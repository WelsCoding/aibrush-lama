"""The loop: a local model, a set of tools, a canvas — and a human who may interrupt.

One *turn* is: send the conversation, stream the answer, run whichever tools the model called,
feed the answers back, repeat until the model stops calling tools (or the step budget runs out).

Steering is the point of the prompt box at the bottom of the window. A message typed while the
model paints either
  * *queues* — it is appended as a user message and the model reads it at the next step, or
  * *cuts in* — generation is stopped at the next chunk and the message becomes the last thing the
    model sees, so "but add more clouds to the sky" lands before the model has finished its plan.
"""
from __future__ import annotations

import io
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image

from . import tools as toolbox
from .llm.server import Chunk, LLMError, LlamaServer
from .painting import Painting

SYSTEM = """You are a painter. You paint on a canvas with brushes, paint and a hand — the way a painter does.
You do not fill in pixels and you do not trace pictures. Every stroke is a decision with a reason:
a form, a light, an edge, an accent.

Your canvas is {w}×{h} px. The painting is {where}.

How you work — this is the whole job, in order:
 1. `plan` once: what is primary, what is secondary, the order of work, which brush for which part,
    where the paint is thick, where an edge is hard. Then start painting in the same answer.
 2. Block in the big masses first with a wide brush and a `wash` or a few long `stroke`s. Then the
    middle tones, then the accents with a small brush. Back to front.
 3. Call `look` after every few strokes. The canvas is the only judge of what came out. When it is
    wrong, `undo` and do it differently — do not layer corrections on top.
 4. If a reference is attached you may `look_reference` now and then and ask `describe_reference` /
    `sample_reference` for words and numbers about it. You may NEVER copy the reference: do not
    sample its pixels into paint. Decide what it shows and paint that from your own knowledge.
 5. Wet paint mixes with the next stroke. `dry` a layer before painting over it cleanly, or paint
    wet-into-wet on purpose.
 6. A wide brush for masses, a small one for accents. Paint until the sheet is done.
 7. When it is done, `critique` with an honest list of what is weak, then `save_project`.

**Every answer that changes the canvas must contain a tool call.** A sentence about what you are
about to do, without the call, does nothing at all — the client sees an answer with no tool in it and
asks you again. Say at most one short sentence, then make the call. Do not stop to report progress
and wait; go on until the painting is finished or the client stops you.

Tools: stroke · wash · look · look_reference · describe_reference · sample_reference · measure_canvas ·
dry · new_layer · palette · undo · save_project · plan · critique.

{extra}"""

STEER_NOTE = ('The painter interrupted you with a new instruction. Take it as the command of the '
              'client: adjust what you are doing, say in one sentence how, and go on.')

NUDGE = """Nothing happened on the canvas: your last answer contained no tool call, and the sheet only
changes when a tool is called. Talking about painting does not paint.

Answer in one sentence at most, and then call the tool you were describing. If you wrote that you will
look at the reference, call `look_reference`. If you described a stroke, call `stroke` (or `wash`) with
its points, colour, brush and load. If you have no plan yet, call `plan` first.

Do not describe what you are about to do and stop — the call has to be in the answer."""

TOOL_FAILED = """Your last tool call did not run, and nothing changed on the canvas because of it.

Read the reason in the tool answer above. Then do something that works: correct the arguments and call
the same tool again (fewer points, a colour as [r, g, b], a region inside the canvas), or use a
different tool. Describing the painting does not paint it — the next thing you write must be a call."""

NUDGE_SEVERE = """Still nothing on the canvas ({n} answers in a row without a tool call). Stop describing the
painting and start it.

Call one of: stroke, wash, plan, look_reference, dry, palette. Nothing else you write counts until one
of those has been called."""

PROMPT_RULES = """How to call a tool in this session — read this twice, it is the only way anything happens:

* Every answer is **one tool call**, written as one line of JSON:
  {{"name": "stroke", "arguments": {{"points": [[100, 200], [400, 260]], "color": [90, 60, 40],
  "brush": "flat", "width": 60, "layer": "sky"}}}}
* One short sentence about what you are doing may come *before* the JSON — the person watching reads
  it. Nothing after the JSON: the client runs the call, answers with the result, and asks again.
* Do not wrap the JSON in a code fence.
* If you want to say something, use the sentence in the call itself: a `plan` or a `critique` call.

The tools:
{catalogue}"""


@dataclass
class StepReport:
    """What happened in a turn — for the window and for the benchmark log."""
    steps: int = 0
    tool_calls: list = field(default_factory=list)
    text: str = ''
    reasoning: str = ''
    stopped: bool = False
    stop_reason: str = ''                           # 'finished' | 'no tools' | 'budget' | 'stopped'
    seconds: float = 0.0
    tokens: dict = field(default_factory=dict)


class Agent:
    """Drives one painting with one server. Not thread-safe on its own: `run` is called from a worker."""

    def __init__(self, painting: Painting, server: LlamaServer | None = None, *, max_steps: int = 200,
                 temperature: float = 0.7, max_tokens: int = 900, thinking: bool = True,
                 tool_mode: str = 'auto',
                 on_event: Callable[[str, dict], None] | None = None, mock=None):
        self.painting = painting
        self.server = server
        self.mock = mock
        self.max_steps = int(max_steps)
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.thinking = bool(thinking)
        self.on_event = on_event or (lambda kind, data: None)
        self.messages: list[dict] = []
        self.steers: 'queue.Queue[tuple[str, str]]' = queue.Queue()
        self._stop = threading.Event()
        self._interrupt = threading.Event()
        self.log: list[dict] = []
        # A model that answers in prose and never calls a tool is the commonest way a local model
        # fails at this. One sentence of narration is not the end of a turn, it is a stall.
        self._silent = 0                 # answers in a row with no tool call
        self.max_silent = 6              # after this many, say what is wrong and end the turn
        self._tool_choice = True         # whether this llama-server accepts tool_choice='required'
        # A build without `--jinja` rejects the `tools` param with a 400 ("tools param requires
        # --jinja flag"). Every request then fails and nothing is ever painted: the catalogue in the
        # system message is enough on its own, so the array is dropped for the rest of the turn.
        self._tools_channel = True
        self.mode = tool_mode if tool_mode in ('native', 'prompt') else 'auto'
        self._chosen_mode = ''           # the mode that actually worked, once one has
        self._mode_used = ''             # how the last answer was asked for
        self._wrapping_up = False        # `save_project` was called: a plain answer now means finished
        # Has the reference been put in front of the model? A vision model that is merely *told* a
        # reference exists never sees it, and paints a picture of the prompt instead of the photo.
        self._reference_sent = False
        # How many tokens one request may spend, as the server reports it (0 = it will not say). The
        # history is fitted to it *before* sending: a prompt that grows past the context is truncated
        # mid-answer, and a tool call cut in half is what poisons a session.
        self.context_tokens = 0
        self._repaired = False           # the history has been repaired once this turn
        self._repair_rounds = 0          # cut-off answers this turn (bounded: two)
        self._tool_worked = False        # did any tool of this turn actually do something?
        self._init_messages()

    # ------------------------------------------------------------------ conversation

    def _init_messages(self) -> None:
        where = 'a fresh sheet' if not self.painting.strokes else f'{len(self.painting.strokes)} strokes in'
        extra = ''
        doc = _the_doc()
        if doc:
            extra = ('The client left a note about how this bench is expected to be used — follow it '
                     'where it does not contradict the rules above:\n\n' + doc + '\n')
        self.messages = [{'role': 'system', 'content': SYSTEM.format(
            w=self.painting.width, h=self.painting.height, where=where, extra=extra)}]

    def new_reference(self) -> None:
        """A different reference (or the first one): send its picture with the next turn."""
        self._reference_sent = False
        # How many tokens one request may spend, as the server reports it (0 = it will not say). The
        # history is fitted to it *before* sending: a prompt that grows past the context is truncated
        # mid-answer, and a tool call cut in half is what poisons a session.
        self.context_tokens = 0
        self._repaired = False           # the history has been repaired once this turn
        self._repair_rounds = 0          # cut-off answers this turn (bounded: two)
        self._tool_worked = False        # did any tool of this turn actually do something?

    def system_note(self, text: str) -> None:
        """Append a note to the system message (a new reference, a change of budget)."""
        self.messages[0]['content'] += '\n\n' + text

    def say(self, role: str, text: str) -> None:
        self.messages.append({'role': role, 'content': text})

    def steer(self, text: str, mode: str = 'queue') -> None:
        """A message from the human. mode: 'queue' (next step) or 'cut' (interrupt generation now)."""
        self.steers.put((mode, text))
        if mode == 'cut':
            self._interrupt.set()

    def stop(self) -> None:
        self._stop.set()
        self._interrupt.set()

    # ------------------------------------------------------------------ one turn

    def _with_contract(self, messages: list[dict], mode: str) -> list[dict]:
        """The messages to send. In prompt mode the tool contract is appended to the system message."""
        if mode != 'prompt':
            return messages
        out = list(messages)
        out[0] = dict(out[0])
        out[0]['content'] = out[0]['content'] + '\n\n' + PROMPT_RULES.format(catalogue=toolbox.catalogue())
        # A model that answered with a tool call as text must not see that JSON echoed back as its own
        # turn: it would copy the shape, and the conversation would fill with fake calls.
        shaped = []
        for m in out:
            if m.get('role') == 'assistant' and not m.get('tool_calls') and _looks_like_a_call(m.get('content')):
                shaped.append({'role': 'assistant', 'content': '…'})
                continue
            if m.get('role') == 'tool' and isinstance(m.get('content'), str):
                shaped.append({'role': 'user',
                               'content': 'The tool answered:\n' + m['content'] + '\n\nNext call?'})
                continue
            shaped.append(m)
        return shaped

    def run(self, prompt: str = '', images: list[bytes] | None = None) -> StepReport:
        """One turn: ask, run the tools the answer asks for, repeat.

        It ends when the model stops calling tools *after* it has saved the project, when it has
        answered several times in a row without touching the canvas, when the step budget is gone,
        or when the human presses Stop — and `stop_reason` says which.
        """
        report = StepReport()
        t0 = time.time()
        # a previous Stop must not end this turn before it starts: the flags are per-turn state
        self._stop.clear()
        self._interrupt.clear()
        self._silent = 0
        self._wrapping_up = False
        self._repaired = False
        self._repair_rounds = 0
        self._tool_worked = False
        self._learn_context()
        if prompt:
            images = list(images or [])
            if self.painting.reference is not None and not self._reference_sent:
                images.append(png_bytes(self.painting.reference))
                self._reference_sent = True
                prompt += ('\n\nThe reference image is attached to this message — look at it before '
                           'you plan. It is not a picture to copy: paint what it shows.')
            self._send_user(prompt, images)
            if images:
                self._reference_msg = self.messages[-1]     # the picture the whole turn is about
        for step in range(self.max_steps):
            if self._stop.is_set():
                report.stopped = True
                report.stop_reason = 'stopped'
                break
            self._drain_steers()
            self._fit_history()
            try:
                msg, chunk = self._one_completion()
            except StopIteration:
                report.stop_reason = 'finished'
                break
            report.steps += 1
            report.text += chunk.text
            report.reasoning += chunk.reasoning
            if chunk.text.strip():
                self.on_event('text', {'text': chunk.text})
            if chunk.reasoning.strip():
                self.on_event('reasoning', {'text': chunk.reasoning})
            if chunk.incomplete_calls and not chunk.tool_calls:
                # the answer stopped in the middle of the arguments (usually: the context was full).
                # Nothing is recorded: llama.cpp re-parses every recorded call, and half an object
                # there is an HTTP 500 on *every* later request — the session would be over.
                if self._repair_rounds < 2:
                    self._repair_rounds += 1
                    self._fit_history(force=0.5)
                    self.on_event('note', {'text': 'the tool call was cut off before its arguments were '
                                                   'complete — shortening the conversation and asking '
                                                   'again'})
                    continue
                self.on_event('error', {'text': 'the model keeps writing tool calls that are cut off: '
                                                'the answer does not fit the context. Raise the '
                                                'context in Settings, or start a new session.'})
                report.stop_reason = 'no tools'
                break
            if chunk.incomplete_calls:
                self.on_event('note', {'text': f'{chunk.incomplete_calls} tool call(s) in that answer '
                                               f'were cut off — not run'})
            if not chunk.tool_calls:
                if chunk.finish_reason == 'length' and self.thinking and self.mock is None:
                    # Cut off at `max_tokens` before it got to the call. With a thinking template the
                    # reasoning alone can eat the whole budget, and asking again the same way would
                    # truncate the same way — the turn then burns every step and paints nothing.
                    self.thinking = False
                    self.on_event('note', {'text': f'the answer was cut off after {self.max_tokens} '
                                                   f'tokens before it called a tool — asking again '
                                                   f'with thinking off'})
                    continue
                if chunk.finish_reason == 'length' and self.mock is None and self._repair_rounds < 2:
                    # thinking is already off: the conversation is what does not fit. Drop its
                    # oldest steps and ask the same question again rather than repeat the truncation
                    self._repair_rounds += 1
                    self._fit_history(force=0.5)
                    continue
                self.messages.append({'role': 'assistant', 'content': chunk.text or ''})
                if report.tool_calls and self._tool_worked:
                    # it has already touched the canvas this turn: the last answer is a sign-off, not a
                    # stall. (An answer with no tool call *before* any tool is the stall this guards.)
                    report.stop_reason = 'finished'
                    break
                if self.mock is not None:
                    continue          # a scripted model narrates between calls: it ends on its own word
                if self._wrapping_up:
                    report.stop_reason = 'finished'
                    break             # it saved the project and is telling us about it
                self._silent += 1
                if self._silent > self.max_silent:
                    report.stop_reason = 'no tools'
                    self.on_event('error', {
                        'text': f'nothing was painted: {self._silent} answers in a row, none with a '
                                f'tool call. The model talks about painting instead of calling the '
                                f'tools. Check that llama-server was built with tool support (it needs '
                                f'a recent llama.cpp) and that the model has a tool-calling template — '
                                f'Qwen2.5/3 instruct, Mistral and most recent models do.'})
                    break
                self.on_event('nudge', {'text': f'no tool call in that answer ({self._silent}) — asking it '
                                                f'to paint rather than describe'})
                if report.tool_calls:
                    # the calls it made came back refused: nothing on the sheet changed because of
                    # them, so this is not a sign-off. Tell it why, and what to do instead.
                    reminder = TOOL_FAILED
                elif self._silent == 1:
                    reminder = NUDGE
                else:
                    reminder = NUDGE_SEVERE.format(n=self._silent)
                self.messages.append({'role': 'user', 'content': reminder})
                continue
            self._silent = 0
            if self._wrapping_up and not (set(c['name'] for c in chunk.tool_calls) - _AFTER_SAVE):
                # it saved the project and is now only admiring it — `critique`, `look`, another
                # `save_project`: that is the end of a turn, not a reason to keep it running
                report.stop_reason = 'finished'
                break
            self.messages.append({'role': 'assistant', 'content': chunk.text or '',
                                 'tool_calls': [{'id': f'call_{step}_{i}', 'type': 'function',
                                                 'function': {'name': c['name'], 'arguments': c['arguments']}}
                                                for i, c in enumerate(chunk.tool_calls)]})
            for i, call in enumerate(chunk.tool_calls):
                if self._stop.is_set():
                    break
                got = self._run_tool(call)
                report.tool_calls.append(got['name'])
                if isinstance(got['answer'], dict) and got['answer'].get('ok') is not False:
                    self._tool_worked = True
                self._wrapping_up = got['name'] == 'save_project'
                self.messages.append({'role': 'tool', 'tool_call_id': f'call_{step}_{i}',
                                      'content': json.dumps(got['answer'], ensure_ascii=False)[:4000]})
                if got.get('picture') is not None:
                    self._send_user(_picture_note(got['name'], got['picture']), [png_bytes(got['picture'])])
                self.on_event('tool', {'name': got['name'], 'answer': _thin(got['answer']),
                                       'strokes': len(self.painting.strokes)})
            self._drain_steers()
        else:
            report.stop_reason = 'budget'
            self.on_event('note', {'text': f'the step budget ran out ({self.max_steps} steps) — press '
                                           f'Start painting to go on, or raise it in Settings'})
        report.seconds = time.time() - t0
        self.on_event('turn_end', {'steps': report.steps, 'seconds': round(report.seconds, 1),
                                   'strokes': len(self.painting.strokes),
                                   'reason': report.stop_reason})
        return report

    # ------------------------------------------------------------------ internals

    def _trim_pictures(self, keep: int = 2) -> None:
        """Keep only the newest few pictures in the conversation.

        Every `look` (and every turn with a reference) adds an image to the history, and an image is
        up to a thousand tokens that are re-sent with every later step. Left alone, the prompt of a
        long turn fills the context with pictures of the canvas as it was an hour ago — until
        llama-server refuses the request as too long.
        """
        picture_msgs = [m for m in self.messages
                        if isinstance(m.get('content'), list)
                        and any(part.get('type') == 'image_url' for part in m['content'])
                        and m is not getattr(self, '_reference_msg', None)]   # the reference stays
        for m in (picture_msgs[:-keep] if keep > 0 else picture_msgs):
            m['content'] = [part if part.get('type') != 'image_url' else
                            {'type': 'text', 'text': '[a look at the canvas from an earlier step]'}
                            for part in m['content']]

    def _compact(self, keep: int = 16) -> int:
        """Drop the oldest steps of this turn, so a long session does not outgrow the context.

        The system message and the opening user turn (the prompt and the reference) stay: they are
        what the painting is *about*. Tool answers are the bulkiest part of a history, so they are
        shortened first. Returns how many messages went.
        """
        system = self.messages[:1]
        rest = self.messages[1:]
        opening, body = [], rest
        if rest and rest[0].get('role') == 'user':
            opening, body = [rest[0]], rest[1:]
        dropped = 0
        while len(body) > keep:
            # never start the kept history with a tool answer or a bare answer: the model would see
            # a result whose call it never made
            body.pop(0)
            dropped += 1
            while body and body[0].get('role') in ('tool',):
                body.pop(0)
                dropped += 1
        for m in body:
            if m.get('role') == 'tool' and isinstance(m.get('content'), str) and len(m['content']) > 600:
                m['content'] = m['content'][:600] + ' … (shortened)'
        self.messages = system + opening + body
        return dropped

    # ------------------------------------------------------------------ the context

    def _estimate_tokens(self, messages: list[dict] | None = None) -> int:
        """A rough size of the conversation in tokens (~3.5 characters each, a picture is 1024)."""
        total = 0
        for m in (messages if messages is not None else self.messages):
            content = m.get('content')
            if isinstance(content, str):
                total += len(content) / 3.5
            elif isinstance(content, list):
                for part in content:
                    if part.get('type') == 'image_url':
                        total += 1024
                    else:
                        total += len(str(part.get('text', ''))) / 3.5
            total += len(json.dumps(m.get('tool_calls') or [])) / 3.5
            total += 8
        return int(total)

    def _fit_history(self, force: float = 0.0) -> int:
        """Keep the conversation inside the context *before* the server truncates it.

        Left alone, every step re-sends all the tool answers and the pictures of a canvas that has
        been painted over ten times, until llama.cpp cuts the answer off at the context limit — which
        is how a tool call arrives half written. Returns how many messages were dropped.
        """
        if not self.context_tokens:
            return 0
        budget = max(1024, self.context_tokens - int(self.max_tokens) - 512)
        if force:                       # the answer was cut off: aim well below the limit
            budget = max(512, int(budget * float(force)))
        dropped = 0
        while self._estimate_tokens() > budget and len(self.messages) > 3:
            before = len(self.messages)
            self._compact(keep=max(4, len(self.messages) - 1))
            if len(self.messages) >= before:      # nothing left to drop
                break
            dropped += before - len(self.messages)
        if dropped:
            self.on_event('note', {'text': f'the turn ran out of context: dropped {dropped} of the '
                                           f'oldest steps to stay inside {self.context_tokens} tokens'})
        return dropped

    def _learn_context(self) -> None:
        """Ask the server how much context one request gets (once per turn)."""
        if self.context_tokens or self.server is None or self.mock is not None:
            return
        try:
            self.context_tokens = int(self.server.context_tokens() or 0)
        except Exception:
            self.context_tokens = 0

    def _repair_history(self) -> int:
        """Make a conversation the server will accept again.

        llama.cpp parses the `arguments` of every assistant tool call it is given. One that is not
        complete JSON — a call cut off at the context limit, or written by an older version of this
        app — makes it answer HTTP 500 to *every* request that contains it, so the session cannot be
        continued at all. Such a call is removed here, and its answer with it.
        """
        fixed = 0
        kept: list[dict] = []
        for m in self.messages:
            if m.get('role') == 'assistant' and m.get('tool_calls'):
                good = [c for c in m['tool_calls'] if _call_arguments_ok(c)]
                if len(good) != len(m['tool_calls']):
                    fixed += len(m['tool_calls']) - len(good)
                    m = dict(m)
                    m['tool_calls'] = good
                    m['content'] = (m.get('content') or '') + (
                        ' (a tool call was cut off before its arguments were complete)').strip()
                    if not good:
                        m.pop('tool_calls', None)
            kept.append(m)
        # a tool answer whose call no longer exists is rejected by some templates too
        live = {c.get('id') for m in kept if m.get('role') == 'assistant'
                for c in (m.get('tool_calls') or [])}
        cleaned = [m for m in kept if not (m.get('role') == 'tool' and m.get('tool_call_id')
                                           and m['tool_call_id'] not in live)]
        fixed += len(kept) - len(cleaned)
        self.messages = cleaned
        return fixed

    def _send_user(self, text: str, images: list[bytes]) -> None:
        if not images:
            self.messages.append({'role': 'user', 'content': text})
            return
        content: list[dict] = [{'type': 'text', 'text': text}]
        for png in images:
            import base64
            png = np.ascontiguousarray(png) if isinstance(png, np.ndarray) else png
            content.append({'type': 'image_url',
                            'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(png).decode()}})
        self.messages.append({'role': 'user', 'content': content})
        self._trim_pictures()
        self.on_event('image', {'png': png})

    def _drain_steers(self) -> None:
        while True:
            try:
                mode, text = self.steers.get_nowait()
            except queue.Empty:
                return
            self.messages.append({'role': 'user', 'content': f'{STEER_NOTE}\n\n{text}'})
            self.on_event('steer', {'text': text, 'mode': mode})
            self._interrupt.clear()

    def _one_completion(self) -> tuple[dict, Chunk]:
        # Once a server has refused the `tools` array, every later answer goes without it — the
        # catalogue in the system message is what carries the tools for the rest of the session.
        tools = toolbox.specs() if self._tools_channel else None
        if self.mock is not None:
            chunk = self.mock.next(self.messages, self.painting)
            return self.messages[-1], chunk
        if self.server is None:
            raise RuntimeError('no server and no mock: nothing to talk to')
        text, reasoning, calls = [], [], []
        finish = ''
        incomplete = 0
        self._interrupt.clear()
        stop = lambda: self._interrupt.is_set() or self._stop.is_set()      # noqa: E731
        # After a silent answer, ask the server to *require* a tool call: some templates answer prose
        # forever when the choice is left to them. Not every build accepts 'required', so fall back.
        # In prompt mode the answer is *only* a call, so the model may keep native tools too — a
        # template that can emit them will, and nothing is lost if it does not.
        choice = 'required' if (self._silent and self._tool_choice) else 'auto'
        kw = dict(tools=tools, tool_choice=choice, temperature=self.temperature,
                  max_tokens=self.max_tokens, thinking=self.thinking, mode='native',
                  should_stop=stop)

        def set_mode():
            """Pick how the tools are offered now (`_tools_channel` can change mid-turn)."""
            nonlocal mode
            mode = self._mode_used = self._mode_for_this_answer()
            kw['mode'] = mode

        mode = 'native'
        set_mode()

        def once():
            nonlocal finish, incomplete
            got = []
            for c in self.server.chat(self._with_contract(self.messages, mode), **kw):
                got.append(c)
                if c.text:
                    text.append(c.text)
                    self.on_event('delta', {'text': c.text})
                if c.reasoning:
                    reasoning.append(c.reasoning)
                    self.on_event('delta_reasoning', {'text': c.reasoning})
                if c.finish_reason:
                    # the aggregated call chunk says 'tool_calls'; a real 'length' (the answer was cut
                    # off) must not be overwritten by it
                    if not (finish == 'length' and c.finish_reason == 'tool_calls'):
                        finish = c.finish_reason
                incomplete += int(getattr(c, 'incomplete_calls', 0) or 0)
                calls.extend(c.tool_calls)
                # NOT `break` on the finish_reason chunk: the assembled tool calls are yielded after
                # the stream ends, so breaking on the first `done` throws the calls away. That was a
                # real bug — a model that called `wash` perfectly produced `0 strokes` every turn.
                if c.done and c.tool_calls:
                    break
            return got

        def retry(**changes):
            """Throw away the partial answer and ask again with different arguments."""
            nonlocal finish
            kw.update(changes)
            del text[:], reasoning[:], calls[:]
            finish = ''
            once()

        try:
            once()
        except LLMError as e:
            if self._tools_channel and _tools_rejected(str(e)):
                # llama-server without `--jinja` (or a template that cannot take a tools array):
                # the request itself is refused, so *every* turn would end as an HTTP error and the
                # sheet would stay empty. The written catalogue in the system message does not need
                # the array — keep painting.
                self._tools_channel = False
                set_mode()                     # …which now means the written catalogue
                self.on_event('note', {'text': 'this llama-server refuses the `tools` array (a build '
                                               'without `--jinja`?): offering the tools as a written '
                                               'catalogue in the prompt instead, so the turn goes on'})
                retry(tools=None, tool_choice=None)
            elif choice != 'auto' and _rejected_tool_choice(str(e)):
                self._tool_choice = False      # this build does not know tool_choice='required'
                self.on_event('note', {'text': 'this llama-server does not accept tool_choice="required" '
                                               '— asking in words instead'})
                retry(tool_choice='auto')
            elif not self._repaired and _tool_call_unreadable(str(e)):
                # llama.cpp refuses to parse a tool call whose arguments are not JSON — a call cut off
                # in an earlier step is in the history, and every request that contains it fails.
                # Removing it is the difference between a session that can be continued and one that
                # answers 500 forever.
                self._repaired = True
                fixed = self._repair_history()
                self.on_event('note', {'text': f'llama-server could not read a tool call in the '
                                               f'history (it was cut off earlier): removed {fixed} '
                                               f'broken call(s) and asked again'})
                retry()
            elif _context_overflow(str(e)):
                # the conversation outgrew the context llama.cpp fitted to this GPU: keep the opening
                # of the turn and the last few steps, and ask again rather than ending on an HTTP error
                dropped = self._compact()
                self.on_event('note', {'text': f'the conversation did not fit the context — dropped '
                                               f'{dropped} of the oldest steps and asked again'})
                retry()
            else:
                raise
        if not calls:
            # Some templates cannot use the tool-call channel and write the call into the text
            # instead ("{"name": "stroke", "arguments": {...}}" — Qwen3-VL does this in some modes).
            # Reading it out is the difference between a painter and a model that only talks.
            calls = extract_tool_calls(''.join(text))
            if calls:
                self.on_event('note', {'text': f'read {len(calls)} tool call(s) out of the text — this '
                                               f'template writes calls as text'})
        # last line of defence: a call whose arguments are not complete JSON never leaves here, who
        # ever produced it — recording one is what makes every later request fail with HTTP 500
        usable = [c for c in calls if _call_arguments_ok(c)]
        incomplete += len(calls) - len(usable)
        calls = usable
        self._note_mode_result(bool(calls))
        return self.messages[-1], Chunk(text=''.join(text), reasoning=''.join(reasoning), tool_calls=calls,
                                        done=True, finish_reason=finish, incomplete_calls=incomplete)

    def _mode_for_this_answer(self) -> str:
        """Which way to offer the tools this time.

        'auto' starts with the native `tools` array and, after one stall there, switches to the
        catalogue in the system message. A real model that answers with a paragraph is not shy — its
        template is not emitting calls at all, and asking again in the same form does not fix that.
        """
        if not self._tools_channel:
            return 'prompt'                    # the array is refused: the catalogue has to carry it
        if self.mode in ('native', 'prompt'):
            return self.mode
        if self._chosen_mode:
            return self._chosen_mode
        return 'prompt' if self._silent >= 1 else 'native'

    def _note_mode_result(self, got_calls: bool) -> None:
        """Remember the way of asking that produced a call, so later steps do not re-learn it."""
        if got_calls and self._mode_used in ('native', 'prompt'):
            self._chosen_mode = self._mode_used

    def _run_tool(self, call: dict) -> dict:
        name = call.get('name', '')
        answer = toolbox.call(self.painting, name, call.get('arguments', '{}'))
        picture = answer.pop('picture', None) if isinstance(answer, dict) else None
        self.log.append({'at': time.time(), 'tool': name, 'answer': _thin(answer)})
        if name in ('stroke', 'wash') and isinstance(answer, dict) and answer.get('ok'):
            self.on_event('paint', {'strokes': len(self.painting.strokes)})
        return {'name': name, 'answer': answer, 'picture': picture}

    # ------------------------------------------------------------------ serialisation

    def to_json(self) -> dict:
        return {'messages': self.messages, 'max_steps': self.max_steps, 'temperature': self.temperature,
                'log': self.log[-500:]}

    @classmethod
    def from_json(cls, d: dict, painting: Painting, server, **kw) -> 'Agent':
        a = cls(painting, server, max_steps=int(d.get('max_steps', 200)),
                temperature=float(d.get('temperature', 0.7)), **kw)
        if d.get('messages'):
            a.messages = d['messages']
        a.log = d.get('log', [])
        return a


def png_bytes(array: np.ndarray) -> bytes:
    """A numpy picture (or already-encoded PNG bytes) → PNG bytes."""
    if isinstance(array, (bytes, bytearray)):
        return bytes(array)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(array)).save(buf, format='PNG')
    return buf.getvalue()


def _picture_note(name: str, picture: np.ndarray) -> str:
    what = 'the reference' if name == 'look_reference' else 'your canvas'
    return (f'Here is {what} as you asked to see it ({picture.shape[1]}×{picture.shape[0]} px). '
            f'Look at it, then go on painting.')


def _the_doc() -> str:
    """An optional note about this bench, read once: `PAINTBENCH_DOC`, else `app/PAINTBENCH.md`.

    It is how a user explains their own expectations to the model (what "recreate this as an oil
    painting" means to them) without editing the code.
    """
    import os

    from . import config
    candidates = [os.environ.get('PAINTBENCH_DOC', ''), str(config.APP_DIR / 'PAINTBENCH.md')]
    for path in candidates:
        if path and os.path.isfile(path):
            try:
                with open(path, encoding='utf-8') as f:
                    text = f.read().strip()
                return text[:6000]
            except OSError:
                continue
    return ''


_AFTER_SAVE = {'save_project', 'critique', 'look', 'measure_canvas'}


def _xml_tool_calls(text: str) -> list[dict]:
    """Qwen's native dialect, when the template leaks a call into the content.

    `<tool_call><function=wash><parameter=region>[0,0,300,120]</parameter>...` — values are JSON
    when they are lists, numbers or objects, and bare strings otherwise.
    """
    import re
    out = []
    for m in re.finditer(r'<function=([a-zA-Z_][\w]*)>(.*?)(?:</function>|<\|tool_call>)', text, re.S):
        name, body = m.group(1), m.group(2)
        if name not in toolbox.ALL:
            continue
        args = {}
        for pm in re.finditer(r'<parameter=([a-zA-Z_][\w]*)>(.*?)(?:</parameter>|<\|)', body, re.S):
            key, raw = pm.group(1), pm.group(2).strip()
            try:
                args[key] = json.loads(raw)
            except json.JSONDecodeError:
                args[key] = raw
        out.append({'name': name, 'arguments': json.dumps(args)})
    return out


def _looks_like_a_call(content) -> bool:
    """Did this assistant turn consist of a tool call written as text?"""
    return isinstance(content, str) and bool(content.strip().startswith('{')) and \
        bool(extract_tool_calls(content))


def extract_tool_calls(text: str) -> list[dict]:
    """Find tool calls written into the answer as text, for templates with no tool channel.

    Accepts the shapes models actually produce: a JSON object with "name" and "arguments"
    (Hermes/Qwen), or the same wrapped in <tool_call>…</tool_call>. Arguments may be a JSON string or
    an object. A name that is not one of our tools is left alone — the model gets no answer for it,
    which is exactly what the server would do with a malformed call.
    """
    import re

    found: list[dict] = []
    found += _xml_tool_calls(text)
    candidates = re.findall(r'<tool_call>\s*(\{.*?\})\s*</tool_call>', text, re.S)
    # a bare JSON object in the prose: find each '{' and walk to its matching '}' — a nested
    # "arguments" object means a non-greedy regex stops in the wrong place
    for m in re.finditer(r'\{\s*"name"\s*:', text):
        depth, i = 0, m.start()
        while i < len(text):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    candidates.append(text[m.start():i + 1])
                    break
            i += 1
    for blob in candidates:
        try:
            d = json.loads(blob)
        except json.JSONDecodeError:
            continue
        name = d.get('name')
        args = d.get('arguments', d.get('parameters', {}))
        if not isinstance(name, str) or name not in toolbox.ALL:
            continue
        if isinstance(args, dict):
            args = json.dumps(args)
        if not isinstance(args, str):
            continue
        if any(c['name'] == name and c['arguments'] == args for c in found):
            continue
        try:
            json.loads(args or '{}')
        except json.JSONDecodeError:
            continue
        found.append({'name': name, 'arguments': args})
    return found


def _call_arguments_ok(call: dict) -> bool:
    """Are this tool call's arguments a complete JSON object?

    Two shapes are in play: `{'name', 'arguments'}` as the client produces, and the OpenAI shape
    `{'id', 'type', 'function': {'name', 'arguments'}}` as it is stored in the conversation.
    """
    if not isinstance(call, dict):
        return False
    raw = call.get('arguments')
    if raw is None and isinstance(call.get('function'), dict):
        raw = call['function'].get('arguments')
    try:
        return isinstance(json.loads(raw or '{}'), dict)
    except (json.JSONDecodeError, TypeError):
        return False


def _tool_call_unreadable(message: str) -> bool:
    """Did llama-server reject the *history* because a recorded tool call is not valid JSON?"""
    m = message.lower()
    return ('tool call' in m and ('json' in m or 'parse' in m)) or 'failed to parse tool call' in m


def _context_overflow(message: str) -> bool:
    """Did llama-server refuse the request because the conversation is longer than its context?"""
    m = message.lower()
    return ('context' in m and ('exceed' in m or 'too long' in m or 'too large' in m)) or \
        'n_past' in m


def _tools_rejected(message: str) -> bool:
    """Does this error mean the server will not take a `tools` array at all?

    llama.cpp says `tools param requires --jinja flag`; a template without tool support can also end
    in a 400 that names the tools. Either way the catalogue is the way in, not an HTTP error.
    """
    m = message.lower()
    if 'requires --jinja' in m or 'requires --tools' in m:
        return True
    return ('tools' in m and ('http 400' in m or 'http 422' in m)
            and 'tool_choice' not in m)


def _rejected_tool_choice(message: str) -> bool:
    """Does this error mean the server does not accept `tool_choice='required'`?"""
    m = message.lower()
    return 'tool_choice' in m or ('400' in m and 'tool' in m)


def _thin(answer: Any) -> Any:
    if isinstance(answer, dict):
        return {k: (v if not isinstance(v, np.ndarray) else f'<picture {v.shape}>')
                for k, v in answer.items() if k != 'picture'}
    return answer
