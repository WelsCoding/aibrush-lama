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
from .llm.server import Chunk, LlamaServer
from .painting import Painting

SYSTEM = """You are a painter. You paint on a canvas with brushes, paint and a hand — the way a painter does.
You do not fill in pixels and you do not trace pictures. Every stroke is a decision with a reason:
a form, a light, an edge, an accent.

Your canvas is {w}×{h} px. The painting is {where}.

How you work:
 1. Call `plan` once at the start: what is primary, what is secondary, the order of work, which brush
    for which part, where the paint is thick, where an edge is hard.
 2. Block in the big masses first with a wide brush and a `wash` or a few long `stroke`s. Then build
    the middle tones, then the accents with a small brush. Paint from the back to the front.
 3. Call `look` after every few strokes. The canvas is the only judge of what came out. When it is
    wrong, `undo` and do it differently — do not layer corrections on top.
 4. If a reference image is attached you may `look_reference` now and then and ask
    `describe_reference` / `sample_reference` for words and numbers about it. You may NEVER copy the
    reference. Do not sample its pixels into paint; decide what it shows and paint that from your own
    knowledge. Looking is allowed, tracing is not.
 5. Wet paint mixes with the next stroke. `dry` a layer before you paint over it cleanly, or paint
    wet-into-wet on purpose.
 6. Keep the number of strokes honest: a wide brush for masses, a small one for accents.
 7. When the sheet is done, call `critique` with an honest list of what is weak, then `save_project`.

Answer with tool calls, and with a sentence or two of what you are doing and why. Short sentences.
"""

STEER_NOTE = ('The painter interrupted you with a new instruction. Take it as the command of the '
              'client: adjust what you are doing, say in one sentence how, and go on.')


@dataclass
class StepReport:
    """What happened in a turn — for the window and for the benchmark log."""
    steps: int = 0
    tool_calls: list = field(default_factory=list)
    text: str = ''
    reasoning: str = ''
    stopped: bool = False
    seconds: float = 0.0
    tokens: dict = field(default_factory=dict)


class Agent:
    """Drives one painting with one server. Not thread-safe on its own: `run` is called from a worker."""

    def __init__(self, painting: Painting, server: LlamaServer | None = None, *, max_steps: int = 200,
                 temperature: float = 0.7, max_tokens: int = 900, thinking: bool = True,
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
        self._init_messages()

    # ------------------------------------------------------------------ conversation

    def _init_messages(self) -> None:
        where = 'a fresh sheet' if not self.painting.strokes else f'{len(self.painting.strokes)} strokes in'
        self.messages = [{'role': 'system', 'content': SYSTEM.format(
            w=self.painting.width, h=self.painting.height, where=where)}]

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

    def run(self, prompt: str = '', images: list[bytes] | None = None) -> StepReport:
        report = StepReport()
        t0 = time.time()
        if prompt:
            self._send_user(prompt, images or [])
        for step in range(self.max_steps):
            if self._stop.is_set():
                report.stopped = True
                break
            self._drain_steers()
            try:
                msg, chunk = self._one_completion()
            except StopIteration:
                break
            report.steps += 1
            report.text += chunk.text
            report.reasoning += chunk.reasoning
            if chunk.text.strip():
                self.on_event('text', {'text': chunk.text})
            if chunk.reasoning.strip():
                self.on_event('reasoning', {'text': chunk.reasoning})
            if not chunk.tool_calls:
                self.messages.append({'role': 'assistant', 'content': chunk.text or ''})
                if self.mock is not None:
                    continue          # a scripted model narrates between calls: its turn ends on its own word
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
                self.messages.append({'role': 'tool', 'tool_call_id': f'call_{step}_{i}',
                                      'content': json.dumps(got['answer'], ensure_ascii=False)[:4000]})
                if got.get('picture') is not None:
                    self._send_user(_picture_note(got['name'], got['picture']), [png_bytes(got['picture'])])
                self.on_event('tool', {'name': got['name'], 'answer': _thin(got['answer']),
                                       'strokes': len(self.painting.strokes)})
            self._drain_steers()
        report.seconds = time.time() - t0
        self.on_event('turn_end', {'steps': report.steps, 'seconds': round(report.seconds, 1),
                                   'strokes': len(self.painting.strokes)})
        return report

    # ------------------------------------------------------------------ internals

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
        tools = toolbox.specs()
        if self.mock is not None:
            chunk = self.mock.next(self.messages, self.painting)
            return self.messages[-1], chunk
        if self.server is None:
            raise RuntimeError('no server and no mock: nothing to talk to')
        text, reasoning, calls = [], [], []
        self._interrupt.clear()
        stop = lambda: self._interrupt.is_set() or self._stop.is_set()      # noqa: E731
        for c in self.server.chat(self.messages, tools=tools, temperature=self.temperature,
                                  max_tokens=self.max_tokens, thinking=self.thinking, should_stop=stop):
            if c.text:
                text.append(c.text)
                self.on_event('delta', {'text': c.text})
            if c.reasoning:
                reasoning.append(c.reasoning)
                self.on_event('delta_reasoning', {'text': c.reasoning})
            calls += c.tool_calls
            if c.done and not (c.text or c.reasoning):
                break
        return self.messages[-1], Chunk(text=''.join(text), reasoning=''.join(reasoning), tool_calls=calls, done=True)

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


def _thin(answer: Any) -> Any:
    if isinstance(answer, dict):
        return {k: (v if not isinstance(v, np.ndarray) else f'<picture {v.shape}>')
                for k, v in answer.items() if k != 'picture'}
    return answer
