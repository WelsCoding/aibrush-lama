"""Talk to `llama-server` over its OpenAI-compatible API.

Only the standard library is used, so the app runs with a minimal venv: `urllib` streams the SSE
response, `json` parses it. The client is deliberately small — llama.cpp does the inference, the app
decides what to send and what to do with the tool calls that come back.

Endpoints used (llama.cpp at the pinned commit):
  POST /v1/chat/completions   stream=true, `tools=[…]`, `chat_template_kwargs` for reasoning
  GET  /health                readiness of the server
  GET  /props                 context per slot, the model's real n_ctx
  GET  /v1/models             the alias of the loaded model
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator


class LLMError(RuntimeError):
    """A failed request. `status` is the HTTP code when the server answered at all."""

    def __init__(self, message: str, status: int = 0):
        super().__init__(message)
        self.status = int(status or 0)


@dataclass
class Chunk:
    """One piece of a streamed answer."""
    text: str = ''                                  # visible content
    reasoning: str = ''                             # `reasoning_content`, when the model has it
    tool_calls: list = field(default_factory=list)   # finished tool calls: {'name', 'arguments'}
    done: bool = False
    finish_reason: str = ''                         # 'stop' | 'length' | 'tool_calls' | …
    # A call whose JSON never arrived whole (the answer was cut off at the context limit, or the
    # model wrote half an object). It must never enter the conversation: llama.cpp re-parses the
    # arguments of every assistant tool call, and one that is not JSON makes it answer 500 to every
    # later request — the session is dead from there on.
    incomplete_calls: int = 0
    usage: dict = field(default_factory=dict)
    # How big the prompt actually was, and how much of the answer llama.cpp made, when the server
    # says so (`usage` or `timings` in the stream). The app used to have only a character count and
    # a guess at 3.5 characters to the token — and on a prompt full of point lists and JSON that
    # guess was 20 % short, which is exactly how a prompt ends up at 8105 of 8192 tokens with no
    # room left to write a tool call. `prompt_tokens` is the truth for the *next* fitting.
    prompt_tokens: int = 0
    predicted_tokens: int = 0


def _is_json_object(text: str) -> bool:
    """Are these tool-call arguments a complete JSON object?"""
    try:
        return isinstance(json.loads(text or '{}'), dict)
    except (json.JSONDecodeError, TypeError):
        return False


class LlamaServer:
    """A running llama-server, addressed over HTTP."""

    def __init__(self, base_url: str = 'http://127.0.0.1:8912', api_key: str = '', timeout: float = 600.0,
                 reuse_prompt: bool = True):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.timeout = float(timeout)
        self.reuse_prompt = bool(reuse_prompt)

    # ------------------------------------------------------------------ transport

    def _request(self, method: str, path: str, payload: dict | None = None, stream: bool = False,
                 headers: dict | None = None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        req.add_header('Content-Type', 'application/json')
        # `Connection: close`: a streamed answer left on a keep-alive socket makes llama-server log
        # "exiting due to HTTP server error" and drop the connection. Closing each stream politely
        # costs one TCP handshake per step and keeps the server's log clean.
        req.add_header('Connection', 'close')
        for k, v in (headers or {}).items():
            req.add_header(k, v)
        if self.api_key:
            req.add_header('Authorization', f'Bearer {self.api_key}')
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode('utf-8', 'replace')[:600]
            raise LLMError(f'{method} {path}: HTTP {e.code} {body}', status=e.code) from e
        except urllib.error.URLError as e:
            raise LLMError(f'cannot reach llama-server at {self.base_url} — is it running? ({e.reason})') from e
        return resp

    def alive(self) -> bool:
        try:
            with self._request('GET', '/health') as r:
                return r.status == 200
        except LLMError:
            return False

    def wait_ready(self, seconds: float = 180.0, on_tick: Callable[[float], None] | None = None,
                   should_stop: Callable[[], bool] | None = None,
                   confirm: float = 1.5) -> bool:
        """llama.cpp answers 503 while the model is loading; poll until it is up.

        `should_stop` lets the caller give up early, and it is asked *after* every probe: a 200 from
        something else on the port must not count as "our server is up". The first 200 is therefore
        not returned at once — the loop keeps watching for `confirm` seconds and only then says yes,
        which is what closes the window in which our own process is still dying from a failed bind.
        """
        t0 = time.time()
        first_ok = 0.0
        while time.time() - t0 < seconds:
            if should_stop is not None and should_stop():
                return False
            try:
                with self._request('GET', '/health') as r:
                    if r.status == 200:
                        if not first_ok:
                            first_ok = time.time()
                        elif time.time() - first_ok >= confirm:
                            return True
            except LLMError:
                pass
            if on_tick:
                on_tick(time.time() - t0)
            time.sleep(0.2)
        return False

    def props(self) -> dict:
        try:
            with self._request('GET', '/props') as r:
                return json.loads(r.read().decode())
        except Exception:
            return {}

    def context_tokens(self) -> int:
        """The context one request may use, as the server reports it (0 when it will not say).

        llama.cpp fits the context to the GPU when the app does not pin one, so the number is not
        known in advance — and a conversation that grows past it is truncated mid-answer, which is
        how a tool call ends up half written.
        """
        p = self.props()
        for key in ('n_ctx', 'context_length'):
            if isinstance(p.get(key), (int, float)):
                return int(p[key])
        settings = p.get('default_generation_settings') or {}
        for key in ('n_ctx', 'n_ctx_per_seq'):
            if isinstance(settings.get(key), (int, float)):
                return int(settings[key])
        return 0

    def model_alias(self) -> str:
        try:
            with self._request('GET', '/v1/models') as r:
                d = json.loads(r.read().decode())
            data = d.get('data') or []
            return data[0].get('id', '') if data else ''
        except Exception:
            return ''

    # ------------------------------------------------------------------ chat

    def chat(self, messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.7,
             top_p: float = 0.95, top_k: int = 40, max_tokens: int = 1024,
             thinking: bool = True, stop: list[str] | None = None,
             tool_choice: str = 'auto', mode: str = 'native',
             should_stop: Callable[[], bool] | None = None) -> Iterator[Chunk]:
        """Stream one completion. `should_stop` is polled between chunks — that is how the
        "send a prompt while painter" box interrupts a running generation.

        `mode` decides how the model is *told* about the tools, which is not a detail for a local
        model: 'native' offers the ordinary `tools` array; 'prompt' puts the catalogue into the
        system message *and* still offers the array, so a template that can call natively does so
        and one that cannot has the written form to fall back on; 'off' says nothing about tools
        (vision croppings). A server that refuses the `tools` param outright — a build without
        `--jinja` — makes the request fail with a 400, which is why the caller may pass `tools=None`
        to leave the array out and rely on the catalogue alone.
        """
        mode = (mode or 'native').lower()
        if mode == 'off':
            tools = None
        else:
            tools = tools or None
        payload = {'messages': messages, 'stream': True, 'temperature': float(temperature),
                   'top_p': float(top_p), 'top_k': int(top_k), 'max_tokens': int(max_tokens)}
        # `cache_prompt` (llama.cpp's KV reuse across requests) and drafts from an external
        # `--spec-draft-model` disagree in the same slots: with both on, a chat stops cold after a
        # handful of tokens. The planner warns; this is the last line of defence.
        if not self.reuse_prompt:
            payload['cache_prompt'] = False
        if tools:
            payload['tools'] = tools
            payload['tool_choice'] = tool_choice
        if stop:
            payload['stop'] = list(stop)
        if not thinking:
            payload['chat_template_kwargs'] = {'enable_thinking': False}

        def open_stream(with_usage: bool):
            body = dict(payload)
            if with_usage:
                # ask for the real token counts on the last chunk of the stream (OpenAI's
                # `stream_options`); a build that does not know it is retried without
                body['stream_options'] = {'include_usage': True}
            return self._request('POST', '/v1/chat/completions', body, stream=True)

        try:
            resp = open_stream(True)
        except LLMError as e:
            if 'stream_options' in str(e) or 'include_usage' in str(e):
                resp = open_stream(False)
            else:
                raise
        calls: dict[int, dict] = {}
        prompt_tokens, predicted_tokens = 0, 0
        with resp:
            for raw in resp:
                if should_stop is not None and should_stop():
                    yield Chunk(done=True, text='', reasoning='')
                    return
                line = raw.decode('utf-8', 'replace').strip()
                if not line or not line.startswith('data:'):
                    continue
                body = line[5:].strip()
                if body == '[DONE]':
                    break
                try:
                    d = json.loads(body)
                except json.JSONDecodeError:
                    continue
                if d.get('error'):
                    raise LLMError(str(d['error']))
                choice = (d.get('choices') or [{}])[0]
                delta = choice.get('delta') or {}
                out = Chunk(text=delta.get('content') or '', reasoning=delta.get('reasoning_content') or '',
                            finish_reason=str(choice.get('finish_reason') or ''))
                for tc in delta.get('tool_calls') or []:
                    i = int(tc.get('index', 0))
                    slot = calls.setdefault(i, {'name': '', 'arguments': ''})
                    fn = tc.get('function') or {}
                    if fn.get('name'):
                        slot['name'] = fn['name']
                    if fn.get('arguments'):
                        slot['arguments'] += fn['arguments']
                if choice.get('finish_reason'):
                    out.done = True
                if d.get('usage'):
                    out.usage = d['usage']
                # llama.cpp says how many tokens it was given and how many it made — in `usage`
                # when asked, in `timings` otherwise. Either one is worth more than a guess.
                usage = d.get('usage') or {}
                timings = d.get('timings') or {}
                got_prompt = usage.get('prompt_tokens') or timings.get('prompt_n') or 0
                got_made = usage.get('completion_tokens') or timings.get('predicted_n') or 0
                if got_prompt:
                    prompt_tokens = int(got_prompt)
                if got_made:
                    predicted_tokens = int(got_made)
                out.prompt_tokens = prompt_tokens
                out.predicted_tokens = predicted_tokens
                if out.text or out.reasoning or out.done:
                    yield out
                elif usage or timings:
                    # the counts arrive on their own chunk (`"choices": []`) — no text, no finish,
                    # and the most useful number in the stream
                    if prompt_tokens or predicted_tokens:
                        yield Chunk(usage=usage, prompt_tokens=prompt_tokens,
                                    predicted_tokens=predicted_tokens)
        done_calls, broken = [], 0
        for c in calls.values():
            if not c['name']:
                continue
            if _is_json_object(c['arguments']):
                done_calls.append({'name': c['name'], 'arguments': c['arguments']})
            else:
                broken += 1
        if done_calls or broken:
            yield Chunk(tool_calls=done_calls, done=True, finish_reason='tool_calls',
                        incomplete_calls=broken)

    def complete(self, messages: list[dict], **kw) -> Chunk:
        """Non-streaming convenience: all the text and all the tool calls in one answer."""
        text, reasoning, calls = [], [], []
        finish, incomplete, prompt, made = '', 0, 0, 0
        for c in self.chat(messages, **kw):
            text.append(c.text)
            reasoning.append(c.reasoning)
            calls += c.tool_calls
            incomplete += int(c.incomplete_calls or 0)
            prompt = int(c.prompt_tokens or prompt)
            made = int(c.predicted_tokens or made)
            if c.finish_reason and not (finish == 'length' and c.finish_reason == 'tool_calls'):
                finish = c.finish_reason
        return Chunk(text=''.join(text), reasoning=''.join(reasoning), tool_calls=calls, done=True,
                     finish_reason=finish, incomplete_calls=incomplete, prompt_tokens=prompt,
                     predicted_tokens=made)

    # ------------------------------------------------------------------ pictures

    def image_message(self, text: str, image_png: bytes, role: str = 'user') -> dict:
        """A message with one picture, in the OpenAI multimodal shape llama.cpp accepts."""
        import base64
        b64 = base64.b64encode(image_png).decode()
        return {'role': role, 'content': [{'type': 'text', 'text': text},
                                          {'type': 'image_url',
                                           'image_url': {'url': f'data:image/png;base64,{b64}'}}]}
