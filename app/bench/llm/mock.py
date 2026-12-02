"""A scripted model — for tests, for the demo without a GGUF, and as a worked example of the loop.

This is not a language model. It reads the prompt, writes a short plan, and then lays a fixed but
sensible series of strokes through the same tool language a real model uses, so everything above it
(agent loop, tools, save/continue, the window) can be exercised and measured without a GPU.
"""
from __future__ import annotations

import json
import re

from ..llm.server import Chunk


from ..llm.server import Chunk
from ..director import Director


class MockModel:
    """Deterministic, tool-calling 'model' driven by `bench.director.Director`.

    It answers the scripted plan one tool call per step and narrates at the points where a real
    model would pause to think. Everything above it (agent loop, tools, save/continue) is exercised
    exactly as with a real GGUF — only the words come from a table.
    """

    def __init__(self, width: int = 900, height: int = 640, palette=None):
        self.width, self.height = width, height
        self.i = 0
        self._steps: list[tuple[str, dict]] = []
        self._prompt = ''

    def _ensure(self, painting, messages) -> None:
        if self._steps:
            return
        prompt = ''
        for m in messages:
            c = m.get('content')
            if m.get('role') == 'user' and isinstance(c, str):
                prompt = c
        if prompt != self._prompt:
            self._prompt = prompt
        d = Director(painting.width, painting.height)
        self._steps = list(d.script(prompt))

    def next(self, messages: list[dict], painting) -> Chunk:
        self._ensure(painting, messages)
        if self.i >= len(self._steps):
            raise StopIteration('the mock has said everything it knows')
        name, args = self._steps[self.i]
        self.i += 1
        if name == 'plan':
            return Chunk(text='Plan: ' + args['text'], done=True)
        if name == 'critique':
            return Chunk(text=args['text'], done=True)
        if name == 'save_project':
            return Chunk(text='The sheet is finished.', done=True,
                         tool_calls=[{'name': 'save_project', 'arguments': json.dumps(args)}])
        return Chunk(text='', tool_calls=[{'name': name, 'arguments': json.dumps(args)}], done=True)
