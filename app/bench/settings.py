"""The app's settings — a small JSON file, everything the Settings menu edits.

The llama.cpp path, the GGUF and the mmproj live here; so do the sampling numbers and the session
size. Nothing is guessed at import time: `Settings.load()` reads the file (or defaults) and
`Settings.save()` writes it back, so the window and the headless CLI share one source of truth.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config


@dataclass
class Settings:
    # llama.cpp
    llama_dir: str = ''                 # …/llama.cpp/build/bin
    model: str = ''                     # the .gguf
    mmproj: str = ''                    # the vision projector; almost always needed
    draft_model: str = ''               # optional, speculative decoding
    host: str = '127.0.0.1'
    port: int = 8912
    api_key: str = ''
    # 0 — let llama.cpp fit the context to the GPU; -1 — the model's own maximum (ctx_train from the
    # GGUF, 50 000 when it does not say); a number — pin that many tokens.
    ctx: int = 0
    vram_gb: float = 0.0                # 0 — do not plan, offload everything
    ram_gb: float = 0.0
    parallel: int = 1
    extra_args: list = field(default_factory=list)
    backend: str = 'server'             # 'server' | 'mock'
    autostart: bool = True

    # the painter
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.95
    max_tokens: int = 900
    thinking: bool = True
    max_steps: int = 200
    steer_mode: str = 'queue'           # 'queue' | 'cut'
    # The written catalogue is the default on purpose: with Qwen3.5/3.6/3.8 templates llama-server
    # does not enforce `tool_choice` at all and the grammar allows an unbounded prose preamble
    # (ggml-org/llama.cpp#33134, #32348), so a model can talk for its whole token budget and never
    # call. A model that emits a native call anyway is still understood — nothing is lost.
    tool_mode: str = 'prompt'           # 'prompt' | 'native' | 'auto'
    # With prompt-cache reuse, `tool_choice: required` degenerates into exactly that prose preamble
    # (#32348), and an external draft model can stall generation outright. Off by default.
    cache_prompt: bool = False

    # the session
    canvas_width: int = 900
    canvas_height: int = 640
    px_on_mm: float = 8.0
    ground: list = field(default_factory=lambda: [150, 141, 126])
    project_dir: str = ''
    reference: str = ''
    reference_note: str = ''

    @property
    def base_url(self) -> str:
        return f'http://{self.host}:{int(self.port)}'

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def set_many(cls, settings: 'Settings', assignments: list[str]) -> list[str]:
        """`llama_dir=/path model=x.gguf port=8912` from the command line. Returns what was rejected.

        A settings dialog is not always reachable (a crash, a headless box, a first run), so every
        field must also be settable without clicking. Types come from the dataclass: `int` 8912 keeps
        a port a number, `list` splits on commas.
        """
        import typing
        hints = typing.get_type_hints(cls)
        problems = []
        for item in assignments:
            key, _, raw = item.partition('=')
            key, raw = key.strip(), raw.strip()
            if key not in hints:
                problems.append(f'no such setting: {key!r} (try --print-config)')
                continue
            hint = hints[key]
            try:
                if hint is bool:
                    value = raw.lower() in ('1', 'true', 'yes', 'on')
                elif hint is int:
                    value = int(raw)
                elif hint is float:
                    value = float(raw)
                elif hint is list:
                    value = [int(v) for v in raw.replace(';', ',').split(',') if v.strip()] \
                        if key == 'ground' else [v.strip() for v in raw.split(',') if v.strip()]
                else:
                    value = raw
                if key in ('model', 'mmproj', 'llama_dir') and value and not os.path.exists(value):
                    problems.append(f'{key}: there is no {value}')
                setattr(settings, key, value)
            except (TypeError, ValueError) as e:
                problems.append(f'{key}={raw!r}: {e}')
        return problems

    @classmethod
    def load(cls, path: Path | None = None) -> 'Settings':
        path = Path(path or config.CONFIG_PATH)
        if not path.exists():
            return cls()
        try:
            d = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            return cls()
        known = {f for f in cls().__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})

    def save(self, path: Path | None = None) -> str:
        path = Path(path or config.CONFIG_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding='utf-8')
        return str(path)
