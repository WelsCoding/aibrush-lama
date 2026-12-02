"""The app's settings — a small JSON file, everything the Settings menu edits.

The llama.cpp path, the GGUF and the mmproj live here; so do the sampling numbers and the session
size. Nothing is guessed at import time: `Settings.load()` reads the file (or defaults) and
`Settings.save()` writes it back, so the window and the headless CLI share one source of truth.
"""
from __future__ import annotations

import json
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
    ctx: int = 0                        # 0 — decide from the GGUF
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
