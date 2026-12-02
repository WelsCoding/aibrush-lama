"""Start, watch and stop `llama-server` for the app.

The app never speaks llama.cpp's internals: it writes the command line from the GGUF's own facts
(`bench.llm.gguf.plan_launch`), runs it, waits for `/health`, and feeds its log to the window — the
loading lines are the only progress a user gets for the first minute, and they are worth showing.

On exit the child is asked to stop, then killed: an orphaned server holding a port is the classic
way a local-LLM tool makes itself unstartable.
"""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from typing import Callable

from .. import config
from . import gguf as gguf_mod
from .server import LlamaServer
from ..settings import Settings


class ServerManager:
    """Owns one `llama-server` process (or none, with the mock backend)."""

    def __init__(self, on_log: Callable[[str], None] | None = None):
        self.proc: subprocess.Popen | None = None
        self.plan: dict | None = None
        self.on_log = on_log or (lambda line: None)
        self._threads: list[threading.Thread] = []
        self._log_lines: list[str] = []

    # ------------------------------------------------------------------ state

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def log(self) -> list[str]:
        return list(self._log_lines)

    def client(self, settings: Settings) -> LlamaServer:
        return LlamaServer(settings.base_url, settings.api_key)

    # ------------------------------------------------------------------ start

    def start(self, settings: Settings, wait: float = 300.0) -> dict:
        """Launch the server for these settings. Returns the plan and whether it came up."""
        if settings.backend == 'mock':
            return {'ok': True, 'mock': True, 'notes': ['mock backend: no llama.cpp is started']}
        if not settings.llama_dir:
            return {'ok': False, 'why': 'Settings: the llama.cpp path is empty (…/llama.cpp/build/bin)'}
        if not settings.model:
            return {'ok': False, 'why': 'Settings: no .gguf model chosen'}
        if not os.path.exists(os.path.join(settings.llama_dir, 'llama-server')):
            return {'ok': False, 'why': f'llama-server is not in {settings.llama_dir} — build llama.cpp '
                                        f'(cmake -B build && cmake --build build -j) and point Settings at build/bin'}
        facts = gguf_mod.read_gguf(settings.model)
        self.plan = gguf_mod.plan_launch(facts, settings.llama_dir, settings.mmproj or None,
                                         budget_vram_gb=settings.vram_gb, budget_ram_gb=settings.ram_gb,
                                         host=settings.host, port=settings.port,
                                         parallel=settings.parallel, api_key=settings.api_key,
                                         draft_model=settings.draft_model or None,
                                         ctx=settings.ctx or None, extra=settings.extra_args)
        if self.running:
            self.stop()
        env = dict(os.environ)
        env.update(self.plan.get('env', {}))
        env.setdefault('LLAMA_ARG_HOST', settings.host)
        self.on_log('$ ' + ' '.join(shlex.quote(a) for a in self.plan['argv']))
        for note in self.plan['notes']:
            self.on_log('  · ' + note)
        try:
            self.proc = subprocess.Popen(self.plan['argv'], cwd=self.plan.get('cwd') or None, env=env,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, bufsize=1, start_new_session=True)
        except OSError as e:
            return {'ok': False, 'why': f'cannot run llama-server: {e}', 'plan': self.plan}
        pump = threading.Thread(target=self._pump, name='llama-log', daemon=True)
        pump.start()
        self._threads = [pump]
        server = self.client(settings)
        ok = server.wait_ready(wait, on_tick=lambda s: self.on_log(f'  … loading, {s:.0f} s'))
        if not ok:
            self.on_log('the server did not answer /health in time — see the log above')
        return {'ok': ok, 'plan': self.plan, 'url': settings.base_url,
                'why': '' if ok else 'the server did not become ready'}

    def _pump(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            line = line.rstrip('\n')
            self._log_lines.append(line)
            if len(self._log_lines) > 4000:
                del self._log_lines[:1000]
            self.on_log(line)
        self.on_log(f'[llama-server exited: {proc.poll()}]')

    # ------------------------------------------------------------------ stop

    def stop(self, timeout: float = 8.0) -> None:
        proc, self.proc = self.proc, None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            proc.terminate()
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.wait(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
