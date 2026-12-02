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
        self._cancel = threading.Event()

    def cancel(self) -> None:
        """Ask a `start()` that is still waiting for /health to give up (the window called this a thread)."""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    # ------------------------------------------------------------------ state

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def log(self) -> list[str]:
        return list(self._log_lines)

    def client(self, settings: Settings) -> LlamaServer:
        return LlamaServer(settings.base_url, settings.api_key,
                           reuse_prompt=getattr(settings, 'cache_prompt', True))

    # ------------------------------------------------------------------ start

    def start(self, settings: Settings, wait: float = 300.0) -> dict:
        """Launch the server for these settings. Returns the plan and whether it came up.

        Clears a pending `cancel()`: each start is a fresh intent, and the caller relies on that when
        it supersedes a start that was still waiting for `/health`.
        """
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
        self._cancel.clear()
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
        # stop waiting the moment the process is gone: a server that died while loading will never
        # answer /health, and sitting out a 300 s timeout for it wastes the user's patience
        ok = server.wait_ready(wait, on_tick=lambda s: self.on_log(f'  … loading, {s:.0f} s'),
                               should_stop=lambda: self._cancel.is_set() or not self.running)
        if not ok:
            tail = [line for line in self._log_lines if line.strip()][-6:]
            why = ('llama-server exited while loading' if not self.running else
                   'the server did not answer /health in time')
            self.on_log(f'{why} — see its log above')
            return {'ok': False, 'plan': self.plan, 'url': settings.base_url,
                    'why': why + (': ' + ' | '.join(tail) if tail else '')}
        return {'ok': True, 'plan': self.plan, 'url': settings.base_url, 'why': ''}

    def _pump(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        stream = proc.stdout
        try:
            for line in stream:
                line = line.rstrip('\n')
                self._log_lines.append(line)
                if len(self._log_lines) > 4000:
                    del self._log_lines[:1000]
                self.on_log(line)
        except (ValueError, OSError):              # the pipe was closed under us on shutdown
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass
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
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()
