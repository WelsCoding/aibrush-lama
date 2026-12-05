"""Start, watch and stop `llama-server` for the app.

The app never speaks llama.cpp's internals: it writes the command line from the GGUF's own facts
(`bench.llm.gguf.plan_launch`), runs it, waits for `/health`, and feeds its log to the window — the
loading lines are the only progress a user gets for the first minute, and they are worth showing.

On exit the child is asked to stop, then killed: an orphaned server holding a port is the classic
way a local-LLM tool makes itself unstartable.
"""
from __future__ import annotations

import atexit
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Callable

from .. import config
from . import gguf as gguf_mod
from .server import LlamaServer
from ..settings import Settings


# Every child this process ever started, so a crash or a hard quit still takes llama-server with it.
# An orphan holding a port is the classic way a local-LLM tool makes itself unstartable.
_children: set = set()


@atexit.register
def _kill_children() -> None:
    for proc in list(_children):
        try:
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.terminate()
            except OSError:
                pass
    _children.clear()


def port_is_free(host: str, port: int) -> bool:
    """Can something be *bound* here? A listening socket says the port is taken."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, int(port)))
            return True
        except OSError:
            return False


def wait_for_port_free(host: str, port: int, seconds: float = 5.0) -> bool:
    """Wait (briefly) for a port to be free.

    A `llama-server` that has just been asked to stop releases its listening socket a moment after
    the SIGTERM; the child's own port then looks "already in use" to a restart — its own port, held
    by its own dying process. That is what made the app report a conflict on whatever port it had
    been given, while `start.sh --doctor` (a fresh process, asked a second later) called it free.
    """
    deadline = time.time() + max(0.0, float(seconds))
    while True:
        if port_is_free(host, port):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(0.1)


def port_pid(port: int) -> str:
    """Who holds the port, if the system will say — for the message the user reads."""
    try:
        out = subprocess.run(['ss', '-ltnpH', f'sport = :{int(port)}'], capture_output=True, text=True,
                             timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return ''
    m = re.search(r'users:\(\(\(?([^"()]+)"?,pid=(\d+)', out or '')
    return f'{m.group(2)} ({m.group(1)})' if m else ''


def next_free_port(host: str, port: int, tries: int = 20) -> int:
    """The first free port at or after `port`."""
    for candidate in range(int(port) + 1, int(port) + 1 + tries):
        if port_is_free(host, candidate):
            return candidate
    return int(port) + 1


class ServerManager:
    """Owns one `llama-server` process (or none, with the mock backend)."""

    def __init__(self, on_log: Callable[[str], None] | None = None):
        self.proc: subprocess.Popen | None = None
        self.plan: dict | None = None
        self.on_log = on_log or (lambda line: None)
        self._threads: list[threading.Thread] = []
        self._log_lines: list[str] = []
        self._cancel = threading.Event()
        # One child at a time. `start` and `stop` are called from different threads by the window
        # (a stop is fired and forgotten, then the new start runs), and without this the late stop
        # killed the server the restart had just brought up — or read the port of its own dying
        # child and called it "already in use".
        self._lock = threading.RLock()
        self._epoch = 0                     # which start owns the port; a stale stop must not win

    def cancel(self) -> None:
        """Ask a `start()` that is still waiting for /health to give up (the window called this a thread)."""
        self._cancel.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    @property
    def epoch(self) -> int:
        """Which start is the newest — a `stop()` from an older one is asked to stand down."""
        return self._epoch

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
        with self._lock:
            self._epoch += 1
            epoch = self._epoch
            was_running = self.running
            if was_running:
                self.stop()                      # …this start is the one that owns the port now
            self._cancel.clear()
            # A child that has just been asked to stop keeps its socket for a moment; give it that
            # moment before calling the port taken, or a restart reports its own server as a stranger.
            if not wait_for_port_free(settings.host, settings.port, 5.0 if was_running else 0.5):
                holder = port_pid(settings.port)
                free = next_free_port(settings.host, settings.port)
                client = self.client(settings)
                alias = client.model_alias() if client.alive() else ''
                why = (f'port {settings.port} is already in use' + (f' by pid {holder}' if holder else '')
                       + (f' (a llama-server is running there: {alias!r})' if alias else '')
                       + f' — stop it, or set another port (e.g. {free}) in Settings')
                self.on_log(why)
                return {'ok': False, 'why': why, 'plan': self.plan, 'busy_port': True,
                        'free_port': free, 'alias': alias}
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
            _children.add(self.proc)
        pump = threading.Thread(target=self._pump, name='llama-log', daemon=True)
        pump.start()
        self._threads = [pump]
        server = self.client(settings)
        # Stop waiting when *this* process is gone — but only once it has really stayed gone. Checking
        # `poll()` on the first tick raced the exec: the fork returns before the child has even started,
        # and a healthy answer from a stranger on the port then looked like our own server coming up.
        ok = server.wait_ready(wait, on_tick=lambda s: self.on_log(f'  … loading, {s:.0f} s'),
                               should_stop=lambda: self._cancel.is_set() or self._died())
        if not ok:
            if self._cancel.is_set() or self._epoch != epoch:
                # Nobody wants this server any more (the window closed, the settings changed). It is
                # ours, it is running, and it would outlive the app holding the port: take it down.
                self.stop(epoch=epoch)
            tail = [line for line in self._log_lines if line.strip()][-6:]
            why = ('llama-server exited while loading' if not self.running else
                   'the server did not answer /health in time')
            self.on_log(f'{why} — see its log above')
            return {'ok': False, 'plan': self.plan, 'url': settings.base_url,
                    'why': why + (': ' + ' | '.join(tail) if tail else ''),
                    'exit_code': self.proc.poll() if self.proc is not None else None,
                    'log': tail}
        # …and the server that answered must be *ours*. If the child is gone, whatever is listening on
        # that port is someone else's — a llama-server from another app, or an autostart. Painting
        # against a stranger's model is exactly how a turn ends up answering about nothing.
        if self._died():
            code = self.proc.poll() if self.proc is not None else None
            holder = port_pid(settings.port)
            why = (f'the llama-server started from {settings.llama_dir} exited immediately (code {code}), '
                   f'so the server answering on port {settings.port} is not ours')
            if holder:
                why += f' — the port is held by pid {holder}'
            tail = [line for line in self._log_lines if line.strip()][-8:]
            self.on_log(why)
            return {'ok': False, 'plan': self.plan, 'url': settings.base_url, 'why': why,
                    'exit_code': code, 'log': tail, 'foreign': True,
                    'free_port': next_free_port(settings.host, settings.port)}
        return {'ok': True, 'plan': self.plan, 'url': settings.base_url, 'why': ''}

    def _died(self) -> bool:
        """Has the child exited, and stayed exited for a moment?"""
        if self.proc is None:
            return True
        if self.proc.poll() is None:
            return False
        time.sleep(0.15)                      # a second look: a fast crash is not a race
        return self.proc.poll() is not None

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

    def stop(self, timeout: float = 8.0, epoch: int | None = None) -> None:
        """Stop our child. `epoch` asks it to be a no-op if a newer `start()` has taken over.

        That is the restart sequence: the window fires `stop()` and immediately `start()`; the stop
        runs on its own thread and must not kill the server the restart just brought up.
        """
        with self._lock:
            if epoch is not None and epoch != self._epoch:
                return
            proc, self.proc = self.proc, None
            if proc is None or proc.poll() is not None:
                return
            self._kill(proc, timeout)

    def _kill(self, proc: subprocess.Popen, timeout: float = 8.0) -> None:
        _children.discard(proc)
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
