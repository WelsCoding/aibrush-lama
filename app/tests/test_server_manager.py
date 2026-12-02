"""`ServerManager` end to end, against a fake `llama-server` on disk.

The real thing cannot be run in CI (no binary, no GGUF, no GPU), but everything around it can: the
command line it builds, that it polls `/health` on a thread instead of blocking, that it notices a
server which dies while loading, and that it kills what it started.
"""
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(__file__))

from bench.llm.server_manager import ServerManager     # noqa: E402
from bench.settings import Settings                    # noqa: E402

FAKE_SERVER = r'''#!/usr/bin/env python3
"""A stand-in for llama-server: /health 503 twice, then 200; /v1/models answers an alias."""
import json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
if '--help' in sys.argv:                       # a real llama-server answers this in milliseconds
    print('usage: llama-server [options]\n'
          '  -m, --model FNAME\n  -mm, --mmproj FNAME\n  --host HOST\n  --port PORT\n'
          '  --jinja\n  -c, --ctx-size N\n  --fit-ctx N\n  -ngl, --n-gpu-layers N\n'
          '  --n-cpu-moe N\n  --cpu-moe\n  --moe-cache-mib N\n  -ub, --ubatch-size N\n'
          '  -fa, --flash-attn [on|off|auto]\n  -ctk, --cache-type-k TYPE\n'
          '  -ctv, --cache-type-v TYPE\n  --image-max-tokens N\n  -np, --parallel N\n'
          '  --cont-batching\n  --no-webui\n  --cors-origins ORIGINS\n  --api-key KEY\n'
          '  --spec-draft-model FNAME\n  --spec-draft-ngl N')
    sys.exit(0)
PORT = int(sys.argv[sys.argv.index('--port') + 1]) if '--port' in sys.argv else 8912
STATE = {'n': 0}

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        sys.stderr.write('fake llama-server: %s\n' % (a[0] % a[1:]))

    def do_GET(self):
        if self.path == '/health':
            STATE['n'] += 1
            code = 503 if STATE['n'] <= 2 else 200
            self.send_response(code); self.end_headers()
            self.wfile.write(json.dumps({'status': 'ok' if code == 200 else 'loading'}).encode())
        elif self.path == '/v1/models':
            body = json.dumps({'data': [{'id': 'fake-gguf'}]}).encode()
            self.send_response(200); self.end_headers(); self.wfile.write(body)
        else:
            self.send_response(404); self.end_headers()

print('loading model', flush=True)
print('server is listening on 127.0.0.1:%d' % PORT, flush=True)
ThreadingHTTPServer(('127.0.0.1', PORT), H).serve_forever()
'''

DIES_SERVER = r'''#!/usr/bin/env python3
import sys
sys.stderr.write('error loading model: bad magic\n')
sys.stderr.flush()
sys.exit(2)
'''


def free_port() -> int:
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def write_bin(folder: str, name: str, body: str) -> str:
    path = os.path.join(folder, name)
    with open(path, 'w') as f:
        f.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


class TestServerManager(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, 'bin')
        os.makedirs(self.bin)
        self.model = os.path.join(self.tmp, 'model.gguf')
        with open(self.model, 'wb') as f:
            f.write(b'GGUF')                       # read_gguf learns the rest from the fixture in test_llm

    def settings(self, **kw) -> Settings:
        s = Settings(llama_dir=self.bin, model=self.model, port=free_port(), backend='server')
        for k, v in kw.items():
            setattr(s, k, v)
        return s

    def test_a_server_that_comes_up_is_reported_ready(self):
        write_bin(self.bin, 'llama-server', FAKE_SERVER)
        mgr = ServerManager()
        settings = self.settings()
        # the minimal GGUF header above is not enough for the flag planner: give it a real one
        from tests.fixture_gguf import write_tiny_gguf
        write_tiny_gguf(self.model)
        report = mgr.start(settings, wait=20)
        try:
            self.assertTrue(report['ok'], report.get('why'))
            self.assertTrue(mgr.running)
            self.assertEqual(mgr.client(settings).model_alias(), 'fake-gguf')
            self.assertTrue(any('loading model' in line for line in mgr.log))
        finally:
            mgr.stop()
        self.assertFalse(mgr.running)

    def test_a_server_that_dies_while_loading_says_why(self):
        write_bin(self.bin, 'llama-server', DIES_SERVER)
        from tests.fixture_gguf import write_tiny_gguf
        write_tiny_gguf(self.model)
        mgr = ServerManager()
        t0 = time.time()
        report = mgr.start(self.settings(), wait=10)
        self.assertLess(time.time() - t0, 4.0)          # noticed the exit, did not sit out the timeout
        self.assertFalse(report['ok'])
        self.assertIn('exited while loading', report['why'])
        self.assertIn('bad magic', report['why'])

    def test_a_missing_binary_is_a_clear_message_not_a_traceback(self):
        mgr = ServerManager()
        report = mgr.start(self.settings())
        self.assertFalse(report['ok'])
        self.assertIn('llama-server is not in', report['why'])

    def test_cancel_drops_out_of_the_health_wait(self):
        write_bin(self.bin, 'llama-server', FAKE_SERVER)
        from tests.fixture_gguf import write_tiny_gguf
        write_tiny_gguf(self.model)
        mgr = ServerManager()
        threading.Timer(0.4, mgr.cancel).start()
        t0 = time.time()
        report = mgr.start(self.settings(), wait=30)
        self.assertFalse(report['ok'])
        self.assertLess(time.time() - t0, 5.0)
        mgr.stop()


if __name__ == '__main__':
    unittest.main()


class TestAPortAlreadyInUse(unittest.TestCase):
    """The failure behind "exiting due to HTTP server error".

    That line has one source in llama.cpp: `ctx_http.start()` failed — the port was taken — or the
    model did not load. And a server that is *already* on that port answers /health perfectly well,
    so without these checks the app painted against a stranger's model and said nothing.
    """

    def setUp(self):
        import json
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        class Foreign(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == '/health':
                    self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
                elif self.path == '/v1/models':
                    self.send_response(200); self.end_headers()
                    self.wfile.write(json.dumps({'data': [{'id': 'someone-elses-model'}]}).encode())
                else:
                    self.send_response(404); self.end_headers()

        self.foreign = ThreadingHTTPServer(('127.0.0.1', 0), Foreign)
        self.port = self.foreign.server_address[1]
        threading.Thread(target=self.foreign.serve_forever, daemon=True).start()
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, 'bin')
        os.makedirs(self.bin)
        open(os.path.join(self.bin, 'llama-server'), 'w').close()
        os.chmod(os.path.join(self.bin, 'llama-server'), 0o755)
        from tests.fixture_gguf import write_tiny_gguf
        self.model = write_tiny_gguf(os.path.join(self.tmp, 'm.gguf'))

    def tearDown(self):
        self.foreign.shutdown()

    def settings(self):
        return Settings(llama_dir=self.bin, model=self.model, port=self.port)

    def test_a_busy_port_is_refused_before_anything_is_spawned(self):
        mgr = ServerManager()
        r = mgr.start(self.settings(), wait=5)
        self.assertFalse(r['ok'])
        self.assertTrue(r['busy_port'])
        self.assertIn('already in use', r['why'])
        self.assertIn('someone-elses-model', r['why'])
        self.assertGreater(r['free_port'], self.port)
        self.assertIsNone(mgr.proc)                       # nothing was even started

    def test_a_child_that_dies_on_a_taken_port_is_not_mistaken_for_ours(self):
        """The race: the port looked free, then the child failed to bind, and a stranger answered."""
        from bench.llm import server_manager as M
        write_bin(self.bin, 'llama-server', DIES_SERVER)
        real = M.port_is_free
        M.port_is_free = lambda host, port: True           # pretend the pre-flight check passed
        try:
            r = ServerManager().start(self.settings(), wait=5)
        finally:
            M.port_is_free = real
        # the old code said ok=True here, painted against the stranger, and told nobody
        self.assertFalse(r['ok'])
        self.assertEqual(r.get('exit_code'), 2)
        self.assertIn('exited while loading', r['why'])
        self.assertIn('bad magic', ' '.join(r.get('log') or []))


class TestARestartDoesNotFightItself(unittest.TestCase):
    """Changing a setting restarts the backend: `stop()` is fired, then `start()` immediately.

    The two run on different threads. The late stop used to be able to kill the server the restart
    had just brought up, and the port check could look at the app's own dying child and call it
    "already in use" — on every port, which is exactly what the report described.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, 'bin')
        os.makedirs(self.bin)
        write_bin(self.bin, 'llama-server', FAKE_SERVER)
        from tests.fixture_gguf import write_tiny_gguf
        self.model = write_tiny_gguf(os.path.join(self.tmp, 'm.gguf'))
        self.port = free_port()
        self.settings = Settings(llama_dir=self.bin, model=self.model, port=self.port)

    def test_a_restart_of_our_own_server_is_not_a_port_conflict(self):
        mgr = ServerManager()
        first = mgr.start(self.settings, wait=20)
        self.assertTrue(first['ok'], first.get('why'))
        stale_epoch = mgr.epoch
        t = threading.Thread(target=mgr.stop, kwargs={'epoch': stale_epoch}, daemon=True)
        t.start()
        second = mgr.start(self.settings, wait=20)
        try:
            self.assertTrue(second['ok'], second.get('why'))     # not "port 89xx already in use"
            self.assertFalse(second.get('busy_port'))
            t.join(timeout=5)
            time.sleep(0.3)
            self.assertTrue(mgr.running)                          # the late stop stood down
            self.assertEqual(mgr.client(self.settings).model_alias(), 'fake-gguf')
        finally:
            mgr.stop()

    def test_a_stop_from_an_older_start_is_a_no_op(self):
        mgr = ServerManager()
        first = mgr.start(self.settings, wait=20)
        self.assertTrue(first['ok'], first.get('why'))
        old = mgr.epoch
        mgr.start(self.settings, wait=20)                         # a newer start owns the port
        try:
            proc = mgr.proc
            mgr.stop(epoch=old)                                   # the stale stop
            self.assertIs(mgr.proc, proc)
            self.assertTrue(mgr.running)
        finally:
            mgr.stop()


class TestWaitingOutAPort(unittest.TestCase):
    """`port_is_free` is a single look; a child that is being shut down needs a moment."""

    def test_a_port_our_own_child_still_holds_comes_free(self):
        from bench.llm.server_manager import wait_for_port_free
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        threading.Timer(0.4, srv.close).start()
        self.assertTrue(wait_for_port_free('127.0.0.1', port, 5.0))

    def test_a_port_someone_else_holds_is_reported_busy_without_hanging(self):
        from bench.llm.server_manager import wait_for_port_free
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('127.0.0.1', 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        try:
            t0 = time.time()
            self.assertFalse(wait_for_port_free('127.0.0.1', port, 0.3))
            self.assertLess(time.time() - t0, 2.0)
        finally:
            srv.close()


class TestAnAbandonedStartTakesItsChildWithIt(unittest.TestCase):
    """Closing the window while the model loads used to leave a llama-server behind, holding the port."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, 'bin')
        os.makedirs(self.bin)
        write_bin(self.bin, 'llama-server', FAKE_SERVER)
        from tests.fixture_gguf import write_tiny_gguf
        self.model = write_tiny_gguf(os.path.join(self.tmp, 'm.gguf'))
        self.port = free_port()

    def test_a_start_cancelled_before_it_is_ready_leaves_no_process(self):
        from bench.llm.server_manager import port_is_free, wait_for_port_free
        mgr = ServerManager()
        threading.Timer(0.3, mgr.cancel).start()
        report = mgr.start(Settings(llama_dir=self.bin, model=self.model, port=self.port), wait=30)
        self.assertFalse(report['ok'])
        self.assertIsNone(mgr.proc)                       # the child it spawned is gone
        self.assertTrue(wait_for_port_free('127.0.0.1', self.port, 5.0))
        self.assertFalse(mgr.running)
