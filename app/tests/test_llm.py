"""The llama.cpp side: GGUF facts → flags, the CORS/prompt-safety of the launch, and the client."""
import json
import os
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from bench.llm import gguf as G
from bench.llm.server import LlamaServer, LLMError
from bench.settings import Settings


def a_gguf(tmp, name='m.gguf', **facts):
    """Write a small but real GGUF so the reader is exercised, not mocked."""
    from gguf import GGUFWriter
    arch = facts.pop('arch', 'qwen2vl')
    w = GGUFWriter(os.path.join(tmp, name), arch)
    w.add_name(facts.pop('name', 'Test-VL-7B'))
    w.add_block_count(facts.pop('layers', 28))
    w.add_context_length(facts.pop('ctx', 32768))
    w.add_embedding_length(facts.pop('embed', 3584))
    w.add_head_count(facts.pop('heads', 28))
    w.add_head_count_kv(facts.pop('kv_heads', 4))
    experts = facts.pop('experts', 0)
    if experts:
        w.add_expert_count(experts)
        w.add_expert_used_count(facts.pop('used', 8))
    w.add_quantization_version(2)
    w.add_file_type(facts.pop('file_type', 15))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    return os.path.join(tmp, name)


class TestGGUF(unittest.TestCase):

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp()

    def test_facts_come_from_the_file(self):
        path = a_gguf(self.tmp)
        f = G.read_gguf(path)
        self.assertEqual(f.arch, 'qwen2vl')
        self.assertEqual(f.layers, 28)
        self.assertEqual(f.ctx_train, 32768)
        self.assertEqual(f.file_type, 'Q4_K_M')      # file_type 15
        self.assertEqual(f.kv_heads, 4)

    def test_context_is_capped_by_the_trained_one(self):
        f = G.read_gguf(a_gguf(self.tmp, ctx=32768))
        self.assertEqual(G.context_for(f, budget_ctx=16384), 16384)
        f2 = G.read_gguf(a_gguf(self.tmp, name='small.gguf', ctx=4096))
        self.assertEqual(G.context_for(f2, budget_ctx=16384), 4096)

    def test_dense_model_offloads_everything(self):
        f = G.read_gguf(a_gguf(self.tmp))
        plan = G.plan_launch(f, '/bin', '/mm.gguf', budget_vram_gb=8)
        argv = plan['argv']
        self.assertIn('-ngl', argv)
        self.assertEqual(argv[argv.index('-ngl') + 1], 'all')
        self.assertEqual(argv[argv.index('-mm') + 1], '/mm.gguf')
        self.assertNotIn('--n-cpu-moe', argv)

    def test_moe_with_a_small_gpu_keeps_experts_in_ram(self):
        path = a_gguf(self.tmp, name='moe.gguf', arch='qwen3moe', layers=48, experts=128, used=8,
                      file_type=17, embed=2048, heads=32, kv_heads=4)
        f = G.read_gguf(path)
        self.assertEqual(f.experts, 128)
        f.size_gb = 18.0                    # a real MoE file weighs more than this GPU has free
        plan = G.plan_launch(f, '/bin', budget_vram_gb=6)
        self.assertIn('--n-cpu-moe', plan['argv'])
        n = int(plan['argv'][plan['argv'].index('--n-cpu-moe') + 1])
        self.assertGreater(n, 0)
        self.assertLess(n, 48)

    def test_server_is_bound_to_localhost_only(self):
        f = G.read_gguf(a_gguf(self.tmp))
        argv = G.plan_launch(f, '/bin', host='127.0.0.1')['argv']
        self.assertEqual(argv[argv.index('--host') + 1], '127.0.0.1')
        self.assertEqual(argv[argv.index('--cors-origins') + 1], 'localhost')
        self.assertIn('--no-webui', argv)

    def test_tool_calls_need_jinja(self):
        f = G.read_gguf(a_gguf(self.tmp))
        self.assertIn('--jinja', G.plan_launch(f, '/bin')['argv'])
        self.assertIn('--jinja', G.plan_cli(f, '/bin')['argv'])

    def test_binaries_are_reported_honestly(self):
        found = G.find_binaries(self.tmp)
        self.assertFalse(any(found.values()))
        open(os.path.join(self.tmp, 'llama-server'), 'w').close()
        self.assertTrue(G.find_binaries(self.tmp)['llama-server'])


class FakeLlama(BaseHTTPRequestHandler):
    """A minimal llama-server: health, props, models, and one streamed completion with a tool call."""
    body = [
        b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"Painting the sky."}}]}\n',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"stroke","arguments":"{\\"points\\": [[1, 2], [3, 4]],"}}]}}]}\n',
        b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":" \\"color\\": [10, 20, 30]}"}}]}}]}\n',
        b'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}]}\n',
        b'data: [DONE]\n',
    ]

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == '/health':
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
        elif self.path == '/props':
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({'default_generation_settings': {'n_ctx': 4096}}).encode())
        elif self.path == '/v1/models':
            self.send_response(200); self.end_headers()
            self.wfile.write(json.dumps({'data': [{'id': 'test-model'}]}).encode())
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        n = int(self.headers.get('content-length', 0))
        self.server.last_request = json.loads(self.rfile.read(n))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        for line in self.body:
            self.wfile.write(line)
        self.wfile.flush()


class TestClient(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), FakeLlama)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_stream_assembles_text_reasoning_and_fragmented_tool_args(self):
        s = LlamaServer(f'http://127.0.0.1:{self.port}')
        self.assertTrue(s.alive())
        self.assertEqual(s.model_alias(), 'test-model')
        got = s.complete([{'role': 'user', 'content': 'go'}])
        self.assertEqual(got.reasoning, 'think')
        self.assertEqual(got.text, 'Painting the sky.')
        self.assertEqual(got.tool_calls[0]['name'], 'stroke')
        self.assertEqual(json.loads(got.tool_calls[0]['arguments'])['color'], [10, 20, 30])

    def test_tools_and_thinking_flag_reach_the_request(self):
        s = LlamaServer(f'http://127.0.0.1:{self.port}')
        s.complete([{'role': 'user', 'content': 'go'}], tools=[{'type': 'function'}], thinking=False)
        sent = self.httpd.last_request
        self.assertEqual(sent['tools'], [{'type': 'function'}])
        self.assertEqual(sent['chat_template_kwargs'], {'enable_thinking': False})

    def test_a_dead_server_is_an_error_not_a_hang(self):
        sock = socket.socket(); sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]; sock.close()
        s = LlamaServer(f'http://127.0.0.1:{port}', timeout=2)
        self.assertFalse(s.alive())
        with self.assertRaises(LLMError):
            s.complete([{'role': 'user', 'content': 'go'}])


class TestSettings(unittest.TestCase):

    def test_round_trip(self):
        import tempfile
        from pathlib import Path
        path = Path(tempfile.mkdtemp()) / 's.json'
        s = Settings(llama_dir='/opt/llama/bin', model='/models/x.gguf', temperature=0.4, max_steps=42)
        s.save(path)
        back = Settings.load(path)
        self.assertEqual(back.llama_dir, '/opt/llama/bin')
        self.assertEqual(back.max_steps, 42)
        self.assertEqual(back.base_url, 'http://127.0.0.1:8912')



class TestToolChoiceAndTextCalls(unittest.TestCase):
    """Two things that decide whether a model paints at all: the `tool_choice` it is given, and
    whether a call written into the text is understood."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), FakeLlama)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_tool_choice_reaches_the_request(self):
        s = LlamaServer(f'http://127.0.0.1:{self.port}')
        s.complete([{'role': 'user', 'content': 'go'}], tools=[{'type': 'function'}], tool_choice='required')
        self.assertEqual(self.httpd.last_request['tool_choice'], 'required')
        s.complete([{'role': 'user', 'content': 'go'}], tools=[{'type': 'function'}])
        self.assertEqual(self.httpd.last_request['tool_choice'], 'auto')

    def test_a_call_written_into_the_text_is_read_out(self):
        from bench.agent import extract_tool_calls
        got = extract_tool_calls('I will block in the sky first. '
                                 '{"name": "wash", "arguments": {"region": [0, 0, 300, 120], '
                                 '"color": [120, 150, 190]}}')
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['name'], 'wash')
        import json
        self.assertEqual(json.loads(got[0]['arguments'])['color'], [120, 150, 190])

    def test_a_nested_arguments_object_is_not_cut_short(self):
        from bench.agent import extract_tool_calls
        got = extract_tool_calls('{"name": "stroke", "arguments": {"points": [[1, 2], [3, 4]], '
                                 '"color": [9, 9, 9], "brush": "round"}}')
        import json
        args = json.loads(got[0]['arguments'])
        self.assertEqual(args['brush'], 'round')
        self.assertEqual(len(args['points']), 2)

    def test_an_unknown_tool_in_the_text_is_not_invented(self):
        from bench.agent import extract_tool_calls
        self.assertEqual(extract_tool_calls('{"name": "teleport", "arguments": {}}'), [])
        self.assertEqual(extract_tool_calls('nothing at all'), [])


if __name__ == '__main__':
    unittest.main()
