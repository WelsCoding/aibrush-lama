"""The llama.cpp side: GGUF facts → flags, the CORS/prompt-safety of the launch, and the client."""
import json
import os
import socket
import tempfile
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



class TestTheAgentOverRealHTTP(unittest.TestCase):
    """The whole path — socket, SSE, assembled tool calls, the agent's step loop — not a scripted stub.

    This is what a mocked `chat()` cannot catch: the client yields the assembled tool calls *after*
    the chunk that carries `finish_reason`, so a loop that breaks on the first `done` throws away
    every call the model made and paints nothing, while every unit test passes.
    """

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), FakeLlama)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_a_stroke_reaches_the_canvas_through_a_streamed_answer(self):
        import tempfile
        from bench.agent import Agent
        from bench.painting import Painting
        p = Painting(300, 220, journal=os.path.join(tempfile.mkdtemp(), 'j.jsonl'))
        server = LlamaServer(f'http://127.0.0.1:{self.port}')
        a = Agent(p, server, max_steps=2)
        r = a.run('go')
        self.assertIn('stroke', r.tool_calls)
        self.assertGreater(len(p.strokes), 0)

    def test_the_stream_is_closed_politely(self):
        """`Connection: close` keeps llama-server from logging "exiting due to HTTP server error"."""
        seen = {}
        real = LlamaServer._request

        def spy(self, method, path, payload=None, stream=False, headers=None):
            seen['close'] = True
            return real(self, method, path, payload, stream, headers)

        LlamaServer._request = spy
        try:
            LlamaServer(f'http://127.0.0.1:{self.port}').complete([{'role': 'user', 'content': 'go'}])
        finally:
            LlamaServer._request = real
        self.assertTrue(seen.get('close'))

    def test_cache_prompt_can_be_turned_off_for_speculative_decoding(self):
        s = LlamaServer(f'http://127.0.0.1:{self.port}', reuse_prompt=False)
        s.complete([{'role': 'user', 'content': 'go'}])
        self.assertIs(self.httpd.last_request.get('cache_prompt'), False)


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



class FakeTemplateWithoutTools(BaseHTTPRequestHandler):
    """A server whose template has no tool channel: it ignores `tools` and answers in prose, until
    the system message carries the written catalogue — then it answers with one JSON call per turn.

    This is the failing case from the desktop, reproduced: same model behaviour, same HTTP.
    """

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == '/health':
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
        else:
            self.send_response(404); self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('content-length', 0))))
        told = 'one line of JSON' in body['messages'][0]['content']
        if not told:
            answer = 'I will start by planning the composition and brushwork for this painting.'
        else:
            answers = [json.dumps({'name': 'wash',
                                   'arguments': {'region': [0, 0, 300, 120], 'color': [120, 150, 190]}}),
                       json.dumps({'name': 'stroke',
                                   'arguments': {'points': [[20, 150], [280, 170]], 'color': [198, 152, 78],
                                                 'brush': 'round', 'width': 12}}),
                       json.dumps({'name': 'save_project', 'arguments': {}}),
                       'The sheet is saved. It is a quiet harbour at dusk.']
            done = sum(1 for m in body['messages'] if m['role'] in ('tool', 'user')) - 2
            answer = answers[min(max(done, 0), len(answers) - 1)]
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        self.wfile.write(b'data: ' + json.dumps({'choices': [{'delta': {'content': answer}}]}).encode() + b'\n\n')
        self.wfile.write(b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n')
        self.wfile.write(b'data: [DONE]\n\n')
        self.wfile.flush()


class TestTheFailingCaseEndToEnd(unittest.TestCase):
    """Prose forever with native tools; paints once it is told, in the prompt, how to call."""

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), FakeTemplateWithoutTools)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_auto_mode_switches_to_the_written_catalogue_and_paints(self):
        import tempfile
        from bench.agent import Agent
        from bench.painting import Painting
        p = Painting(300, 220, journal=os.path.join(tempfile.mkdtemp(), 'j.jsonl'))
        a = Agent(p, LlamaServer(f'http://127.0.0.1:{self.port}'), max_steps=8, tool_mode='auto')
        notes = []
        a.on_event = lambda k, d: notes.append((k, d.get('text', '')))
        r = a.run('Paint the sheet.')
        self.assertGreater(len(p.strokes), 0)               # it painted
        self.assertIn('wash', r.tool_calls)
        self.assertIn('save_project', r.tool_calls)
        self.assertTrue(any(k == 'nudge' for k, _ in notes))  # it stalled once, and was pushed
        self.assertEqual(r.stop_reason, 'finished')          # save_project, then a sentence

    def test_native_only_still_fails_loudly_rather_than_silently(self):
        import tempfile
        from bench.agent import Agent
        from bench.painting import Painting
        p = Painting(300, 220, journal=os.path.join(tempfile.mkdtemp(), 'j.jsonl'))
        a = Agent(p, LlamaServer(f'http://127.0.0.1:{self.port}'), max_steps=20, tool_mode='native')
        r = a.run('Paint the sheet.')
        self.assertEqual(len(p.strokes), 0)
        self.assertEqual(r.stop_reason, 'no tools')          # and the window says why


if __name__ == '__main__':
    unittest.main()


class TestTheLaunchFlagsLetABiggerModelLoad(unittest.TestCase):
    """`-ngl all` on a model larger than the VRAM is an out-of-memory abort.

    Recent llama.cpp fits a model that does not fit by itself (`--fit`, on by default) — but only
    when the user did not pin the layer count, and only when the context is not pinned either.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def moe(self, **kw):
        path = a_gguf(self.tmp, name='moe.gguf', arch='qwen3moe', layers=48, experts=128, used=8,
                      file_type=17, embed=2048, heads=32, kv_heads=4, **kw)
        f = G.read_gguf(path)
        f.size_gb = 72.0
        return f

    def test_without_a_budget_the_layer_count_is_left_to_llama_cpp(self):
        f = G.read_gguf(a_gguf(self.tmp))
        argv = G.plan_launch(f, '/bin')['argv']
        self.assertNotIn('-ngl', argv)
        self.assertNotIn('--n-cpu-moe', argv)

    def test_a_model_larger_than_the_budget_is_not_pinned_to_the_gpu(self):
        f = G.read_gguf(a_gguf(self.tmp))
        f.size_gb = 40.0
        argv = G.plan_launch(f, '/bin', budget_vram_gb=8)['argv']
        self.assertNotIn('-ngl', argv)                     # the old code said `-ngl all` and died

    def test_the_context_is_not_pinned_unless_it_was_asked_for(self):
        f = G.read_gguf(a_gguf(self.tmp))
        self.assertNotIn('-c', G.plan_launch(f, '/bin')['argv'])
        self.assertIn('-c', G.plan_launch(f, '/bin', ctx=8192)['argv'])

    def test_a_build_is_asked_which_options_it_has(self):
        caps = {'--model', '--jinja', '-c', '--ctx-size', '-fa', '--flash-attn', '--fit-ctx',
                '--image-max-tokens', '-ub', '--ubatch-size', '--no-webui', '--cors-origins'}
        f = G.read_gguf(a_gguf(self.tmp))
        argv = G.plan_launch(f, '/bin', '/mm.gguf', caps=caps)['argv']
        self.assertIn('--fit-ctx', argv)                   # the fitting keeps a floor
        self.assertIn('--image-max-tokens', argv)          # one picture cannot eat the turn
        # …and an option the build does not list is never passed
        self.assertNotIn('--moe-cache-mib', argv)

    def test_an_old_build_is_not_handed_a_flag_it_cannot_know(self):
        caps = {'--model', '--jinja', '-c', '--ctx-size', '-fa'}
        argv = G.plan_launch(G.read_gguf(a_gguf(self.tmp)), '/bin', '/mm.gguf', caps=caps)['argv']
        for flag in ('--fit-ctx', '--image-max-tokens', '--no-webui', '--cors-origins', '-ub'):
            self.assertNotIn(flag, argv)

    def test_a_moe_model_with_a_budget_keeps_experts_in_ram(self):
        argv = G.plan_launch(self.moe(), '/bin', budget_vram_gb=24)['argv']
        self.assertIn('--n-cpu-moe', argv)


class TestACutOffToolCallNeverLeavesTheClient(unittest.TestCase):
    """The exact stream from the report: the context was full, so the arguments stop mid-object.

    `{"points": [[361, 237], [605, 444]], "color": [198, 142` — the app used to pass that on as a
    finished call, record it in the conversation, and from then on llama-server answered HTTP 500 to
    everything.
    """

    class Broken(FakeLlama):
        body = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"stroke",'
            b'"arguments":"{\\"points\\": [[361, 237], [605, 444]], \\"color\\": [198, 142"}}]}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n',
            b'data: [DONE]\n',
        ]

    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(('127.0.0.1', 0), cls.Broken)
        cls.port = cls.httpd.server_address[1]
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()

    def test_the_call_is_counted_and_not_handed_over(self):
        got = LlamaServer(f'http://127.0.0.1:{self.port}').complete([{'role': 'user', 'content': 'go'}])
        self.assertEqual(got.tool_calls, [])
        self.assertEqual(got.incomplete_calls, 1)

    def test_the_context_size_is_read_from_the_server(self):
        self.assertEqual(LlamaServer(f'http://127.0.0.1:{self.port}').context_tokens(), 4096)


class TestTheServerTellsHowBigThePromptWas(unittest.TestCase):
    """The guess at 3.5 characters to the token was 20 % short on a painting prompt.

    A prompt filled by point lists and JSON is denser than prose, and the difference is the whole
    failure: 8105 of 8192 tokens, 87 tokens of room, no call. llama.cpp reports the real count — in
    `usage` when asked, in `timings` otherwise — so the client hands it to the agent.
    """

    class WithUsage(FakeLlama):
        body = [
            b'data: {"choices":[{"delta":{"content":"ok"}}]}\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":8105,"completion_tokens":87,'
            b'"total_tokens":8192}}\n',
            b'data: [DONE]\n',
        ]

    class WithTimings(FakeLlama):
        body = [
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}],'
            b'"timings":{"prompt_n":8105,"predicted_n":87}}\n',
            b'data: [DONE]\n',
        ]

    class RefusesStreamOptions(FakeLlama):
        def do_POST(self):
            n = int(self.headers.get('content-length', 0))
            body = json.loads(self.rfile.read(n))
            self.server.last_request = body
            if 'stream_options' in body:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error":"unknown field: stream_options"}')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            for line in self.body:
                self.wfile.write(line)
            self.wfile.flush()

    @classmethod
    def a_server(cls, handler):
        httpd = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        cls.addClassCleanup(httpd.shutdown)
        return LlamaServer(f'http://127.0.0.1:{httpd.server_address[1]}'), httpd

    def test_usage_is_read_and_the_counts_passed_on(self):
        s, httpd = self.a_server(self.WithUsage)
        got = s.complete([{'role': 'user', 'content': 'go'}])
        self.assertEqual(got.prompt_tokens, 8105)
        self.assertEqual(got.predicted_tokens, 87)
        self.assertEqual(httpd.last_request['stream_options'], {'include_usage': True})

    def test_timings_are_read_when_usage_is_not_there(self):
        s, _ = self.a_server(self.WithTimings)
        got = s.complete([{'role': 'user', 'content': 'go'}])
        self.assertEqual(got.prompt_tokens, 8105)
        self.assertEqual(got.predicted_tokens, 87)
        self.assertEqual(got.finish_reason, 'length')

    def test_a_build_that_refuses_stream_options_is_asked_again_without_it(self):
        s, httpd = self.a_server(self.RefusesStreamOptions)
        got = s.complete([{'role': 'user', 'content': 'go'}])
        self.assertEqual(got.reasoning, 'think')
        self.assertNotIn('stream_options', httpd.last_request)


class TestTheContextIsAsBigAsTheModel(unittest.TestCase):
    """An 8B Qwen3 was trained on 256k tokens; the app used to stop the user at 9999.

    `-1` is the model's own maximum: `ctx_train` from the GGUF, or 50 000 when the file does not say.
    A number is that number, pinned; 0 is still "let llama.cpp fit it to the GPU".
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def facts(self, ctx=262144):
        return G.read_gguf(a_gguf(self.tmp, arch='qwen3', layers=36, embed=4096, heads=32, kv_heads=8,
                                  ctx=ctx))

    def a_capable_build(self):
        return {'--model', '--jinja', '-c', '--ctx-size', '-fa', '--flash-attn', '-ctk',
                '--cache-type-k', '--fit-ctx', '--no-webui', '--cors-origins'}

    def test_minus_one_pins_the_trained_context(self):
        argv = G.plan_launch(self.facts(), '/bin', ctx=-1, caps=self.a_capable_build())['argv']
        self.assertEqual(argv[argv.index('-c') + 1], '262144')

    def test_minus_one_says_where_the_number_came_from(self):
        plan = G.plan_launch(self.facts(), '/bin', ctx=-1, caps=self.a_capable_build())
        self.assertTrue(any('own maximum' in n and '262144' in n for n in plan['notes']))

    def test_minus_one_without_a_trained_context_assumes_fifty_thousand(self):
        argv = G.plan_launch(self.facts(ctx=0), '/bin', ctx=-1, caps=self.a_capable_build())['argv']
        self.assertEqual(argv[argv.index('-c') + 1], '50000')

    def test_the_fallback_is_said_out_loud(self):
        plan = G.plan_launch(self.facts(ctx=0), '/bin', ctx=-1, caps=self.a_capable_build())
        self.assertTrue(any('50' in n and 'does not say' in n for n in plan['notes']))

    def test_zero_still_means_fit_it_to_the_gpu(self):
        argv = G.plan_launch(self.facts(), '/bin', ctx=0, caps=self.a_capable_build())['argv']
        self.assertNotIn('-c', argv)
        self.assertIn('--fit-ctx', argv)

    def test_a_pinned_number_is_that_number(self):
        argv = G.plan_launch(self.facts(), '/bin', ctx=16384, caps=self.a_capable_build())['argv']
        self.assertEqual(argv[argv.index('-c') + 1], '16384')

    def test_the_ceiling_is_not_a_thousand_and_not_a_million_nine(self):
        self.assertGreaterEqual(G.MAX_CONTEXT, 256 * 1024)
        self.assertEqual(G.wanted_context(self.facts(), 10 ** 9), G.MAX_CONTEXT)

    def test_a_256k_context_warns_about_its_kv_cache(self):
        plan = G.plan_launch(self.facts(), '/bin', ctx=-1, caps=self.a_capable_build(),
                             budget_vram_gb=24)
        self.assertTrue(any('KV cache' in n for n in plan['notes']))
        self.assertTrue(any('Settings → Context' in n for n in plan['notes']))

    def test_the_one_shot_cli_knows_minus_one_too(self):
        argv = G.plan_cli(self.facts(), '/bin', ctx=-1)['argv']
        self.assertEqual(argv[argv.index('-c') + 1], '262144')
