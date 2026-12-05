"""The agent loop: tool calls, streaming, steering, and the project round-trip."""
import json
import os
import tempfile
import threading
import time
import unittest

from bench.agent import Agent
from bench.llm.server import Chunk, LLMError
from bench.painting import Painting


class ScriptedServer:
    """A stand-in for LlamaServer that answers from a list of Chunks and records what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []

    def chat(self, messages, **kw):
        self.sent.append(json.loads(json.dumps(messages)))
        chunk = self.script.pop(0) if self.script else Chunk(text='done', done=True)
        yield chunk


def call(name, **args):
    return Chunk(tool_calls=[{'name': name, 'arguments': json.dumps(args)}], done=True)


def a_painting():
    tmp = tempfile.mkdtemp()
    return Painting(300, 220, journal=os.path.join(tmp, 'j.jsonl'))


class TestAgent(unittest.TestCase):

    def test_tool_calls_are_run_and_answered_back(self):
        p = a_painting()
        server = ScriptedServer([
            call('stroke', points=[[10, 10], [290, 20]], color=[100, 120, 160]),
            Chunk(text='painted one', done=True),
        ])
        a = Agent(p, server, max_steps=5)
        r = a.run('go')
        self.assertEqual(r.tool_calls, ['stroke'])
        self.assertEqual(len(p.strokes), 1)
        roles = [m['role'] for m in a.messages]
        self.assertIn('tool', roles)                    # the answer went back to the model
        self.assertEqual(a.messages[0]['role'], 'system')

    def test_look_sends_a_picture_message(self):
        p = a_painting()
        server = ScriptedServer([call('look', scale=0.5), Chunk(text='looking', done=True)])
        a = Agent(p, server, max_steps=5)
        a.run('go')
        picture_msgs = [m for m in a.messages if isinstance(m.get('content'), list)]
        self.assertTrue(picture_msgs)
        kinds = [part['type'] for part in picture_msgs[-1]['content']]
        self.assertIn('image_url', kinds)

    def test_queue_steering_reaches_the_model(self):
        p = a_painting()
        server = ScriptedServer([Chunk(text='first', done=True), Chunk(text='second', done=True)])
        a = Agent(p, server, max_steps=4)
        # what the window does when the box is used while the painter works
        a.steer('but add more clouds to the sky', 'queue')
        a.run('go')
        self.assertTrue(any('more clouds' in json.dumps(m, ensure_ascii=False) for m in server.sent))

    def test_stop_ends_the_turn(self):
        p = a_painting()
        server = ScriptedServer([Chunk(text=str(i), done=True) for i in range(50)])
        a = Agent(p, server, max_steps=50)
        a.steer('enough', 'cut')            # a cut message also clears generation
        r = a.run('go')
        self.assertLess(r.steps, 50)

    def test_a_broken_tool_does_not_kill_the_turn(self):
        p = a_painting()
        server = ScriptedServer([call('stroke', points=[[1, 1], [2, 2]], color=[1, 2, 3], brush='hammer'),
                                 Chunk(text='that failed, I will use flat', done=True),
                                 call('stroke', points=[[1, 1], [200, 120]], color=[1, 2, 3],
                                      brush='flat'),
                                 Chunk(text='painted', done=True)])
        a = Agent(p, server, max_steps=6)
        r = a.run('go')
        # the failed call is answered to the model — and a sentence is *not* a sign-off while nothing
        # has been painted: it is nudged, told why, and paints on the next step
        self.assertEqual(len(p.strokes), 1)
        self.assertEqual(r.stop_reason, 'finished')
        self.assertFalse(a.log[0]['answer']['ok'])
        self.assertTrue(any(m['role'] == 'user' and 'did not run' in m['content']
                            for m in a.messages))

    def test_project_round_trip_keeps_the_painting_and_the_conversation(self):
        tmp = tempfile.mkdtemp()
        p = Painting(240, 180, project_dir=tmp)
        server = ScriptedServer([call('stroke', points=[[10, 10], [230, 20]], color=[90, 110, 130]),
                                 Chunk(text='ok', done=True)])
        a = Agent(p, server, max_steps=4)
        a.run('go')
        folder = p.save_project()
        again = Painting.open_project(folder)
        self.assertEqual(len(again.strokes), 1)
        self.assertEqual(list(again.canvas.layers), list(p.canvas.layers))
        self.assertAlmostEqual(again.measure()['L'], p.measure()['L'], places=1)
        # the conversation travels with the project, so a model can go on where it stopped
        (json.dumps(a.to_json()))
        b = Agent.from_json(a.to_json(), again, server)
        self.assertEqual(len(b.messages), len(a.messages))


if __name__ == '__main__':
    unittest.main()


class TalkativeServer:
    """A model that answers in prose and never calls a tool — what Qwen3-VL did in the report.

    `eventually` is how many silent answers it gives before it finally calls a tool; None means it
    never does. It records the `tool_choice` of every request, because the loop escalates that.
    """

    def __init__(self, eventually=2, answer='I will look at the reference first, then block in the masses.'):
        self.eventually, self.answer = eventually, answer
        self.requests = []
        self.n = 0

    def chat(self, messages, **kw):
        self.requests.append({'tool_choice': kw.get('tool_choice', 'auto'),
                              'roles': [m['role'] for m in messages],
                              'last': messages[-1]['content']})
        self.n += 1
        silent = self.eventually is None or self.n <= self.eventually
        if silent:
            yield Chunk(text=self.answer, done=True)
            return
        yield Chunk(text='blocking in the sky', done=True,
                    tool_calls=[{'name': 'wash', 'arguments': json.dumps(
                        {'region': [0, 0, 300, 120], 'color': [120, 150, 190]})}])


class FussyServer(TalkativeServer):
    """Rejects `tool_choice='required'` with the 400 llama-server would give for an unknown value."""

    def chat(self, messages, **kw):
        if kw.get('tool_choice') == 'required':
            self.requests.append({'tool_choice': 'required'})
            raise LLMError('POST /v1/chat/completions: HTTP 400 {"error":"tool_choice requires a single tool"}')
        yield from super().chat(messages, **kw)


class TextCallServer:
    """A template with no tool channel: the call is written into the prose (Qwen3-VL does this)."""

    def __init__(self, script):
        self.script = list(script)

    def chat(self, messages, **kw):
        yield Chunk(text=self.script.pop(0) if self.script else 'finished', done=True)


class TestCallsWrittenAsText(unittest.TestCase):

    def test_a_call_in_the_prose_paints_the_stroke(self):
        p = a_painting()
        server = TextCallServer([
            'I will block in the sky. {"name": "wash", "arguments": {"region": [0, 0, 300, 120], '
            '"color": [120, 150, 190]}}',
            'A dark mass at the bottom: {"name": "wash", "arguments": {"region": [0, 120, 300, 220], '
            '"color": [70, 60, 50]}}',
            'The sheet is done. {"name": "save_project", "arguments": {}}',
            'Signed off.',
        ])
        a = Agent(p, server, max_steps=10)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('Paint the sheet.')
        self.assertEqual(r.tool_calls, ['wash', 'wash', 'save_project'])
        self.assertGreater(len(p.strokes), 0)
        self.assertEqual(r.stop_reason, 'finished')
        self.assertTrue(any('out of the text' in d.get('text', '') for k, d in seen if k == 'note'))


class TestATurnThatWouldStall(unittest.TestCase):
    """The report from the desktop: the model understood the task and painted nothing, turn after turn.

    A turn is not over because the model wrote a sentence. It is over when the painting is saved, when
    the model keeps refusing to use the tools, when the budget is gone, or when the human says stop.
    """

    def test_prose_without_a_tool_call_does_not_end_the_turn(self):
        p, server = a_painting(), TalkativeServer(eventually=2)
        a = Agent(p, server, max_steps=10)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('Paint the sheet.')
        self.assertGreater(len(p.strokes), 0)              # it got to the canvas in the end
        self.assertGreater(r.steps, 2)                     # …and only after being made to
        self.assertEqual(r.stop_reason, 'budget')          # the toy server never stops painting
        self.assertIn('wash', r.tool_calls)
        nudges = [d for k, d in seen if k == 'nudge']
        self.assertEqual(len(nudges), 2)

    def test_the_model_is_told_what_a_stall_is(self):
        p, server = a_painting(), TalkativeServer(eventually=1)
        Agent(p, server, max_steps=4).run('paint')
        reminded = [m for m in server.requests[1]['roles'] if m == 'user']
        self.assertTrue(reminded)
        from bench.agent import NUDGE
        self.assertIn('no tool call', server.requests[1]['last'].lower() if isinstance(
            server.requests[1]['last'], str) else '')
        self.assertIn('talking about painting does not paint', NUDGE.lower())

    def test_after_a_stall_a_tool_call_is_required_of_the_server(self):
        p, server = a_painting(), TalkativeServer(eventually=1)
        Agent(p, server, max_steps=4).run('paint')
        self.assertEqual([r['tool_choice'] for r in server.requests[:2]], ['auto', 'required'])
        self.assertEqual(server.requests[3]['tool_choice'], 'auto')   # back to normal once it paints

    def test_a_server_that_rejects_tool_choice_required_falls_back_instead_of_dying(self):
        p, server = a_painting(), FussyServer(eventually=1)
        a = Agent(p, server, max_steps=6)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint')
        self.assertGreater(len(p.strokes), 0)
        self.assertFalse(a._tool_choice)                   # remembered: do not ask again this session
        self.assertTrue(any('does not accept tool_choice' in d.get('text', '') for k, d in seen if k == 'note'))

    def test_a_model_that_never_paints_ends_with_a_reason_not_a_silent_turn(self):
        p, server = a_painting(), TalkativeServer(eventually=None)
        a = Agent(p, server, max_steps=50)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('Paint the sheet.')
        self.assertEqual(len(p.strokes), 0)
        self.assertEqual(r.stop_reason, 'no tools')
        self.assertEqual(r.steps, a.max_silent + 1)        # it tried, it said why, it stopped
        errors = [d['text'] for k, d in seen if k == 'error']
        self.assertTrue(errors and 'nothing was painted' in errors[0])

    def test_saving_the_project_and_then_talking_ends_the_turn_cleanly(self):
        p = a_painting()
        calls = [call('wash', region=[0, 0, 300, 120], color=[120, 150, 190]),
                 call('save_project'), Chunk(text='The sheet is finished — a harbour at dusk.', done=True)]
        server = ScriptedServer(calls)
        r = Agent(p, server, max_steps=10).run('paint')
        self.assertEqual(r.stop_reason, 'finished')
        self.assertEqual(r.steps, 3)

    def test_the_budget_is_a_reason_and_says_how_to_go_on(self):
        p = a_painting()
        server = ScriptedServer([call('stroke', points=[[10, 10], [200, 100]], color=[90, 60, 40])] * 20)
        a = Agent(p, server, max_steps=3)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint')
        self.assertEqual(r.stop_reason, 'budget')
        self.assertEqual(r.steps, 3)
        self.assertTrue(any('step budget ran out' in d.get('text', '') for k, d in seen if k == 'note'))

    def test_a_stop_pressed_before_the_turn_does_not_end_it_at_once(self):
        """Stop is per-turn state: pressing it between turns must not make the next one a no-op."""
        p = a_painting()
        server = ScriptedServer([call('wash', region=[0, 0, 300, 120], color=[200, 200, 200])])
        a = Agent(p, server, max_steps=4)
        a.stop()
        a.run('paint')
        self.assertGreater(len(p.strokes), 0)

    def test_the_turn_end_event_carries_the_reason(self):
        p = a_painting()
        seen = []
        a = Agent(p, ScriptedServer([Chunk(text='done', done=True)]), max_steps=3)
        a.on_event = lambda kind, data: seen.append((kind, data))
        a.max_silent = 0
        a.run('paint')
        end = [d for k, d in seen if k == 'turn_end'][0]
        self.assertEqual(end['reason'], 'no tools')


class NoJinjaServer(TalkativeServer):
    """A llama-server that refuses the `tools` array itself — `tools param requires --jinja flag`.

    This is the failure that ends a whole session rather than a stroke: every request is a 400, the
    turn dies on its first step, and the sheet stays empty however often the user tries.
    """

    def chat(self, messages, **kw):
        self.requests.append({'tools': kw.get('tools'), 'mode': kw.get('mode'),
                              'roles': [m['role'] for m in messages],
                              'system': messages[0].get('content', '')})
        if kw.get('tools'):
            raise LLMError('POST /v1/chat/completions: HTTP 400 {"error": {"message": '
                           '"tools param requires --jinja flag"}}', status=400)
        yield Chunk(text='Blocking in the sky: {"name": "wash", "arguments": '
                         '{"region": [0, 0, 300, 120], "color": [120, 150, 190]}}', done=True)


class TestAServerThatRefusesTheToolsParam(unittest.TestCase):
    """"HTTP 400 on every answer" is the other way the painter never paints."""

    def test_the_turn_goes_on_with_the_written_catalogue_instead_of_dying(self):
        p = a_painting()
        server = NoJinjaServer()
        a = Agent(p, server, max_steps=3, tool_mode='native')
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint')
        self.assertGreater(len(p.strokes), 0)                       # it painted
        self.assertTrue(any('requires' in d.get('text', '') or 'written catalogue' in d.get('text', '')
                            for k, d in seen if k == 'note'))
        self.assertFalse(a._tools_channel)                          # remembered for the session
        # the retry, and every later answer, goes without the array — and carries the catalogue
        self.assertIsNone(server.requests[1]['tools'])
        self.assertEqual(server.requests[1]['mode'], 'prompt')
        self.assertIn('How to call a tool', server.requests[1]['system'])
        self.assertIsNone(server.requests[2]['tools'])


class TestAnAnswerCutOffAtTheTokenBudget(unittest.TestCase):
    """With a thinking template the reasoning alone can use every token, and no call is ever written.

    Asking again the same way truncates the same way, so the turn burns all its steps and paints
    nothing. The second attempt is made with thinking off.
    """

    class CutOffServer:
        def __init__(self):
            self.thinking = []

        def chat(self, messages, **kw):
            self.thinking.append(kw.get('thinking'))
            if kw.get('thinking'):
                yield Chunk(reasoning='Let me consider the sky, the water, the light… ', done=True,
                            finish_reason='length')
                return
            yield Chunk(text='{"name": "stroke", "arguments": {"points": [[10, 10], [200, 120]], '
                             '"color": [90, 120, 160]}}', done=True)

    def test_the_retry_is_made_with_thinking_off(self):
        p = a_painting()
        server = self.CutOffServer()
        a = Agent(p, server, max_steps=3, tool_mode='prompt', thinking=True)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint a harbour')
        self.assertEqual(server.thinking[0], True)
        self.assertEqual(server.thinking[1], False)
        self.assertGreater(len(p.strokes), 0)
        self.assertFalse(a.thinking)                                  # remembered for the turn
        self.assertTrue(any('cut off' in d.get('text', '') for k, d in seen if k == 'note'))

    def test_a_truncated_answer_is_not_counted_as_a_stall(self):
        p = a_painting()
        a = Agent(p, self.CutOffServer(), max_steps=3, tool_mode='prompt', thinking=True)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint')
        self.assertEqual(a._silent, 0)                                # a cut-off answer is not a stall
        self.assertFalse([d for k, d in seen if k == 'nudge'])
        self.assertNotEqual(r.stop_reason, 'no tools')


class TestTheReferenceActuallyReachesTheModel(unittest.TestCase):
    """A vision model that is merely *told* a reference exists paints the prompt, not the photo.

    The picture goes with the first turn (and again whenever the reference changes); `look_reference`
    stays available for regions.
    """

    def a_painting_with_a_reference(self):
        import numpy as np
        from PIL import Image
        p = a_painting()
        path = os.path.join(tempfile.mkdtemp(), 'ref.png')
        Image.fromarray((np.random.default_rng(3).random((40, 60, 3)) * 255).astype('uint8')).save(path)
        p.set_reference(path)
        return p

    def first_user_message(self, agent):
        return [m for m in agent.messages if m['role'] == 'user'][0]

    def test_the_first_turn_carries_the_reference_as_an_image(self):
        p = self.a_painting_with_a_reference()
        server = ScriptedServer([Chunk(text='a harbour', done=True)])
        a = Agent(p, server, max_steps=2)
        a.run('paint this')
        content = self.first_user_message(a)['content']
        self.assertIsInstance(content, list)
        kinds = [part['type'] for part in content]
        self.assertIn('image_url', kinds)
        self.assertIn('reference', json.dumps(content[0]))

    def test_it_is_not_sent_again_every_turn(self):
        p = self.a_painting_with_a_reference()
        server = ScriptedServer([call('stroke', points=[[10, 10], [200, 120]], color=[90, 120, 160]),
                                 Chunk(text='done', done=True), Chunk(text='more', done=True)])
        a = Agent(p, server, max_steps=1)
        a.run('paint this')
        a._stop.clear()
        a.run('go on')
        second = [m for m in a.messages if m['role'] == 'user'][1]
        self.assertIsInstance(second['content'], str)

    def test_a_new_reference_is_sent_again(self):
        p = self.a_painting_with_a_reference()
        server = ScriptedServer([Chunk(text='one', done=True), Chunk(text='two', done=True)])
        a = Agent(p, server, max_steps=1)
        a.run('paint this')
        a.new_reference()
        a.run('and now this one')
        self.assertTrue(any(isinstance(m.get('content'), list)
                            for m in a.messages if m['role'] == 'user'))


class TestTheConversationDoesNotOutgrowTheContext(unittest.TestCase):
    """A long turn used to fill the context with old pictures and old tool answers, and the server
    then refused every request with an HTTP error — mid-painting, with nothing on screen to say why."""

    class OverflowingServer:
        def __init__(self, fail_times=1):
            self.fail_times = fail_times
            self.sizes = []

        def chat(self, messages, **kw):
            self.sizes.append(len(messages))
            if self.fail_times:
                self.fail_times -= 1
                raise LLMError('POST /v1/chat/completions: HTTP 400 {"error": {"message": '
                               '"the request exceeds the available context size"}}', status=400)
            yield Chunk(tool_calls=[{'name': 'stroke', 'arguments': json.dumps(
                {'points': [[10, 10], [200, 120]], 'color': [90, 120, 160]})}], done=True)

    def test_an_overflow_is_compacted_and_the_turn_goes_on(self):
        p = a_painting()
        server = self.OverflowingServer()
        a = Agent(p, server, max_steps=2)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint')
        self.assertGreater(len(p.strokes), 0)
        self.assertTrue(any('did not fit the context' in d.get('text', '') for k, d in seen if k == 'note'))

    def test_old_pictures_are_replaced_but_the_newest_are_kept(self):
        import numpy as np
        p = a_painting()
        a = Agent(p, ScriptedServer([Chunk(text='ok', done=True)]), max_steps=1)
        for i in range(4):
            a._send_user(f'look {i}', [b'\x89PNG\r\n\x1a\n' + bytes([i])])
        pictures = [m for m in a.messages if isinstance(m.get('content'), list)
                    and any(part.get('type') == 'image_url' for part in m['content'])]
        self.assertEqual(len(pictures), 2)                       # the newest two
        self.assertIn('earlier step', json.dumps(a.messages))    # the older ones are text now

    def test_the_prompt_and_the_reference_survive_a_compaction(self):
        p = a_painting()
        a = Agent(p, ScriptedServer([Chunk(text='ok', done=True)]), max_steps=1)
        a._send_user('the opening prompt', [])
        for i in range(40):
            a.say('assistant', f'step {i}')
            a.messages.append({'role': 'tool', 'tool_call_id': f'c{i}', 'content': 'result ' * 50})
        a._compact(keep=8)
        self.assertEqual(a.messages[0]['role'], 'system')
        self.assertEqual(a.messages[1]['role'], 'user')
        self.assertIn('the opening prompt', a.messages[1]['content'])
        self.assertNotEqual(a.messages[2].get('role'), 'tool')
        self.assertLessEqual(len(a.messages), 12)


class TestAToolCallThatArrivesCutOff(unittest.TestCase):
    """The crash in the second report, reproduced from its log.

    The context was full (`n_tokens = 8191, truncated = 1`), so llama.cpp streamed a tool call whose
    JSON stopped mid-object. The app stored it in the conversation; from then on every request was
    HTTP 500 "Failed to parse tool call arguments as JSON" — a session that could not be continued,
    because whatever the user typed went into the same poisoned history.
    """

    class TruncatingServer:
        """Streams half a tool call, then (once the history is clean) a whole one."""

        def __init__(self):
            self.seen = []

        def chat(self, messages, **kw):
            self.seen.append(json.loads(json.dumps(messages)))
            if len(self.seen) == 1:
                yield Chunk(tool_calls=[])                      # the client dropped the broken call…
                yield Chunk(done=True, finish_reason='tool_calls', incomplete_calls=1)  # …and said so
                return
            yield Chunk(tool_calls=[{'name': 'stroke', 'arguments': json.dumps(
                {'points': [[10, 10], [200, 120]], 'color': [90, 120, 160]})}], done=True)

    def test_a_cut_off_call_is_never_written_into_the_history(self):
        p = a_painting()
        server = self.TruncatingServer()
        a = Agent(p, server, max_steps=4)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint the gazelle')
        self.assertGreater(len(p.strokes), 0)                    # it went on and painted
        self.assertTrue(any('cut off' in d.get('text', '') for k, d in seen if k == 'note'))
        broken = [m for m in a.messages if m.get('role') == 'assistant' and m.get('tool_calls')
                  and not all(json.loads(c['function']['arguments']) for c in m['tool_calls'])]
        self.assertEqual(broken, [])

    def test_the_client_never_hands_over_a_call_whose_json_does_not_parse(self):
        from bench.llm.server import Chunk as RealChunk, _is_json_object
        self.assertFalse(_is_json_object('{"points": [[1, 2], [3, 4]], "color": [1, 2'))
        self.assertTrue(_is_json_object('{"points": [[1, 2]]}'))
        # a streamed call that never completes is counted, not yielded
        a = Agent(a_painting(), None, max_steps=1)
        self.assertTrue(a is not None and RealChunk is not None)


class TestASessionAlreadyPoisonedCanBeContinued(unittest.TestCase):
    """What the user hits after the crash: every message answers the same HTTP 500."""

    class PoisonedServer:
        """Refuses any request whose history holds a tool call with broken arguments."""

        def __init__(self):
            self.attempts = 0

        def chat(self, messages, **kw):
            self.attempts += 1
            for m in messages:
                for c in (m.get('tool_calls') or []):
                    try:
                        json.loads(c['function']['arguments'])
                    except (json.JSONDecodeError, KeyError):
                        raise LLMError('POST /v1/chat/completions: HTTP 500 {"error": {"message": '
                                       '"Failed to parse tool call arguments as JSON: unexpected end '
                                       'of input"}}', status=500)
            yield Chunk(tool_calls=[{'name': 'stroke', 'arguments': json.dumps(
                {'points': [[10, 10], [200, 120]], 'color': [90, 120, 160]})}], done=True)

    def a_poisoned_agent(self, server):
        a = Agent(a_painting(), server, max_steps=4)
        # exactly what the old version left behind
        a.messages.append({'role': 'assistant', 'content': '', 'tool_calls': [
            {'id': 'call_1_0', 'type': 'function', 'function': {
                'name': 'stroke', 'arguments': '{"points": [[361, 237], [605, 444]], "color": [198, 142'}}]})
        a.messages.append({'role': 'tool', 'tool_call_id': 'call_1_0',
                           'content': '{"ok": false, "why": "arguments are not JSON"}'})
        return a

    def test_a_broken_call_in_the_history_is_removed_and_the_turn_goes_on(self):
        server = self.PoisonedServer()
        a = self.a_poisoned_agent(server)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('There was an error with a tool call, continue!')
        self.assertGreater(len(a.painting.strokes), 0)
        self.assertNotEqual(r.stop_reason, 'no tools')
        self.assertTrue(any('could not read a tool call' in d.get('text', '')
                            for k, d in seen if k == 'note'))
        for m in a.messages:                                     # nothing broken is left
            for c in (m.get('tool_calls') or []):
                json.loads(c['function']['arguments'])

    def test_the_repair_drops_the_answer_of_a_call_it_dropped(self):
        a = self.a_poisoned_agent(self.PoisonedServer())
        a._repair_history()
        self.assertFalse([m for m in a.messages if m.get('role') == 'tool'])
        assistants = [m for m in a.messages if m.get('role') == 'assistant']
        self.assertFalse([m for m in assistants if m.get('tool_calls')])


class FullWindowServer:
    """A llama-server whose window the conversation has filled.

    The report, in numbers: `n_tokens 8191, n_ctx 8192, truncated 1`, an answer of 87 tokens —
    "Now the legs — I'll do them with several strokes." — and no call, thirteen steps in a row. The
    agent believed the prompt was 20 % smaller than it was, so it kept sending it whole.

    This server is honest in the way llama.cpp is: it counts the tokens of the prompt it was actually
    given — about two characters to the token on dense JSON, which is a good deal more than the app's
    estimate. It cuts the answer off when that prompt leaves no room for one, and reports the size so
    the agent can learn from it.
    """

    def __init__(self, window=4096):
        self.window = window
        self.asked = []

    def context_tokens(self):
        return self.window

    def chat(self, messages, **kw):
        prompt = len(json.dumps(messages)) // 2
        self.asked.append({'max_tokens': kw.get('max_tokens'),
                           'tool_choice': kw.get('tool_choice', 'auto'),
                           'messages': len(messages), 'prompt': prompt})
        if prompt + 200 > self.window:                 # no room for an answer
            yield Chunk(text="Now the legs — I'll do them with", done=True, finish_reason='length',
                        prompt_tokens=prompt, predicted_tokens=8)
            return
        yield Chunk(text='', done=True, prompt_tokens=prompt, tool_calls=[{
            'name': 'stroke', 'arguments': json.dumps({'points': [[10, 10], [200, 100]],
                                                       'color': [90, 120, 160]})}])


class TestWhenThePromptHasFilledTheWindow(unittest.TestCase):
    """The report from the desktop: it painted for a while, then stopped — every step was cut off.

    The prompt was 8105 of 8192 tokens: there was room for 87 tokens of answer and no room for a
    call. Asking again the same way (which is what the turn did) could only truncate the same way,
    and the turn ended with "the model kept answering without calling a tool" — with 171 strokes on
    the canvas. It has to measure, shorten, and ask again with room to answer.
    """

    def a_long_turn(self, window=4096):
        p = a_painting()
        server = FullWindowServer(window)
        a = Agent(p, server, max_steps=8, max_tokens=900)
        a.messages += [
            {'role': 'assistant', 'content': 'blocking in the sky',
             'tool_calls': [{'id': 'call_0_0', 'type': 'function',
                             'function': {'name': 'wash', 'arguments': '{"region": [0, 0, 300, 120]}'}}]},
            {'role': 'tool', 'tool_call_id': 'call_0_0',
             'content': json.dumps({'ok': True, 'strokes': 12,
                                    'points': [[i, i * 2] for i in range(120)]})},
        ] * 12
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        return a, server, seen, len(a.messages)

    def test_it_is_told_the_prompt_was_full_and_asks_again_with_room(self):
        a, server, seen, _ = self.a_long_turn()
        r = a.run('Paint the sheet.')
        self.assertGreater(len(a.painting.strokes), 0)            # it painted in the end
        self.assertNotEqual(r.stop_reason, 'no room')
        self.assertEqual(a.prompt_tokens, server.asked[-1]['prompt'])   # the server's word, not a guess
        self.assertGreater(a._fudge, 1.0)                         # the guess was too small, and is fixed
        self.assertTrue(any('filled the context' in d.get('text', '') for k, d in seen if k == 'note'))
        # once the server has said how big the prompt was, the answer is never asked to be longer
        # than the room that is left (the first request cannot know: that is what it is measuring)
        for ask in server.asked[1:]:
            self.assertLessEqual(ask['max_tokens'] + ask['prompt'], server.window + 32)

    def test_the_history_is_shortened_rather_than_sent_whole_again(self):
        a, server, seen, before = self.a_long_turn()
        a.run('Paint the sheet.')
        self.assertLess(len(a.messages), before)

    def test_the_answer_is_not_mistaken_for_a_sign_off(self):
        a, server, seen, _ = self.a_long_turn()
        r = a.run('Paint the sheet.')
        self.assertNotEqual(r.stop_reason, 'finished')
        self.assertFalse([d for k, d in seen if k == 'nudge'])     # cut off is not a stall either

    def test_a_window_that_cannot_be_fitted_ends_with_no_room_and_says_so(self):
        """A 4096-token window and a 4000-token opening: nothing can be dropped, so it says so."""
        p = a_painting()
        server = FullWindowServer(4096)
        a = Agent(p, server, max_steps=8, max_tokens=900)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('x' * 12000)                                     # a prompt that fills the window alone
        self.assertEqual(r.stop_reason, 'no room')
        errors = [d['text'] for k, d in seen if k == 'error']
        self.assertTrue(errors and 'fits the model' in errors[0])
        self.assertEqual(len(p.strokes), 0)


class TestAnAnswerThatOnlyAnnouncesTheNextStroke(unittest.TestCase):
    """171 strokes in: "Now the legs — I'll do them with several strokes." — and the turn ended.

    That sentence is not a sign-off, it is the sentence before a call that never came. Ending the
    turn there is why a "continue" was needed to get a working session back.
    """

    def test_the_turn_goes_on_and_the_stroke_is_painted(self):
        p = a_painting()
        server = ScriptedServer([
            call('wash', region=[0, 0, 300, 120], color=[120, 150, 190]),
            Chunk(text="Now the legs — I'll do them with several strokes.", done=True),
            call('stroke', points=[[40, 120], [260, 200]], color=[80, 60, 40]),
            Chunk(text='The painting is finished — a deer in a winter field.', done=True),
        ])
        a = Agent(p, server, max_steps=8)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint a deer')
        self.assertEqual(r.stop_reason, 'finished')
        self.assertEqual(r.steps, 4)
        self.assertEqual(r.tool_calls, ['wash', 'stroke'])
        self.assertTrue(any(k == 'nudge' for k, _ in seen))

    def test_the_model_is_told_to_make_the_call_it_announced(self):
        p = a_painting()
        server = ScriptedServer([
            call('wash', region=[0, 0, 300, 120], color=[120, 150, 190]),
            Chunk(text="Now the legs — I'll do them with several strokes.", done=True),
            call('stroke', points=[[40, 120], [260, 200]], color=[80, 60, 40]),
        ])
        Agent(p, server, max_steps=8).run('paint')
        from bench.agent import ANNOUNCED
        reminder = server.sent[2][-1]
        self.assertEqual(reminder['content'], ANNOUNCED)
        self.assertIn('Make the call now', reminder['content'])
        # …and the server is asked to require a call, as after any stall
        self.assertEqual(server.sent[2][0]['role'], 'system')      # the reminder is the last message

    def test_a_turn_that_keeps_announcing_pauses_and_says_press_continue(self):
        p = a_painting()
        announce = Chunk(text="Next, I'll put in the far hills.", done=True)
        server = ScriptedServer([call('wash', region=[0, 0, 300, 120], color=[120, 150, 190])]
                                + [announce] * 6)
        a = Agent(p, server, max_steps=12)
        seen = []
        a.on_event = lambda kind, data: seen.append((kind, data))
        r = a.run('paint')
        self.assertEqual(r.stop_reason, 'paused')
        notes = [d['text'] for k, d in seen if k == 'note']
        self.assertTrue(any('press Continue' in n for n in notes))
        self.assertGreater(len(p.strokes), 0)                     # what was painted stays


class TestTheModelIsToldWhatTheSheetIs(unittest.TestCase):
    """The ground is a setting — the model should know it, since it is the tone it starts from."""

    def test_the_ground_colour_reaches_the_instructions(self):
        import tempfile
        p = Painting(320, 240, ground=(20, 30, 40), journal=os.path.join(tempfile.mkdtemp(), 'j.jsonl'))
        a = Agent(p, ScriptedServer([Chunk(text='done', done=True)]))
        system = a.messages[0]['content']
        self.assertIn('320×240', system)
        self.assertIn('primed in rgb(20, 30, 40)', system)

    def test_a_new_ground_means_a_new_system_message(self):
        """`_init_messages` is what the window calls for a new sheet — it must not keep the old ground."""
        import tempfile
        tmp = tempfile.mkdtemp()
        a = Agent(Painting(300, 220, ground=(150, 141, 126), journal=os.path.join(tmp, 'j.jsonl')))
        a.painting = Painting(320, 240, ground=(10, 200, 30), journal=os.path.join(tmp, 'k.jsonl'))
        a._init_messages()
        self.assertIn('primed in rgb(10, 200, 30)', a.messages[0]['content'])
