"""The agent loop: tool calls, streaming, steering, and the project round-trip."""
import json
import os
import tempfile
import threading
import time
import unittest

from bench.agent import Agent
from bench.llm.server import Chunk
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
                                 Chunk(text='that failed, I will use flat', done=True)])
        a = Agent(p, server, max_steps=4)
        r = a.run('go')
        self.assertEqual(r.steps, 2)
        self.assertIsNotNone(a.log)
        self.assertFalse(a.log[0]['answer']['ok'])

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
