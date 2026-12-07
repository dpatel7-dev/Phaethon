"""Phaethon: the int8 maths is exact, the Qwen3 forward matches a plain one written another way, the cache
changes nothing, conversations are written the Qwen3 way, tools run (and only on files they may read), and
the verifier learns."""
import io
import json
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402
from phaethon import agent  # noqa: E402
from phaethon.chat import ByteTokenizer, parse, render  # noqa: E402
from phaethon.qwen import Int8, Qwen, quantize_rows, sample  # noqa: E402
from phaethon.tools import Tools  # noqa: E402
from phaethon.verify import Verifier  # noqa: E402

TINY = {'layers': 2, 'hidden': 64, 'intermediate': 96, 'heads': 4, 'kv_heads': 2, 'head_dim': 16,
        'vocab': 265, 'rope_theta': 10000.0, 'rms_eps': 1e-6, 'tied': True}


def plain_forward(m, ids):
    """Qwen3 written out the slow, obvious way (loops over heads and positions), to check the real one."""
    c = m.cfg
    H, KV, D = c['heads'], c['kv_heads'], c['head_dim']
    deq = lambda W: W.w8.astype(np.float64) * W.s                   # noqa: E731

    def mm(x, W):
        q, s = quantize_rows(x.astype(np.float32))
        return (q.astype(np.float64) @ W.w8.astype(np.float64)) * s * W.s

    def norm(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + c['rms_eps']) * w

    def rot(v, p):
        out = v.copy()
        half = D // 2
        for j in range(half):
            a = p / c['rope_theta'] ** (2 * j / D)
            out[j] = v[j] * np.cos(a) - v[j + half] * np.sin(a)
            out[j + half] = v[j + half] * np.cos(a) + v[j] * np.sin(a)
        return out
    e8, es = m.w['embed']
    x = e8[ids].astype(np.float64) * es[ids]
    T = len(ids)
    for i in range(c['layers']):
        p = '%d.' % i
        h = norm(x, m.w[p + 'n1'])
        q, k, v = mm(h, m.w[p + 'q']), mm(h, m.w[p + 'k']), mm(h, m.w[p + 'v'])
        o = np.zeros((T, H * D))
        for hd in range(H):
            kv = hd // (H // KV)
            Q = np.array([rot(norm(q[t, hd * D:(hd + 1) * D], m.w[p + 'qn']), t) for t in range(T)])
            K = np.array([rot(norm(k[t, kv * D:(kv + 1) * D], m.w[p + 'kn']), t) for t in range(T)])
            V = v[:, kv * D:(kv + 1) * D]
            for t in range(T):
                s = K[:t + 1] @ Q[t] / np.sqrt(D)
                a = np.exp(s - s.max())
                o[t, hd * D:(hd + 1) * D] = (a / a.sum()) @ V[:t + 1]
        x = x + mm(o, m.w[p + 'o'])
        h = norm(x, m.w[p + 'n2'])
        g = mm(h, m.w[p + 'gate'])
        x = x + mm(g / (1 + np.exp(-g)) * mm(h, m.w[p + 'up']), m.w[p + 'down'])
    hf = norm(x, m.w['norm'])
    return mm(hf, Int8(e8.T, es.reshape(1, -1))), hf


class Maths(unittest.TestCase):
    def test_int8_is_exact_even_for_long_sums(self):
        r = np.random.default_rng(0)
        for K in (16, 1024, 2500):
            w8 = r.integers(-127, 128, (K, 24)).astype(np.int8)
            W = Int8(w8, np.ones(24))
            x = r.normal(0, 1, (5, K)).astype(np.float32)
            q, s = quantize_rows(x)
            exact = (q.astype(np.int64) @ w8.astype(np.int64)) * s
            self.assertTrue(np.array_equal((x @ W).astype(np.float64), exact.astype(np.float32).astype(np.float64)))
            eng = he.Engine('numpy')
            self.assertTrue(np.allclose(x @ W, eng.mm_q(x, w8, np.ones(24, np.float32)), rtol=1e-6, atol=1e-6))

    def test_the_forward_matches_a_plain_one(self):
        m = Qwen.random(TINY, seed=1)
        ids = [5, 200, 17, 99, 3, 250, 64]
        got, h = m.forward(ids)
        want, hw = plain_forward(m, np.array(ids))
        self.assertLess(np.abs(got - want).max(), 2e-3 * np.abs(want).max())
        self.assertTrue(np.allclose(h, hw, atol=1e-3))

    def test_the_cache_changes_nothing(self):
        m = Qwen.random(dict(TINY, tied=False), seed=2)
        ids = list(np.random.default_rng(3).integers(0, 265, 12))
        full, _ = m.forward(ids)
        cache = m.new_cache()
        step = [m.forward(ids[:5], cache)[0][-1]] + [m.forward([t], cache)[0][-1] for t in ids[5:]]
        self.assertTrue(np.allclose(full[4:], np.array(step), atol=1e-4))
        s = agent.Session(m)
        s.feed(ids[:8])
        s.feed(ids[:6] + [1, 2])                               # a different ending: only that part is redone
        self.assertTrue(np.allclose(s.last[0], m.forward(ids[:6] + [1, 2])[0][-1], atol=1e-4))

    def test_sampling(self):
        s = np.array([0.0, 5.0, 1.0])
        self.assertEqual(sample(s, temp=0), 1)
        r = np.random.default_rng(0)
        got = {sample(s, temp=1.0, top_p=0.99, top_k=2, rng=r) for _ in range(200)}
        self.assertEqual(got, {1, 2})                          # top_k=2 never gives the worst


class Conversations(unittest.TestCase):
    def test_qwen3_format(self):
        tools = [{'type': 'function', 'function': {'name': 'calc'}}]
        msgs = [{'role': 'system', 'content': 'Be brief.'}, {'role': 'user', 'content': 'Hi'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'calc', 'arguments': {'program': '1+1'}}]},
                {'role': 'tool', 'content': '2'}, {'role': 'tool', 'content': '3'}]
        text = render(msgs, tools)
        self.assertTrue(text.startswith('<|im_start|>system\nBe brief.\n\n# Tools\n'))
        self.assertIn('<tools>\n{"type": "function", "function": {"name": "calc"}}\n</tools>', text)
        self.assertIn('<|im_start|>assistant\n<tool_call>\n{"name": "calc", "arguments": {"program": "1+1"}}\n</tool_call><|im_end|>\n', text)
        self.assertIn('<|im_start|>user\n<tool_response>\n2\n</tool_response>\n<tool_response>\n3\n</tool_response><|im_end|>\n', text)
        self.assertTrue(text.endswith('<|im_start|>assistant\n<think>\n\n</think>\n\n'))
        self.assertTrue(render(msgs[:2], think=True).endswith('<|im_start|>assistant\n'))
        r, said, calls, bad = parse('<think>\nhmm\n</think>\n\nOK <tool_call>\n{"name": "calc", "arguments": {"program": "2*3"}}\n</tool_call><tool_call>{oops</tool_call>')
        self.assertEqual((r, said, calls, len(bad)), ('hmm', 'OK', [{'name': 'calc', 'arguments': {'program': '2*3'}}], 1))

    def test_training_sees_what_answering_sees(self):
        from phaethon.chat import training_pairs
        msgs = [{'role': 'user', 'content': 'Hi'},
                {'role': 'assistant', 'content': '', 'tool_calls': [{'name': 'calc', 'arguments': {'program': '1+1'}}], 'reasoning': 'add'},
                {'role': 'tool', 'content': '2'}, {'role': 'assistant', 'content': 'Two.', 'reasoning': 'done'}]
        for think in (False, True):
            pairs = training_pairs(msgs, None, think)
            self.assertEqual(len(pairs), 2)
            self.assertEqual(pairs[0][0], render(msgs[:1], None, think))
            self.assertEqual(pairs[1][0], render(msgs[:3], None, think))
            self.assertTrue(pairs[1][1].endswith('Two.<|im_end|>'))
            self.assertEqual('<think>' in pairs[1][1], think)
            r, said, calls, bad = parse(pairs[0][1][:-len('<|im_end|>')])
            self.assertEqual(calls, [{'name': 'calc', 'arguments': {'program': '1+1'}}])

    def test_byte_tokenizer_round_trip(self):
        tok = ByteTokenizer()
        text = render([{'role': 'user', 'content': 'café ☕'}])
        self.assertEqual(tok.decode(tok.encode(text)), text)


class Script:
    """A pretend model that writes a fixed reply: a tool call first, then (after the tool's answer) a sentence."""

    def __init__(self, tok):
        self.tok, self.L = tok, 1
        self.first = '<tool_call>\n{"name": "calc", "arguments": {"program": "round(84.50 * 18/100, 2)"}}\n</tool_call>'
        self.then = 'It is $15.21.'

    def new_cache(self):
        c = type('C', (), {})()
        c.ids, c.length = [], 0
        c.truncate = lambda n: (setattr(c, 'ids', c.ids[:n]), setattr(c, 'length', min(c.length, n)))
        c.copy = lambda: c
        return c

    def forward(self, ids, cache=None):
        cache.ids = cache.ids + list(ids)
        cache.length = len(cache.ids)
        text = self.tok.decode(cache.ids)
        start = text.rfind('<|im_start|>assistant\n<think>\n\n</think>\n\n')
        said = text[start + len('<|im_start|>assistant\n<think>\n\n</think>\n\n'):]
        want = (self.then if '<tool_response>' in text else self.first)
        want_ids = self.tok.encode(want) + [self.tok.token('<|im_end|>')]
        nxt = want_ids[len(self.tok.encode(said))] if len(self.tok.encode(said)) < len(want_ids) else want_ids[-1]
        scores = np.zeros((len(ids), self.tok.vocab), np.float32)
        scores[-1, nxt] = 10
        return scores, np.ones((len(ids), 4), np.float32) * len(said)


class Tooling(unittest.TestCase):
    def test_it_calls_a_tool_and_uses_the_answer(self):
        tok = ByteTokenizer()
        model = Script(tok)
        with tempfile.TemporaryDirectory() as t:
            tools = Tools(t)
            msgs = [{'role': 'system', 'content': agent.SYSTEM}, {'role': 'user', 'content': 'What is 18% of $84.50?'}]
            seen = []
            text, _ = agent.answer(agent.Session(model), tok, msgs, tools, temp=0, on_tool=lambda c, r: seen.append(r))
        self.assertEqual(text, 'It is $15.21.')
        self.assertEqual(seen, ['15.21'])
        self.assertEqual([m['role'] for m in msgs], ['system', 'user', 'assistant', 'tool', 'assistant'])

    def test_tools_only_read_their_own_folder(self):
        with tempfile.TemporaryDirectory() as t:
            with open(os.path.join(t, 'sales.csv'), 'w') as f:
                f.write('region,amount\nwest,10\neast,5\nwest,2.5\n')
            tools = Tools(t)
            self.assertEqual(tools.run('calc', {'program': 'sum(amount | region=west)', 'table': 'sales.csv'}), '12.5')
            self.assertIn('columns: region, amount\nrows: 3', tools.run('look', {'table': 'sales.csv'}))
            self.assertIn('error', tools.run('calc', {'program': 'sum(x)', 'table': '../../etc/passwd'}))
            self.assertIn('error', tools.run('look', {'table': '/etc/passwd'}))
            self.assertIn('error', tools.run('calc', {'program': '1 +'}))
            self.assertIn('error', tools.run('nope', {}))

    def test_the_printer_hides_tool_calls(self):
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import ask
        p = ask.Printer(colour=False)
        out = io.StringIO()
        real, sys.stdout = sys.stdout, out
        try:
            for ch in 'Let me check. <tool_call>\n{"name": "calc"}\n</tool_call>Done.':
                p(ch)
        finally:
            sys.stdout = real
        self.assertEqual(out.getvalue(), 'Let me check. Done.')


class Verifying(unittest.TestCase):
    def test_it_learns_on_the_engine(self):
        r = np.random.default_rng(0)
        H = r.normal(0, 1, (400, 32)).astype(np.float32)
        y = (H[:, 0] + 0.5 * H[:, 1] > 0).astype(np.float32)
        v = Verifier(32, 16)
        eng = he.Engine('numpy')
        v.train(eng, H, y, steps=300, lr=3e-3)
        self.assertGreater(((v.score(eng, H) > 0.5) == (y > 0.5)).mean(), 0.9)
        with tempfile.TemporaryDirectory() as t:
            v.save(os.path.join(t, 'v.npz'), {'marks': 3})
            v2, extra = Verifier.load(os.path.join(t, 'v.npz'))
        self.assertEqual(extra, {'marks': 3})
        self.assertTrue(np.allclose(v2.score(eng, H[:5]), v.score(eng, H[:5])))

    def test_features_are_where_it_ended(self):
        from phaethon.verify import features, last_turn
        m = Qwen.random(TINY, seed=4)
        tok = ByteTokenizer()
        msgs = [{'role': 'user', 'content': 'Hi'}, {'role': 'assistant', 'content': 'Hello.'}]
        prompt, said = last_turn(msgs)
        self.assertEqual(said, 'Hello.')
        h = features(agent.Session(m), tok, prompt, said)
        self.assertTrue(np.allclose(h, m.forward(tok.encode(prompt + said))[1][-1], atol=1e-5))

    def test_answers_that_agree_win(self):
        self.assertEqual(agent.key('So each pays $33.24.'), agent.key('$33.24'))
        self.assertEqual(agent.key('It is 1,250.'), 'n:1250.0')
        self.assertEqual(agent.key('Paris.'), 't:paris')


if __name__ == '__main__':
    unittest.main()
