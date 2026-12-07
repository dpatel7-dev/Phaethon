"""The engine gives Hyperion's answers: the numpy one exactly as the chip, and the pretend board the same."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hyperion_engine as he  # noqa: E402

HOST = os.environ.get('HYPERION_HOST') or os.path.join(os.path.dirname(__file__), '..', '..', 'hyperion-hardware', 'host')


class Engine(unittest.TestCase):
    def test_int_maths_is_the_chips(self):
        rng = np.random.default_rng(0)
        eng = he.Engine('numpy')
        a = rng.integers(-128, 128, (5, 300)).astype(np.int8)
        b = rng.integers(-128, 128, (300, 3)).astype(np.int8)
        want = [[sum(int(a[i, k]) * int(b[k, j]) for k in range(300)) for j in range(3)] for i in range(5)]
        self.assertEqual(eng.mm_int(a, b).tolist(), want)
        # Hyperion's way out: ReLU, round half up, shift, clamp to int8
        c = np.array([[-300, -1, 0, 1, 15, 16, 17, 4000]], dtype=np.int64)
        self.assertEqual(he.post(c, relu=True, shift=5).tolist(), [[0, 0, 0, 0, 0, 1, 1, 125]])
        self.assertEqual(he.post(c, shift=4).tolist(), [[-19, 0, 0, 0, 1, 1, 1, 127]])
        with self.assertRaises(TypeError):
            eng.mm_int(a.astype(np.int16), b)

    def test_float_through_int8_is_close(self):
        rng = np.random.default_rng(1)
        x, w = rng.normal(size=(40, 64)).astype(np.float32), rng.normal(size=(64, 24)).astype(np.float32)
        got = he.Engine('numpy').mm(x, w)
        self.assertLess(np.abs(got - x @ w).max() / np.abs(x @ w).max(), 0.03)
        # stacks of matrices, as attention uses
        xs, ws = rng.normal(size=(2, 3, 8, 16)), rng.normal(size=(2, 3, 16, 8))
        self.assertEqual(he.Engine('numpy').mm(xs, ws).shape, (2, 3, 8, 8))
        # stochastic rounding: right on average
        g = np.full((1, 64), 0.3, dtype=np.float32)
        g[0, 0] = 127.0
        ones = np.ones((64, 1), dtype=np.float32)
        e = he.Engine('numpy', seed=3)
        mean = np.mean([e.mm(g, ones, grad=True)[0, 0] for _ in range(300)])
        self.assertAlmostEqual(mean, float(g.sum()), delta=1.0)

    def test_counts(self):
        e = he.Engine('numpy')
        e.mm(np.ones((32, 64)), np.ones((64, 16)))
        self.assertEqual((e.calls, e.macs), (1, 32 * 64 * 16))
        self.assertGreater(e.wire, 2 * 16 * 64)
        self.assertIn('on the Arty about', e.report())

    @unittest.skipUnless(os.path.exists(os.path.join(HOST, 'hyperion_board.py')), 'hyperion-hardware is not next to this folder')
    def test_the_pretend_board_gives_the_same(self):
        rng = np.random.default_rng(2)
        fake, here = he.Engine('fake', host=HOST), he.Engine('numpy')
        for M, K, N, relu, shift in ((5, 7, 3, False, None), (20, 300, 18, False, None), (17, 40, 33, True, 6), (3, 520, 2, True, 9)):
            a = rng.integers(-128, 128, (M, K)).astype(np.int8)
            b = rng.integers(-128, 128, (K, N)).astype(np.int8)
            x, y = fake.mm_int(a, b, relu, shift), here.mm_int(a, b, relu, shift)
            self.assertEqual((x.tolist(), x.dtype), (y.tolist(), y.dtype), (M, K, N, relu, shift))
        x, w = rng.normal(size=(9, 20)), rng.normal(size=(20, 5))
        self.assertEqual(fake.mm(x, w).tolist(), here.mm(x, w).tolist())


if __name__ == '__main__':
    unittest.main()
