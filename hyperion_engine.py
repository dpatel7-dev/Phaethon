"""Hyperion's matrix multiply, for training and running this model.

Every matrix multiply in the model goes through an Engine, and the Engine does it the way Hyperion
does: both sides as int8 (whole numbers from -128 to 127), multiplied and added up in 32 bits.
Everything else (softmax, the optimizer, the game or the map) stays on the computer, in ordinary numbers.

    eng = Engine('numpy')          # Hyperion's maths on this computer: exactly what the chip gives
    eng = Engine('fake')           # the real command stream, answered by the pretend board (slow)
    eng = Engine('board')          # the real Arty A7-100T, over USB (needs hyperion-hardware/host)
    eng = Engine('float')          # no Hyperion at all: plain float maths, to compare against

    y = eng.mm(x, w)               # float in, float out: x and w go to int8, Hyperion multiplies, back to float
    c = eng.mm_int(a8, b8)         # int8 in, int32 out (or int8, with shift=): exactly the chip's answer
    y = eng.mm_q(x, w8, ws)        # float in, against weights already in int8 (an exported model)

"numpy", "fake" and "board" give the same numbers, bit for bit (the tests check it), so a model trained
with "numpy" here runs the same on the board, and a run can move between them.

The way to int8: each row of the left side and each column of the right side gets its own scale
(the biggest number in it becomes 127). A row scale times a column scale undoes it afterwards, so it
works on the chip unchanged: Hyperion only ever sees int8. Gradients round "stochastically" (up or down
at random, in proportion), so small updates don't all round to nothing.

This file is the same in Kepler, Hermes, Orion, Phaethon and hyperion-model-training: change it in all of them.
"""
import math
import os
import sys
import time

import numpy as np

TILE = 16            # Hyperion's array is 16 x 16
KMAX = 256           # the most of K it adds up on the chip at once (longer K is sent in pieces)
BAUD = 2_000_000     # the Arty's USB serial link
MHZ = 100            # the Arty runs Hyperion at 100 MHz
BACKENDS = ('numpy', 'fake', 'board', 'float')


def quantize(x, axis=None, stochastic=False, rng=None):
    """x (float) as int8 and the scale(s) to undo it: x ~= q * scale.
    axis=None: one scale for all of x; axis=1: one per row; axis=0: one per column."""
    x = np.asarray(x, dtype=np.float32)
    big = np.max(np.abs(x), axis=axis, keepdims=axis is not None)
    scale = np.where(big > 0, big / 127.0, 1.0).astype(np.float32)
    y = x / scale
    if stochastic:
        rng = rng or np.random.default_rng()
        y = np.floor(y + rng.random(y.shape, dtype=np.float32))
    else:
        y = np.rint(y)
    return np.clip(y, -127, 127).astype(np.int8), scale


def post(c, relu=False, shift=None):
    """What Hyperion does to a result on its way out: ReLU, then (for int8) round, shift right, clamp."""
    c = np.asarray(c, dtype=np.int64)
    if relu:
        c = np.maximum(c, 0)
    if shift is None:
        return c.astype(np.int64)
    if shift > 0:
        c = (c + (1 << (shift - 1))) >> shift          # numpy's >> rounds down, like the chip's
    return np.clip(c, -128, 127).astype(np.int8)


def wire_bytes(M, K, N, int8_out=False):
    """About how many bytes go over the USB link for one M x K x N multiply (each way added up)."""
    ti, tj = math.ceil(M / TILE), math.ceil(N / TILE)
    total = 0
    for k0 in range(0, K, KMAX):
        kk = min(KMAX, K - k0)
        load = TILE * kk + 6 + 7                       # a LOAD and its answer
        total += ti * load                              # A's rows, once per row of tiles
        total += ti * tj * (load + 6 + 9 + 6)           # B's columns, MATMUL, READ's question
        total += ti * tj * (5 + (TILE * TILE if int8_out and K <= KMAX else 4 * TILE * TILE))   # READ's answer
    return total


class Engine:
    """Where the multiplies happen, and a count of them."""

    def __init__(self, backend='numpy', port=None, host=None, seed=0):
        if backend not in BACKENDS:
            raise ValueError('backend is one of %s, not %r' % (', '.join(BACKENDS), backend))
        self.backend = backend
        self.rng = np.random.default_rng(seed)
        self.board = None
        self.calls = self.macs = self.wire = 0
        self.seconds = 0.0
        if backend in ('fake', 'board'):
            hb = _board_module(host)
            self.board = hb.Hyperion.open(port=port, fake=(backend == 'fake'))
            self.board_error = hb.BoardError

    # ── int8 in, the chip's answer out ──
    def mm_int(self, a, b, relu=False, shift=None):
        """a (M x K) and b (K x N), both int8: the int32 sums (int64 here, to be safe), or with shift=,
        Hyperion's int8 (after ReLU, rounding and clamping), exactly as the chip gives them."""
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != np.int8 or b.dtype != np.int8:
            raise TypeError('mm_int takes int8 on both sides (got %s and %s)' % (a.dtype, b.dtype))
        if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
            raise ValueError('a is %s and b is %s: a\'s columns must match b\'s rows' % (a.shape, b.shape))
        M, K = a.shape
        N = b.shape[1]
        self.calls += 1
        self.macs += M * K * N
        self.wire += wire_bytes(M, K, N, shift is not None)
        t0 = time.time()
        if self.board is not None:
            got = self.board.matmul(a.tolist(), b.tolist(), relu, shift)
            out = np.array(got, dtype=np.int8 if shift is not None else np.int64).reshape(M, N)
        else:
            # in float64 the sums are exact (each is under 2^53 for any K up to 500 billion), and fast (BLAS)
            out = post(np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64), relu, shift)
        self.seconds += time.time() - t0
        return out

    # ── float in, float out, through int8 ──
    def mm(self, x, w, grad=False):
        """x @ w, done the way Hyperion does it. grad=True: the inputs are gradients (rounded at random).
        Works on stacks too: x (..., M, K) @ w (..., K, N), one multiply per matrix in the stack."""
        if self.backend == 'float':     # (as given: float64 stays float64, for checking gradients)
            x, w = np.asarray(x), np.asarray(w)
            M, K, N = x.shape[-2], x.shape[-1], w.shape[-1]
            count = int(np.prod(np.broadcast_shapes(x.shape[:-2], w.shape[:-2]) or (1,)))
            self.calls += count
            self.macs += count * M * K * N
            self.wire += count * wire_bytes(M, K, N)
            return x @ w
        x, w = np.asarray(x, dtype=np.float32), np.asarray(w, dtype=np.float32)
        if x.ndim > 2 or w.ndim > 2:
            lead = np.broadcast_shapes(x.shape[:-2], w.shape[:-2])
            xs = np.broadcast_to(x, lead + x.shape[-2:]).reshape(-1, *x.shape[-2:])
            ws = np.broadcast_to(w, lead + w.shape[-2:]).reshape(-1, *w.shape[-2:])
            return np.stack([self.mm(a, b, grad) for a, b in zip(xs, ws)]).reshape(lead + (x.shape[-2], w.shape[-1]))
        qa, sa = quantize(x, axis=1, stochastic=grad, rng=self.rng)
        qb, sb = quantize(w, axis=0, stochastic=grad, rng=self.rng)
        return (self.mm_int(qa, qb).astype(np.float32) * sa * sb).astype(np.float32)

    # ── a layer whose weights are already int8 (a model trained for Hyperion and exported) ──
    def mm_q(self, x, w8, ws, grad=False):
        """x (float, M x K) @ an int8 weight matrix w8 (K x N) with a scale per column ws (N): x goes to int8 a row
        at a time, Hyperion multiplies, and the row and column scales bring it back. Exactly what training on a
        GPU with hyperion_quant simulated, so an exported model gives the same answers here as it did there."""
        x = np.asarray(x, dtype=np.float32)
        if self.backend == 'float':
            return x @ (w8.astype(np.float32) * ws)
        lead = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1])
        qa, sa = quantize(x2, axis=1, stochastic=grad, rng=self.rng)
        return (self.mm_int(qa, w8).astype(np.float32) * sa * np.asarray(ws, dtype=np.float32)).reshape(lead + (w8.shape[1],))

    # ── how it went ──
    def arty_seconds(self):
        """About how long the multiplies so far would take on the Arty: the USB link, mostly."""
        return self.wire * 10 / BAUD + self.macs / (TILE * TILE * MHZ * 1e6)

    def report(self):
        return ('%s: %s multiplies, %.2f G multiply-adds; on the Arty about %s (%.1f MB over USB)'
                % (self.backend, '{:,}'.format(self.calls), self.macs / 1e9, _duration(self.arty_seconds()), self.wire / 1e6))

    def close(self):
        if self.board is not None:
            self.board.close()
            self.board = None


def _duration(s):
    return '%.1f s' % s if s < 120 else '%.1f min' % (s / 60) if s < 7200 else '%.1f h' % (s / 3600)


def _board_module(host=None):
    """hyperion_board, from hyperion-hardware/host: --host, $HYPERION_HOST, or next to this repo."""
    here = os.path.dirname(os.path.abspath(__file__))
    for d in (host, os.environ.get('HYPERION_HOST'), os.path.join(here, '..', 'hyperion-hardware', 'host')):
        if d and os.path.exists(os.path.join(d, 'hyperion_board.py')):
            if d not in sys.path:
                sys.path.insert(0, os.path.abspath(d))
            import hyperion_board
            return hyperion_board
    raise SystemExit('Can\'t find hyperion_board.py. Clone hyperion-hardware next to this folder '
                     '(git clone https://github.com/dpatel7-dev/hyperion-hardware), or give its host folder with --host.')


def add_args(parser):
    """The command-line options every script here shares."""
    parser.add_argument('--backend', choices=BACKENDS, default='numpy',
                        help='numpy: Hyperion\'s maths on this computer (default); fake: the pretend board; board: the real Arty; float: no Hyperion')
    parser.add_argument('--port', help='the board\'s serial port (found by itself if left out)')
    parser.add_argument('--host', help='hyperion-hardware/host, if it isn\'t next to this folder')
    return parser


def from_args(args, seed=0):
    return Engine(args.backend, port=args.port, host=args.host, seed=seed)
