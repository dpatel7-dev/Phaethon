"""Phaethon's brain: a Qwen3 language model, run in numpy, with every weight in int8 the way Hyperion keeps it.

The shape (the same as Qwen3's own code):

    tokens -> embedding -> [RMSNorm -> attention (grouped-query, RoPE, a norm on q and k) -> +
                            RMSNorm -> MLP (SwiGLU) -> +] x layers -> RMSNorm -> scores for the next token

Every weight matrix is int8 with one float32 scale per output column (what hyperion-model-training exports),
and every multiply by one is Hyperion's maths: what comes in is rounded to int8 per row, the int8 x int8 sums
are worked out exactly, then scaled back. The sums are done with float32 BLAS on blocks of 1,024 (no partial sum
can pass 2^24, so every one is exact) and added up as whole numbers: the same numbers as Hyperion, quickly.

Attention's own small multiplies (queries against the cache of keys, and the mix of values) stay in float32
on the computer. A key/value cache keeps what earlier tokens worked out, so each new token is one pass.
"""
import json

import numpy as np

BLOCK = 1024                         # 127 * 127 * 1024 < 2^24: a float32 sum of up to 1,024 int8 products is exact


def quantize_rows(x):
    """x (rows x n) as int8 with one scale per row (Hyperion's way of taking in activations)."""
    big = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(big > 0, big / 127.0, 1.0).astype(np.float32)
    return np.clip(np.rint(x / scale), -127, 127).astype(np.float32), scale


class Int8:
    """A weight matrix kept as int8 (in x out) with a float32 scale per output column. x @ W does Hyperion's maths."""

    __array_ufunc__ = None              # so numpy hands `x @ W` to __rmatmul__ below

    def __init__(self, w8, scale, lowmem=False):
        self.w8 = np.ascontiguousarray(w8, dtype=np.int8)
        self.s = np.asarray(scale, dtype=np.float32).reshape(1, -1)
        self.lowmem = lowmem
        self._f = None

    @classmethod
    def from_float(cls, w):
        """w (in x out, float) -> int8 per column, the way the exporter does it."""
        w = np.asarray(w, dtype=np.float32)
        big = np.max(np.abs(w), axis=0, keepdims=True)
        s = np.where(big > 0, big / 127.0, 1.0)
        return cls(np.clip(np.rint(w / s), -127, 127), s)

    @property
    def shape(self):
        return self.w8.shape

    def _float(self):
        if self.lowmem:
            return self.w8.astype(np.float32)
        if self._f is None:
            self._f = self.w8.astype(np.float32)
        return self._f

    def __rmatmul__(self, x):
        """x @ W, Hyperion's way: x to int8 per row, exact int8 sums, scaled back."""
        lead = x.shape[:-1]
        q, sx = quantize_rows(np.asarray(x, dtype=np.float32).reshape(-1, x.shape[-1]))
        w = self._float()
        K = w.shape[0]
        if K <= BLOCK:
            acc = (q @ w).astype(np.float64)
        else:
            acc = np.zeros((q.shape[0], w.shape[1]), dtype=np.float64)
            for a in range(0, K, BLOCK):
                acc += q[:, a:a + BLOCK] @ w[a:a + BLOCK]
        return (acc * sx * self.s).astype(np.float32).reshape(lead + (w.shape[1],))


def rmsnorm(x, w, eps):
    x = x.astype(np.float32)
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, pos, theta):
    """Rotary positions, Qwen's way (the first half of each head with the second). x: (..., T, head_dim)."""
    d = x.shape[-1]
    inv = 1.0 / (theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    cos = np.concatenate([np.cos(ang)] * 2, -1).astype(np.float32)
    sin = np.concatenate([np.sin(ang)] * 2, -1).astype(np.float32)
    half = d // 2
    rot = np.concatenate([-x[..., half:], x[..., :half]], -1)
    return x * cos + rot * sin


class Cache:
    """What earlier tokens worked out, per layer: keys and values (kv_heads x T x head_dim)."""

    def __init__(self, layers):
        self.k = [None] * layers
        self.v = [None] * layers
        self.length = 0

    def truncate(self, n):
        """Forget everything after the first n tokens."""
        self.k = [None if k is None else k[:, :n] for k in self.k]
        self.v = [None if v is None else v[:, :n] for v in self.v]
        self.length = min(self.length, n)

    def add(self, i, k, v):
        self.k[i] = k if self.k[i] is None else np.concatenate([self.k[i], k], 1)
        self.v[i] = v if self.v[i] is None else np.concatenate([self.v[i], v], 1)
        return self.k[i], self.v[i]

    def copy(self):
        c = Cache(len(self.k))
        c.k, c.v, c.length = list(self.k), list(self.v), self.length
        return c


class Qwen:
    """cfg: layers, hidden, intermediate, heads, kv_heads, head_dim, vocab, rope_theta, rms_eps, tied."""

    def __init__(self, cfg, weights):
        self.cfg = c = dict(cfg)
        self.w = weights
        self.L, self.H, self.KV, self.D = c['layers'], c['heads'], c['kv_heads'], c['head_dim']
        self.eps, self.theta = c.get('rms_eps', 1e-6), c.get('rope_theta', 1e6)

    # ── loading ──────────────────────────────────────────────────────────────────────────────────────
    @classmethod
    def load(cls, path, lowmem=False):
        """A .hyp.npz from hyperion-model-training: int8 matrices (in x out) with `.s` scales, float32 norms,
        the embedding as int8 rows with a scale per row (`embed`, `embed.s`), and `__cfg__`."""
        z = np.load(path, allow_pickle=False)
        cfg = json.loads(str(z['__cfg__']))
        w = {}
        for k in z.files:
            if k.startswith('__') or k.endswith('.s'):
                continue
            a = z[k]
            if a.dtype == np.int8 and k != 'embed':
                w[k] = Int8(a, z[k + '.s'], lowmem)
            elif k == 'embed':
                w[k] = (a, z[k + '.s'].astype(np.float32).reshape(-1, 1))
            else:
                w[k] = a.astype(np.float32)
        return cls(cfg, w)

    @classmethod
    def random(cls, cfg, seed=0):
        """A small Qwen with random weights (for the tests): the same shapes as a real one."""
        c = cfg
        r = np.random.default_rng(seed)
        h, f, H, KV, D, V = c['hidden'], c['intermediate'], c['heads'], c['kv_heads'], c['head_dim'], c['vocab']
        g = lambda *s: r.normal(0, 0.08, s).astype(np.float32)      # noqa: E731
        w = {'norm': 1 + g(h) * 0.5}
        emb = g(V, h) * 6
        big = np.abs(emb).max(1, keepdims=True)
        es = np.where(big > 0, big / 127, 1).astype(np.float32)
        w['embed'] = (np.clip(np.rint(emb / es), -127, 127).astype(np.int8), es)
        if not c.get('tied', True):
            w['lm_head'] = Int8.from_float(g(h, V) * 3)
        for i in range(c['layers']):
            p = '%d.' % i
            w[p + 'n1'], w[p + 'n2'] = 1 + g(h) * 0.5, 1 + g(h) * 0.5
            w[p + 'qn'], w[p + 'kn'] = 1 + g(D) * 0.5, 1 + g(D) * 0.5
            for name, shape in (('q', (h, H * D)), ('k', (h, KV * D)), ('v', (h, KV * D)), ('o', (H * D, h)),
                                ('gate', (h, f)), ('up', (h, f)), ('down', (f, h))):
                w[p + name] = Int8.from_float(g(*shape) * 3)
        return cls(c, w)

    def count(self):
        n = 0
        for v in self.w.values():
            n += v.w8.size if isinstance(v, Int8) else v[0].size if isinstance(v, tuple) else v.size
        return n

    # ── running ──────────────────────────────────────────────────────────────────────────────────────
    def embed(self, ids):
        e8, es = self.w['embed']
        return e8[ids].astype(np.float32) * es[ids]

    def head(self, h):
        if 'lm_head' in self.w:
            return h @ self.w['lm_head']
        # tied: the embedding's rows, as an int8 matrix of hidden x vocab with a scale per column (per token)
        if 'lm_tied' not in self.__dict__:
            e8, es = self.w['embed']
            self.lm_tied = Int8(e8.T, es.reshape(1, -1), lowmem=False)
        return h @ self.lm_tied

    def forward(self, ids, cache=None):
        """ids: a list of token ids (one sequence). Returns (scores for the next token after each, the final
        hidden states), and fills the cache. With a cache that already has earlier tokens, ids are the new ones."""
        ids = np.asarray(ids, dtype=np.int64)
        T = len(ids)
        start = cache.length if cache else 0
        pos = np.arange(start, start + T)
        x = self.embed(ids)
        H, KV, D = self.H, self.KV, self.D
        group = H // KV
        for i in range(self.L):
            p = '%d.' % i
            h = rmsnorm(x, self.w[p + 'n1'], self.eps)
            q = (h @ self.w[p + 'q']).reshape(T, H, D).transpose(1, 0, 2)
            k = (h @ self.w[p + 'k']).reshape(T, KV, D).transpose(1, 0, 2)
            v = (h @ self.w[p + 'v']).reshape(T, KV, D).transpose(1, 0, 2)
            q = rope(rmsnorm(q, self.w[p + 'qn'], self.eps), pos, self.theta)
            k = rope(rmsnorm(k, self.w[p + 'kn'], self.eps), pos, self.theta)
            if cache is not None:
                k, v = cache.add(i, k, v)
            S = k.shape[1]
            kk = np.repeat(k, group, axis=0)                                  # each kv head serves `group` q heads
            vv = np.repeat(v, group, axis=0)
            s = q @ kk.transpose(0, 2, 1) / np.sqrt(D)                         # H x T x S
            allowed = (np.arange(S)[None, :] <= (pos[:, None]))                # a token only sees itself and before
            s = np.where(allowed[None], s, -np.inf)
            s = s - s.max(-1, keepdims=True)
            a = np.exp(s)
            a /= a.sum(-1, keepdims=True)
            o = (a @ vv).transpose(1, 0, 2).reshape(T, H * D)
            x = x + o @ self.w[p + 'o']
            h = rmsnorm(x, self.w[p + 'n2'], self.eps)
            x = x + (silu(h @ self.w[p + 'gate']) * (h @ self.w[p + 'up'])) @ self.w[p + 'down']
        if cache is not None:
            cache.length += T
        hf = rmsnorm(x, self.w['norm'], self.eps)
        return self.head(hf), hf

    def new_cache(self):
        return Cache(self.L)


def sample(scores, temp=0.7, top_p=0.8, top_k=20, rng=None):
    """One token: greedy if temp is 0, else from the top_k, within top_p of the probability (Qwen's settings)."""
    s = np.asarray(scores, dtype=np.float64)
    if temp <= 0:
        return int(np.argmax(s))
    rng = rng or np.random.default_rng()
    top = np.argsort(-s)[:top_k]
    p = np.exp((s[top] - s[top[0]]) / temp)
    p /= p.sum()
    keep = np.cumsum(p) - p < top_p
    top, p = top[keep], p[keep] / p[keep].sum()
    return int(rng.choice(top, p=p))
