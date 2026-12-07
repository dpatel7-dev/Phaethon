"""Phaethon's verifier: a small head that reads Phaethon's last hidden state when it finishes an answer and
says how likely the answer is to be right (and good).

    hidden (2,048 for the 1.7B base) -> 64 (ReLU) -> 1 -> sigmoid          131,201 weights

It's trained first on RunPod (hyperion-model-training: many answers to questions with known answers, marked
right or wrong), then specialised on Hyperion from your own /good and /bad ratings (specialize.py). It's small
on purpose: everything Phaethon worked out is in the hidden state already, so the head only has to learn
what "right" looks like there, which is quick to learn on the Arty. Every multiply goes through the engine,
backwards too.
"""
import json

import numpy as np


class Verifier:
    def __init__(self, hidden, mid=64, seed=0):
        r = np.random.default_rng(seed)
        self.p = {'A': (r.normal(0, np.sqrt(2.0 / hidden), (hidden, mid))).astype(np.float32),
                  'a': np.zeros(mid, np.float32),
                  'B': (r.normal(0, 0.01, (mid, 1))).astype(np.float32),
                  'b': np.zeros(1, np.float32)}

    def logits(self, eng, H, keep=False):
        pre = eng.mm(np.asarray(H, np.float32), self.p['A']) + self.p['a']
        mid = np.maximum(pre, 0)
        z = (eng.mm(mid, self.p['B']) + self.p['b'])[:, 0]
        return (z, pre, mid) if keep else z

    def score(self, eng, H):
        """How likely each answer is to be good (0-1)."""
        return 1.0 / (1.0 + np.exp(-self.logits(eng, H)))

    def train(self, eng, H, y, steps=300, lr=1e-3, batch=64, wd=0.01, seed=0, log=None):
        """Learn from hidden states H and marks y (1 good, 0 bad): cross-entropy, AdamW, every multiply on eng."""
        H, y = np.asarray(H, np.float32), np.asarray(y, np.float32)
        r = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v2 = {k: np.zeros_like(v) for k, v in self.p.items()}
        pos = max(1.0, float(y.sum()))
        weight = np.where(y > 0.5, len(y) / (2 * pos), len(y) / (2 * max(1.0, len(y) - pos)))   # good and bad count equally
        losses = []
        for t in range(1, steps + 1):
            i = r.integers(0, len(H), min(batch, len(H)))
            z, pre, mid = self.logits(eng, H[i], keep=True)
            p = 1 / (1 + np.exp(-z))
            w = weight[i]
            losses.append(float(np.mean(w * -(y[i] * np.log(p + 1e-9) + (1 - y[i]) * np.log(1 - p + 1e-9)))))
            dz = (w * (p - y[i]) / len(i))[:, None].astype(np.float32)
            g = {'B': eng.mm(mid.T, dz, grad=True), 'b': dz.sum(0)}
            dmid = eng.mm(dz, self.p['B'].T, grad=True) * (pre > 0)
            g['A'] = eng.mm(H[i].T, dmid, grad=True)
            g['a'] = dmid.sum(0)
            for k in self.p:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v2[k] = 0.999 * v2[k] + 0.001 * g[k] * g[k]
                step = (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
                self.p[k] = (self.p[k] * (1 - lr * wd * (k in 'AB')) - lr * step).astype(np.float32)
            if log and t % 50 == 0:
                log('step %d  loss %.3f' % (t, float(np.mean(losses[-50:]))))
        return losses

    def save(self, path, extra=None):
        np.savez(path, __extra__=json.dumps(extra or {}), **self.p)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        v = cls(z['A'].shape[0], z['A'].shape[1])
        v.p = {k: z[k].astype(np.float32) for k in ('A', 'a', 'B', 'b')}
        return v, json.loads(str(z['__extra__'])) if '__extra__' in z.files else {}


def features(session, tok, prompt, said):
    """The hidden state Phaethon ends an answer with, exactly as when it wrote it: prompt is everything before its
    last turn (render(..., prompt=True)), said is that turn (chat.turn), without the <|im_end|>."""
    _, h = session.feed(tok.encode(prompt) + tok.encode(said))
    return h


def last_turn(messages, tools=None, think=False):
    """(prompt, said) for the last of Phaethon's turns in a conversation: what features() takes."""
    from .chat import training_pairs
    prompt, said = training_pairs(messages, tools, think)[-1]
    return prompt, said[:-len('<|im_end|>')]
