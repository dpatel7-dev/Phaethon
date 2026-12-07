"""Phaethon answering: write, call tools when it should, read what they said, and carry on; then, with
best_of > 1, several answers, and the verifier and a vote pick one.

    answer(...)    one answer, with as many tool calls as it needs (up to `rounds`)
    best_of(...)   n answers from the same start; each gets the verifier's score (how likely it's right),
                   answers that agree add their scores together (self-consistency), the best group wins
"""
import re

import numpy as np

from .chat import END_TOKENS, parse, render
from .qwen import sample

SYSTEM = ('You are Phaethon, the largest of the models that run on Hyperion, a home-made AI chip. You are careful '
          'and honest. For any number, use the calc tool rather than working it out yourself. If you are not sure, '
          'say so. Keep answers short unless asked for more.')


class Session:
    """The model, with a cache of what it has already read: a new prompt that starts the same way only costs
    the new part."""

    def __init__(self, model):
        self.model = model
        self.cache = model.new_cache()
        self.ids = []
        self.last = None

    def feed(self, ids):
        """Make the model have read exactly ids. Returns (scores for the next token, the last hidden state)."""
        n = 0
        top = min(len(ids), len(self.ids))
        while n < top and ids[n] == self.ids[n]:
            n += 1
        if n == len(ids) and n == len(self.ids) and self.last is not None:
            return self.last
        n = min(n, len(ids) - 1)                  # always read at least the last token again, for its scores
        self.cache.truncate(n)
        self.ids = list(ids[:n])
        scores, h = self.model.forward(ids[n:], self.cache)
        self.ids = list(ids)
        self.last = (scores[-1], h[-1])
        return self.last

    def fork(self):
        s = Session(self.model)
        s.cache, s.ids, s.last = self.cache.copy(), list(self.ids), self.last
        return s


def generate(session, tok, prompt_ids, most=512, temp=0.7, top_p=0.8, top_k=20, rng=None, on_text=None):
    """Write until the end of the turn. Returns (the text, the hidden state where it decided it was done)."""
    ends = {tok.token(t) for t in END_TOKENS} - {None}
    scores, h = session.feed(prompt_ids)
    out, shown, done_h = [], '', h
    for _ in range(most):
        t = sample(scores, temp, top_p, top_k, rng)
        if t in ends:
            done_h = h
            break
        out.append(t)
        if on_text:
            text = tok.decode(out)
            if not text.endswith('�'):
                on_text(text[len(shown):])
                shown = text
        scores, h = session.feed(session.ids + [t])
        done_h = h
    return tok.decode(out), done_h


def answer(session, tok, messages, tools, think=False, most=512, rounds=6, temp=0.7, rng=None, on_text=None, on_tool=None):
    """Phaethon's turn: messages gets its turn(s) added. Returns (final text, hidden state at the end)."""
    if think and temp == 0.7:
        temp = 0.6                                            # Qwen's settings for thinking
    h = None
    for _ in range(rounds):
        ids = tok.encode(render(messages, tools.specs() if tools else None, think))
        text, h = generate(session, tok, ids, most, temp, 0.95 if think else 0.8, 20, rng, on_text)
        reasoning, said, calls, bad = parse(text)
        messages.append({'role': 'assistant', 'content': said, 'tool_calls': calls, 'reasoning': reasoning})
        if not calls and not bad:
            return said, h
        for c in calls:
            result = tools.run(c['name'], c['arguments']) if tools else 'error: no tools'
            if on_tool:
                on_tool(c, result)
            messages.append({'role': 'tool', 'content': result})
        for raw in bad:
            messages.append({'role': 'tool', 'content': 'error: that tool call wasn\'t valid JSON: %s' % raw[:200]})
    return said, h


NUMBER = re.compile(r'-?\$?\d[\d,]*(?:\.\d+)?%?')


def key(text):
    """What an answer comes down to, to see which answers agree: its last number if it has one, else its
    last line, simplified."""
    nums = NUMBER.findall(text)
    if nums:
        n = nums[-1].replace('$', '').replace(',', '').rstrip('%')
        try:
            return 'n:%s' % float(n)
        except ValueError:
            pass
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    return 't:' + re.sub(r'[^a-z0-9 ]', '', (lines[-1] if lines else '').lower()).strip()


def best_of(session, tok, messages, tools, n=4, verifier=None, eng=None, think=False, most=512, seed=0, on_tool=None):
    """n answers; the verifier's scores, added up over answers that agree, pick one. Returns (the chosen
    answer, its messages, [(answer, score, key)] for all of them)."""
    rng = np.random.default_rng(seed)
    session.feed(tok.encode(render(messages, tools.specs() if tools else None, think)))     # read the question once
    tries = []
    for _ in range(n):
        msgs = [dict(m) for m in messages]
        text, h = answer(session.fork(), tok, msgs, tools, think, most, rng=rng, on_tool=on_tool)
        p = float(verifier.score(eng, h[None])[0]) if verifier is not None else 1.0
        tries.append((text, p, key(text), msgs))
    votes = {}
    for text, p, k, _ in tries:
        votes[k] = votes.get(k, 0.0) + p
    win = max(votes, key=votes.get)
    text, p, k, msgs = max((t for t in tries if t[2] == win), key=lambda t: t[1])
    return text, msgs, [(t, p_, k_) for t, p_, k_, _ in tries]
