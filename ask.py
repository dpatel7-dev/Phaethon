r"""Talk to Phaethon.

    python3 ask.py                                   # a conversation (type /help in it for the commands)
    python3 ask.py "What's 18% of \$84.50, split 3 ways?"
    python3 ask.py --think "..."                     # think it through first: slower, better on hard questions
    python3 ask.py --best-of 4 "..."                 # 4 answers; the verifier and a vote pick one
    python3 ask.py --lowmem                          # keep the weights as int8 only: a quarter of the memory, slower

In a conversation: /good or /bad marks Phaethon's last answer (specialize.py learns from your marks), /think
turns thinking on or off, /new starts again, /quit (or Ctrl+C) stops.

Files: runs/phaethon/phaethon.hyp.npz and runs/phaethon/tokenizer.json (from hyperion-model-training), and
runs/phaethon/verifier.npz (from there too, then from specialize.py). Phaethon's tools can read CSV files in
the folder you start it in.
"""
import argparse
import json
import os
import sys
import time

import hyperion_engine
from phaethon.agent import SYSTEM, Session, answer, best_of
from phaethon.chat import Tokenizer, render
from phaethon.qwen import Qwen
from phaethon.tools import Tools
from phaethon.verify import Verifier

DIM, END = '\033[2m', '\033[0m'


class Printer:
    """Prints what Phaethon writes as it writes it: thinking dimmed, tool calls hidden (they're shown with their
    answers instead), and nothing printed that might turn out to be the start of a tag."""

    TAGS = ('<think>', '</think>', '<tool_call>', '</tool_call>')

    def __init__(self, colour=True):
        self.text, self.shown, self.colour = '', '', colour

    def visible(self, text, final=False):
        out, i, mode = [], 0, 'say'
        while i < len(text):
            tag = next((t for t in self.TAGS if text.startswith(t, i)), None)
            if tag:
                mode = {'<think>': 'think', '</think>': 'say', '<tool_call>': 'call', '</tool_call>': 'say'}[tag]
                if self.colour and tag in ('<think>', '</think>'):
                    out.append(DIM if tag == '<think>' else END)
                i += len(tag)
                continue
            if not final and text[i] == '<' and any(t.startswith(text[i:]) for t in self.TAGS):
                break                                          # might be a tag still being written
            if mode != 'call':
                out.append(text[i])
            i += 1
        return ''.join(out)

    def __call__(self, chunk):
        self.text += chunk
        v = self.visible(self.text)
        if v.startswith(self.shown):
            sys.stdout.write(v[len(self.shown):])
            sys.stdout.flush()
            self.shown = v


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('question', nargs='*')
    ap.add_argument('--model', default='runs/phaethon/phaethon.hyp.npz')
    ap.add_argument('--tokenizer', default='runs/phaethon/tokenizer.json')
    ap.add_argument('--verifier', default='runs/phaethon/verifier.npz')
    ap.add_argument('--think', action='store_true')
    ap.add_argument('--best-of', type=int, default=1)
    ap.add_argument('--most', type=int, default=1024, help='most tokens in one turn')
    ap.add_argument('--lowmem', action='store_true')
    ap.add_argument('--feedback', default='runs/phaethon/feedback.jsonl')
    args = ap.parse_args(argv)
    for f in (args.model, args.tokenizer):
        if not os.path.exists(f):
            raise SystemExit('There\'s no %s yet. Train Phaethon with hyperion-model-training on RunPod, and put '
                             'phaethon.hyp.npz and tokenizer.json in runs/phaethon/ (the README goes step by step).' % f)
    print('loading Phaethon...', end=' ', flush=True)
    t0 = time.time()
    model = Qwen.load(args.model, lowmem=args.lowmem)
    tok = Tokenizer(args.tokenizer)
    eng = hyperion_engine.from_args(args)
    verifier = Verifier.load(args.verifier)[0] if os.path.exists(args.verifier) else None
    tools = Tools(os.getcwd())
    print('%.1f billion weights, in %.0f s. Tools: %s' % (model.count() / 1e9, time.time() - t0,
                                                         ', '.join(t['function']['name'] for t in tools.specs())))
    session = Session(model)
    think = args.think
    messages = [{'role': 'system', 'content': SYSTEM}]

    def show_tool(call, result):
        print('\n  %s[%s: %s -> %s]%s' % (DIM, call['name'], json.dumps(call['arguments'], ensure_ascii=False)[:120],
                                        result.replace('\n', '; ')[:200], END))

    def turn(q):
        messages.append({'role': 'user', 'content': q})
        if args.best_of > 1:
            text, msgs, tries = best_of(session, tok, messages, tools, args.best_of, verifier, eng, think, args.most, on_tool=show_tool)
            messages[:] = msgs
            print(text)
            print('%s(%d answers; %s)%s' % (DIM, len(tries), ', '.join('%.2f' % p for _, p, _ in tries), END))
        else:
            p = Printer(sys.stdout.isatty())
            text, h = answer(session, tok, messages, tools, think, args.most, on_text=p, on_tool=show_tool)
            print()
            if verifier is not None:
                print('%s(the verifier: %.0f%% sure this is right)%s' % (DIM, 100 * float(verifier.score(eng, h[None])[0]), END))

    if args.question:
        for q in args.question:
            turn(q)
        return
    print('Ask anything. /good /bad /think /new /quit')
    while True:
        try:
            q = input('\n> ').strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ('/quit', '/exit'):
            break
        if q == '/new':
            messages[:] = messages[:1]
            print('(starting again)')
            continue
        if q == '/think':
            think = not think
            print('(thinking %s)' % ('on' if think else 'off'))
            continue
        if q in ('/good', '/bad'):
            if len(messages) < 3:
                print('(nothing to mark yet)')
                continue
            os.makedirs(os.path.dirname(args.feedback) or '.', exist_ok=True)
            with open(args.feedback, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'messages': messages, 'good': q == '/good', 'think': think}, ensure_ascii=False) + '\n')
            print('(marked %s: %s)' % (q[1:], args.feedback))
            continue
        if q == '/help':
            print(__doc__)
            continue
        turn(q)


if __name__ == '__main__':
    main()
