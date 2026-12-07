"""Teach Phaethon's verifier what you count as a good answer, on Hyperion.

    python3 specialize.py                            # from your /good and /bad marks, on this computer
    python3 specialize.py --backend board            # every multiply of the learning on the Arty

First Phaethon reads each conversation you marked once, with Hyperion's exact maths on this computer, and keeps
the hidden state it ended its answer with. Then the verifier (a small head: about 131 thousand weights) learns
from your marks, with every multiply, forwards and backwards, on --backend. Phaethon itself doesn't change,
and nothing leaves your computer. It needs at least 10 good and 10 bad marks.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np

import hyperion_engine
from phaethon.agent import Session
from phaethon.chat import Tokenizer, render
from phaethon.qwen import Qwen
from phaethon.tools import Tools
from phaethon.verify import Verifier, features


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--model', default='runs/phaethon/phaethon.hyp.npz')
    ap.add_argument('--tokenizer', default='runs/phaethon/tokenizer.json')
    ap.add_argument('--verifier', default='runs/phaethon/verifier.npz')
    ap.add_argument('--feedback', default='runs/phaethon/feedback.jsonl')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--lowmem', action='store_true')
    args = ap.parse_args(argv)
    if not os.path.exists(args.feedback):
        raise SystemExit('There are no marks yet: talk to Phaethon (python3 ask.py) and type /good or /bad after its answers.')
    rows = [json.loads(line) for line in open(args.feedback, encoding='utf-8') if line.strip()]
    good = sum(r['good'] for r in rows)
    if good < 10 or len(rows) - good < 10:
        raise SystemExit('%d good and %d bad marks so far: it needs at least 10 of each.' % (good, len(rows) - good))
    model = Qwen.load(args.model, lowmem=args.lowmem)
    tok = Tokenizer(args.tokenizer)
    specs = Tools(os.getcwd()).specs()
    print('Reading %d marked answers (Hyperion\'s exact maths, on this computer)...' % len(rows))
    t0 = time.time()
    H = []
    for r in rows:
        H.append(features(Session(model), tok, render(r['messages'], specs, r.get('think', False), prompt=False)))
    H, y = np.array(H, np.float32), np.array([float(r['good']) for r in rows], np.float32)
    print('  done in %.0f s' % (time.time() - t0))
    if os.path.exists(args.verifier):
        v, extra = Verifier.load(args.verifier)
        base = args.verifier.replace('.npz', '-base.npz')
        if not os.path.exists(base):
            shutil.copy(args.verifier, base)                  # the one from RunPod, kept
    else:
        v, extra = Verifier(H.shape[1]), {}
    eng = hyperion_engine.from_args(args)
    before = float(((v.score(hyperion_engine.Engine('float'), H) > 0.5) == (y > 0.5)).mean())
    print('The verifier agrees with %.0f%% of your marks. Learning on %s...' % (100 * before, args.backend))
    v.train(eng, H, y, steps=args.steps, lr=args.lr, log=print)
    after = float(((v.score(hyperion_engine.Engine('float'), H) > 0.5) == (y > 0.5)).mean())
    print('Now it agrees with %.0f%% of them.' % (100 * after))
    extra.update({'marks': len(rows), 'backend': args.backend, 'agrees': after})
    v.save(args.verifier, extra)
    print('saved %s' % args.verifier)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
