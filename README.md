# Phaethon

Phaethon is the biggest of Hyperion's models: a **language model you can talk to**, that thinks things
through, uses Hyperion's other models as tools, and checks its own answers. It's built on Qwen3-1.7B
(an open model, Apache 2.0), taught on RunPod to use its tools, and then taught by you, on Hyperion, what you
count as a good answer.

```
> In examples/sales.csv, which region made the most in March, and by how much over the next one?
  [look: {"table": "examples/sales.csv"} -> columns: date, region, product, units, amount; rows: 400; ...]
  [calc: {"program": "sum(amount | month=2026-03) by region", "table": "examples/sales.csv"}
         -> east: 2132; north: 2259.5; south: 2225; west: 5004]
  [calc: {"program": "5004 - 2259.5"} -> 2744.5]
The west made the most in March, $5,004, which is $2,744.50 more than the north ($2,259.50).
```
(What a good answer looks like: the tool calls and what came back are real; Phaethon writes the sentence.)

## How Phaethon is different

- **It doesn't do sums in its head.** For any number it calls Kepler's exact calculator (`calc`), and for a
  table it looks at the columns first (`look`). Language models slip on digits; this one hands digits to a
  calculator that can't.
- **It uses the other models as tools**: Orion plans deliveries (`plan_deliveries`, if Orion is next to this
  folder) and Hermes decides what a home's heating should do (`home_decision`, if Hermes is next to it and
  trained). Every tool call is shown to you, with what came back.
- **New with Nyx, the same for one person or a whole company:** Orion plans a crew's day of jobs and re-plans
  the rest when it changes (`plan_jobs`); Hermes plans a car's charging overnight, or a fleet's
  (`charge_plan`), and an office building's heating and cooling (`building_plan`); Kepler trades several
  markets from one account (`portfolio`). Each one is offered when its model's code is next to this folder.
- **It checks itself.** A small verifier reads Phaethon's last hidden state and says how likely an answer is to
  be right. With `--best-of 4` it writes 4 answers; answers that agree add their scores together, and the best
  group wins (self-consistency). That's how a small model gets more of the hard questions right.
- **It learns what *you* count as good, on Hyperion.** Type `/good` or `/bad` after an answer; `specialize.py`
  teaches the verifier your marks with every multiply on the Arty. Phaethon itself doesn't change, and nothing
  leaves your computer.
- **Every weight is int8, with Hyperion's maths**: what comes in is rounded to int8 per row, the int8 sums are
  exact, then scaled back, exactly like the chip. It runs on your computer's processor; no GPU needed.

Honestly: it's a 1.7-billion-weight model. It's quick and careful for its size, and much better at numbers and
plans than its size suggests, but it isn't a giant cloud model. If you have 16 GB of memory and patience, train
it on Qwen3-4B instead (step 2).

## Step by step

You need Python 3.9 or newer, numpy and tokenizers, and about 9 GB of free memory (about 3 GB with `--lowmem`).

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Phaethon
   cd Phaethon
   python3 -m pip install numpy tokenizers
   python3 -m unittest discover -s tests -v
   ```
   (On Windows, type `py` instead of `python3`.) Every test should say `ok`.
2. **Train it on RunPod** with `hyperion-model-training` (its README goes step by step: one A100 GPU, about
   4-5 hours, about $6-10). It gives you three files: `phaethon.hyp.npz` (Phaethon, in int8, about 2 GB),
   `tokenizer.json` and `verifier.npz`. For the bigger one, it takes `--base Qwen/Qwen3-4B`.
3. **Put them in place**: make a folder `runs/phaethon` here and put the three files in it.
4. **Talk to it:**
   ```
   python3 ask.py
   ```
   It takes a minute to load. Then ask anything. `/think` makes it think first (slower, better on hard
   questions), `/new` starts again, `/quit` stops. Or one question at a time:
   ```
   python3 ask.py "Dinner was \$84.50 plus an 18% tip, split 3 ways. How much each?"
   python3 ask.py --best-of 4 "In examples/sales.csv, what was the average amount per order in the west?"
   ```
5. **Mark its answers.** After an answer, type `/good` or `/bad`. They're saved in
   `runs/phaethon/feedback.jsonl`.
6. **Teach it your marks, on Hyperion** (once you have at least 10 of each):
   ```
   python3 specialize.py --backend board
   ```
   (Put `hyperion-hardware` next to this folder first. Leave out `--backend board` to do it on this computer
   with the same maths.)
7. **Give it the other models' tools**: put `Orion` and `Hermes` next to this folder (`git clone` them in the
   same parent folder). Hermes's tool needs a trained home pilot (`runs/hermes/home.npz` in Hermes).

## Where the multiplies happen

Phaethon's own multiplies are Hyperion's maths on your computer (`numpy`): 1.7 billion multiply-adds a token is
far too many for the Arty's USB link. The verifier's learning is small enough for the Arty (`--backend board`
in `specialize.py`).

## The files

- `phaethon/qwen.py`: Qwen3 in numpy (grouped-query attention, RoPE, a norm on q and k, SwiGLU, a key/value
  cache), every weight int8 with Hyperion's maths
- `phaethon/chat.py`: the tokenizer, and writing conversations out the Qwen3 way (tools, thinking)
- `phaethon/agent.py`: answering, with tool calls; best-of-n and the vote
- `phaethon/tools.py`: look, calc, plan_deliveries, home_decision, and Nyx's plan_jobs, charge_plan, building_plan, portfolio
- `phaethon/verify.py`: the verifier
- `phaethon/calc.py`: Kepler's calculator (the same file as in Kepler)
- `ask.py`, `specialize.py`
- `SPEC.md`: the exact sizes, numbers and costs
- `hyperion_engine.py`: where the multiplies go (the same file is in Kepler, Hermes and Orion)
