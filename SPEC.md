# Phaethon: the exact specification

## The model

Qwen3-1.7B (Apache 2.0), unchanged in shape:

| | Qwen3-1.7B (the default) | Qwen3-4B (`--base Qwen/Qwen3-4B`) |
|---|---|---|
| Layers | 28 | 36 |
| Width (hidden) | 2,048 | 2,560 |
| MLP (SwiGLU) | 6,144 | 9,728 |
| Query heads / key-value heads | 16 / 8 (grouped-query) | 32 / 8 |
| Head size | 128 | 128 |
| Vocabulary | 151,936 | 151,936 |
| Embedding and output | tied | tied |
| Positions | RoPE, θ = 1,000,000; trained here at up to 2,048 tokens (the model itself takes 40,960) | the same |
| Norms | RMSNorm, ε = 1e-6, and one on each query and key head | the same |
| Weights | about 1.7 billion | about 4 billion |
| As int8 (`phaethon.hyp.npz`) | about 2 GB | about 4.4 GB |
| Memory to run | about 9 GB (about 3 GB with `--lowmem`) | about 21 GB (about 6 GB with `--lowmem`) |

## int8, Hyperion's way

- Every weight matrix: int8, one float32 scale per output column (round to nearest, clamp to ±127).
- The embedding: int8 rows with a scale per row; tied, it's also the output matrix (a scale per token).
- Norm weights stay float32.
- Every multiply by a weight matrix: the input is rounded to int8 per row, the int8 × int8 sums are exact, then
  × the row's scale × the column's scale. The sums are done in float32 blocks of 1,024 (127 × 127 × 1,024 is
  under 2²⁴, so each is exact) and added up in float64: bit for bit what `hyperion_engine` and the chip give.
- Attention's own multiplies (queries against cached keys, the mix of values) and softmax stay float32.

On an ordinary computer (measured on 2 cores): about 0.5 s a token for the 1.7B, and about 12 s to read a
300-token start. More cores and faster memory help in proportion.

## Conversations

Qwen3's own format (`<|im_start|>` / `<|im_end|>`, tools in the system message, `<tool_call>` JSON,
`<tool_response>` in a user turn, `<think>` for thinking; with thinking off, an empty `<think>\n\n</think>`).
Sampling: thinking off: temperature 0.7, top-p 0.8, top-k 20; thinking on: 0.6, 0.95, 20 (Qwen's
recommendations). Up to 6 rounds of tool calls a turn.

## Tools

| Tool | What | Arguments |
|---|---|---|
| `look` | a CSV's columns, row count, first 3 rows | table |
| `calc` | Kepler's calculator (exact Decimal arithmetic; aggregates over a table) | program, table (optional) |
| `plan_deliveries` | Orion's `plan.py deliveries` (if Orion is next to this folder) | stops, vans, van_holds, start, end |
| `home_decision` | Hermes's home pilot through `hermes/live.py` (if Hermes is next to it, trained) | inside, outside, someone_home, minutes_until_home, price, price_soon, hour |

Files: only `.csv`, only in the folder Phaethon was started in (or below it).

## Training (on RunPod, `hyperion-model-training/phaethon/`)

1. **Data** (`make_data.py`), every conversation written with `phaethon.chat.render`:

   | Kind | Conversations |
   |---|---|
   | money questions → `calc` → an answer in words | 4,000 |
   | table questions → `look` → `calc` → an answer | 4,000 |
   | a company's books → `look` → `calc` → an answer | 4,000 |
   | deliveries → `plan_deliveries` → a summary | 1,000 |
   | a home's heating → `home_decision` → an answer | 500 |
   | a calculation that fails → it says so and why | 500 |
   | everyday questions (Dolly-15k prompts, CC BY-SA 3.0), answered by the base model itself, so it keeps what it knew | 6,000 |

2. **LoRA fine-tuning** (`sft.py`): rank 32, α 64, dropout 0.05, on every linear layer (q, k, v, o, gate, up,
   down); learning rate 1e-4, 3% warm-up then cosine; 2 passes over the data; up to 2,048 tokens; 8 a step × 4
   steps accumulated (32); bfloat16; the loss only on Phaethon's own turns.
3. **Merge and export** (`export.py`): the LoRA folded into the weights, then int8 as above, with
   `tokenizer.json`.
4. **The verifier's base** (`verifier.py`): 2,000 new questions with known answers (money, tables, books), 4
   answers each at temperature 0.7 with real tool calls; each marked right if its last number matches the
   answer; the hidden state where each answer ends (with the same int8 maths); 2,000 steps of training.

| GPU | Time | Cost (RunPod; prices change) |
|---|---|---|
| 1 × A100 80 GB | about 4-5 h (1.7B), 8-10 h (4B) | about $6-10 (1.7B) |

## The verifier

hidden → 64 (ReLU) → 1 → sigmoid: 2,048 × 64 + 64 + 64 + 1 = 131,201 weights (163,969 for the 4B).
Cross-entropy with good and bad weighted equally, AdamW (learning rate 1e-3, weight decay 0.01), batch 64.

Specialising on the Arty (`specialize.py --backend board`): your marked conversations are read once on the
computer; then 200 steps, each about 25 million multiply-adds through Hyperion (forwards and backwards):
roughly 1-2 hours over USB.

Best-of-n: n answers from the same start; each answer's key is its last number (or its last line, simplified);
scores of answers with the same key are added; the group with the most wins, and its best-scored answer is
the one you see.

## Files (never committed)

`runs/phaethon/phaethon.hyp.npz`, `tokenizer.json`, `verifier.npz` (`verifier-base.npz`: RunPod's, kept),
`feedback.jsonl` (your marks).
