**Subject:** Question-first post-prefill visual KV eviction measurement on Qwen2.5-VL-3B (arXiv:2612.18988)

Hi Mahyar, Milad, and Peng,

Thank you for your paper *Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models* (arXiv:2612.18988) and for releasing the code.

In the Discussion, you noted that question-first ordering (`[Q, I, G]`) had not been tested. Out of curiosity, I measured how post-prefill visual KV eviction behaves when switching from Image-First (`[I, Q, G]`) to Question-First (`[Q, I, G]`) on `Qwen/Qwen2.5-VL-3B-Instruct` (`bfloat16`, eager attention, RTX 4090).

As expected from lower-triangular causal masking, question tokens placed before the image cannot attend to image patches (`V -> Q = 0.0000`), so visual information conditioned on the question sits in the image KV states rather than the question KV states. On a small self-generated set of `n = 30` synthetic 4-option geometric visual QA items (balanced A/B/C/D; four categories: `shape_color`, `counting`, `spatial_relation`, `quadrant_color`), I observed:

| Ordering (`Qwen2.5-VL-3B-Instruct`, `n = 30`) | Mid-depth `V -> Q` | Full KV Acc | Static Evict Acc (`75.21%` KV saved) | Decode Entropy Shift (`Delta H`) |
|---|---:|---:|---:|---:|
| Image-First `[I, Q, G]` | `0.0860` | `96.67%` (`29/30`) | `90.00%` (`27/30`) | `-14.93%` (`0.6241 -> 0.5309` nats) |
| Question-First `[Q, I, G]` | `0.0000` | `66.67%` (`20/30`) | `30.00%` (`9/30`) | `+32.60%` (`0.4910 -> 0.6511` nats) |

A few quick details from the breakdown:
- Even with Full KV, Question-First accuracy starts lower (`20/30` vs `29/30`), consistent with general prompt-order sensitivity in decoder-only VLMs.
- Static post-prefill visual eviction drops Question-First accuracy by `-36.67` percentage points to `9/30` (`30.00%`, near `25%` chance): `spatial_relation` and `quadrant_color` drop to `0/7` and `0/7` (`0/14` combined), `counting` drops from `7/8` to `3/8`, while `shape_color` retains `6/8` (likely via the `3–5` post-image assistant chat-template tokens).
- A simple prefill token-order check (skipping visual eviction whenever the prompt places the question before the image span) flagged `30/30` Question-First prompts and `0/30` Image-First prompts, matching Full KV (`20/30`) on Question-First while keeping `75.21%` KV byte savings on Image-First.

**Important caveat:** This is a small pilot measurement (`n = 30` self-generated geometric scenes on a single 3B model, not a standard VQA benchmark like A-OKVQA or MMStar), so the percentages carry wide sampling uncertainty. Still, it seems useful as a practical guard for anyone applying post-prefill visual KV eviction across varied chat templates.

If this is helpful, I would be happy to share the evaluation script and a small additive patch matching `src/runner.py` in `Mahyar-GH79/looking-without-seeing`.

Best regards,
Raidh Shaaz Waleed
