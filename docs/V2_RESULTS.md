# V2 — B3 vs B4, measured

What per-artist adaptation actually bought, on the eval cases. 10–11 October 2026.
Gate from `DESIGN_SPACE.md` §3: *a style-gap number exists*. It does. It is negative.

> **Superseded in part, 11 Oct.** The LoRA measured here is v1/v2, which kohya ran for
> 0.55 / 0.25 of an epoch (see Appendix A). LoRA v3
> (alpha 32, epoch 4) fixed it. §3's undertraining suspicion was right; the numbers in §1
> are v1's, not the current system's.

---

## 1. The number

Style is measured as a distance between an image's **ink profile** and the mean profile of
30 of Endo's own held-out panels. Lower is better; 0 is the artist. The scale is arbitrary
and only comparable between our own runs.

| | identity ↑ | style_gap ↓ |
|---|---|---|
| **B3** — ControlNet + IP-Adapter | 0.793 | **1.249** |
| **B4** — B3 + LoRA at scale 1.0 | 0.781 | **1.729** |

**The LoRA loses on both metrics.** It widens the style gap by 39%.

Breakdown against the target:

| | black | midtone | white | edge |
|---|---|---|---|---|
| Endo, 30 held-out panels | 0.107 | 0.120 | **0.672** | 8.75 |
| B3 | 0.043 | 0.422 | **0.069** | 3.92 |
| B4 | 0.009 | 0.682 | **0.146** | 4.69 |

`white_ratio` is the dominant failure and it is **larger than the LoRA question**. Endo's
panels are two-thirds white paper; ours are 7–15%. The LoRA mostly inflates `midtone` —
it turns the image into grey mush — while `black_ratio` collapses to near zero.

Raw rows live in `outputs/<series>/metrics.csv`, one per run, appended by `scripts/evaluate.py`.

## 2. What was ruled out

**Not the training data.** The 270 training panels were measured against the 77 held-out
ones: style_gap 0.146, effectively identical (0.123 / 0.153 / 0.627 / 9.58 vs
0.107 / 0.120 / 0.672 / 8.75). The panels are white and inked. Rebuilding the dataset for
tone reasons would fix nothing. *This reversed an earlier recommendation to bring V4
forward.*

**Not Counterfeit's gender bias.** POC character 1 was a teenage boy, 5/5 pass; case M1
reproduced it with a clean outline.

**Not `lora_scale`.** A sweep at 0.4 / 0.6 / 0.8 / 1.0 showed the grey field identical at
every value. That sweep contained **no zero point**, so it was wrongly read at the time as
"the LoRA is not the cause". B3 *is* the zero point, and it says otherwise. A sweep without
a control is not a control.

## 3. The remaining suspect

The `.safetensors` metadata:

```
ss_max_train_steps       = 1500
ss_num_batches_per_epoch = 1350
ss_network_dim = 32   ss_network_alpha = 16   ss_clip_skip = 2
ss_sd_model_name = gsdf/Counterfeit-V2.5
```

1500 / 1350 = **1.1 epochs**. `ss_num_epochs` said 2, but `max_train_steps` cut it short.
The LoRA saw the data roughly once — enough to disturb the rendering, not enough to impose
a style.

**Decision rule for the retrain** (`max_train_steps` 1500 → 4000, nothing else changed):

| new B4 style_gap | conclusion |
|---|---|
| < 1.25 | the LoRA finally helps — V2 passes with a positive number |
| 1.25 – 1.73 | better but still losing; undertraining was only part of it |
| ≥ 1.73 | undertraining was not the cause → the base model is |

Independently of the outcome: **B3 itself sits at `white_ratio` 0.069 against 0.672.** The
grey field is Counterfeit's, not the LoRA's — exactly the weakness `DESIGN_SPACE` §1.1
attributes to it.

## 4. The dataset rebuild — in flight

Manual inspection found roughly **10 of 270** panels met the ideal (one character, no
lettering, light background). Filtering ten volumes to that standard is not viable.

**The move is not to filter panels but to crop characters out of them.** A panel with three
characters and two speech bubbles yields three single-character crops with no text. Magi
(`ragavsachdeva/magiv2`) gives a box per character.

Two corrections to the requirements that made this work:

- **Full body is not needed for a style LoRA.** Style is line weight, screentone, how a face
  and fabric are drawn. Waist-up teaches all of it. The full body comes from ControlNet.
- **Multi-character crops are a dead end** — they teach composition the pipeline never
  generates.

**First attempt, 11 October:** 1443 crops from 355 pages, rejecting anything under 256 px.
Visual check of 40 found roughly **1 in 3 usable**. The rest carried panel borders and
neighbouring panels, speech text and SFX, two characters, or were extreme close-ups — an
eye, a mouth, a hand. The ink metric does not filter these (85% pass), so it is no help here.

Root cause: crops were padded to 512 square around Magi's box, pulling in surroundings, and
the JSON was not saved so nothing could be recut.

**Second attempt:** six crop rules (now `src/manga/dataset/crops.py`) —

| | Rule | Fixes |
|---|---|---|
| 1 | 5% margin, no square padding | panel borders, neighbouring panels |
| 2 | whiten Magi's text boxes inside the crop | bubbles and SFX |
| 3 | drop a box another character covers by >15% | two-character crops |
| 4 | box short side ≥ 256 px | blur |
| 5 | aspect ratio within 0.5–2.0 | eye-slits, narrow strips |
| 6 | resize short side to 512, centre crop | uniform size |

It saves `magi.json` so thresholds can be retuned without re-running Magi. Expect 400–700
clean crops. Below 300, add the third volume.

> Shipped (now `src/manga/dataset/crops.py`) with rules 2 and 6 corrected: never fill a text
> box with white (it punched holes through ~258 faces — erase only ink blobs fully inside
> the box), and no square pad or centre crop (it cut heads and feet; kohya buckets handle
> aspect). Result: 647 crops. Panel-filtering numbers for dataset v1: Appendix B.

## 5. Tooling added

| File | What |
|---|---|
| `src/manga/evaluate.py` | `ink_target()` computes the target profile from the held-out panels; `style_gap()` is the distance; `white_ratio` added; `pose_distance()` implemented with OpenPose (the `NotImplementedError` stub is gone); everything resized to 512² so panels and outputs are comparable |
| `scripts/evaluate.py` | generates images **individually** (the grid from `run_poses.py` is not measurable), scores them, appends one row to `outputs/<series>/metrics.csv`. `--compare` prints the history |
| `src/manga/dataset/crops.py` | the six crop rules above |
| `src/manga/pipeline.py` | `load_lora()` no longer calls `fuse_lora` — see §6; `set_lora_scale()` added |
| `scripts/sweep.py` | `lora_scale` added as a sweepable parameter, with `--lora` |
| `scripts/run_poses.py` | reads `cfg.characters[...]`; `--no-pose-text` ablation flag; `_nopose` output suffix |

**FID is deliberately not reported.** It needs ~50 images per side; 9 cases at n=2 gives 18.
`scripts/evaluate.py` skips it and writes the reason into the row's `note` column. For a real
FID, run with `--n 6`.

## 6. One bug worth remembering

B4 was identical to B3 for a whole morning. Cause: `models.pipe.fuse_lora(lora_scale=scale)`
called **without** `components`. In the installed diffusers version the default is an empty
list, so it fused nothing and raised nothing.

The fix was to stop fusing. `load_lora_weights` + `set_adapters` leaves the adapter live, the
scale is read inside the layer's forward pass, and that survives being called through
`cn_pipe` — a different pipeline object sharing the same UNet. It also makes a `lora_scale`
sweep cheap, since no reload is needed per value. A hard assertion on injected module count
now fails loudly instead of silently.

---

## 7. LoRA v3 measured — 22 October (Kaggle, n=6, 9 cases, 54 images per side)

| | identity ↑ | style_gap ↓ | midtone | white | FID ↓ |
|---|---|---|---|---|---|
| B3 | 0.774 | 1.356 | 0.477 | 0.001 | 283.0 |
| **B4 — LoRA v3 (epoch 4), scale 1.0** | **0.785** | **1.149** | **0.367** | **0.212** | **265.6** |
| Endo, held-out | — | 0 | 0.120 | 0.672 | — |

**V2 passes.** style_gap 1.149 < 1.25, so §3's decision rule says the LoRA helps. B4 beats B3
on every metric. v1 → v3 took B4 from 1.73 (worse than B3) to 1.15 (better), which confirms
undertraining was the cause. A repeated B4 run gave identical numbers (fixed seed).

Remaining gap: white_ratio 0.21 against 0.67. FID is meaningful only as B3 vs B4, not in
absolute terms, at 54 images per side.

**But visually the result is still bad.** The metrics measure *relative* progress over B3, not
quality: B4 is less wrong than B3, not right. The outputs still read as grey, soft renders
rather than Endo's flat ink on white paper (white 0.21 vs 0.67 says the same thing in numbers).
The headline is "the LoRA moves the system in the right direction", **not** "the style is
solved". Report both the table and the image grids side by side, so the claim is not overstated.

---

## Appendix A — why LoRA v1/v2 did nothing, and what v3 fixed

**kohya counts steps in images × folder repeats, not images.** One epoch = sum of
(images × the `N_` prefix) over all concept folders.

| Run | Folders | Images / epoch | 1500 steps = |
|---|---|---|---|
| v1 | `10_` × 270 | 2700 | 0.55 epoch |
| v2 | `10_` × 270 + `5_` × 647 | 5935 | 0.25 epoch |
| **v3** | `2_` × 270 + `1_` × 647 | **1187** | 10 epochs saved |

**Failed (v1, v2):** each image seen less than once. B4 grids were near pixel-identical to B3,
and a `lora_scale` sweep 0.4 → 1.0 changed nothing.

**Solved (v3):** alpha 32 (was 16), max_train_steps 6000, repeats 2/1 on
`data/datasets/spyxfamily_v2`; everything else unchanged (`configs/spyxfamily.yaml`).
`scripts/compare_loras.py` (same poses, same seed, one column per checkpoint): epoch 2 → 10
style strengthens (white background, flat black fills, cleaner ink); from epoch 6 pose details
fade. **Epoch 4 kept** → `models/loras/spyxfamily/spyxfamily_style_v3.safetensors`.

## Appendix B — dataset v1 panel filtering, measured

355 pages → 2864 panel candidates → **363 kept** → 347 after lettering removal
→ 270 train + 77 holdout.

| Rejected by | Count |
|---|---|
| smaller than 448 native | 1554 |
| too much lettering (>0.30) | 434 |
| oversized type: logos and drawn SFX (>0.02) | 247 |
| sliver aspect | 124 |
| blank or solid black | 23 |
| lettering sat on artwork, unerasable | 16 |

Threshold sensitivity, if more panels are needed:

| min_side | text≤0.25 | text≤0.30 | text≤0.35 |
|---|---|---|---|
| 512 | 246 | 323 | 382 |
| **448** | 284 | **367** | 433 |
| 416 | 299 | 388 | 464 |
| 384 | 323 | 414 | 495 |

WD14 audit of the 270 training panels: 45% still tagged `english text` — the residual
lettering that motivated the Magi crops (§4).

---

## 8. Artist #2 — Bungo Stray Dogs, 29 October (local, n=6, 9 cases, 54 images per side)

Same recipe as Spy × Family v3 (rank 32, alpha 32, lr 1e-4). Dataset from `prepare_series.py`:
1084 panels ×2 + 2529 crops ×1 = 4697 images per epoch. 12000 steps, checkpoint every 1200.

| | identity ↑ | style_gap ↓ | midtone | white | FID ↓ |
|---|---|---|---|---|---|
| B3 | **0.683** | 1.075 | 0.488 | 0.045 | 336.3 |
| B4 step 3600 | 0.660 | 1.047 | 0.497 | 0.085 | **316.1** |
| **B4 step 4800 = `bungo_style_v1`** | 0.657 | **0.914** | **0.396** | **0.282** | 323.3 |

**The method transfers:** −15% style_gap with no retuning, the same gain as Spy × Family
(1.356 → 1.149).

**Checkpoint choice.** The 10-column grid (`outputs/bungo/compare_all_steps.png`) showed the LoRA stops
changing after ~4800 steps: 12000 was ~2.5x too many, next artist ~5000. The grid (one seed) suggested
3600; the metrics (54 images) chose 4800. Rule: the grid narrows to 2–3 candidates, the metrics pick.

**Unchanged:** grey background on standing poses at every step — base model and prompt, not the LoRA.

## 9. Dataset pipeline notes (26–27 Oct)

- **Bubble erase** (`crops.erase_bubbles`, `configs/dataset.yaml`: `erase_bubbles`, `bubble_grow`,
  `bubble_ring`): the white region under each Magi text box is whitened with its outline, only if it
  stays within 1x the text box on each side; otherwise it is the panel background and is left alone.
  60 of 125 smoke-test crops lost their bubbles. Bubbles open onto the panel border survive.
- **Regression check:** on Spy × Family's Magi boxes the new pipeline reproduces all 647 crops of
  dataset v2, 40/40 sampled pixel-identical.
- **Magi runs in `.venv-magi`** (`requirements-magi.txt`): its remote code breaks on transformers 5,
  and pinning transformers 4.x in the main env breaks diffusers.
- **FID on Windows:** clean-fid needs `num_workers=0` (worker processes cannot be pickled).
- Images removed by the tag filter go to `<dataset>_dropped/`, outside `train_data_dir`.

---

## 10. Final measurements — 7 December (local RTX 5060, n=6, 9 cases, 54 images per side)

One table, both series, every metric. Spy × Family re-run locally reproduces the Kaggle run of
§7 (style_gap 1.152 vs 1.149, FID 263 vs 266). Bungo rows are §8's, re-scored for outline fidelity.

| Series | | identity ↑ | style_gap ↓ | white | FID ↓ | outline_dist (px) ↓ | outline_cov ↑ |
|---|---|---|---|---|---|---|---|
| Spy × Family | B3 | 0.773 | 1.376 | 0.001 | 280.8 | **1.77** | 0.846 |
| | **B4** (`spyxfamily_style_v3`) | **0.783** | **1.152** | **0.209** | **262.9** | 2.38 | 0.847 |
| Bungo | B3 | 0.683 | 1.075 | 0.045 | 336.3 | 1.23 | 0.920 |
| | **B4** (`bungo_style_v1`) | 0.657 | **0.914** | **0.282** | 323.3 | **1.05** | **0.923** |

**What each metric measures**

| Metric | Measures |
|---|---|
| identity | DINOv2 similarity, character reference vs output |
| style_gap, white | distance to the artist's ink profile; share of white paper |
| FID | distribution distance to the artist's held-out panels |
| outline_dist / outline_cov | pose: pixels between input outline and output lines / share of the outline traced within 2 px |

**Outline fidelity replaces OpenPose**, which found no keypoints on bare outlines (empty head
oval). Sanity check on Bungo: 1.2 px against the right outline, 18 px against another pose's.

**Reading.** On both series the LoRA lowers style_gap by ~15% and FID by 4–6%. Pose is held:
the input outline is traced within ~1–2.4 px on 512×768. On Spy × Family the LoRA loosens the
contour slightly (1.77 → 2.38 px, coverage unchanged) — the same pose-detail fade seen past
epoch 6 in Appendix A.
