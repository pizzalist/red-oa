<div align="center">
<h1>Design Patent Prior-Art Retrieval<br>Grounded in Examiner Citations</h1>

**Youjin Jung**<sup>1*</sup> · **Noah Lee**<sup>1*</sup> · **Hyun-seok Min**<sup>2†</sup> · **Sungchul Choi**<sup>1,3†</sup>

<sup>1</sup>Pukyong National University&emsp;&emsp;<sup>2</sup>Tomocube Inc.&emsp;&emsp;<sup>3</sup>Teamreboott, Inc.

*equal contribution&emsp;†corresponding authors

**AAAI 2027**

<a href="https://arxiv.org/abs/2612.18571"><img src="https://img.shields.io/badge/arXiv-2612.18571-b31b1b.svg?logo=arXiv&logoColor=ff6b6b" alt="arXiv"></a>
<a href="https://huggingface.co/datasets/red-oa/red-oa"><img src="https://img.shields.io/badge/Benchmark-ReD--OA-ffcc4d?logo=huggingface&logoColor=ffd21e" alt="Benchmark"></a>
</div>

Given a design patent application, rank prior patents by how likely an
examiner is to cite them as prior art against it.

![teaser](figs/intro_task_overview.png)

This checkout holds both artifacts: the benchmark (`red-oa/`) and the
retriever evaluated on it (`dali/`). The benchmark data is hosted at
<https://huggingface.co/datasets/red-oa/red-oa>.

## ReD-OA — the benchmark

Every query–reference pair comes from a real USPTO Non-Final Office Action: an
examiner rejected the query design and cited the reference, so relevance is an
examination outcome rather than an annotator's similarity judgment.

- **§102** (anticipation) — 100 queries, 121 targets
- **§103** (obviousness) — 229 queries, 338 targets, split into Primary
  (overall visual impression) and Secondary (individual features)

Both splits are scored against a pool of DeepPatent2 distractors plus the
collected references, with candidates published after the query's Office
Action date masked out.

Relevance judgments, dates and class codes are committed in `red-oa/`
as plain JSON — read them directly, no download needed. `red-oa/README.md`
documents the four-stage construction pipeline.

The drawings are the one piece too large to commit (13 GB). They live here:

    https://huggingface.co/datasets/red-oa/red-oa

```bash
huggingface-cli download red-oa/red-oa --repo-type dataset --local-dir red-oa \
    --include "oa-102-pair/*" "oa-103-pair/*" "preload.tar" "SHA256SUMS.txt"
(cd red-oa/oa-102-pair && tar -xf target_candidate_pool_deeppatent2_20.tar)
(cd red-oa/oa-103-pair && tar -xf target_candidate_pool_deeppatent2_20.tar)
mv red-oa/preload.tar . && tar -xf preload.tar     # see DALI, below
```

Only the distractor pools are archived; every query and
cited-target drawing comes down as a plain PNG, so you can look at the data
before running anything.
Each patent directory holds exactly the ten crops the reported runs encoded —
the model takes `drawings[:10]`, and pinning the directories to ten keeps that
slice from depending on your filesystem's readdir order. Do not add to them.

They are derived from public USPTO bulk data and DeepPatent2 and are
regenerable with `red-oa/redoa/`; the archives just save you the collection run.

## DALI — the retriever

```
DALI(q, c) = z_q( MaxSim(text tokens) ) + z_q( MaxSim(image patches) )
MaxSim(X(q), X(c)) = (1/|X(q)|) * sum_i max_j cos(x_i, x_j)
```

Training-free: two late-interaction channels, equal weight, no learned fusion.
The text side compares CLIP token embeddings of LLM-extracted design
attributes; the image side compares CLIP patch embeddings of the drawings.

The attributes are an input to DALI, not part of the benchmark: one LLM pass
over each design's drawings, one directory per extractor. They ship as
`preload.tar` (140 MB) from the same place — unpack it as `preload/` at the
root of this checkout, or point `DALI_PRELOAD` elsewhere. `dali/extraction/`
regenerates them from scratch if you would rather not trust the pickles.

Verify the archives with `sha256sum -c SHA256SUMS.txt` from `red-oa/`.

## Setup

```bash
pip install -r requirements.txt          # Python 3.11, torch 2.4.1+cu121, open_clip 3.3.0
export DALI_BENCHMARK=$PWD/red-oa
export DALI_CACHE=/scratch/dali-caches   # needs ~150 GB
```

Everything beyond the two archives — CLIP encodings, MaxSim matrices — is
computed by the scripts below and cached on disk; a script that finds its cache
reuses it, so every step is resumable and re-running is cheap.

All results in the paper come from a single RTX 3090 (24 GB). `--device`
defaults to `auto` and picks CUDA when available.

Other paths (`DALI_HOME`, `DALI_PRELOAD`, `DALI_FP32_CACHE`, `DALI_RESULTS`,
`DALI_ENV_FILE`) default inside this checkout — see `dali/paths.py`.

## Run, in order

Steps 1–2 encode the drawings once; everything after reads their caches.
Times are per backbone on one 3090.

```bash
# 1. drawing embeddings                                        ~1 h
python dali/extract_drawing_embeddings.py

# 2. drawing patch tokens  (~100 GB under $DALI_CACHE)         ~6 h
python dali/extract_patch_tokens.py

# 3. image branch: Image-Patch MaxSim scores                   ~1 h
python dali/experiments/run_image_patch_maxsim.py

# 4. Table 2 — Text-Token MaxSim, Image-Patch MaxSim, DALI     ~2 h
python dali/run_dali.py --llms claude_sonnet_4_6

# 5. Table 2 — the remaining rows
python dali/experiments/run_image_baselines.py                 # ~2 min
python dali/experiments/run_text_baselines.py                  # ~20 min
python dali/experiments/run_attr_level_maxsim.py               # ~20 min

# 6. Table 3 — decomposed attributes vs one holistic description  ~30 min
python dali/experiments/run_text_form_ablation.py

# 7. Table 4 — the same pipeline with each extractor swapped in   ~2 h each
python dali/run_dali.py

# 8. Appendix — DALI vs Image-Patch MaxSim, paired tests       ~1 min
python dali/experiments/run_significance.py
```

### Additional candidate pool

The dataset also holds a second candidate pool: 7,966 DeepPatent2 patents drawn
with the rule of the main pool under a new seed, disjoint from the main pools
and from every cited reference. Step 9 scores it and evaluates DALI and
Image-Patch MaxSim on two pools: *Resampled* (the cited references plus the new
patents) and *2×* (the original pool plus the new patents). It needs the caches
of steps 2–4.

```bash
huggingface-cli download red-oa/red-oa --repo-type dataset \
    --include "pools/resampled_seed43/*" --local-dir red-oa
(cd red-oa/pools/resampled_seed43 && tar -xf target_candidate_pool_resampled_seed43.tar)

# 9. Appendix — candidate-pool robustness     ~2 h (ViT-L/14), ~3 h (ViT-g/14)
python dali/experiments/run_additional_pool.py
```

Every script writes its metrics to `$DALI_RESULTS` as JSON (and markdown where
there is a table). All report **mAP@10 / mAP@50**, the paper's two cutoffs.
Add `--force` (`--force-tokens` / `--force-scores` for `run_dali.py`) to
recompute a step that already has a cache.

Row names differ slightly from the paper: `Only-Text` / `Text+Image` are the
paper's `Text` / `Text+Img`, and `Attribute-Level MaxSim` is `Text-Level
MaxSim`. The two Random rows are seeded (42 for §102, 145 for §103, 100
trials) and reproduce digit for digit.

## Layout

```
dali/
  paths.py core.py scoring.py       paths, data loading, time masking, fusion, metrics
  extract_drawing_embeddings.py     step 1
  extract_patch_tokens.py           step 2
  run_dali.py                       steps 4, 7
  experiments/                      steps 3, 5, 6, 8, 9  (+ baselines/)
  extraction/                       regenerating the attributes
red-oa/                             the benchmark — JSONs committed, drawings downloaded
  *.json                            relevance judgments, dates, class codes
  redoa/                            the four-stage construction pipeline
preload/                            the LLM attributes, downloaded
examples/                           one real Claude Sonnet 4.6 extraction
figs/                               the figure shown above
```

## Citation

```bibtex
@inproceedings{jung2027redoa,
  title     = {Design Patent Prior-Art Retrieval Grounded in Examiner Citations},
  author    = {Jung, Youjin and Lee, Noah and Min, Hyun-seok and Choi, Sungchul},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
