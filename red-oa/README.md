# ReD-OA — Rejected Design patent pairs in Office Action

Every query–reference pair is grounded in a real USPTO Non-Final Office Action:
an examiner rejected the query design and cited the reference, so relevance is
an examination outcome, not an annotator's similarity judgment.

- **§102** (anticipation) — the reference is "substantially the same" as the
  claimed design. 100 queries, 121 targets.
- **§103** (obviousness) — a **Primary** reference supplies the overall visual
  impression, **Secondary** references supply individual features.
  229 queries, 338 targets.

Each statute is scored against its own candidate pool: the cited references
plus **8,133 DeepPatent2 distractors** — 20 per (Locarno top-level class,
grant year) cell under a fixed seed, 8,133 rather than 412 × 20 = 8,240
because eight cells hold fewer than 20 designs. With each statute's references
added this gives the score-matrix widths the evaluation reports:
8,133 + 163 = **8,296** for §102 and 8,133 + 459 = **8,592** for §103. The pool
holds every collected reference (163 / 459); the 121 / 338 target counts above
are the subset surviving `filtered_query_pari.py`, which keeps a pair only when
both its query and its reference have segmented drawings — the rest remain in
the pool as distractors.

Retrieval is time-aware: any candidate published after the query's Office
Action date is masked out, so no result depends on art the examiner could not
have cited.

## Contents

```
filtered_citation_102_design_pairs.json   relevance judgments, §102
filtered_citation_103_design_pairs.json   relevance judgments, §103 (Primary/Secondary)
query_patent_datetime.json                query Office Action dates ─┐ time-aware
target_patent_datetime.json               candidate dates           ─┘ masking
query_classcode.json  target_natclass.json   national design classes
oa-102-pair/  oa-103-pair/                segmented drawings (downloaded separately)
pools/resampled_seed43/                   additional candidate pool (downloaded separately)
redoa/                                    the construction pipeline
```

The JSONs are committed here. The drawings are 13 GB and are hosted separately:

    https://huggingface.co/datasets/red-oa/red-oa

```bash
huggingface-cli download red-oa/red-oa --repo-type dataset --local-dir . \
    --include "oa-102-pair/*" "oa-103-pair/*" "preload.tar" "SHA256SUMS.txt"
(cd oa-102-pair && tar -xf target_candidate_pool_deeppatent2_20.tar)
(cd oa-103-pair && tar -xf target_candidate_pool_deeppatent2_20.tar)
export DALI_BENCHMARK=$PWD
```

Query and cited-target drawings arrive as loose PNGs; only the two distractor
pools are archived. Every patent directory holds exactly ten crops, which is
what the reported runs encoded — the loader slices `drawings[:10]` after an
unsorted `os.listdir`, so a directory with more than ten would hand the
selection to your filesystem. Leave them as they are.

The JSONs alone define the evaluation — queries, relevance judgments and the
time-aware mask are all read from them. The drawings are needed for the image
branch, and so for any DALI number.

## Construction pipeline

```bash
pip install -r requirements.txt
```

Stages run in order, each consuming the previous one's output. Paths resolve
from environment variables with in-checkout defaults (`redoa/paths.py`:
`REDOA_HOME`, `REDOA_WORK`, `REDOA_OA_TEXT`, `REDOA_OUT`, `REDOA_ENV_FILE`).
USPTO and LLM API keys are read from the environment; none is stored here.

| Stage | What it does |
| --- | --- |
| `01_collect_oa/` | query the USPTO Office Action API, keep CTNFs carrying a §102/§103 design rejection, download the PDFs |
| `02_extract_citations/` | an LLM parses each Office Action into (query, reference, statute, role), with a second verification pass |
| `03_build_drawings/` | fetch drawing PDFs, split and crop per-figure images, OCR/LLM-match figure captions, build the patent-date map |
| `04_candidate_pool/` | sample the DeepPatent2 distractors, collect class codes and dates, and emit the final query–target pairs (`filtered_query_pari.py`) |

Stage 4 writes the JSONs listed above.

Reconstructing ReD-OA end to end needs network access to USPTO services and an
LLM API key, and the USPTO endpoints change over time. The scripts are
published so the construction decisions — which rejections count, how roles are
assigned, how time filtering is applied — are auditable, not because the
pipeline is expected to re-run unattended.
