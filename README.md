# metis-eval

Evaluation harness and per-case results for the paper

> **When Is a Better Instruction Worth a Bigger Model? Evidence from Five Agent Tasks**
> Vikas Goel, ThinkerWave AITech, 2026. arXiv: `https://arxiv.org/abs/XXXX.XXXXX` (link added on publication)

The paper rewrites a cheap worker model's instruction from 40 labelled training cases (method: Metis) and
evaluates the result on held-out cases of five decision tasks, against unchanged, minimal and author-written
instructions, against GEPA, and against larger frontier models.

This repository holds what the paper's Reproducibility paragraph promises:

| What | Where |
|---|---|
| Per-split train and test case ids (40 train / 120 test; 30 / 60 for tau2-bench) | `data/splits/<task>_seed<split>.json` |
| Baseline instructions A, A0 and AW, verbatim | `instructions/<task>/{A,A0,AW}.txt` |
| Per-case answers and scores for every arm | `data/results/<task>_<worker>_seed<split>.json` |
| Per-call spend ledger | `data/spend_ledger.jsonl` |
| Scoring and statistics scripts | `scripts/` |
| The tables and numbers they produce | `outputs/` |

## What is not released

- **The optimiser** (Metis) and its rewriter prompts, traces and memory. The evaluation can be re-scored and the
  baselines re-run; the optimisation itself cannot be reproduced from this release.
- **The full evolved instructions** of the T, TP, TC, G and GT arms. The paper's appendix gives one excerpt per
  task. Their answers and scores are released like every other arm's.
- **Case inputs** (telecom logs, contracts and hypotheses, patient notes, CVE descriptions, customer scenarios).
  Only ids are released; `scripts/join_datasets.py` fetches the public datasets and joins them by id.
- The agents' free-text reasoning, the raw replies, and provider error messages.

## Tasks and data sources

| Task key | Paper name | Source used | Licence |
|---|---|---|---|
| `rca` | TeleLogs (5G root cause, C1..C8) | [`emolero/telelogs`](https://huggingface.co/datasets/emolero/telelogs) @ `5756dc0`, a multiple-choice export of the test set of [`netop/TeleLogs`](https://huggingface.co/datasets/netop/TeleLogs) | netop/TeleLogs: MIT (the export's card says Apache-2.0) |
| `cnli` | ContractNLI | [official v1 release](https://stanfordnlp.github.io/contract-nli/), `train.json` and `test.json` | CC BY 4.0 |
| `medcalc` | MedCalc-Bench v1.2 | [`ncbi/MedCalc-Bench-v1.2`](https://huggingface.co/datasets/ncbi/MedCalc-Bench-v1.2) @ `915b1aa` | CC BY-SA 4.0 |
| `vuln` | CTI-Bench (CTI-RCM: CVE to CWE) | [`AI4Sec/cti-bench`](https://huggingface.co/datasets/AI4Sec/cti-bench) @ `9237e16`, `cti-rcm.tsv` | CC BY-NC-SA 4.0 (non-commercial) |
| `tau2` | tau2-bench (airline + retail) | [`sierra-research/tau2-bench`](https://github.com/sierra-research/tau2-bench) @ `768f3d8` | MIT |

Case id formats are listed at the top of `scripts/join_datasets.py`. The ids, gold labels and answers in
`data/` are derived from these datasets and keep each dataset's licence (CTI-Bench-derived files are
non-commercial, share-alike).

## Workers, arms and file names

`data/results/<task>_<worker>_seed<split>.json` holds every arm run on one task, worker and split
(splits 7, 11 and 23; tau2-bench 7 and 11).

Worker labels: `haiku` Claude Haiku 5.5, `gpt41mini` GPT-4.1-mini, `qwen3` Qwen3-235B, `deepseek` DeepSeek-V3.2,
`kimi` Kimi K2 (thinking). Suffix `-free`: free reply format (the agent may work before a final JSON answer line;
no suffix = the fixed JSON-only format). `-rep2`, `-rep3`: independent optimisation runs 2 and 3 on the same
splits (run 1 has no suffix). `-opt5`, `-optopus`: rewriter cross-check with GPT-5 and Opus 5.5 as the rewriter.

Arms: `A` unchanged generation-0 instruction; `A0` role paragraph only; `AE` author-written instruction (called
**AW** in the paper); `T` Metis; `TP` Metis with a token penalty; `TC` Metis with a consistency fitness; `G` GEPA;
`GT` GEPA's instruction further rewritten by Metis; `F` frontier model (GPT-5 or GPT-4.1, see the arm's `model`)
with A's instruction; `F_opus55`, `F_fable52` Claude Opus 5.5 and Claude Fable 5.2 with A's instruction.

Per-case row (`arms.<arm>.results[]`): `id`, `answer`, `gold`, `verdict` (`true` right, `false` wrong, `null`
escalated), `stop`, `in` / `out` (tokens), `usd` (list price), and data-correction flags `rerun_of_error`,
`original_stop`, `rerun_attempts`, `rerun_failed`, `answer_recovered`. `test_reruns` and `repeats` hold the
answers and verdicts of the same instruction run again on the same test cases. Optimised arms keep only score
summaries (`best_train`: the selected instruction on the 40 training cases; `rewrite_rounds`).

Spend ledger row: `ts` (Unix time), `provider`, `model`, `in`, `out`, `usd_per_mtok_in`, `usd_per_mtok_out`,
`usd` (= tokens x list price), `tag` (`<task>_<worker>_seed<split>_<arm>[_train|_rN|...]`; `optimiser_transform`
= rewriter calls; `probe` / `smoke` = connectivity checks). tau2-bench judge calls are not in the ledger.

Scoring: +1 right, -1 wrong, 0 escalated; net = right - wrong. A row that still failed with a provider error
after the re-run counts as escalated. On 1 December 2026 one uniform rule recovered empty answers from the stored
reply: when the reply had no parseable JSON answer but exactly one candidate in the task's answer format (or one
explicit answer field), that candidate became the answer (`answer_recovered: true`). `scripts/paper_posthoc.py`
reports every main comparison with this rule undone.

## Reproduce the tables

Python 3.11 with numpy and matplotlib (`requirements.txt`):

```sh
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
python scripts/paper_tables.py     # outputs/TABLES.md, outputs/headline_numbers.json
python scripts/paper_posthoc.py    # outputs/POSTHOC.md, outputs/posthoc_numbers.json, outputs/latex/*.tex
python scripts/paper_figures.py    # outputs/figures/*.pdf (and prints the Holm-adjusted p-values in two captions)
```

No model calls; each script reads `data/` only. Every number in the committed `outputs/` equals the output of the
original scripts on the original files. One analysis is precomputed: the post-hoc leakage scan (shared text
between evolved instructions and test inputs) needs the evolved instructions and case inputs, so its counts are
read from `data/leakage_scan.json` and the matching text is withheld.

## Re-score the answers

```sh
python scripts/join_datasets.py    # downloads the public datasets to data/external/ and joins them by id
python scripts/rescore.py          # recomputes every verdict from answer + gold and checks it against the files
```

`rescore.py` works without the download for every task except MedCalc (which needs each case's answer limits).
`scripts/tasks.py` has the case rendering, the user message for both reply formats, the answer extraction and
the verdict rules, so the baselines can be re-run with any client: system prompt = the arm's instruction,
user message = `tasks.user_message(task, case, fmt)`. tau2-bench conversations run in the tau2-bench harness
with the instruction as the agent's system prompt and GPT-4.1-mini as the user simulator.

## Licence

Code: MIT (`LICENSE`). Data derived from each benchmark keeps that benchmark's licence (table above).

## Citation

See `CITATION.cff`.
