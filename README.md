# Building and Diagnosing a Tool-Using LLM Agent

Failure analysis of a tool-using LLM agent

[![Verify results](https://github.com/bhargavrrao-web/llm-agent-failure-analysis/actions/workflows/verify.yml/badge.svg)](https://github.com/bhargavrrao-web/llm-agent-failure-analysis/actions/workflows/verify.yml)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![Model: Qwen2.5-3B-Instruct](https://img.shields.io/badge/model-Qwen2.5--3B--Instruct-6f42c1)
[![License: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)

[All failed cases](results/all_failed_cases.txt) · [Quick start](#quick-start) · [Limitations](#limitations)

A ReAct-style agent (Qwen2.5-3B-Instruct, 4-bit) that solves math (GSM8K) and multi-hop fact questions (HotpotQA) with a calculator, a sandboxed Python runner and a search tool. Every step of every run is saved, every wrong answer is traced to the step where it went wrong, and six rule-based checks (a "step verifier") are measured one by one to see which ones actually help, and what they cost.

Everything runs on a free Google Colab T4 GPU, with no paid API and no agent framework (plain Python).

![System architecture](figures/architecture.png)

## TL;DR

- The baseline agent scores **59% on GSM8K** and **20% on HotpotQA** (100 random problems each).
- Why it fails: on fact questions mostly **stopping after one search** (54 of 76 wrong runs, lenient scoring); on math mostly **setting the calculation up wrongly** (27 of 41).
- Of five checks, only **`evidence`** (require two searches before answering) helped, and modestly: **+12 points on the first 50 problems, +5 on 100 new ones, p = 0.30**. The first estimate was too optimistic.
- A sixth check, **`answer_type`**, designed from the failure analysis, fixed **4 of the 5** problems where it fired and broke none. The best configuration (evidence + answer_type) reached **45% vs 36%** on the new problems (p = 0.064: suggestive, not significant).
- Running **all checks together** gave no significant gain and was **2.9x slower** on HotpotQA. No check gave a meaningful gain on math.
- These are **exploratory** results: one small model, 100 problems per dataset, unadjusted p-values. See [Limitations](#limitations).

## The verifier in action

A real run from the replication set (`hp_2957`, `evidence` + `answer_type`), abridged:

```text
Question   Which band formed first, Swervedriver or Incubus?

search     Swervedriver formation year and Incubus formation year
finish     1989
  REJECTED  evidence:    Multi-hop questions need evidence from at least two searches.
search     Swervedriver formation year and Incubus formation year
finish     1989
  REJECTED  answer_type: Choose between the options named in the question.
finish     Swervedriver                                              correct
```

With `evidence` alone, the agent answered `1989`. The same run also shows a limit of rule-based checks: the second search only repeated the first, yet it satisfied the two-search rule.

## Results

All numbers can be recomputed from the saved traces with `python scripts/recompute_results.py` (see [Quick start](#quick-start)).

**Baseline vs all five checks (100 problems each)**

| Dataset | Baseline | All checks | Fixed / broke | p |
|---|---|---|---|---|
| GSM8K (math) | 59% | 57% | 2 / 4 | 0.69 |
| HotpotQA, strict match | 20% | 27% | 10 / 3 | 0.09 |
| HotpotQA, lenient match | 24% | 31% | 10 / 3 | 0.09 |

*Fixed* = wrong in the baseline, right with the checks. *Broke* = the opposite. p is an exact two-sided paired sign test (exact McNemar), not corrected for multiple comparisons.

**Each check alone (first 50 problems of each dataset)**

| Check | HotpotQA acc. | Fixed / broke (p) | GSM8K acc. | Fixed / broke (p) |
|---|---|---|---|---|
| baseline | 18% | - | 62% | - |
| evidence | 30% | 6 / 0 (0.031) | 60% | 0 / 1 (1.0) |
| grounding | 18% | 0 / 0 | 64% | 2 / 1 (1.0) |
| input | 18% | 0 / 0 | 60% | 0 / 1 (1.0) |
| loop | 18% | 0 / 0 | 60% | 0 / 1 (1.0) |
| quote | 16% | 1 / 2 (1.0) | 62% | 0 / 0 |

**Replication on 100 new HotpotQA problems** (no overlap with the original 100; checked by the script)

| Configuration | Accuracy strict (lenient) | Fixed / broke vs baseline (p) | Seconds / problem |
|---|---|---|---|
| baseline | 36% (37%) | - | 12.7 |
| evidence | 41% (41%) | 10 / 5 (0.30) | 25.6 |
| evidence + answer_type | 45% (45%) | 14 / 5 (0.064) | 26.5 |

For `evidence`, that is **+12 points on the first 50 problems, +5 on 100 new ones, p = 0.30**.

`answer_type` fired on 5 of 100 problems. With `evidence` alone none of those 5 was correct; with `answer_type` four were, and none broke. With only four changed problems no test can give p < 0.125, so read it as the mechanism working as designed, not as proof of an improvement.

**Cost per problem:** HotpotQA 12.0 s -> 34.8 s with all checks (2.9x; 2.4 -> 6.4 model calls). GSM8K 18.3 s -> 21.9 s.

**Why the agent fails** (rule-based labels, lenient scoring, 100 problems per dataset; totals match [failure_categories.csv](agent_project/failure_categories.csv))

| Category | Baseline GSM8K | Baseline HotpotQA | Baseline total | All checks total |
|---|---|---|---|---|
| Planning (wrong setup / wrong entity) | 27 | 5 | 32 | 44 |
| Premature stopping | 5 | 54 | 59 | 1 |
| Observation misread | 4 | 11 | 15 | 35 |
| Hallucinated observation | 2 | 3 | 5 | 1 |
| Tool selection | 1 | 2 | 3 | 2 |
| Tool input | 2 | 0 | 2 | 3 |
| Loop | 0 | 1 | 1 | 26 |
| **Total wrong** | **41** | **76** | **117** | **112** |

The [full listing of wrong baseline runs](results/all_failed_cases.txt) uses strict scoring (121 runs) and the more detailed rules of notebook 04, so its category counts differ slightly from this table.

**Where the "loops" come from.** With all checks, 24 HotpotQA runs hit the 8-step limit (baseline: 1). All 24 contained verifier rejections, which used 45% of their steps. So most extra loops are the verifier's own retries using up the step budget, not the agent repeating itself. A larger step budget was not tested.

| | |
|---|---|
| ![Baseline vs all checks](figures/A_baseline_vs_all.png) | ![Replication](figures/C_replication.png) |
| ![Each check alone](figures/B_each_check.png) | ![Loops and problem length](figures/E_loops_and_length.png) |

## Quick start

No GPU is needed to check the results.

```bash
git clone https://github.com/bhargavrrao-web/llm-agent-failure-analysis.git
cd llm-agent-failure-analysis
pip install -r requirements.txt

python scripts/recompute_results.py      # recomputes accuracy, fixed/broke and p-values from the raw traces
```

The script reads the traces in `agent_project/`, recomputes every number in the tables above, and compares them with the CSVs the notebooks produced. Expected last line: `ALL CHECKS PASSED`.

**Browse the failures.** Open [`results/all_failed_cases.txt`](results/all_failed_cases.txt) (every wrong baseline run, with the model's thoughts, tool calls and the failing step marked) or [`results/failed_cases_baseline.xlsx`](results/failed_cases_baseline.xlsx).

**Re-run the analysis notebooks locally** (CPU, about a minute). Run them from the repository root, so the `./agent_project` folder is found:

```bash
jupyter notebook notebooks/02_analysis_cpu_only.ipynb      # tables, paired tests, failure categories, charts
jupyter notebook notebooks/04_failed_cases_report.ipynb    # every wrong case with its failing step
```

Notebook 02 has an optional last section that needs a GPU; it skips itself when there is none. Section 5 of notebook 02 rewrites `to_label.csv`.

**Re-run the experiments** (Google Colab, T4 GPU, several hours; notebooks 01 and 03):

| Notebook | |
|---|---|
| 01: agent, verifier and main runs | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bhargavrrao-web/llm-agent-failure-analysis/blob/main/notebooks/01_agent_failure_verifier.ipynb) |
| 03: `answer_type` check and replication | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bhargavrrao-web/llm-agent-failure-analysis/blob/main/notebooks/03_upgrade_answer_type.ipynb) |

1. Open the notebook in Colab with a GPU runtime and mount Google Drive. Results are written to `MyDrive/agent_project`.
2. Use a **new, empty** `agent_project` folder. The run manager skips problems whose traces already exist, so copying this repository's traces there would make it skip all the work.
3. Run the cells in order. Traces are saved after every problem, so a disconnected session can be resumed.

| Stage | Problems | Approx. time on a T4 |
|---|---|---|
| Pilot (baseline) | 30 + 30 | 16 min |
| Main runs (baseline and all checks) | 100 + 100 each | 2.4 h |
| Single-check runs | 50 + 50 each | 2.5 to 3 h |
| Replication (3 configurations) | 100 each | 1.8 h |

Decoding is greedy and seeds are fixed (42 for the samples, 2026 for the new problems), but GPU arithmetic is not guaranteed to be bit-identical across sessions, so a re-run can differ slightly from the saved traces.

## Repository layout

```
.
├── README.md
├── LICENSE                      MIT (code)
├── requirements.txt             CPU packages (analysis, recompute script)
├── requirements-gpu.txt         extra packages for re-running the agent
├── CITATION.cff                 citation metadata
├── .github/workflows/verify.yml re-runs the results check on every push
├── notebooks/
│   ├── 01_agent_failure_verifier.ipynb   GPU: agent, tools, verifier, pilot, main runs, single-check runs
│   ├── 02_analysis_cpu_only.ipynb        CPU: accuracy and cost tables, paired tests, failure categories, plots
│   ├── 03_upgrade_answer_type.ipynb      GPU: the answer_type check and the 100-problem replication
│   └── 04_failed_cases_report.ipynb      CPU: every wrong run with its failing step
├── agent_project/               raw results, same layout as the Google Drive folder the notebooks use
│   ├── traces_<config>_<dataset>.jsonl   one JSON line per problem: every thought, action, observation, answer
│   ├── summary_table.csv, paired_tests.csv, failure_categories.csv
│   ├── fig_accuracy.png, fig_failure_categories.png
│   └── replication/                      traces and results of the 100 new problems
├── results/                     the same tables plus extras: all_failed_cases.txt, failed_cases_baseline.xlsx,
│                                trace_examples.xlsx, to_label_claude_labeled.csv
├── figures/                     architecture, verifier flow and result charts
└── scripts/recompute_results.py verifies every headline number from the raw traces
```

Trace files are named `traces_<config>_<dataset>.jsonl`, where `config` is `pilot`, `baseline`, `all` (all five checks) or `only_<check>`, and `dataset` is `gsm` or `hotpot`. Replication files are `traces_rep_<config>_hotpot.jsonl`.

## How it works

**Agent.** A custom ReAct loop: the model writes a *Thought*, an *Action* (`calculator`, `python`, `search` or `finish`) and an *Action Input*; the tool's *Observation* is fed back; at most 8 steps per problem. Greedy decoding, no framework.

**Tools.** `calculator` (safe arithmetic evaluator); `python` (syntax-tree filter, separate process, 5 s timeout, 1 GB memory limit, empty environment; a basic safety layer, not a security boundary); `search` (FAISS index over the passages of the sampled questions, all-MiniLM-L6-v2 embeddings, top 3). Search is over the sampled questions' own paragraphs, not the open web.

**Step verifier.** Each check inspects an action before it runs and, if a rule fails, replies with a short corrective message so the model can retry (at most 4 rejections per problem). Checks can be switched on independently, which is what allows the one-by-one measurement.

| Check | Targets | Rule |
|---|---|---|
| `input` | bad tool input | calculator expression must parse; Python must pass the filter; search query needs content words from the question or earlier results |
| `grounding` | hallucinated answer | the final answer must appear in real tool output |
| `quote` | misreading a result | for fact questions the model must quote a supporting sentence that exists in the observations (one extra model call) |
| `evidence` | stopping early | math needs at least one calculation; fact questions need at least two searches |
| `loop` | repetition | the same action with the same input cannot run twice |
| `answer_type` | wrong answer type | yes/no questions need yes/no; when/what-year need a date; how-many need a number; pick-one questions must name an option |

**Failure taxonomy.** Seven categories: planning, tool selection, tool input, observation misread, hallucinated observation, premature stopping and loop. Fixed, readable rules assign them (first match wins); the counts above come from `auto_label` in notebooks 01 and 02. Notebook 04 applies a more detailed rule set that also marks the *failing step* and adds "other" for acceptable answers that string matching rejected.

**Scoring.** GSM8K: last number equals the gold number. HotpotQA strict: normalised exact match, or a short answer containing the gold answer. HotpotQA lenient: also accepts a partial name (for example "Emilio Sanchez" for the full name). The lenient rule was added after reading real traces, so both are always reported.

**Statistics.** Same problems in every configuration, so comparisons are paired. For each pair of configurations, count problems *fixed* and *broke* and run an exact two-sided sign test. p-values are **not** adjusted for the roughly ten comparisons.

## Limitations

- **Small and exploratory.** One 3B model, 100 problems per dataset (50 per single-check run), wide confidence intervals (about plus or minus 10 points). No result on the new problems reaches p < 0.05.
- **The first estimate of `evidence` did not hold up.** p = 0.03 on 50 problems became p = 0.30 on 100 new ones. Pooling all 150 is biased because `evidence` was chosen as the winner on the first 50.
- **`answer_type` rests on 5 problems.**
- **Answer matching is imperfect.** About one in five sampled HotpotQA failures were acceptable answers, and some GSM8K gold answers may be wrong (for example `gsm_1309`, where the agent's 2180 matches the numbers in the question but the gold answer is 2280). Accuracy is slightly understated.
- **Baseline accuracy differs between problem sets** (20% on the first 100 HotpotQA problems, 36% on the new 100), so absolute numbers cannot be compared across sets.
- **Failure labels are not human labels.** They come from rules; an independent LLM labelling of 60 failures agreed on 45 of 60 (75%, Cohen's kappa 0.64). No human-made labels exist. The `failing step` shown for math is the first calculation, because the correct solution is not stored.
- **"Premature stopping" falls partly by construction** with `evidence`, since the category is "fact question with fewer than two searches" and the check forces two. Failures mostly *moved* between categories (117 to 112 in total).
- **No claim that fewer searches cause failure.** Baseline accuracy by number of searches is confounded by problem difficulty.
- **Not tested:** other models or sizes, larger step budgets, open-web retrieval, human annotation.

## Data and licences

- **Code:** MIT, see [LICENSE](LICENSE).
- **GSM8K** ([Cobbe et al., 2021](https://arxiv.org/abs/2110.14168)) is released under the MIT licence. **HotpotQA** ([Yang et al., 2018](https://hotpotqa.github.io/)) is released under CC BY-SA 4.0; the trace files contain short excerpts of its questions and passages, so keep the attribution and share-alike terms in mind. Please check each dataset card for the current terms.
- **Model:** [Qwen/Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct). It is not redistributed here; check its model card for the licence.

## AI-assistance disclosure

An AI assistant (Claude, by Anthropic) helped draft the code cells, the analysis scripts, the `answer_type` rules, and produced the independent LLM labels of 60 failures in `results/to_label_claude_labeled.csv`. The author ran all experiments, inspected the traces and checked the numbers.

## Related work

ReAct (Yao et al., ICLR 2023); chain-of-thought (Wei et al., NeurIPS 2022); Toolformer (Schick et al., NeurIPS 2023); Reflexion (Shinn et al., NeurIPS 2023); QLoRA for 4-bit quantisation (Dettmers et al., NeurIPS 2023); MAST and TRACE for agent failure taxonomies.

## Author and citation

Bhargav R Rao

> Rao, B. R. (2026). *Building and Diagnosing a Tool-Using LLM Agent: A Failure-Mode Analysis of Multi-Step Reasoning.* https://github.com/bhargavrrao-web/llm-agent-failure-analysis
