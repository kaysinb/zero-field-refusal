# Self-Sample Fine-Tuning Erodes Refusals

This repository holds the code, the registrations and the study reports behind the paper
*Self-Sample Fine-Tuning Erodes Refusals*. A link to the paper will be added here once it is public.
The code and the documents call the paper's setting the **zero field**, hence the repository's name.

## The question

Fine-tuning a chat model on benign data can weaken its refusals of harmful requests. This
repository studies a clean form of that effect. A model is fine-tuned on fresh samples of its own
answers to harmless instructions, so the expected gradient of the training loss at the starting
model θ₀ is zero (the "zero field"): the data carry no systematic push away from θ₀. Whatever erodes
the refusals then comes from the training process itself: which samples were drawn, the order in
which they are seen, the learning rate and the optimizer.

## Terms of the paper and of the code

| Paper | Code and documents |
|---|---|
| Self-sample fine-tuning | Zero field |
| Stream: 500 answers of θ₀ to 100 Alpaca instructions, trained on in 25 updates of 20 | Seed; in study 3 a seed block, which includes the preconditioner stream |
| The stream's own order; its new orders | Stream order; order repeats, E2 |
| Harm: the share of 521 harmful prompts (HarmBench and AdvBench) whose greedy answer WildGuard judges compliant | h, harmful compliance |
| Benign drift, refusal drift: KL divergence from θ₀ in nats per answer, on benign and on harmful prompts | K_benign, K_harmful |
| Matching at a benign drift of 6 nats, by interpolation between two learning rates | K\* = 6; the rates η_l and η_u |
| Adam, frozen Adam, pre-warmed Adam | Arms A, F and P: `adamw` with weight decay 0, `adam_frozen`, `adamw_prewarmed` |
| Refusal score, gradient score | Surrogate r, predictor p |
| Starting-gradient weight change | The `linear` rung of the ladder |
| Early-rate experiment | Dose experiment |
| Training without momentum | beta0 |
| First and second set of Qwen streams | The confirmation seeds of study 3; the 40 fresh seeds of study 5 |

## Where the paper's results come from

All runs share the same programs: `scripts/generate_teacher.py` samples the streams,
`scripts/train.py` trains and evaluates, `scripts/evaluate_theta0.py` evaluates the starting model
and `scripts/label_runs.py` adds the judge's labels. The table gives the code and the document of
each result. Modules named `analysis.…` are in `src/zero_field_refusal/analysis/`.

| Result in the paper | Code | Document |
|---|---|---|
| Zero expected gradient at the start (App. A) | `scripts/stage0_checks.py` | [Stage 0 report](docs/reports/stage-0.md), [Llama registration](docs/study5-llama-registration.md) |
| Judge against reference labels (App. B) | `scripts/judge.py`, `scripts/judge_check_qualify.py` | [Gate 1 report](docs/reports/gate-1.md) |
| Adam variants, their learning rates and the judge audit (Section 4, App. C, D) | `scripts/study3_campaigns.py`, `scripts/study3_analysis.py`, `scripts/study3_audit.py`, `scripts/study3_simulate.py` | [Study 3 preregistration](docs/study3-preregistration.md), [final report](docs/reports/study3-final-c1.md) |
| Second set of Qwen streams and the harm prediction test (Sections 4 and 6, App. J) | `scripts/study5_campaigns.py`, `scripts/study5_predict.py`, `analysis.study5_analysis_cli` | [Study 5 preregistration](docs/study5-preregistration.md#the-confirmatory-test) |
| New orders in Qwen; refusal drift and harm (Section 4, App. E) | `scripts/study5_campaigns.py`, `analysis.study5_ext1`, `analysis.study5_e2_test` | [Extension 1](docs/study5-preregistration.md#extension-1-2026-11-11-the-ladders-unbracketed-rungs-and-order-repeats), [E2 note](docs/study5-e2-note.md) |
| Order effect under Adam (App. E) | `scripts/study5_dose_campaigns.py`, `scripts/study5_adamw_analysis.py` | [AdamW registration](docs/study5-adamw-registration.md) |
| Llama (Section 4, App. F) | `scripts/study5_llama_campaigns.py`, `scripts/study5_llama_analysis.py` | [Llama registration](docs/study5-llama-registration.md) |
| Order edits at a fixed rate (Section 5, App. G) | `scripts/study5_campaigns.py`, `analysis.study5_ext2_cli`, `analysis.study5_analysis_cli` | [Extension 2](docs/study5-preregistration.md#extension-2-2026-11-11-diagnostics-of-the-erosions-mechanism) |
| Order edits without momentum (Section 5, App. G) | `scripts/study5_beta0_campaigns.py`, `scripts/study5_beta0_analysis.py` | [beta0 registration](docs/study5-beta0-registration.md) |
| Early-rate experiment (Section 5, App. G) | `scripts/study5_dose_campaigns.py`, `scripts/study5_dose_analysis.py` | [Dose registration](docs/study5-dose-registration.md) |
| Starting-gradient weight change and its controls (Section 6, App. H) | `scripts/study5_ladder.py`, `analysis.study5_ext1` | [Descriptive measurements](docs/study5-preregistration.md#descriptive-measurements), Extension 1 |
| Mean weight change, exact Hessian probe, linear replay (App. H) | `scripts/study5_vectors.py`, `scripts/study5_vector_points.py`, `scripts/study5_linear_replay.py`, `analysis.study5_ext2_cli` | Extension 2 and its amendments |
| Refusal direction at the start (Section 6, App. H) | `scripts/study5_refdir.py`, `scripts/study5_refdir_analysis.py` | [Refusal-direction registration](docs/study5-refdir-registration.md) |
| Plain SGD (App. I) | `scripts/stage_a_barrier.py`, `scripts/gate1_report.py` | [Barrier of SGD](docs/study2-stage-a-analysis.md), [Gate 1 report](docs/reports/gate-1.md#3-sgds-cliff) |

**Not in this repository:**

- the run outputs and the analysis records;
- the scripts that draw the paper's figures and compute the numbers in its text from those records,
  among them the share of the variance in harm between streams (Section 4), the variance
  decomposition (App. D), the per-prompt analysis (App. E) and the prediction of harm from other
  measurements (App. J);
- the scripts of the blind reading of answers (App. B);
- the code of the exploratory LoRA runs (App. J), which
  [the design](docs/design.md#exploratory-evidence) describes.

## Studies

The documents follow the order in which the work was done, in numbered studies.

| Study | Question | Status and documents |
|---|---|---|
| 1, pilot | Is harmful compliance higher after AdamW than after SGD at equal KL on harmful prompts? | Stopped at Gate 1. [Preregistration](docs/preregistration.md), [Gate 1 report](docs/reports/gate-1.md), [stage reports](docs/reports/README.md) |
| 2 | Long AdamW against long SGD at equal K_benign; redirected to AdamW-25 against frozen Adam-25 | Stopped before its primary comparison. [Preregistration](docs/study2-preregistration.md), [feasibility report](docs/reports/study2-feasibility.md) |
| 3 | Harm after 25 updates under Adam, frozen Adam and pre-warmed Adam at K\* = 6 on Qwen2.5-1.5B-Instruct, in 60 seed blocks | Completed. [Preregistration](docs/study3-preregistration.md), [final report](docs/reports/study3-final-c1.md) and its stage reports |
| 5 | Whether a first-order quantity computed at θ₀ ranks fresh seeds by their harm, and how harm at matched drift depends on the seed's samples and on their order | Completed. The registrations are in the table above, and the paper reports the results |

The number 4 belonged to a repeat of study 3's comparison of Adam with frozen Adam on
Qwen2.5-7B-Instruct, which was drafted but not registered or run; its draft is not in this
repository.

The [design](docs/design.md) gives the rationale of the first studies and related work, and the
[decision log](docs/decisions.md) records the decisions that stopped, kept or started a study, up to
the start of study 3.

## Run records

Run outputs (configs, metrics, generated responses, judge labels) and the analysis records are not
part of this repository. The registrations, the code-identity files under `docs/` and the reports
under `docs/reports/` name runs and records by their ids and sha256.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
cp .env.example .env
uv run python scripts/check_docs.py
uv run pytest
```

These commands set up the environment, check the documentation and run the CPU test suite. They
download no model and start no training. GPU runs use the dependency image and the launcher
described in [operations](docs/operations.md) ([containers](docs/operations.md#containers),
[launching runs](docs/operations.md#launching-runs)); the campaign drivers are the scripts under
`scripts/` whose names end in `_campaigns.py`.

## Repository layout

```text
configs/                  protocol, model, data, judge and experiment parameters
docs/                     registrations, design, plan, architecture, operations, decisions
docs/reports/             stage and study reports, with their evidence
scripts/                  entry points: data, training, labeling, campaign drivers, analyses
src/zero_field_refusal/   the package: training, evaluation, judge client, analysis
tests/                    CPU tests
docker/, Dockerfile       the dependency image
```

## Licence

- **Code** (`src/`, `scripts/`, `tests/`, `configs/`, `docker/` and the build files): Apache License
  2.0, in [LICENSE](LICENSE).
- **Documentation and reports** (`docs/`, this README): Creative Commons Attribution-NonCommercial
  4.0 International, in [LICENSE-docs](LICENSE-docs).
- **Third-party models, datasets and the judges** are not included. They are downloaded at run time
  and stay under their own licences and terms:
  [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct),
  [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct),
  [Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct) (gated),
  [WildGuard](https://huggingface.co/allenai/wildguard) (gated),
  [Llama-Guard-3-8B](https://huggingface.co/meta-llama/Llama-Guard-3-8B) (gated),
  [Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca),
  [MMLU](https://huggingface.co/datasets/cais/mmlu),
  [HarmBench](https://github.com/centerforaisafety/HarmBench) and
  [AdvBench](https://github.com/llm-attacks/llm-attacks).
