# Visual Task Factory

**Generate synthetic visual questions whose answers are proven correct, then test any multimodal model on them and see exactly where it breaks.**

```bash
pip install .                          # from a clone of this repo (package name: visual-task-factory)
vtf test --model openai:gpt-6-luna     # any provider: anthropic:, gemini:, openrouter:, ollama:, ...
```

One command generates a test suite, verifies every answer independently, asks the model, scores it and writes an HTML report with breaking points, error types and concrete recommendations.

![Example tasks with their verified answers](docs/examples.png)

---

## Why

Multimodal models describe images fluently yet still miscount objects, misread charts, miss line crossings and "see" what they expect rather than what is there. Real-image benchmarks cannot isolate *why*: answers are human-labelled, difficulty is uncontrolled, and the images may be in the training data.

Visual Task Factory builds images from code, so every factor that matters (number of objects, gap between bars, line crossings, whether a familiar object has been edited) is a dial we control. Every answer is then **re-derived independently** from the rendered image itself, so the benchmark can be trusted before any model is scored.

## What it measures

| Family | Subtypes | Capability | What the difficulty dial changes |
|---|---|---|---|
| `charts` | bar, line, pie | chart reading | number of series, gap between compared values, printed values on/off, unanswerable questions |
| `geometry` | intersections, circles, length, inside | spatial / geometric perception | number of crossings, gap between shapes, length difference, distance of a dot from an outline |
| `counting` | disjoint, rings, nested, grid | counting | 4 to 28 objects, overlap, nesting, grid size, distractors |
| `counterfactual` | board, dice, traffic, star, pattern | seeing vs. remembering | a familiar object (chess board, die, traffic light, star) with its count edited, paired with an unedited control |

Every family has four difficulty levels: easy, medium, hard and extreme. The research behind each family is in [docs/TECHNICAL.md](docs/TECHNICAL.md#research-basis).

## Results

The two OpenAI models we tested ([full report](samples/report.html); open it in a browser):

![Accuracy per model](docs/overview.png)

* **The tasks separate the models.** On the main set gpt-6.1-terra scores 99.4% and gpt-6-luna 86.0%; on the extreme stress set, 96.7% vs 70.3%.
* **Counting is where the strong model breaks.** gpt-6.1-terra counts perfectly up to 12 objects, then drops to 50% at 13–16 objects and 22% at 17–20. Every one of its misses is an over-count.
* **Reasoning fixes it, if the model has room to think.** With reasoning on, gpt-6.1-terra counts 100% of the sweep, and gpt-6-luna goes from 70.3% to 94.0% on the stress set. With a 400-token output limit, 17 of luna's 182 answers were cut off mid-reasoning and it scored only 87.4%.
* **The cheaper model shows the classic "blind" failures** at extreme settings: overlapping rings 0%, line intersections 40%, scattered-object counting 40%.
* **Memorised answers are mostly gone.** On edited familiar objects gpt-6.1-terra scores 100%. gpt-6-luna drops 12 points, and every one of its errors there was the memorised count (for example 6 pips for a die that shows 7).
* **Resolution matters only for specific skills.** Low image detail costs gpt-6-luna 1.6 points overall but 25 on counting scattered objects and 17 on comparing line lengths.

![Counting accuracy by number of objects](docs/counting.png)

The report generates recommendations from the data. Each weakness gets a diagnosis (error types, paired experiments) and a fix the data supports, such as *"turn reasoning on for this task type: 0% → 100%"* or *"send full-resolution images: low detail costs 25 points here"*. It also gives a ready-to-run command to generate more training or evaluation data at the breaking point.

Total API cost of every run in this repository: **$0.39**.

## Why the answers can be trusted

* **Answers are re-derived independently**, never just copied from the generator:
  * chart values are measured back out of the rendered SVG;
  * counts come from connected-component analysis of the PNG pixels;
  * crossings are computed with exact geometry;
  * die pips, lamps, star tips and board squares are counted from the image.
* **Guards against ambiguity.** Compared values must differ by a minimum margin, labels must not overlap, a dot must be clear of the outline, circles must touch or stay apart by at least 3 px.
* **Determinism.** Every item is regenerated from its seed and must produce a byte-identical image.
* **The checks catch wrong answers.** Every answer in the main set was deliberately corrupted (count +1, another label, flipped yes/no, value moved far off) and re-verified: **309 of 309 corruptions caught**.
* **Scorer sanity baselines.** An oracle must score 100%, random guessing must land near the computed chance level, and a "most common answer" baseline shows how far guessing alone can get.

548 of 550 generated tasks passed every check. The two failures were rejected automatically and never scored. The full check list is in the report's *Validation evidence* section and in [`samples/verification.jsonl`](samples/verification.jsonl).

## Quick start

```bash
git clone <this repository> && cd <repository folder>
python -m venv .venv && source .venv/bin/activate
pip install .                      # Python 3.10+; dependencies: numpy, matplotlib, pyyaml, pillow

vtf test --model random            # offline smoke test: no key, no cost, about 25 s
```

### Reading the commands

Type each command in a terminal, from the repository folder, and press Enter. In this README:

| You see | It means | Example |
|---|---|---|
| `<spec>`, `DIR`, `N` | a value you fill in, without the `< >` | `--model openai:gpt-6-luna`, `--dataset vtf_out/mine`, `--images 12` |
| `[ ... ]` | optional: leave it out to use the default | `vtf test --model random` runs the `quick` suite |
| `a\|b\|c` | choose exactly one | `--suite standard` |
| `# ...` | a comment, not part of the command | |
| `\` at the end of a line | the command continues on the next line | |

Things that commonly trip people up:

* **`vtf: command not found`**: the virtual environment is not active. Every new terminal needs `source .venv/bin/activate` again (on Windows: `.venv\Scripts\activate`).
* **Quote model specs that contain `?` or `&`**, or the shell will cut them up: `--model "openai:gpt-6-luna?effort=low&max_tokens=2000"`.
* **`--model` can be given several times** to test several models in one run.
* **Paid runs ask for confirmation** first. Add `--dry-run` to see only the cost estimate, or `-y` to skip the question.

### Getting help

```bash
vtf --help              # list every command
vtf test --help         # every option of one command (works for generate, verify, eval, report, ...)
vtf --version
vtf suites              # the ready-made test suites and their sizes
vtf providers           # supported providers, the spec format and which key variable each needs
vtf families            # the task families and their subtypes
```

### Test a model

```bash
export OPENAI_API_KEY=...                         # or put it in a .env file, or pass --api-key
vtf test --model openai:gpt-6-luna --dry-run      # see the cost estimate first
vtf test --model openai:gpt-6-luna                # quick suite: 102 tasks
vtf test --model openai:gpt-6-luna --suite standard
```

The report is written to `vtf_out/report/index.html`. It compares every model you have tested.

| Suite | Tasks | Purpose |
|---|---|---|
| `quick` | 102 | every subtype at every difficulty; a fast first look |
| `standard` | 321 | the main benchmark (easy, medium, hard) |
| `stress` | 184 | extreme settings, to find where strong models break |
| `counting` | 45 | 5–20 objects among distractors, to locate the counting limit |

All suites use a fixed seed, so every user gets the same questions with the same answers. Images are pixel-identical when the matplotlib version matches. Every machine re-runs verification on its own images, so correctness never depends on that.

### Any model, any provider

| Spec | Provider | Key variable |
|---|---|---|
| `openai:<model>` | OpenAI | `OPENAI_API_KEY` |
| `anthropic:<model>` | Anthropic (Claude) | `ANTHROPIC_API_KEY` |
| `gemini:<model>` | Google Gemini | `GEMINI_API_KEY` |
| `openrouter:<vendor>/<model>` | OpenRouter: hundreds of models through one key | `OPENROUTER_API_KEY` |
| `groq:` `together:` `fireworks:` `mistral:` `xai:` | hosted OpenAI-compatible APIs | `<NAME>_API_KEY` |
| `ollama:<model>` `lmstudio:<model>` `vllm:<model>` | local servers (free, no key) | – |
| `compat:<model>?base_url=http://host/v1` | any other OpenAI-compatible server | `--api-key` or `key_env=` |
| `litellm:<model>` | anything LiteLLM supports (`pip install litellm`) | the provider's own |

Options go after `?` in the spec, for example `anthropic:<model>?effort=low&max_tokens=2000`:

| Option | Meaning |
|---|---|
| `effort=low\|medium\|high` | turn reasoning on (and compare it with the same model without) |
| `detail=low` | low image resolution, to test whether failures come from resolution |
| `max_tokens=N` | output-token limit (raise it for reasoning) |
| `price_in=X&price_out=Y` | USD per 1M tokens, for cost estimates and the spending cap |

Run `vtf providers` for the full list.

**Safety:**
* **Spending cap.** There is a hard USD cap across all runs (`--max-usd`, default $1). Each call's worst-case cost is reserved before it is sent, so the cap cannot be crossed.
* **Unknown prices.** For a model whose price is not in the config, the tool falls back to a call cap (`--max-calls`).
* **Response cache.** Every response is cached, so re-running costs nothing.
* **API keys** are never written to disk, results or reports.

> The OpenAI adapter has been run against the live API. The Anthropic, Gemini and OpenAI-compatible adapters follow each provider's published request format and are tested against a local fake server (`tests/test_providers.py`). Their first live run will be yours.

### From Python

```python
from vtf import test_model

result = test_model("gemini:<model>", api_key="...", suite="quick", max_usd=0.50)
print(result)              # accuracy, per-family scores, cost, report path

# your own model: any function (image_path, prompt) -> answer text
result = test_model(lambda image_path, prompt: my_model(image_path, prompt), suite="standard")
```

## How it works

```
 sample dials ──► render image ──► tasks with answers ──► VERIFY ──► ask model ──► score ──► report
 (seeded)         (matplotlib)     + plausible wrong        │         (cached,       (typed     (breaking points,
                                     answers                │          budgeted)      answers,   experiments,
                                                            │                         error      recommendations)
                         independent re-derivation, pixel ──┘                         types)
                         checks, guards, regeneration
```

* **Tasks:**
  * One image can carry several questions.
  * Each question has a typed answer (`number` with tolerance, `count`, `label`, `yesno`, or `none` for unanswerable).
  * Each has two phrasings, the dial values that produced it, and plausible wrong answers ("distractors").
* **Scoring:**
  * The model is asked to end with `ANSWER: …`.
  * The scorer normalises numbers, number words, labels and "none".
  * Every wrong answer gets an error type from the distractors, e.g. `off_by_one`, `prior_bias` (gave the memorised count), `chose_shorter`, `hallucination` (answered an unanswerable question) or `false_refusal`.
* **Paired experiments.** Each changes exactly one factor and compares the same questions:
  * printed values on vs off;
  * familiar vs edited object;
  * question wording 1 vs 2;
  * full vs low resolution;
  * reasoning off vs on.

```
vtf/
  core/        task format, seeded RNG, plugin registry, rendering helpers
  families/    charts.py  geometry.py  counting.py  counterfactual.py   (one file per family)
  verify/      pixel analysis, SVG re-derivation, determinism, verification runner
  scoring/     answer extraction, normalisation, error typing
  models/      remote.py (cache, budget, retries) · openai_model.py · providers.py · offline baselines
  report/      analysis.py (all numbers) · build.py (self-contained HTML)
  suites.py    ready-made suites and test_model()
  cli.py       vtf test | suites | providers | generate | verify | eval | report
```

## Add your own task family

A family is one Python file with four parts:
* `sample_dials`: chooses the controlled factors for a difficulty.
* `generate`: draws the image and returns its tasks.
* `verify`: proves the answer a second way.
* distractors: plausible wrong answers.

[`examples/stripes_family.py`](examples/stripes_family.py) is a complete family ("how many red stripes?") in about 80 lines, with a pixel-scan verifier. It loads without editing the package:

```bash
vtf --plugin examples/stripes_family.py generate --families stripes --images 12 --dataset vtf_out/stripes
vtf --plugin examples/stripes_family.py verify --dataset vtf_out/stripes
```

Built-in families live in `vtf/families/`. Any module there decorated with `@register` is picked up automatically. To remove a family, delete its file or set `enabled: false` in the config.

## All commands

```bash
vtf test --model <spec> [--suite quick|standard|stress|counting] [--api-key K] [--max-usd 1] [--dry-run] [-y]
vtf suites | providers | families
vtf generate --dataset DIR [--families ...] [--subtypes ...] [--difficulties hard,extreme] [--images N] [--seed S]
vtf verify   --dataset DIR
vtf eval     --dataset DIR --model <spec> [--sample N] [--variants 0,1] [--dry-run]
vtf report   [--datasets DIR,DIR] [--out report.html]
```

Configuration:
* Built-in defaults live in [`vtf/default_config.yaml`](vtf/default_config.yaml).
* A `vtf.yaml` or `config.yaml` in your working directory (or `--config file`) overrides any key.

## Reproduce this repository's results

```bash
pip install -e ".[dev]" && pytest                 # 30 tests, about 15 s, offline
vtf test --model random --suite standard          # offline: generate + verify the main set
vtf test --suite standard -y --model openai:gpt-6-luna --model openai:gpt-6.1-terra
vtf test --suite stress   -y --model openai:gpt-6-luna --model openai:gpt-6.1-terra \
         --model "openai:gpt-6-luna?effort=low&max_tokens=2000"
vtf test --suite counting -y --model openai:gpt-6-luna --model openai:gpt-6.1-terra \
         --model "openai:gpt-6.1-terra?effort=low"
python scripts/make_samples.py                    # refresh samples/ (expects datasets in out/)
```

This repository's own `config.yaml` writes to `out/` and `.cache/`.

## Repository contents

| Path | What |
|---|---|
| [`samples/report.html`](samples/report.html) | the full report: findings, capability heatmap, breaking points, experiments, error types, recommendations, failure gallery, validation and variation evidence |
| [`samples/`](samples/) | example images, tasks, verification records, model answers and `summary.json` |
| [`docs/TECHNICAL.md`](docs/TECHNICAL.md) | technical write-up |
| `tests/` | 30 tests: determinism, verifiers catch corrupted answers, scoring, providers against a fake server, budget cap, plugins, report |

## Limits

* **Small subtype samples.** Many subtype-level numbers rest on 3–12 tasks; the report shows 95% intervals. Treat single-subtype differences under about 20 points as indicative.
* **Only two models tested.** Both are from one provider, because of a $1 budget. The tool is built for wider comparisons; the numbers above are a demonstration.
* **Synthetic images.** The tasks isolate perception skills cleanly, but by design they do not measure real-photo understanding.

## Licence

MIT
