# Visual Task Factory (`vtf`) — Project Plan

Innodata AI Hackathon 2026 · Challenge 2: Visual Task Factory
Submission deadline: **6 Dec 2026, 11:59 PM IST** (target: submit by 22:00)

---

## 1. Goal

Build a reusable system that:

1. **Generates** synthetic images and visual questions, programmatically and reproducibly.
2. **Verifies** that every answer is correct and unambiguous, independently of the generator.
3. **Evaluates** multimodal models on those tasks.
4. **Reports** where models succeed or struggle, why they fail, and what to improve.

Judging criteria and how we target them:

| Criterion | Weight | Our answer |
|---|---|---|
| Working implementation | 25% | End-to-end CLI: generate → verify → eval → report |
| Accuracy & validation | 25% | Answers correct by construction + independent re-derivation + unambiguity guards + determinism + scorer sanity checks (oracle = 100%, random ≈ chance) |
| Meaningful variation | 20% | Families × dials × difficulty × styles; measured variation metrics |
| Originality & engineering | 15% | Plugin families, controlled experiments, automatic error taxonomy, cache + budget cap |
| Practical impact & clarity | 15% | Breaking-point curves, diagnosis, concrete improvement recommendations, targeted data generation |

---

## 2. Research basis (why these task families)

| Finding | Source | Consequence for us |
|---|---|---|
| Models score ~90% on simple chart QA, but GPT-4o is 84% on *descriptive* vs 47% on *reasoning* chart questions (humans 92/80) | CharXiv (charxiv.github.io) | Plain labelled charts test OCR. Use labels on/off pairs and reasoning questions |
| Top models fail at line-intersection counting (41–76%), circles touching, counting overlapping shapes (≥83% at 5 circles, ~0% at 6), grid rows/cols | BlindTest / "VLMs are blind" (vlmsareblind.github.io) | Geometry and counting families with fine-grained dials |
| Accuracy on counterfactual images (5-legged dog, 31-piece chess board) is 17%; 75.7% of answers are the memorized value; "double-check" prompting adds ~2 points | VLMBias / "VLMs are biased" (vlmsarebiased.github.io) | Counterfactual-pattern family; recommend data, not prompting |
| Leading models < 10% on realistic analog clocks | arXiv 2603.08011 | Clock family (stretch) |
| Geometric perception (angles, lengths, shapes) far below humans; LLM side is a bottleneck | VisOnlyQA (visonlyqa.github.io) | Geometry family; "info is in the encoder" framing for recommendations |

---

## 3. Task families (plugins)

Each family is one file in `vtf/families/`, self-registers, and can be toggled in `config.yaml`
or with `--families`. Adding a family = adding a file. No other code changes.

| # | Family | Capability | Dials | Priority |
|---|---|---|---|---|
| 1 | `charts` (bar, line, pie) | OCR vs perception, chart reasoning | value labels on/off, value closeness, number of items, orientation, label rotation, descriptive / reasoning / unanswerable questions | Must |
| 2 | `geometry` | Fine perception | line intersections (0–2), circles touching/overlapping (gap), length/angle comparison | Must |
| 3 | `counting` | Counting | disjoint / overlapping / nested shapes, count 3–12, grid rows/cols | Must |
| 4 | `counterfactual` | Prior/memory bias | non-standard boards, dice with odd pips, patterned grid with an anomalous cell (generic objects only, no real brands/flags) | Must |
| 5 | `clocks` | Orientation/angle reading | hand angles, numerals on/off, similar hand lengths | Should |
| 6 | `paths` | Line tracing / connectivity | number of lines, crossings | Stretch |

Dropped: table images (mostly OCR, already strong in models).

### Family interface

```python
class TaskFamily:
    name: str; capability: str; description: str
    def sample_dials(rng, item) -> dict                # item.difficulty: easy / medium / hard
    def generate(rng, dials, ctx) -> list[Task]         # one image -> several questions
    def verify(task, ctx) -> list[Check]                # guards + independent re-derivation
    def classify_error(task, parsed) -> str | None      # family-specific error types
```

### Task record (one JSON line per question)

`id, family, subtype, capability, difficulty, seed, dials, image, svg, questions[2 phrasings],
answer {type, value, tolerance, choices}, distractors {error_type: value}, pair {id, role}, meta`

---

## 4. Precise testing methodology

| Technique | Tells us |
|---|---|
| Accuracy vs one dial (others fixed or binned) | The exact **breaking point** |
| Labels on/off pairs | Reads text vs actually perceives |
| Counterfactual vs normal pairs | Memory bias |
| Two phrasings per question | Robustness / consistency |
| Low vs high image detail (API param) | Resolution-limited vs reasoning-limited |
| Unanswerable questions | Hallucination rate |
| Automatic error taxonomy (distractors known in advance) | *Why* it failed: off-by-one, biased answer, adjacent item, hallucination, format error |

### Recommendations output (per capability)
1. Breaking point (e.g. "counting fails beyond 6 overlapping objects")
2. Diagnosis (bias / resolution / OCR shortcut) from error types and paired tests
3. Concrete fix (high-detail/crop-zoom, counterfactual training data, unlabeled-chart training data…)
4. The factory generates targeted training data at the failing dial settings

---

## 5. Verification (accuracy & validation)

1. **Correct by construction:** answers computed from the generating data.
2. **Independent re-derivation:** charts also rendered as SVG; a separate parser recomputes answers from drawn geometry. Geometry answers computed analytically.
3. **Unambiguity guards:** reject near-ties, overlapping labels, hidden objects, too-small slices.
4. **Determinism:** same seed ⇒ identical image hash.
5. **Scorer sanity:** oracle model must score 100%, random model ≈ chance, majority baseline reported.

---

## 6. Architecture

```
vtf/
  core/        task.py, family.py (base + registry), rng.py, render.py (shared matplotlib helpers)
  families/    charts.py, geometry.py, counting.py, counterfactual.py, clocks.py, paths.py
  verify/      runner (guards, re-derivation, determinism)
  models/      base, offline (oracle/random/majority), openai adapter, cache, budget
  scoring/     normalize, score, error taxonomy
  report/      HTML report
  cli.py       vtf families | generate | verify | eval | report
config.yaml    families on/off, counts, dials, models, budget
tests/         pytest
```

Output layout: `out/<dataset>/tasks.jsonl, images/, svg/, verification.jsonl, results/<model>.jsonl, report/index.html`

---

## 7. Roadmap

**Status:** M1 done (5 Dec). M2 done (6 Dec): 4 families, 16 subtypes, 237/237 tasks verified; verifiers catch 100% of deliberately corrupted answers. M3 done (6 Dec): gpt-6-luna and gpt-6.1-terra on three datasets (main, extreme stress, counting sweep), plus low-res and reasoning settings; $0.39 of the $1 cap spent. M4 done (6 Dec): `vtf report` builds one self-contained HTML report across all datasets (findings, capability heatmap, breaking points, paired experiments, error types, recommendations, failure gallery, validation and variation evidence). Generalised (6 Dec): `pip install .` gives a `vtf test --model <provider>:<model>` tool for any provider, ready-made suites, plugin families. Phase 5 (clocks, paths) skipped to protect the submission. M6 done (6 Dec): README, samples/, docs/TECHNICAL.md, fresh-clone test.

| Phase | Time | Work | Checkpoint |
|---|---|---|---|
| 0 · Setup | 5 Dec 21:30–22:00 | Package, venv, config, structure | `vtf --help` runs |
| 1 · Core + charts (no API) | 22:00–01:30 | Task format, registry, seeded RNG, charts family, scorer, offline baselines, basic report, tests | **M1:** generate → verify → eval (offline) → report; oracle 100%, random ≈ chance |
| Sleep | 01:30–08:00 | | |
| 2 · Families + verification | 6 Dec 08:00–12:00 | geometry, counting, counterfactual; SVG re-derivation, guards, determinism | **M2:** 4 families, all tasks pass checks. Fallback: 3 families |
| 3 · Live evaluation | 12:00–14:00 | OpenAI adapter + cache + budget cap; ~30-call pilot; full run gpt-4o-mini (300–500 calls); stronger model on subset; low/high detail | **M3:** real results, spend reported |
| 4 · Analysis + report | 14:00–17:00 | Breaking-point curves, paired effects, error taxonomy, failure gallery, recommendations, variation metrics | **M4:** judge-ready HTML report |
| 5 · Stretch | 17:00–19:00 | clocks, then paths (cut if behind) | |
| 6 · Submission | 19:00–22:00 | README, setup (fresh-clone test), samples, validation evidence, technical write-up | **Submit by 22:00** |

### Standing rules
- **Budget:** cost estimate before any paid call; responses cached; hard cap in config.
- **Disk:** small PNGs, a few hundred tasks, nothing heavy.
- **Commits:** at every checkpoint, so a working version always exists.
- **Cut rules:** a slip removes features, never the submission.

### Submission checklist
- [ ] Source code
- [ ] Setup instructions
- [ ] Sample outputs
- [ ] Validation evidence
- [ ] Brief technical explanation
