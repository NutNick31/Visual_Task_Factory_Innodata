# Visual Task Factory: technical write-up

**Challenge 2, Visual Task Factory.** Generate synthetic images and visual questions, verify the answers independently, evaluate multimodal models, and show where they succeed or struggle.

## 1. Approach

The research literature shows the same pattern repeatedly. Vision-language models describe images well but fail at low-level perception: counting, line intersections, overlap, reading values off charts. They also often report what they expect an object to look like rather than what is drawn. Real-image benchmarks struggle to isolate these failures: labels are noisy, difficulty is uncontrolled, and images may have leaked into training data.

We therefore draw every image from code. Each task family exposes **dials**, the factors that plausibly cause failure. A difficulty level (easy → extreme) sets the dial ranges. Because the dials are recorded with each task, accuracy can be read off as a function of the cause rather than as one opaque score.

| Family | Subtypes | Dials (examples) |
|---|---|---|
| charts | bar, line, pie | number of categories (up to 16), gap between compared values (down to 0.8% of the axis), printed values on/off, unanswerable questions |
| geometry | intersections, circles, length, inside | crossings, gap or overlap between circles, length ratio, dot distance from an outline |
| counting | disjoint, rings, nested, grid | 4–28 objects, overlap, nesting, grid size, distractor shapes |
| counterfactual | board, dice, traffic, star, pattern | a familiar object with its count edited, paired with the unedited control |

Families are plugins: one file with `sample_dials`, `generate`, `verify` and distractors, registered by a decorator. External families load through `--plugin` (see `examples/stripes_family.py`).

### Research basis

Each family targets a weakness reported in published work.

| Finding | Source | Family it motivates |
|---|---|---|
| Models score about 90% on simple chart QA, but GPT-4o gets 84% on descriptive and 47% on reasoning chart questions (humans 92% and 80%) | CharXiv (charxiv.github.io) | charts: printed values on/off, reasoning questions |
| Top models fail at counting line intersections (41–76%), judging whether circles touch, counting overlapping shapes and counting grid rows and columns | "VLMs are blind" (vlmsareblind.github.io) | geometry, counting |
| On counterfactual images (a five-legged dog, a chess board with an edited square count) accuracy is 17%, and 75.7% of answers give the familiar value; asking the model to double-check adds about 2 points | "VLMs are biased" (vlmsarebiased.github.io) | counterfactual |
| Geometric perception (angles, lengths, shapes) is far below human level | VisOnlyQA (visonlyqa.github.io) | geometry |

## 2. Generation

* **Seeding.**
  * Each item's seed is `sha256(master seed, family, index)`, so any single item can be regenerated in isolation.
  * Matplotlib state is reset before every figure, and file metadata and SVG ids are fixed. The result: the same seed gives byte-identical files across processes.
* **Questions.**
  * Each task has two phrasings and a typed answer: `number` with tolerance, `count`, `label` with choices, `yesno`, or `none` for unanswerable.
  * Each records its dials and its **distractors**, the plausible wrong answers (the adjacent month, the highest bar instead of the asked one, the memorised count). Distractors let every wrong answer be classified automatically.
* **Controlled pairs.**
  * Charts are rendered with and without printed values (same data).
  * Counterfactual items come as control and edited pairs.
  * Each task has two question wordings.
  * The same tasks can be asked at low image resolution or with reasoning on.

## 3. Verification

| Check | Method |
|---|---|
| Independent re-derivation | Separate code recomputes the answer from the generating data |
| Rendered-image re-derivation | Bar heights, line points and pie angles are measured back out of the SVG. Counts come from run-length connected components on the PNG. Board squares and grid lines from scan lines. Star tips from a radial profile. Overlap of circles from blob connectivity |
| Unambiguity guards | Minimum margin between compared values, no overlapping labels, clearance between a dot and an outline, a ≥3 px gap or overlap between circles, a minimum line separation, pie slices ≥4% |
| Determinism | Every item is regenerated from its seed; the image hash must match |
| Do the checks work? | Every answer in the main set was deliberately corrupted and re-verified: **309 of 309 caught** |
| Is the scorer right? | Oracle must score 100%, random must sit at the computed chance level, plus a most-common-answer baseline |

548 of 550 tasks passed. The two failures were extreme-level circle images in which two circles meant to be separate formed one connected blob in the rendered pixels; the pixel check caught them and they were excluded automatically. The verification log is written per task (`verification.jsonl`), so any answer can be audited.

## 4. Evaluation

* **Model adapters** need only describe a request and parse a response. A shared base class handles:
  * a disk response cache, so a repeated question is free;
  * a persistent spending ledger that reserves each call's worst-case cost before sending it, so the cap cannot be crossed;
  * a call cap for models with unknown prices;
  * retries with backoff;
  * API keys taken from the command line, environment or `.env`, never written out.
* **Supported providers:** OpenAI (Responses API), any OpenAI-compatible server (OpenRouter, Groq, Together, Fireworks, Mistral, xAI, Ollama, LM Studio, vLLM), Anthropic, Gemini, LiteLLM, or a plain Python function.
* **Scoring.**
  * The scorer extracts the final `ANSWER:` line and normalises numbers, number words, months, labels and refusals.
  * It applies the answer's tolerance, then assigns an error type: from the distractors, or `off_by_one`, `hallucination`, `false_refusal`, `format_error`.
* **Analysis.**
  * Accuracy comes with Wilson 95% intervals.
  * Results are broken down per subtype × difficulty.
  * A breaking point is the first level below 75%.
  * The counting curve is plotted against the true number of objects.
  * The paired experiments report how many tasks each change *fixed* and *broke*.

## 5. Results (gpt-6-luna and gpt-6.1-terra, $0.39 in total)

| Setting | Main set (321) | Stress set (182) | Counting sweep (45) |
|---|---|---|---|
| gpt-6.1-terra | 99.4% | 96.7% | 57.8% |
| gpt-6.1-terra + reasoning | – | – | 100% |
| gpt-6-luna | 86.0% | 70.3% | 24.4% |
| gpt-6-luna + reasoning (2000-token cap) | – | 94.0% | – |
| gpt-6-luna + reasoning (400-token cap) | – | 87.4% | – |
| gpt-6-luna, low resolution | 84.4% | – | – |
| random guessing / chance level | 16.2% / 16.6% | 14.3% / 12.6% | 4.4% / 2.4% |

Findings:
1. **Counting is the strong model's limit.** It is perfect up to 12 objects, then scores 50% at 13–16 and 22% at 17–20, and every miss is an over-count.
2. **Reasoning repairs perception errors.** It brings both models close to perfect, at about twice the cost per question.
3. **Reasoning needs an adequate output budget.** At 400 tokens, 9% of luna's answers were cut off mid-thought. That would have been misread as "reasoning hurts geometry" had we not inspected the empty answers.
4. **Answering from memory has mostly gone** for generic objects: terra is unaffected by edits, while luna's few errors on edited objects all gave the memorised count.
5. **Resolution is a targeted, not a general, bottleneck:** about −2 points overall, but −25 on scattered-object counting and −17 on length comparison.

From these results the report generates per-weakness recommendations: diagnosis, a fix the data supports, and a `vtf generate` command at the breaking point for targeted training or evaluation data.

## 6. Variation

Across the main set:
* 4 families, 16 subtypes and 33 question templates;
* 260+ distinct dial values;
* answer spread of 0.90–0.99 normalised entropy per template; a template's most common answer is right 24–43% of the time, depending on the family;
* no exact duplicate images outside the counterfactual controls, which repeat on purpose.

A near-duplicate is a pair that looks alike under a 256-bit perceptual hash **and** asks the same question with the same answer: 4 such pairs outside the counterfactual controls. Look-alike pairs with different answers are deliberate minimal pairs.

## 7. Limitations and next steps

* **Small cells.** Subtype-level cells are small (3–12 tasks); differences under about 20 points are indicative.
* **Two models, one provider.** The other adapters are tested against a fake server, not yet live.
* **Synthetic only.** The images measure perception skills in isolation, not real-photo understanding.
* **Next:**
  * analog clocks and path tracing (both well documented as model weaknesses);
  * larger suites for tighter intervals;
  * a public leaderboard, which the shared seed makes possible.
