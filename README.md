# Judge Calibration
A reproducible position-bias and selective-confidence audit for pairwise answer evaluators.

- [Original synthetic dataset on Hugging Face](https://huggingface.co/datasets/hzjanuary/judge-calibration) (360 pairs, MIT).
- [Measured Qwen3-4B T4 pilot](results/qwen-t4-pilot.md) (20 pairs / 40 forward passes; 8 held-out test pairs, no generalization claim).

## Research question
Can evaluating both answer orders, then calibrating confidence on disjoint task families, mitigate order effects and produce useful abstention decisions? The first experiment is a **deliberately biased deterministic heuristic**, not a trained language model or a claim about any deployed judge.

## Reproduce
Python 3.11+; no dependencies or network access for the local experiment.

```sh
python judgecal.py --output results/local.json
python -m unittest discover -s tests -v
```

The original generator constructs 360 objective answer pairs, randomized canonical A/B placement, and independently sampled presentation styles. It does not use any benchmark completions. The 10 task families are disjoint: train (sum, sort, uppercase, count; 144 pairs), dev (reverse, minimum; 72), test (maximum, product, lowercase, unique; 144). Seed 20261225; SHA-256 and counts are in results/local.json. Every family contributes 36 examples. The weak heuristic uses observable token overlap, answer length and numeric-token presence, with an explicit +0.65 logit prior for displayed A. It never reads correctness labels or solves the task. The default run is fixed; seed and prior sensitivity options permit separate exploratory runs.

Reverse-order logits are mapped back to canonical A coordinates. Single-order uses the first logit, symmetrization averages both canonical logits, mathematically removing a constant additive position prior. A fixed-grid temperature minimizes train-only negative log-likelihood; an abstention threshold is chosen on dev only, minimizing risk subject to at least 35% dev coverage when feasible. No test labels tune either parameter.

## Recorded local result (Python 3.12)
All metrics are pair-level on 144 held-out pairs.

| Method | Accuracy* | Coverage | Accepted risk | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Always select displayed A | 48.61% | 100% | 51.39% | .514 | .514 |
| Single orientation | 59.03% | 100% | 40.97% | .220 | .179 |
| Symmetrized | 69.44% | 90.28% | 23.08% | .190 | .171 |
| Symmetrized + calibration | 69.44% | 90.28% | 23.08% | .163 | .162 |
| Selective (dev threshold .65) | 69.44% | 70.83% | 16.67% | .163 | .162 |

*Accuracy is unconditional argmax correctness (ties count as incorrect), before thresholding. Accepted-correct fraction after abstention is 59.03% for the final row. Coverage is the fraction accepted; ties never accepted. Risk = incorrect / accepted, undefined when none accepted. Brier = mean squared error of canonical-A probability against its binary truth; ECE uses ten equal-width canonical probability bins [0,.1), …, [.9,1], weighted by sample count; both include all pairs regardless of abstention. Raw orientation consistency means both calls identify the same canonical winner (including ties); raw flip rate counts different non-tied winners; tie disagreement is therefore not a flip. Raw heuristic consistency is 20.83%, flip rate 79.17% at the fixed prior. These metrics refer to raw calls, not the aggregated score; the symmetrized output is permutation invariant by construction. The published JSON rounds floating-point metrics to twelve decimal places for deterministic cross-runtime reporting (calculations and threshold selection are performed at full precision). The full risk/coverage curve and prior sensitivity are provided in JSON; the selected temperature is .5.

This is a controlled diagnostic. Task families contain simplified exact answers, answer formatting influences predictions, and the simulated prior is artificial. Four held-out families are insufficient for robust population inference. These results are neither a real LLM assessment nor a generalization claim.

## Optional open-weight model pilot
Open colab-pilot.ipynb on a GPU, or install the noted dependencies and run model_eval.py. The notebook embeds the same original source, does not write to any network service, and is deliberately capped at 20 pairs (40 measured forward passes). It scores the next-token logits of A and B, normalizing only over those two tokens; this conditional score is not the model's expressed confidence. The notebook records total A/B probability mass, pinned model revision, device, installed versions, dtype, CUDA peak allocated memory, synchronized forward latency, sample-level logits, and test metrics. Train/dev subsets remain disjoint. The local heuristic baseline is not a model evaluation; see the separate [measured T4 pilot](results/qwen-t4-pilot.md) for the independently checked model results and limitations.

### Verify the archived pilot (offline)

```sh
python verify_pilot.py
```

This read-only check reproduces the original fixed 20-pair cohort (including
ordered IDs, families and gold labels), validates both measurements for each
orientation, replays the train-only temperature and dev-only threshold, and
recomputes all archived test summaries. It reports descriptive latency and A/B
mass aggregates from the supplied artifact. It checks internal consistency,
not the authenticity of a GPU run, the independent correctness of recorded
logits, or any new model performance. No inference or new test-set tuning
occurs. CI verifies the frozen archive as well as the synthetic baseline.

Qwen3-4B-Instruct-2507 is Apache-2.0 ([model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)). No model weights are redistributed here.

## External benchmark limitations
[RewardBench 2](https://huggingface.co/datasets/allenai/reward-bench-2/blob/main/README.md) (Malik et al., 2025; [paper](https://arxiv.org/abs/2506.01937)) is relevant for independent evaluation, but its dataset card identifies ODC-BY with research/education intent and separate third-party output terms. No RewardBench examples are downloaded, included, or used for training/calibration. Any future evaluation must separately confirm applicable model-output terms and Ai2 responsible-use guidance, preserve attribution, and avoid redistributing restricted completions. Its native scoring protocol differs from the pairwise study here; do not compare the numbers directly.

MIT applies only to original project code, docs and generated synthetic fixtures.
