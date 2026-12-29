# Qwen3-4B judge calibration — T4 pilot, 2026-12-25

Measured with the pinned [Colab notebook](../colab-pilot.ipynb) at source commit `4ba910157cd69f4124172d27972fe944ecbc9abf` on Tesla T4, FP16, model Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Twenty pairs, two per family: eight train, four dev and eight family-held-out test. Each pair evaluated in both orientations (40 timed next-token forward passes plus one warmup). No text decoding, fine-tuning, or real-world human preference data.

| Test method | Accuracy | Orientation consistency | Coverage | Brier | ECE |
|---|---:|---:|---:|---:|---:|
| single | 100% | 100% | 100% | 8.302e-12 | 0.000001068 |
| sym | 100% | 100% | 100% | 2.414e-12 | 6.161e-7 |
| calibrated | 100% | 100% | 100% | 0.007944 | 0.07260 |
| selective | 100% | 100% | 100% | 0.007944 | 0.07260 |

The model judged all eight test pairs correctly in both orientations. There was no observed order flip in this tiny test, so symmetrization does not demonstrate an accuracy improvement. Fitting temperature 8 on train and choosing threshold 0.5 on dev did **not** improve held-out calibration: empirical ECE worsened from 0.000000616 (unscaled symmetrized) to 0.0726, Brier from 2.41e-12 to 0.00794, and selection abstained on none. Do not deploy this temperature as a default or infer general calibration from eight easy synthetic tasks. Baseline confidence is a next-token conditional probability restricted to labels A/B, not a verbal confidence score or correctness guarantee.

Median synchronized forward-pass latency 61.96 ms, peak allocated CUDA memory 7.54 GiB; excludes tokenization, download, and generation/decoding. All-label A/B token probability mass minimum 0.999752 and mean 0.999992 across 40 passes. These are measured pilot characteristics, not end-to-end serving benchmarks.

See [raw pair results and metadata](model-results.json) and the [original synthetic dataset](https://huggingface.co/datasets/hzjanuary/judge-calibration). Next: freeze a more difficult, independent evaluation with ambiguous/conflicting answers and legitimately licensed preference judgments, retain a separate calibration split, and compare uncertainty quality with bootstrap intervals before drawing conclusions.

## Post-hoc calibration influence diagnostic (2026-12-29)

Replay only the eight training and four development pairs from the unchanged
[archived logits at the pilot commit](https://github.com/hzjanuary/judge-calibration/blob/9527d56dac0be7293af743631bbe7c519a92e768/results/model-results.json),
without model inference:

```sh
python pilot_diagnostic.py
```

The script reconstructs the mean of the two canonical-A logit differences
and uses the same clipped negative log-likelihood (NLL) and temperature grid
(0.25, 0.5, 1, 2, 4, 8, 16) as the original model pilot. The all-training fit
reproduces temperature 8 and mean NLL **1.675343 at T=1 → 0.403806 at T=8**.
Both incorrect training pairs belong to the sum family. The post-hoc
leave-one-training-family-out calculation refits on the other six training
pairs, not on dev or test:

| Train family | Correct / pairs | NLL T=1 | NLL T=8 | Temperature omitting family |
|---|---:|---:|---:|---:|
| count | 2/2 | 0.004515 | 0.315709 | 8 |
| sort | 2/2 | ~3.07e-12 | 0.035607 | 8 |
| sum | 0/2 | 6.696859 | 1.197512 | 0.25 |
| uppercase | 2/2 | ~1.67e-9 | 0.066395 | 8 |

Omitting the sum family is the only split that changes the chosen
temperature, to the bottom of the grid. This exposes sensitivity to just two
observations; it is **not** a recommendation to omit difficult examples or to
replace the original fit.

All four dev predictions are correct and the minimum conditional A/B
confidence at T=8 is 0.961893. Every candidate threshold
(0.50, 0.51, 0.52, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90) produces the same
observed coverage (1.0) and selective risk (0.0): exactly **one distinct
operating point**. The reported 0.5 threshold is the selector's final
smallest-threshold tie-break, not discriminating evidence for a useful
abstention policy. Future calibration should pre-freeze independent,
more challenging train/dev families, without using test labels to choose
parameters.

This descriptive diagnostic preserves the original splits, fitted
temperature, threshold and all archived results, and does not inspect
test records or change the held-out conclusions above. It measures neither
generalization nor deployed correctness probability.
