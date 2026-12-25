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
