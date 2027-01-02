"""Verify the fixed archived T4 pilot without running the model or tuning test labels."""
import argparse
import json
import math
import statistics
from pathlib import Path

from judgecal import SEED, dataset, logistic, metrics, predict, choose_threshold
from model_eval import MODEL, REVISION, PER_FAMILY
from pilot_diagnostic import ARCHIVE, temperature_fit


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(rows, method, temperature):
    out = []
    for row in rows:
        x, y = row["x"], row["y"]
        z = x if method == "single" else (x + y) / 2
        p = logistic(z / temperature)
        a, b = predict(logistic(x)), predict(logistic(y))
        out.append(dict(p=p, gold=row["gold"], choice=predict(p),
                        confidence=max(p, 1-p), consistent=a == b,
                        orientation_a=a, orientation_b=b))
    return out


def verify(report):
    require(report["model"] == MODEL and report["revision"] == REVISION
            and type(report["seed"]) is int and report["seed"] == SEED
            and type(report["per_family"]) is int and report["per_family"] == PER_FAMILY
            and report["device"] == "Tesla T4" and report["dtype"] == "float16",
            "unexpected pilot configuration")
    require(report["confidence_definition"] ==
            "conditional next-token probability over labels A/B only",
            "unexpected confidence definition")
    require(type(report["peak_allocated_bytes"]) is int
            and report["peak_allocated_bytes"] > 0, "invalid peak memory")
    require(all(isinstance(report[k], str) and report[k]
                for k in ("python", "torch", "transformers")), "missing runtime metadata")
    splits = report["splits"]
    expected = dataset()
    require(set(splits) == set(expected), "unexpected archive splits")
    latencies, masses = [], []
    for split, originals in expected.items():
        counts, chosen = {}, []
        for pair in originals:
            counts[pair.family] = counts.get(pair.family, 0) + 1
            if counts[pair.family] <= PER_FAMILY:
                chosen.append(pair)
        rows = splits[split]
        require(isinstance(rows, list) and len(rows) == len(chosen),
                f"{split}: incomplete or extra pairs")
        for row, original in zip(rows, chosen):
            require((row["id"], row["family"], row["gold"]) ==
                    (original.id, original.family, original.gold),
                    f"{split}: unexpected pair identity, order or gold")
            require(all(number(row[k]) for k in ("x", "y")), "invalid logit")
            require(number(row["x"] + row["y"]), "overflowing combined logits")
            for key, values in (("latency_s", latencies), ("ab_token_mass", masses)):
                v = row[key]
                require(isinstance(v, list) and len(v) == 2
                        and all(number(i) and i > 0 for i in v),
                        f"invalid {key}")
                if key == "ab_token_mass":
                    require(all(i <= 1 for i in v), "token mass exceeds one")
                values.extend(v)
    # Reproduce the original train-only and dev-only choices; test is never fit.
    fitted = temperature_fit(splits["train"])
    selected = choose_threshold(records(splits["dev"], "sym", fitted))
    require(number(report["temperature"]) and report["temperature"] == fitted
            and number(report["threshold"]) and report["threshold"] == selected,
            "archived calibration choices disagree with replay")
    methods = (
        ("single", "single", 1., 0.),
        ("sym", "sym", 1., 0.),
        ("calibrated", "sym", fitted, 0.),
        ("selective", "sym", fitted, selected),
    )
    require(set(report["test"]) == {r[0] for r in methods}, "unexpected test methods")
    for name, method, t, th in methods:
        actual = metrics(records(splits["test"], method, t), th)
        stored = report["test"][name]
        require(set(stored) == set(actual), f"{name}: unexpected metric fields")
        for key, value in actual.items():
            observed = stored[key]
            if value is None:
                equal = observed is None
            elif type(value) is int:
                equal = type(observed) is int and observed == value
            else:
                equal = number(observed) and math.isclose(observed, value,
                                                          rel_tol=1e-9, abs_tol=1e-15)
            require(equal, f"{name}: inconsistent {key}")
    return dict(pairs=sum(map(len, splits.values())), forward_passes=len(latencies),
                median_forward_s=statistics.median(latencies),
                ab_mass_min=min(masses), ab_mass_mean=statistics.mean(masses),
                peak_allocated_bytes=report["peak_allocated_bytes"],
                temperature=fitted, threshold=selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    try:
        result = verify(json.loads(args.archive.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError, OverflowError) as exc:
        parser.exit(1, f"Archive verification failed: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
