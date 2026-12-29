"""Post-hoc influence audit for the archived model pilot (CPU, no inference)."""
import argparse
import json
import math
from pathlib import Path

from judgecal import choose_threshold, logistic, metrics, predict, round_report

# Replay the fixed grids in model_eval.pilot and judgecal.choose_threshold.
TEMPERATURES = (.25, .5, 1., 2., 4., 8., 16.)
THRESHOLDS = (.5, .51, .52, .55, .6, .65, .7, .8, .9)
ARCHIVE = Path(__file__).resolve().parent / "results" / "model-results.json"


def model_records(rows, temperature):
    records = []
    for row in rows:
        x, y = row["x"], row["y"]  # both already in canonical A coordinates
        p = logistic((x + y) / 2 / temperature)
        a, b = predict(logistic(x)), predict(logistic(y))
        records.append(dict(id=row["id"], family=row["family"], gold=row["gold"],
                            p=p, choice=predict(p), confidence=max(p, 1-p),
                            consistent=a == b, orientation_a=a, orientation_b=b))
    return records


def nll(rows, temperature):
    return sum(-math.log(max(1e-15, r["p"] if r["gold"] == "A" else 1-r["p"]))
               for r in model_records(rows, temperature)) / len(rows)


def temperature_fit(rows):
    return min(TEMPERATURES, key=lambda t: nll(rows, t))


def validate_splits(train, dev):
    ids, families = set(), []
    for rows in (train, dev):
        if not rows:
            raise ValueError("train and dev must both contain pairs")
        seen = set()
        for row in rows:
            if (not isinstance(row["id"], str) or not row["id"]
                    or row["id"] in ids or not isinstance(row["family"], str)
                    or not row["family"] or row["gold"] not in ("A", "B")
                    or any(not isinstance(row[k], (int, float))
                           or not math.isfinite(row[k]) for k in ("x", "y"))):
                raise ValueError("invalid archived pair or duplicate ID")
            ids.add(row["id"])
            seen.add(row["family"])
        families.append(seen)
    if len(families[0]) < 2 or families[0] & families[1]:
        raise ValueError("need at least two train families and disjoint train/dev")


def diagnose(archive):
    """Explain the existing fit; do not inspect the held-out test split."""
    train = archive["splits"]["train"]
    dev = archive["splits"]["dev"]
    validate_splits(train, dev)
    fitted = temperature_fit(train)
    if fitted != archive["temperature"]:
        raise ValueError("archived temperature does not match the replay")

    groups = []
    for name in sorted({r["family"] for r in train}):
        group = [r for r in train if r["family"] == name]
        remaining = [r for r in train if r["family"] != name]
        rec = model_records(group, 1.)
        groups.append(dict(family=name, pairs=len(group),
                           correct=sum(r["choice"] == r["gold"] for r in rec),
                           nll_unscaled=nll(group, 1.),
                           nll_fitted=nll(group, fitted),
                           temperature_without_family=temperature_fit(remaining)))

    dev_records = model_records(dev, fitted)
    threshold = choose_threshold(dev_records)
    if threshold != archive["threshold"]:
        raise ValueError("archived threshold does not match the replay")
    curve = []
    for t in THRESHOLDS:
        m = metrics(dev_records, t)
        curve.append(dict(threshold=t, coverage=m["coverage"],
                          selective_risk=m["selective_risk"]))

    return round_report(dict(
        train_pairs=len(train), dev_pairs=len(dev),
        fitted_temperature=fitted, selected_threshold=threshold,
        train_nll_unscaled=nll(train, 1.),
        train_nll_fitted=nll(train, fitted), train_families=groups,
        dev_min_confidence=min(r["confidence"] for r in dev_records),
        dev_correct=sum(r["choice"] == r["gold"] for r in dev_records),
        dev_curve=curve,
        dev_distinct_operating_points=len({(r["coverage"], r["selective_risk"])
                                           for r in curve}),
    ))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args(argv)
    archive = json.loads(args.archive.read_text(encoding="utf-8"))
    print(json.dumps(diagnose(archive), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
