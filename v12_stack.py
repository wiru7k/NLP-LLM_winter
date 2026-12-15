"""Cross-fitted candidate scoring for Services using frozen V10 and V11 outputs."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def features(row, scores, price):
    q, r = scores["qwen"], scores["rubert"]
    x, y = q[price], r[price]
    texts = [t for side, t in row["messages"] if not side]
    return [
        x,
        y,
        x * y,
        abs(x - y),
        q["NONE"],
        1 - sum(r.values()),
        x - max((v for a, v in q.items() if a != price), default=0),
        y - max((v for a, v in r.items() if a != price), default=0),
        float(row["base"] == price),
        float(row["base"] == "NONE"),
        np.log1p(len(r)),
        np.log1p(len(texts)) / 3,
        np.log1p(sum(map(len, texts))) / 6,
        float(any(c.isalpha() or c == "₽" for c in price)),
        float(sum(price in text for text in texts) > 1),
    ]


def stack(rows, scores):
    index = [(i, p) for i, s in scores.items() for p in s["rubert"]]
    X = np.asarray([features(rows[i], scores[i], p) for i, p in index])
    ids = np.asarray([i for i, p in index])
    dev = np.array([i for i in scores if rows[i]["split"] == "dev"])
    y = np.array(
        [
            int(rows[i]["gold"] == p) if rows[i]["split"] == "dev" else -1
            for i, p in index
        ]
    )
    # Keep every price in the same dialogue in the same fold.
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=42)
    out = np.zeros(len(y))
    counts = np.zeros(len(y))
    for tr, va in cv.split(dev, [rows[i]["gold"] != "NONE" for i in dev]):
        train = np.isin(ids, dev[tr])
        predict = np.isin(ids, dev[va]) | (y < 0)
        model = LogisticRegression(C=1.0, max_iter=1000).fit(X[train], y[train])
        out[predict] += model.predict_proba(X[predict])[:, 1]
        counts[predict] += 1
    assert np.all(counts[y >= 0] == 5) and np.all(counts[y < 0] == 25)
    result = {i: {} for i in scores}
    for (i, p), v in zip(index, out / counts):
        result[i][p] = float(v)
    return result


def f1(rows, pred, split, cat):
    pairs = [
        (r["gold"], pred[i])
        for i, r in rows.items()
        if r["split"] == split and r["category"] == cat
    ]
    return (
        2
        * sum(g == p != "NONE" for g, p in pairs)
        / sum((g != "NONE") + (p != "NONE") for g, p in pairs)
    )


def main(source, out):
    with ZipFile("avito_v11_input.zip") as z:
        rows = {
            r["id"]: r
            for r in json.loads(z.read("avito_v11_input.json"))
            if r["split"] != "fit"
        }
    scores = {
        r["chat_id"]: r
        for r in map(json.loads, (source / "v11_scores.jsonl").read_text().splitlines())
    }
    assert set(scores) == {i for i, r in rows.items() if "rubert" in r}
    assert all(
        rows[i]["category"] == "Services" and rows[i]["rubert"] == s["rubert"]
        for i, s in scores.items()
    )
    baseline = {i: r["base"] for i, r in rows.items()}
    for c in read(Path("v11_long/changes.csv")):
        i = c["chat_id"]
        assert rows[i]["category"] == "Services" and int(c["tokens"]) > 1024
        baseline[i] = c["hybrid"]
    assert {i: p for i, p in baseline.items() if rows[i]["split"] == "test"} == {
        r["chat_id"]: r["target_price"] for r in read(Path("v11_long/answer.csv"))
    }
    probs = stack(rows, scores)

    def choose(threshold, margin):
        pred = baseline.copy()
        for i, dist in probs.items():
            top = max(dist, key=dist.get)
            old = baseline[i]
            if (
                dist[top] >= threshold + margin
                and dist[top] >= dist.get(old, 0) + margin
            ):
                pred[i] = top
            elif dist[top] < threshold - margin:
                pred[i] = "NONE"
        return pred

    # Select a threshold and abstention band using only out-of-fold dev predictions.
    trials = []
    for margin in (0.15, 0.075, 0.0):
        for t in (0.4, 0.35, 0.45, 0.3, 0.5):
            vals = [
                f1(rows, choose(t + d, margin), "dev", "Services")
                for d in (-0.04, 0.0, 0.04)
            ]
            trials.append((sum(vals) / 3, vals[1], margin, t))
    _, _, margin, t = max(trials)
    print("Selected from dev", t, margin)
    pred = choose(t, margin)
    report = []
    for name, p in [("V11_long", baseline), ("V12_stack", pred)]:
        for k in ("dev", "val"):
            f = {
                cat: f1(rows, p, k, cat)
                for cat in ("Goods", "Transport", "Realty", "Services")
            }
            changes = [
                i for i, r in rows.items() if r["split"] == k and p[i] != baseline[i]
            ]
            report.append(
                dict(
                    model=name,
                    split=k,
                    **f,
                    macro=sum(f.values()) / 4,
                    fixed=sum(rows[i]["gold"] == p[i] for i in changes),
                    broken=sum(rows[i]["gold"] == baseline[i] for i in changes),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    passed = all(report[j + 2]["Services"] > report[j]["Services"] for j in (0, 1))
    print(
        "Improved on both splits",
        passed,
        "test differences",
        sum(r["split"] == "test" and pred[i] != baseline[i] for i, r in rows.items()),
    )
    if passed:
        with (out / "answer.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["chat_id", "target_price"])
            writer.writerows(
                (i, p) for i, p in pred.items() if rows[i]["split"] == "test"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, default=Path("v12"))
    args = parser.parse_args()
    main(args.source, args.out)
