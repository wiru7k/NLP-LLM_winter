"""Build the private Kaggle input for V14 from frozen, automatically produced predictions."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from sklearn.feature_extraction.text import TfidfVectorizer

from prepare_v9 import pipeline

TARGET = ("Services", "Realty")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def normalized(r):
    text = " ".join(
        ("продавец " if side else "клиент ") + t for side, t in r["messages"]
    )
    text = re.sub(r"<[^>]*-#\d+>", " ", text)
    return re.sub(r"\d+(?:[., ]\d+)*", " сумма ", text)


def examples_for(fit, selected):
    # Retrieve one positive and one negative example, from fit only.
    examples = {}
    seen = {tuple(map(tuple, r["messages"])) for r in selected}
    for cat in TARGET:
        queries = [r for r in selected if r["cat"] == cat]
        corpus = [
            r
            for r in fit
            if r["cat"] == cat
            and sum(len(t) for _, t in r["messages"]) <= 300
            and any(
                not side and re.search(r"\d", re.sub(r"<[^>]*>", "", t))
                for side, t in r["messages"]
            )
        ]
        assert all(
            r["split"] == "fit" and tuple(map(tuple, r["messages"])) not in seen
            for r in corpus
        )
        for positive in (True, False):
            pool = [r for r in corpus if (r["gold"] != "NONE") == positive]
            assert pool
            vec = TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2
            )
            matrix = vec.fit_transform(map(normalized, pool))
            similarity = vec.transform(map(normalized, queries)) @ matrix.T
            for q, idx in zip(queries, similarity.argmax(axis=1).A1):
                demo = pool[int(idx)]
                q["demos"].append(demo["id"])
                examples[demo["id"]] = {
                    "messages": demo["messages"],
                    "answer": demo["gold"],
                }
    return examples


def build(data, scores_path):
    with ZipFile("avito_v13_input.zip") as z:
        records = json.loads(z.read("avito_v13_input.json"))
    fit = [r for r in records if r["split"] == "fit"]
    rows = [r for r in records if r["split"] != "fit"]
    by_id = {r["id"]: r for r in rows}
    assert len(by_id) == len(rows) == 9949 and not {r["id"] for r in fit}.intersection(
        by_id
    )
    scores = {}
    with scores_path.open(encoding="utf8") as file:
        for line in file:
            item = json.loads(line)
            i = item["chat_id"]
            assert i not in scores and item["base"] == by_id[i]["base"]
            scores[i] = item
    assert scores.keys() == by_id.keys()
    for version in ("v11_long", "v13_units"):
        for edit in read(Path(version) / "changes.csv"):
            i = edit["chat_id"]
            if version == "v11_long":
                assert by_id[i]["base"] == edit["hybrid"]
            else:
                assert by_id[i]["base"] == edit["before"]
                by_id[i]["base"] = edit["after"]
    test = {r["id"]: r["base"] for r in rows if r["split"] == "test"}
    assert test == {
        r["chat_id"]: r["target_price"] for r in read(Path("v13_units/answer.csv"))
    }
    previous = {r["chat_id"]: r["target_price"] for r in read(Path("v10/answer.csv"))}
    assert test.keys() == previous.keys()
    env = pipeline(data)
    scores6 = env["score_file"](Path("v6_gpu/v6_scores.npz"))
    rank = {}
    for split in env["infer"]:
        frame = env["price_groups"](split, scores6)
        for i, g in frame[frame.cat.isin(TARGET)].groupby("chat", sort=False):
            rank[i] = dict(zip(g.price, map(float, g.ranker)))
    result = []
    review = []
    for r in rows:
        i = r["id"]
        x = scores[i]
        item = {k: v for k, v in r.items() if k != "messages"}
        result.append(item)
        if r["cat"] not in TARGET:
            continue
        prices = rank.get(i, {})
        top = max(prices.values(), default=0.0)
        # Selection is independent of dev and val labels.
        if r["base"] == "NONE" and max(x["qa"], x["offer"], top) < 0.05:
            continue
        ordered = [r["base"], *sorted(prices, key=prices.get, reverse=True)]
        if x["qa"] >= 0.05 or not prices:
            ordered.insert(1, x["price"])
        choices = list(
            dict.fromkeys(p for p in ordered if p != "NONE" and p.strip() == p and p)
        )[:10]
        if not choices:
            continue
        assert all(
            any(not side and p in t for side, t in r["messages"]) for p in choices
        )
        item.update(
            messages=r["messages"],
            prices=choices,
            demos=[],
            qa=x["qa"],
            offer=x["offer"],
            reader=x["price"],
            rank={p: prices.get(p, 0.0) for p in choices},
        )
        review.append(item)
    examples = examples_for(fit, review)
    assert not examples.keys() & by_id.keys()
    print(
        "review",
        Counter((r["split"], r["cat"]) for r in review),
        "examples",
        len(examples),
    )
    for k in ("dev", "val"):
        for cat in TARGET:
            errors = [
                r
                for r in result
                if r["split"] == k and r["cat"] == cat and r["gold"] != r["base"]
            ]
            reachable = [
                r
                for r in errors
                if "prices" in r and r["gold"] in ["NONE", *r["prices"]]
            ]
            print(k, cat, "reachable", len(reachable), "of", len(errors))
    return dict(rows=result, examples=examples, previous=previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    pack = build(args.data, args.scores)
    with ZipFile("avito_v14_input.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "avito_v14_input.json",
            json.dumps(pack, ensure_ascii=False, separators=(",", ":")).encode(),
        )
