"""Reproduce the submitted V10, then attach V6 RuBERT probabilities for Services."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_v9 import ROOT, pipeline


def build(data, scores_path):
    with ZipFile(ROOT / "avito_v10_input.zip") as archive:
        original = json.loads(archive.read("avito_v10_input.json"))
    with (ROOT / "v10/answer.csv").open(encoding="utf-8", newline="") as stream:
        submitted = {r["chat_id"]: r["target_price"] for r in csv.DictReader(stream)}
    with scores_path.open(encoding="utf-8") as stream:
        scores = [json.loads(line) for line in stream if line.strip()]
    votes = {r["chat_id"]: r for r in scores}
    assert len(votes) == len(scores) == 1145
    env = pipeline(data)
    rank = env["score_file"](ROOT / "v6_gpu/v6_scores.npz")
    groups = {}
    for split in env["infer"]:
        frame = env["price_groups"](split, rank)
        for i, g in frame[frame.cat == "Services"].groupby("chat", sort=False):
            g = g.sort_values("ranker", ascending=False, kind="stable")
            dist = dict(zip(g.price, map(float, g.ranker)))
            assert sum(dist.values()) <= 1.00001
            groups[i] = dist
    source = {
        i: (k, cat, m, gold)
        for k, examples in env["splits"].items()
        for i, cat, m, gold in examples
    }
    held = {m for k, cat, m, g in source.values() if k != "fit"}
    records = []
    for row in original:
        k, cat, i = row["split"], row["category"], row["id"]
        if cat != "Services" and k == "fit":
            continue
        split, vertical, messages, gold = source[i]
        assert (k, cat, row.get("gold")) == (split, vertical, gold)
        if k == "fit":
            assert messages not in held and row["messages"] == list(map(list, messages))
            records.append(row)
            continue
        base = row["base"]
        if i in votes:
            vote = votes.pop(i)
            p = vote["scores"]
            assert vote["split"] == k and set(p) == {"NONE", *row["prices"]}
            assert abs(sum(p.values()) - 1) < 1e-4 and all(
                0 <= v <= 1 for v in p.values()
            )
            winner = max(p, key=p.get)
            if p[winner] >= 0.9:
                base = winner
        item = dict(id=i, category=cat, split=k, base=base)
        if k != "test":
            item["gold"] = gold
        if cat == "Services" and i in groups:
            dist = groups[i]
            prices = list(dist)[:12]
            if base != "NONE" and base not in prices:
                prices[-1] = base
            assert all(
                p in dist and any(not side and p in text for side, text in messages)
                for p in prices
            )
            item.update(
                messages=messages, prices=prices, rubert={p: dist[p] for p in prices}
            )
        records.append(item)
    assert not votes and len({r["id"] for r in records}) == len(records)
    assert {r["id"]: r["base"] for r in records if r["split"] == "test"} == submitted
    print("Контроль V10 пройден", len(submitted))
    print(
        "Services",
        Counter(
            (r["split"], "prices" in r) for r in records if r["category"] == "Services"
        ),
    )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Запустите из корня проекта")
    blob = json.dumps(
        build(args.data, args.scores), ensure_ascii=False, separators=(",", ":")
    ).encode()
    with ZipFile(ROOT / "avito_v11_input.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("avito_v11_input.json", blob)
