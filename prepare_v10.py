"""Pack candidate-bearing fit chats and the unchanged V9 review cohort for Kaggle."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from prepare_v9 import ROOT, pipeline


def build(data):
    env = pipeline(data)
    with ZipFile(ROOT / "avito_v9_input.zip") as archive:
        evaluation = json.loads(archive.read("avito_v9_input.json"))
    with (ROOT / "v8/answer.csv").open(encoding="utf-8-sig", newline="") as stream:
        base = {r["chat_id"]: r["target_price"] for r in csv.DictReader(stream)}
    assert base == {r["id"]: r["base"] for r in evaluation if r["split"] == "test"}
    split = env["splits"]
    held = {m for k in ("dev", "val", "test") for _, _, m, _ in split[k]}
    held_ids = {row["id"] for row in evaluation}
    assert len(held_ids) == len(evaluation) == 9949
    fit = []
    skipped = Counter()
    for i, cat, m, gold in split["fit"]:
        if m in held or i in held_ids:
            skipped["overlap"] += 1
            continue
        prices = list(dict.fromkeys(m[n][1][a:b] for n, a, b in env["options"](m)))
        if not 1 <= len(prices) <= 12:
            skipped["no_price" if not prices else "too_many"] += 1
            continue
        if gold != "NONE" and gold not in prices:
            skipped["unreachable"] += 1
            continue
        fit.append(dict(id=i, category=cat, messages=m, prices=prices, gold=gold, split="fit"))
    source = {i: (cat, m, g) for k in ("dev", "val", "test") for i, cat, m, g in split[k]}
    for r in evaluation:
        cat, m, g = source[r["id"]]
        assert r.get("gold") == g and r["category"] == cat
        if "choices" in r:
            assert r["messages"] == list(map(list, m))
            r["prices"] = [p for p, _ in r.pop("choices")]
            assert all(any(not side and p in s for side, s in m) for p in r["prices"])
    print("fit", len(fit), Counter((r["category"], r["gold"] == "NONE") for r in fit))
    print("skipped", skipped)
    return fit + evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the repository root")
    records = build(args.data)
    content = json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode()
    with ZipFile(ROOT / "avito_v10_input.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("avito_v10_input.json", content)
