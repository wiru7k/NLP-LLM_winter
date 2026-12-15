"""Reproduce the original splits and V11 Long predictions for the V13 notebook."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def build(data):
    cache = json.loads(Path(".avito_runs/avito_scores.json").read_text())
    for name, digest in cache["sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == digest
    with ZipFile("avito_v11_input.zip") as z:
        old = json.loads(z.read("avito_v11_input.json"))
    base = {r["id"]: r["base"] for r in old if r["split"] != "fit"}
    for c in read(Path("v11_long/changes.csv")):
        i = c["chat_id"]
        assert base[i] == c["v10"] and int(c["tokens"]) > 1024
        base[i] = c["hybrid"]
    train = {r["chat_id"]: r for r in read(data / "train.csv")}
    parts = {k: [train[i] for i in cache[k + "_ids"]] for k in ("fit", "dev")}
    parts.update({k: read(data / (k + ".csv")) for k in ("val", "test")})
    held = {i for i in base}
    records = []
    seen = set()
    for k in ("test", "val", "dev", "fit"):
        for r in parts[k]:
            i = r["chat_id"]
            messages = tuple((m["side"], m["text"]) for m in json.loads(r["payload"]))
            if k == "fit" and (i in held or messages in seen):
                continue
            seen.add(messages)
            row = dict(id=i, cat=r["vertical"], split=k, messages=messages)
            if k != "test":
                row["gold"] = r["target"]
            if k != "fit":
                row["base"] = base[i]
            records.append(row)
    assert len(records) == len({r["id"] for r in records})
    assert {r["id"] for r in records if r["split"] != "fit"} == held
    assert {r["id"]: r["base"] for r in records if r["split"] == "test"} == {
        r["chat_id"]: r["target_price"] for r in read(Path("v11_long/answer.csv"))
    }
    for k in parts:
        rows = [r for r in records if r["split"] == k]
        print(k, len(rows), sum(r.get("gold", "NONE") != "NONE" for r in rows))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    records = build(parser.parse_args().data)
    with ZipFile("avito_v13_input.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            "avito_v13_input.json",
            json.dumps(records, ensure_ascii=False, separators=(",", ":")).encode(),
        )
