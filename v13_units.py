"""Constrain V13 boundary changes to unit suffixes seen in fit. Run from the project root."""

import argparse
import csv
import json
import re
from pathlib import Path
from zipfile import ZipFile


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def normalize(text):
    return re.sub(r"[\s.,]", "", text.casefold())


def learn_units(rows):
    units = set()
    for r in rows.values():
        if r["split"] == "fit":
            match = re.fullmatch(r"\d+([^\d]+)", normalize(r["gold"]))
            if match:
                units.add(match[1])
    return units


def evaluate(rows, answers, split):
    report = {}
    for cat in ("Goods", "Transport", "Realty", "Services"):
        pairs = [
            (r["gold"], answers[i])
            for i, r in rows.items()
            if r["split"] == split and r["cat"] == cat
        ]
        denom = sum((g != "NONE") + (p != "NONE") for g, p in pairs)
        report[cat] = 2 * sum(g == p != "NONE" for g, p in pairs) / max(1, denom)
    return {**report, "macro": sum(report.values()) / len(report)}


def extend_price(old, item, units, threshold):
    """Разрешаем только продолжение исходной суммы знакомой единицей."""
    if item["qa"] < threshold or item["offer"] < 0.4 or item["gap"] < 1.5:
        return old
    price = item["price"]
    if not normalize(old).isdecimal() or not price.startswith(old):
        return old
    return price if normalize(price[len(old) :]) in units else old


def main(source, out):
    with ZipFile("avito_v13_input.zip") as archive:
        rows = {r["id"]: r for r in json.loads(archive.read("avito_v13_input.json"))}
    units = learn_units(rows)
    base = {i: r["base"] for i, r in rows.items() if r["split"] != "fit"}
    assert len(base) == 9949
    best = max(
        read(source / "v13_dev.csv"),
        key=lambda t: (float(t["smoothed"]), -int(t["changes"])),
    )
    if best["mode"] != "edges":
        raise ValueError("This experiment expects V13 boundary proposals.")
    pred = base.copy()
    changes = []
    seen = set()
    with (source / "v13_scores.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            i = item["chat_id"]
            assert (
                i not in seen
                and item["base"] == base[i]
                and item["split"] == rows[i]["split"]
            )
            seen.add(i)
            old = base[i]
            price = extend_price(old, item, units, float(best["threshold"]))
            if price == old:
                continue
            assert price == price.strip() and any(
                not side and price in msg for side, msg in rows[i]["messages"]
            )
            pred[i] = price
            changes.append(
                dict(
                    chat_id=i,
                    split=item["split"],
                    category=rows[i]["cat"],
                    before=old,
                    after=price,
                )
            )
    assert seen == set(base)
    report = []
    for name, p in (("V11_long", base), ("V13_units", pred)):
        for split in ("dev", "val"):
            ids = [i for i in p if rows[i]["split"] == split and p[i] != base[i]]
            report.append(
                dict(
                    model=name,
                    split=split,
                    **evaluate(rows, p, split),
                    changed=len(ids),
                    fixed=sum(p[i] == rows[i]["gold"] for i in ids),
                    broken=sum(base[i] == rows[i]["gold"] for i in ids),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "metrics.csv", report)
    if changes:
        write(out / "changes.csv", changes)
    if not all(report[j + 2]["macro"] > report[j]["macro"] for j in (0, 1)):
        raise ValueError("No consistent gain over V11 Long.")
    old = read(Path("v11_long/answer.csv"))
    assert {r["chat_id"]: r["target_price"] for r in old} == {
        i: p for i, p in base.items() if rows[i]["split"] == "test"
    }
    result = [dict(chat_id=r["chat_id"], target_price=pred[r["chat_id"]]) for r in old]
    assert len(result) == 3349
    write(out / "answer.csv", result)
    assert read(out / "answer.csv") == result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Directory with v13_dev.csv and v13_scores.jsonl"
    )
    parser.add_argument("--out", type=Path, default=Path("v13_units"))
    args = parser.parse_args()
    main(args.source, args.out)
