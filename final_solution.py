"""Локальная сборка финального ответа из сохранённых прогнозов V10, V11 и V13."""

import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from v11_long import CATS, LIMIT, choose_price
from v13_units import evaluate, extend_price, learn_units, read, write

ROOT = Path(__file__).resolve().parent
REFERENCE_SHA = "e10df842070c5c6c969300f25b9d16a73ada05b5df388281ae9d1a21ff981c09"


def load_rows(version):
    name = f"avito_v{version}_input"
    with ZipFile(ROOT / f"{name}.zip") as archive:
        records = json.loads(archive.read(f"{name}.json"))
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records) or not all(isinstance(i, str) and i for i in rows):
        raise ValueError(f"Ошибка идентификаторов в {name}")
    return rows


def run_dir(version):
    return ROOT / ".avito_runs" / f"v{version}" / "kaggle"


def scores(version, rows, expected_ids):
    remaining = set(expected_ids)
    path = run_dir(version) / f"v{version}_scores.jsonl"
    with path.open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            i = item["chat_id"]
            if i not in remaining or item["split"] != rows[i]["split"]:
                raise ValueError(
                    f"Лишний, повторный или перепутанный прогноз V{version}"
                )
            remaining.remove(i)
            yield i, item
    if remaining:
        raise ValueError(f"В V{version} пропущено прогнозов {len(remaining)}")


def apply_services(rows):
    source = load_rows(11)
    ids = {i for i, r in rows.items() if r["split"] != "fit"}
    if ids != {i for i, r in source.items() if r["split"] != "fit"}:
        raise ValueError("Состав выборок V11 и V13 отличается")
    base = {i: source[i]["base"] for i in ids}
    trials = read(run_dir(11) / "v11_dev.csv")
    best = max(trials, key=lambda t: (float(t["smoothed"]), float(t["dev_services"])))
    lengths = json.loads(
        (run_dir(11).parent / "lengths.json").read_text(encoding="utf8")
    )
    full, hybrid = base.copy(), base.copy()
    eligible = {i for i in ids if "rubert" in source[i]}
    for i, item in scores(11, rows, eligible):
        if rows[i]["cat"] != "Services" or item["rubert"] != source[i]["rubert"]:
            raise ValueError("Неверная категория или оценки RuBERT")
        full[i] = choose_price(item, float(best["qwen_weight"]), float(best["cut"]))
        if lengths[i] > LIMIT:
            hybrid[i] = full[i]
    if any(hybrid[i] != rows[i]["base"] for i in ids):
        raise ValueError("V11 Long расходится с базой следующего этапа")
    return base, full, hybrid


def apply_units(rows, hybrid):
    units = learn_units(rows)
    trials = read(run_dir(13) / "v13_dev.csv")
    best = max(trials, key=lambda t: (float(t["smoothed"]), -int(t["changes"])))
    if best["mode"] != "edges":
        raise ValueError("Ожидался режим проверки границ")
    final = hybrid.copy()
    for i, item in scores(13, rows, hybrid):
        if item["base"] != hybrid[i]:
            raise ValueError("Прогноз V13 получен на другой базе")
        final[i] = extend_price(hybrid[i], item, units, float(best["threshold"]))
    return final


def counts(pairs):
    """Неверная сумма входит и в P, и в T, но не в C."""
    c = missed = extra = wrong = 0
    for gold, pred in pairs:
        if gold == pred:
            c += gold != "NONE"
        elif pred == "NONE":
            missed += 1
        elif gold == "NONE":
            extra += 1
        else:
            wrong += 1
    p, t = c + extra + wrong, c + missed + wrong
    return dict(
        P=p,
        T=t,
        C=c,
        missed=missed,
        extra=extra,
        wrong=wrong,
        f1=2 * c / (p + t) if p + t else 0.0,
    )


def error_report(rows, pred, split="val"):
    if split not in ("dev", "val"):
        raise ValueError("Эталоны доступны для dev и val")
    return [
        dict(
            category=cat,
            **counts(
                (r["gold"], pred[i])
                for i, r in rows.items()
                if r["split"] == split and r["cat"] == cat
            ),
        )
        for cat in CATS
    ]


def submission(rows, pred):
    records = []
    for i, r in rows.items():
        if r["split"] != "test":
            continue
        price = pred[i]
        if not isinstance(price, str) or not price or price != price.strip():
            raise ValueError("Пустая цена или неверное форматирование")
        if price != "NONE" and not any(
            not seller and price in text for seller, text in r["messages"]
        ):
            raise ValueError("В репликах покупателя нет такой подстроки")
        records.append(dict(chat_id=i, target_price=price))
    return records


def render_answer(records):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(
        buf, fieldnames=["chat_id", "target_price"], lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
    return buf.getvalue().encode("utf-8")


def assemble(rows):
    base, full, hybrid = apply_services(rows)
    final = apply_units(rows, hybrid)
    return {"V10": base, "V11": full, "V11_long": hybrid, "V13_units": final}


def export(rows, stages):
    final = stages["V13_units"]
    records = submission(rows, final)
    data = render_answer(records)
    if len(records) != 3349 or hashlib.sha256(data).hexdigest() != REFERENCE_SHA:
        raise ValueError("Ответ отличается от проверенного файла. Запись отменена.")
    report = [
        dict(model=name, split=s, **evaluate(rows, pred, s))
        for name, pred in stages.items()
        for s in ("dev", "val")
    ]
    changes = [
        dict(
            stage=name,
            split=r["split"],
            category=r["cat"],
            chat_id=i,
            before=stages[prev][i],
            after=stages[name][i],
        )
        for prev, name in [("V10", "V11_long"), ("V11_long", "V13_units")]
        for i, r in rows.items()
        if r["split"] != "fit" and stages[prev][i] != stages[name][i]
    ]
    out = ROOT / "final"
    out.mkdir(exist_ok=True)
    (out / "answer.csv").write_bytes(data)
    write(out / "metrics.csv", report)
    write(out / "val_errors.csv", error_report(rows, final))
    write(out / "changes.csv", changes)
    return report


if __name__ == "__main__":
    rows = load_rows(13)
    stages = assemble(rows)
    for result in export(rows, stages):
        print(f"{result['model']:12} {result['split']}  {result['macro']:.5f}")
    print("final/answer.csv  ·  3 349 строк  ·  SHA-256 совпадает")
