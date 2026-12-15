"""Rebuild the private V9 input from the local V6 project and recorded scores."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from price_filters import apply_filters

ROOT = Path(__file__).resolve().parent


def pipeline(data):
    # Reuse the project's V6 candidate order, data cleaning and ensemble code.
    # No cells from the data archive are executed.
    cells = json.loads((ROOT / "avito_ranker_v6.ipynb").read_text(encoding="utf-8"))["cells"]
    code = ["".join(c["source"]) for c in cells]
    import hashlib

    env = dict(
        DATA=data, Path=Path, SEED=42, KAGGLE=False, hashlib=hashlib, infer=["dev", "val", "test"]
    )
    for part in [code[3], code[5].split("SOURCE = ")[0]]:
        exec(part, env)
    env["encoded"] = {}
    for key, rows in env["splits"].items():
        records = []
        for chat, cat, messages, gold in rows:
            locs = env["options"](messages)
            if locs:
                prices = [messages[n][1][a:b] for n, a, b in locs]
                records.append(
                    dict(
                        chat=chat,
                        cat=cat,
                        prices=prices,
                        gold=gold,
                        old=len(env["candidates"](messages)),
                    )
                )
        env["encoded"][key] = records
    for part in [code[9], code[10], code[12].split("def save_results")[0]]:
        exec(part, env)
    env["aux"].pop("base", None)  # This Kaggle run used exactly three auxiliary models.
    if list(env["aux"]) != ["tfidf", "boost", "tiny"]:
        raise ValueError("Нужен .avito_runs/avito_scores.json из исходного комплекта V4.")
    return env


def prepare(data):
    env = pipeline(data)
    scores = env["score_file"](ROOT / "v6_gpu/v6_scores.npz")
    frames = {k: env["price_groups"](k, scores) for k in env["infer"]}
    adaptive = env["adaptive_mix"](frames, list(env["aux"]) + ["ranker"])
    records = []
    for key, frame in frames.items():
        rows = env["splits"][key]
        prob = np.where(frame.cat == "Goods", (frame.ranker + frame.tfidf) / 2, adaptive[key])
        frame["prob"] = prob
        top = env["winners"](frame, prob)
        cuts = {"Goods": 0.402, "Transport": 0.316, "Realty": 0.371, "Services": 0.299}
        v7 = env["decisions"](key, top, cuts)
        base, changes = apply_filters(rows, v7)
        protected = {r[0] for r in changes}
        if key == "test":
            with (ROOT / "v8/answer.csv").open(encoding="utf-8", newline="") as stream:
                assert base == {r["chat_id"]: r["target_price"] for r in csv.DictReader(stream)}
        else:
            print("V8", key, env["metrics"](rows, base))
        groups = {
            i: list(zip(g.price, g.prob))
            for i, g in frame.sort_values("prob", ascending=False, kind="stable").groupby(
                "chat", sort=False
            )
        }
        n = 0
        for chat, cat, messages, gold in rows:
            row = dict(id=chat, category=cat, split=key, base=base[chat])
            if key != "test":
                row["gold"] = gold
            choices = groups.get(chat, [])[:8]
            if choices and chat not in protected:
                best = choices[0][1]
                second = choices[1][1] if len(choices) > 1 else 0
                low = 0.01 if cat == "Services" else 0.075
                high = 0.93 if cat == "Services" else 0.80
                if best >= low and (best < high or best - second < 0.35):
                    assert row["base"] == "NONE" or row["base"] in dict(choices)
                    row["choices"] = [[p, round(float(x), 6)] for p, x in choices]
                    row["messages"] = messages
                    n += 1
            records.append(row)
        print(key, "для проверки", n, "из", len(rows))
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with the three task CSV files")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Запустите из корня проекта")
    blob = json.dumps(prepare(args.data), ensure_ascii=False, separators=(",", ":")).encode()
    with ZipFile("avito_v9_input.zip", "w", compression=ZIP_DEFLATED) as z:
        z.writestr("avito_v9_input.json", blob)
