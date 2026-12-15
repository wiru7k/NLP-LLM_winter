"""Small CPU pilot: fit LoRA on the final token-wise MLP of a pretrained Qwen3."""

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from peft import LoraConfig, get_peft_model
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

SEED = 42
LETTERS = "ABCDEFGHIJKLM"
MAX_LEN = 160
CHECK_LEN = 320
OUT = Path(".avito_runs/v10/pilot")
OUT.mkdir(parents=True, exist_ok=True)


def encode(row, tokenizer):
    options = sorted(row["prices"])
    random.Random(row["id"] + "-pilot").shuffle(options)
    options = ["NONE", *options]
    messages = "\n".join(
        ("П:" if side else "К:") + text for side, text in row["messages"]
    )
    variants = " ".join(f"{letter}={price}" for letter, price in zip(LETTERS, options))
    prompt = (
        "Максимальная цена, предложенная клиентом К? Ответь буквой.\n"
        + messages
        + "\n"
        + variants
    )
    text = tokenizer.apply_chat_template(
        [dict(role="user", content=prompt)],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )
    ids = tokenizer.encode(text, add_special_tokens=False)
    return dict(row, options=options, ids=ids)


def prepare(tokenizer):
    with ZipFile("avito_v10_input.zip") as z:
        data = json.loads(z.read("avito_v10_input.json"))
    small, extra = [], []
    for row in data:
        if (
            row["category"] != "Services"
            or "prices" not in row
            or row["split"] == "test"
        ):
            continue
        e = encode(row, tokenizer)
        if len(e["ids"]) <= MAX_LEN:
            small.append(e)
        elif row["split"] != "fit" and len(e["ids"]) <= CHECK_LEN:
            extra.append(e)
    fit = [e for e in small if e["split"] == "fit"]
    random.Random(SEED).shuffle(fit)
    train = [e for e in fit if e["gold"] != "NONE"][:120] + [
        e for e in fit if e["gold"] == "NONE"
    ][:240]
    selected = train + [e for e in small if e["split"] != "fit"]
    selected.sort(key=lambda e: len(e["ids"]))
    print(
        Counter((e["split"], e["gold"] == "NONE") for e in selected),
        sum(len(e["ids"]) for e in selected),
        flush=True,
    )
    return selected, sorted(extra, key=lambda r: len(r["ids"])), data


@torch.no_grad()
def cache_features(model, rows, pad, labels, cache):
    # LoRA sees only the last MLP. Preserve the final token's residual just before it.
    state = []
    last = model.model.layers[-1]
    hook = last.post_attention_layernorm.register_forward_pre_hook(
        lambda module, args: state.append(args[0][:, -1].clone())
    )
    vectors = []
    start = perf_counter()
    for a in range(0, len(rows), 8):
        batch = rows[a : a + 8]
        width = max(len(r["ids"]) for r in batch)
        ids = torch.tensor([[pad] * (width - len(r["ids"])) + r["ids"] for r in batch])
        mask = ids.ne(pad).long()
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        ref = model.model(
            input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False
        ).last_hidden_state[:, -1]
        h = state.pop()
        if a == 0:
            recalculated = model.model.norm(
                h + last.mlp(last.post_attention_layernorm(h))
            )
            torch.testing.assert_close(recalculated, ref, rtol=1e-3, atol=0.0002)
        vectors.append(h)
        if a % 80 == 0:
            print(
                "processed",
                a + len(batch),
                "/",
                len(rows),
                "time",
                round(perf_counter() - start, 1),
                flush=True,
            )
    hook.remove()
    cached = {
        "vectors": torch.cat(vectors),
        "head": model.lm_head.weight[labels].clone(),
    }
    torch.save(cached, cache)
    return cached


def fit_adapter(model, rows, features):
    layer = model.model.layers[-1]
    model.requires_grad_(False)
    adapter = get_peft_model(
        layer.mlp,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules=["gate_proj", "up_proj", "down_proj"],
        ),
    )
    adapter.print_trainable_parameters()
    vectors = features["vectors"]
    hidden = layer.post_attention_layernorm(vectors).detach()
    order = [i for i, r in enumerate(rows) if r["split"] == "fit"]
    target = torch.tensor(
        [r["options"].index(r["gold"]) if r["split"] == "fit" else -100 for r in rows]
    )
    valid = (
        torch.arange(len(LETTERS))[None, :]
        < torch.tensor([len(r["options"]) for r in rows])[:, None]
    )

    def forward(idx):
        h = model.model.norm(vectors[idx] + adapter(hidden[idx]))
        return F.linear(h, features["head"]).masked_fill(~valid[idx], -1e4)

    opt = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad], lr=6e-4
    )
    logs = []
    for ep in range(7):
        if ep:
            random.Random(SEED + ep).shuffle(order)
            adapter.train()
            for a in range(0, len(order), 16):
                idx = order[a : a + 16]
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(forward(idx), target[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()
        adapter.eval()
        with torch.no_grad():
            logits = forward(slice(None))
            loss = F.cross_entropy(logits, target)
            preds = {
                r["id"]: r["options"][int(j)]
                for r, j in zip(rows, logits.argmax(-1))
                if r["split"] != "fit"
            }
        print("epoch", ep, "fit loss", round(loss.item(), 5))
        logs.append(dict(epoch=ep, fit_loss=loss.item(), preds=preds))
        if ep:
            adapter.save_pretrained(OUT / f"epoch_{ep}")
    return logs


def metrics(data, split, changes, reviewed):
    scores = {}
    diagnostics = {}
    for category in ("Services", "Goods", "Realty", "Transport"):
        rows = [r for r in data if r["split"] == split and r["category"] == category]
        pairs = [(r["gold"], changes.get(r["id"], r["base"])) for r in rows]
        correct = sum(g == p != "NONE" for g, p in pairs)
        scores[category] = (
            2 * correct / sum((g != "NONE") + (p != "NONE") for g, p in pairs)
        )
        if category == "Services":
            checked = [r for r in rows if r["id"] in reviewed]
            diagnostics = dict(
                reviewed=len(checked),
                reviewed_with_price=sum(r["gold"] != "NONE" for r in checked),
                changed=sum(
                    changes.get(r["id"], r["base"]) != r["base"] for r in checked
                ),
                services_exact=correct,
                services_extra=sum(g == "NONE" and p != "NONE" for g, p in pairs),
                services_missed=sum(g != "NONE" and p == "NONE" for g, p in pairs),
                services_wrong=sum(g != p and "NONE" not in (p, g) for g, p in pairs),
            )
    return dict(**scores, macro=sum(scores.values()) / 4, **diagnostics)


def evaluate(logs, data, short):
    # Choose the epoch once, before evaluating longer messages or val.
    def restrict(entry, cohort):
        return {i: p for i, p in entry["preds"].items() if i in cohort}

    for entry in logs:
        entry["dev"] = metrics(data, "dev", restrict(entry, short), short)["Services"]
    winner = max(logs[1:], key=lambda entry: entry["dev"])
    report = []
    for limit, cohort in [(MAX_LEN, short), (CHECK_LEN, set(winner["preds"]))]:
        for split in ("dev", "val"):
            for name, run in [("V8", None), ("pretrained", logs[0]), ("LoRA", winner)]:
                changes = restrict(run, cohort) if run else {}
                report.append(
                    dict(
                        max_tokens=limit,
                        model=name,
                        split=split,
                        **metrics(data, split, changes, cohort),
                    )
                )
    ep = winner["epoch"]
    print("Selected", ep)
    (OUT / "report.json").write_text(
        json.dumps(dict(metrics=report, selected=ep, epochs=logs), ensure_ascii=False)
    )
    with open("v10_pilot_metrics.csv", "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    with ZipFile("v10_pilot_adapter.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in ("adapter_model.safetensors", "adapter_config.json"):
            z.write(OUT / f"epoch_{ep}" / name, name)
        z.writestr(
            "README.txt",
            f"""Qwen/Qwen3-0.6B CPU pilot, epoch {ep}. See qwen_pilot.py for the prompt.
Use the extracted directory as adapter_path. Attach to the last MLP only.
from peft import PeftModel
layer = model.model.layers[-1]
layer.mlp = PeftModel.from_pretrained(layer.mlp, adapter_path).eval()
""",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="Qwen/Qwen3-0.6B")
    args = parser.parse_args()
    set_seed(SEED)
    torch.set_num_threads(6)
    tokenizer = AutoTokenizer.from_pretrained(args.source)
    rows, extra, data = prepare(tokenizer)
    letters = [tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
    assert all(len(x) == 1 for x in letters)
    model = AutoModelForCausalLM.from_pretrained(
        args.source, dtype=torch.float32, use_safetensors=True
    ).eval()

    def cached(batch):
        key = hashlib.sha256(
            json.dumps([args.source, letters, [e["ids"] for e in batch]]).encode()
        ).hexdigest()[:16]
        cache = OUT / f"{key}.pt"
        if cache.exists():
            return torch.load(cache, weights_only=True)
        return cache_features(
            model, batch, tokenizer.pad_token_id, [x[0] for x in letters], cache
        )

    features = cached(rows)
    additional = cached(extra)
    torch.testing.assert_close(features["head"], additional["head"])
    features["vectors"] = torch.cat((features["vectors"], additional["vectors"]))
    logs = fit_adapter(model, rows + extra, features)
    evaluate(logs, data, {r["id"] for r in rows if r["split"] != "fit"})
