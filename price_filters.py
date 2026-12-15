"""Контекстная проверка ответа V7. Модели и пороги не изменяются."""

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Decision:
    price: str
    reason: str = ""


def _context(text, match):
    left = text[: match.start()].lower().replace("ё", "е")
    right = text[match.end() :].lower().replace("ё", "е")
    return left[-120:], right[:140]


def _rejected(left, right):
    # «Больше 10 тысяч не готов платить» задаёт допустимый максимум.
    if re.search(r"\b(?:больше|свыше|дороже|выше|более|максимум)\W*$", left):
        return False
    if re.search(r"\bне (?:выйдет|получится|потяну|потянем) (?:на|за)\s*$", left):
        return True
    if re.search(r"\bне (?:могу|готов[аы]?|хочу) (?:платить|отдать|заплатить)\s*$", left):
        return True
    after = re.sub(r"^[\s,.!—–-]+", "", right)
    return bool(
        re.match(
            r"(?:(?:я|мы) )?(?:не (?:готов[аы]?|могу|хочу|собираюсь) (?:столько |так много )?"
            r"(?:платить|отдавать|заплатить)|не (?:потяну|потянем)|"
            r"выходит за (?:рамки|пределы) (?:моего |нашего )?бюджета)\b",
            after,
        )
    )


def _invalid_reason(category, price, left, right, seller_text):
    if _rejected(left, right):
        return "отказ платить"
    if (
        category == "Goods"
        and re.fullmatch(r"\d{10,14}", price)
        and not left.strip()
        and not right.strip()
    ):
        return "длинный цифровой идентификатор"
    if re.search(
        r"\b(?:скинете|сбросите|скиньте|скидк[уа]|сделаете скидку)(?: на| в)?\W*$", left
    ) and not re.match(r"\s+за\b", right):
        return "размер скидки"
    if re.search(r"\bуступите\W*$", left) and re.match(
        r"\s+на (?:доставку|транспорт|дорогу)", right
    ):
        return "уступка на расходы"
    if re.match(r"\s+уступите на (?:доставку|транспорт|дорогу)", right):
        return "уступка на расходы"
    if category == "Realty":
        if re.search(r"\b(?:залог|депозит)(?: можно| в размере)?\W*$", left):
            return "залог за жильё"
        if re.search(r"\bдень месяца\b", left) and re.match(r"\s+буду платить", right):
            return "дата платежа"
    if re.match(r"\s*(?:могу\s+)?сразу[\s.,]+остальн(?:ое|ые|ую)\b", right):
        return "первый взнос"
    if category != "Services":
        return ""
    if re.search(
        r"\b(?:получить|оформить|взять) (?:кредит|заем|займ)"
        r"(?: на сумму| в размере| на| до)?[\s±+~–-]*$",
        left,
    ):
        return "размер кредита"
    if price.isdigit() and re.search(
        r"\b(?:форм[уыеа]|справк[уаи]|бланк|заявк[аиу])\s*(?:№|номер)?\s*$", left
    ):
        if not re.match(r"\s*(?:₽|руб|р\b|тыс)", right):
            return "номер документа"
    if re.search(r"\bза\s*$", left) and re.match(r"\W*(?:я )?(?:лучше|проще|не поленюсь)\b", right):
        if re.search(r"\bсам(?:а|и|остоятельно)?\b", right):
            return "отказ в пользу самостоятельной работы"
    # Модель процессора в техническом обсуждении без денежной единицы.
    if re.fullmatch(r"\d{4,5}[kкfф]?", price.lower()) and re.search(
        r"\b(?:проц|процессор|cpu|intel|ryzen)\b", left
    ):
        if re.search(r"\b(?:у мен[яь]?|у него|у нас|вместо|на базе)\s*$", left):
            return "модель процессора"
    if re.search(r"\b(?:с меня|с нас)\b.{0,30}$", left) and re.match(r"\s+берут\b", right):
        return "тариф другого исполнителя"
    if re.search(r"\bберут\s*$", left) and re.search(r"\b(?:их слов|они|берут)\b", left):
        return "тариф другого исполнителя"
    if re.search(r"\bбюджет\W*$", left) and re.search(
        r"\b(?:был запуск|запускали|потратили)\b", left
    ):
        if re.search(r"\b(?:были клики|израсходован|его как и не было)\b", right):
            return "уже израсходованный бюджет"
    if price in seller_text and (
        re.search(r"\b(?:кто согласится|кто будет делать) за\s*$", left)
        or re.search(r"\b(?:впервые|первый раз) слышу\s*$", left)
    ):
        return "возражение на цену продавца"
    return ""


_OFFER = re.compile(
    r"\b(?:я\s+)?(?:бы\s+)?(?:хотел[аи]?|готов[аы]?|заберу|куплю|отдам|возьму)\s+(?:бы\s+)?за\s+"
    r"(\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?(?:\s*(?:тысяч[аи]?|тыс|млн|тр|[кkт]))?"
    r"(?:\s*(?:руб(?:лей|ля)?|₽|р))?)(?!\w)(?=\s*[,.;!?]|$)",
    re.I,
)


def _before_resale(text, position):
    """Вернуть явное предложение до оценки перепродажи, только если оно одно."""
    prefix = text[:position]
    sale = re.search(
        r"\b(?:можно (?:его |е[её] |их )?(?:реализовать|продать)|перепродать)\b"
        r"[^.!?\n]{0,40}$",
        prefix,
        re.I,
    )
    if not sale:
        return None
    before = prefix[: sale.start()]
    offers = list(_OFFER.finditer(before))
    if len(offers) != 1 or re.search(r"\bне\s*$", before[: offers[0].start()], re.I):
        return None
    return offers[0].group(1)


def review(category, messages, price):
    """Фильтруем только при объяснимом возражении для каждого вхождения цены."""
    if price == "NONE":
        return Decision(price)
    occurrences = re.compile(r"(?<!\d)" + re.escape(price) + r"(?!\d)")
    sellers, reasons, alternatives = [], [], set()
    for side, text in messages:
        if side:
            sellers.append(text)
            continue
        for match in occurrences.finditer(text):
            replacement = _before_resale(text, match.start())
            if replacement:
                alternatives.add(replacement)
                reasons.append("предложение до оценки перепродажи")
                continue
            left, right = _context(text, match)
            reason = _invalid_reason(category, price, left, right, " ".join(sellers[-3:]))
            if not reason:
                return Decision(price)
            reasons.append(reason)
    if not reasons or len(alternatives) > 1:
        return Decision(price)
    return Decision(next(iter(alternatives), "NONE"), ", ".join(dict.fromkeys(reasons)))


def apply_filters(rows, predictions):
    """Формат rows совпадает со splits учебного ноутбука."""
    if len(rows) != len(predictions) or {r[0] for r in rows} != predictions.keys():
        raise ValueError("Разные наборы chat_id или повторяющиеся диалоги")
    result, changes = {}, []
    for chat, category, messages, _ in rows:
        before = predictions[chat]
        decision = review(category, messages, before)
        after = decision.price
        if not after or (
            after != "NONE" and not any(after in text for seller, text in messages if not seller)
        ):
            raise ValueError(f"Фрагмент отсутствует в репликах покупателя, chat_id={chat}")
        result[chat] = after
        if before != after:
            changes.append((chat, category, before, after, decision.reason))
    return result, changes


def main():
    import argparse
    import csv
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Проверка контекста предложений V7")
    parser.add_argument("test", type=Path, help="Путь к исходному test.csv")
    parser.add_argument("--source", type=Path, default=Path("v7/answer.csv"))
    parser.add_argument("--out", type=Path, default=Path("v8"))
    args = parser.parse_args()
    if args.source.resolve() == (args.out / "answer.csv").resolve():
        parser.error("Выберите отдельный каталог для нового ответа")
    with args.source.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream, strict=True))
        predictions = {r["chat_id"]: r["target_price"] for r in source}
        if len(source) != len(predictions):
            raise ValueError("Повтор chat_id в файле прогнозов")
    with args.test.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            (
                r["chat_id"],
                r["vertical"],
                [(m["side"], m["text"]) for m in json.loads(r["payload"])],
                None,
            )
            for r in csv.DictReader(stream, strict=True)
        ]
    result, changes = apply_filters(rows, predictions)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, header, values in [
        ("answer.csv", ["chat_id", "target_price"], result.items()),
        ("changes.csv", ["chat_id", "vertical", "before", "after", "reason"], changes),
    ]:
        dest = args.out / name
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(values)
        with tmp.open(encoding="utf-8", newline="") as stream:
            content = list(csv.reader(stream, strict=True))
            if content != [header, *map(list, values)]:
                raise ValueError(f"Неверная запись {name}")
        tmp.replace(dest)
    print(f"Строк {len(result)}, изменений {len(changes)}")


if __name__ == "__main__":
    main()
