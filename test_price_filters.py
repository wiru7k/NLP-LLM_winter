import unittest

from price_filters import apply_filters, review


class TestFilters(unittest.TestCase):
    def test_explicit_rejections(self):
        for text, price in [
            ("Мне называли 7200, не готова столько платить.", "7200"),
            ("У меня не выйдет на 15к.", "15к"),
            ("За 3000 я лучше сделаю сам.", "3000"),
            ("Можно оформить кредит на сумму 900000?", "900000"),
            ("Цена 30 тыс выходит за рамки бюджета.", "30 тыс"),
            ("Как получить форму 27?", "27"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(review("Services", [(False, text)], price).price, "NONE")

    def test_protect_offers(self):
        for text, price in [
            ("Больше 10 тысяч не готов платить.", "10 тысяч"),
            ("До 12,5к, больше нет", "12,5к"),
            ("Скинете до 5000?", "5000"),
            ("За 1000 я сам заберу.", "1000"),
            ("Бюджет на услугу до: 5 000 ₽", "5 000 ₽"),
            ("Нам дали кредит 500т. Продадите за эту сумму?", "500т"),
            ("Готов платить 500р за час.", "500р"),
            ("Максимум 7000 не готов платить больше.", "7000"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(review("Services", [(False, text)], price).price, price)

    def test_repeated_offer(self):
        m = [(True, "За 4000?"), (False, "4000 не потяну"), (False, "Давайте всё же за 4000.")]
        self.assertEqual(review("Services", m, "4000").price, "4000")

    def test_resale(self):
        m = [(False, "Я бы хотел за 12,5к, потом можно его продать в районе 20-30.")]
        self.assertEqual(review("Services", m, "30").price, "12,5к")
        self.assertEqual(review("Services", m, "NONE").price, "NONE")

    def test_expenses(self):
        for cat, text, price in [
            ("Realty", "Депозит можно 3000?", "3000"),
            ("Goods", "Уступите 250 на доставку?", "250"),
            ("Transport", "90 сразу, остальное позже.", "90"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(review(cat, [(False, text)], price).price, "NONE")

    def test_seller_and_missing_dialogue(self):
        rows = [("007", "Goods", [(True, "За 20?"), (False, "Нет")], None)]
        with self.assertRaises(ValueError):
            apply_filters(rows, {"007": "20"})
        with self.assertRaises(ValueError):
            apply_filters(rows, {"008": "NONE"})
