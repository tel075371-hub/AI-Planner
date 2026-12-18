"""Pixel has to understand ordinary phrases without Gemini."""
import unittest
from datetime import date
from ai_engine import explain_many, train_model
from pixel_agent import (guess_intent, is_time_window, local_answer, parse_minutes,
                         parse_period, parse_when, remember_facts)

TODAY = date(2026, 12, 17)  # Thursday

def d(month, day, year=2026):
    return date(year, month, day)

class PixelTests(unittest.TestCase):
    def test_name(self):
        for phrase in ("я устал", "Я дома", "как меня зовут скажи", "меня зовут не так"):
            self.assertEqual(remember_facts({}, phrase), {}, phrase)
        for phrase in ("меня зовут Анна", "меня зовут анна", "Я Анна", "моё имя Анна"):
            self.assertEqual(remember_facts({}, phrase), {"name": "Анна"}, phrase)

    def test_arithmetic_only(self):
        self.assertEqual(local_answer("сколько будет 2+2*3?", {}), "8")
        self.assertEqual(local_answer("(2+3)*4", {}), "20")
        for phrase in ("2026", "15.12", "15.12.2026", "2026-12-17"):
            self.assertIsNone(local_answer(phrase, {}), phrase)

    def test_periods(self):
        for phrase, expected in {
            "освободи с 20 по 25 декабря": (d(12, 20), d(12, 25)),
            "освободи с 20 до 25 декабря": (d(12, 20), d(12, 25)),
            "с 28 декабря до 3 января": (d(12, 28), d(1, 3, 2027)),
            "с 28 по 3 января": (d(12, 28), d(1, 3, 2027)),
            "с 20 по 25": (d(12, 20), d(12, 25)),
            "с 5 по 8 января": (d(1, 5, 2027), d(1, 8, 2027)),
            "с 20.12 по 25.12": (d(12, 20), d(12, 25)),
            "не могу заниматься с 10 до 12": None,
        }.items():
            self.assertEqual(parse_period(phrase, TODAY), expected, phrase)
        self.assertTrue(is_time_window("не могу заниматься с 10 до 12"))
        self.assertFalse(is_time_window("освободи с 10 до 12 декабря"))

    def test_when(self):
        for phrase, expected in {
            "Освободи выходные": {"dates": [d(12, 19), d(12, 20)]},
            "освободи каждые выходные": {"weekdays": [5, 6]},
            "не могу заниматься по средам": {"weekdays": [2]},
            "освободи субботу": {"dates": [d(12, 19)]},
            "Покажи завтра": {"dates": [d(12, 18)]},
            "15 марта": {"dates": [d(3, 15, 2027)]},
            "20 и 22 декабря": {"dates": [d(12, 20), d(12, 22)]},
            "завтра не могу с 10 до 12": {"dates": [d(12, 18)]},
            "привет": {},
        }.items():
            self.assertEqual(parse_when(phrase, TODAY), expected, phrase)

    def test_minutes(self):
        for phrase, expected in {"освободи завтра": 0, "поставь завтра 30 минут": 30,
                                 "не могу больше 2 часов": 120, "не могу с 10 до 12": None,
                                 "поставь полтора часа": 90, "3 человека": None}.items():
            self.assertEqual(parse_minutes(phrase), expected, phrase)

    def test_intents(self):
        for phrase, expected in {
            "Покажи завтра": "schedule", "Что у меня завтра?": "schedule",
            "Покажи расписание": "schedule", "Помоги составить расписание": "schedule",
            "Освободи выходные": "set_availability", "Не могу заниматься с 20 по 25 декабря": "set_availability",
            "поставь завтра 30 минут": "set_availability",
            "Поставь 5 часов в день": "set_preferences",
            "Добавь задание": "create_task", "Удали задание": "delete_task", "измени дедлайн": "edit_task",
            "Спасибо, не добавляй ничего": "chat", "удали из памяти имя": "chat",
            "Помоги решить задание по математике": "chat", "Объясни, что такое срочность": "chat",
            "Объясни приоритеты": "priority", "покажи задания": "tasks", "скачай excel": "export",
            "я устал": "chat",
        }.items():
            self.assertEqual(guess_intent(phrase), expected, phrase)

class PriorityTests(unittest.TestCase):
    def test_one_rating_matters_and_stays_local(self):
        far, near = [40, 2, 2.0], [1, 5, 10.0]
        before = [x[0] for x in explain_many(train_model([]), [far, near])]
        after = [x[0] for x in explain_many(train_model([{"features": far, "label": 2}]), [far, near])]
        self.assertEqual(before, [0, 2])
        self.assertEqual(after, [2, 2])

if __name__ == "__main__":
    unittest.main()
