"""Regression tests for scheduling limits, urgency, reviews and Excel export."""
import random
import unittest
from datetime import date, timedelta
from io import BytesIO
from openpyxl import load_workbook
from study_scheduler import build_schedule, export_excel, suggest_end

class PlannerTests(unittest.TestCase):
    def task(self, hours, days, difficulty=5, name="Math"):
        return {"id": name, "name": name, "subject": name,
                "hours": hours, "difficulty": difficulty,
                "deadline": (date(2026, 12, 6) + timedelta(days=days)).isoformat()}

    def test_no_unapproved_overload(self):
        df, missing, info = build_schedule([self.task(10, 2)], 1, 3,
            today=date(2026, 12, 6), return_details=True)
        self.assertTrue(missing)
        self.assertTrue(info["recommendations"])
        self.assertLessEqual(df.groupby("Дата")["Часов"].sum().max(), 1.00001)

    def test_opt_in_intensive(self):
        df, missing, info = build_schedule([self.task(10, 2)], 1, 3,
            today=date(2026, 12, 6), allow_overload=True, return_details=True)
        self.assertFalse(missing)
        self.assertGreater(info["daily_limit"], 1)
        self.assertLessEqual(df.groupby("Дата")["Часов"].sum().max(), info["daily_limit"] + .00001)

    def test_review_and_russian_weekdays(self):
        df, _, _ = build_schedule([self.task(1, 20)], 2, 21,
            today=date(2026, 12, 6), return_details=True)
        self.assertIn("🔁 Повторение", set(df["Статус"]))
        self.assertNotIn("Monday", set(df["День"]))
        book = load_workbook(BytesIO(export_excel(df)))
        self.assertEqual(book.active["A1"].value, "МОЙ УЧЕБНЫЙ ПЛАН")

    def plan(self, tasks, hours, days, **options):
        return build_schedule(tasks, hours, days, today=date(2026, 12, 6), return_details=True, **options)

    def test_near_deadline_not_diluted_by_far_one(self):
        _, missing, _ = self.plan([self.task(8, 3, 3, "Лаба"), self.task(10, 25, 3, "Экзамен")], 3, 26)
        self.assertFalse(missing)

    def test_everything_that_fits_is_planned(self):
        random.seed(1)
        checked = 0
        for _ in range(600):
            limit = random.randint(1, 6)
            raw = [(random.choice([1, 2, 3, 5, 8, 12]), random.randint(0, 20), random.randint(1, 5))
                   for _ in range(random.randint(1, 5))]
            days = max(x[1] for x in raw) + 1
            if any(sum(x[0] for x in raw if x[1] <= d) > limit * (d + 1) for d in range(days)):
                continue
            checked += 1
            tasks = [self.task(*x, name=str(i)) for i, x in enumerate(raw)]
            df, missing, info = self.plan(tasks, limit, days)
            self.assertFalse(missing, raw)
            self.assertEqual(info["unplanned_hours"], 0)
            self.assertLessEqual(df.groupby("Дата")["Часов"].sum().max(), limit + .001)
            study = df[df["Статус"] == "📚 Изучение"]
            self.assertTrue((study["Дата"].astype(str) <= study["Дедлайн"]).all())
        self.assertGreater(checked, 300)

    def test_overdue_is_planned_first_without_breaking_live_deadline(self):
        df, missing, _ = self.plan([self.task(4, -2, name="Долг"), self.task(6, 2, name="Срочное")], 3, 4)
        self.assertFalse(missing)
        self.assertEqual(df[df["Задание"] == "Долг"]["Часов"].sum(), 4)
        self.assertLessEqual(df[df["Задание"] == "Срочное"]["Дата"].max(), date(2026, 12, 8))

    def test_suggest_end_makes_room_for_overdue(self):
        self.assertEqual(suggest_end([self.task(6, -2)], 3, date(2026, 12, 6)), date(2026, 12, 7))
        self.assertEqual(suggest_end([self.task(6, 9)], 3, date(2026, 12, 6)), date(2026, 12, 15))

    def test_personal_limit_respected_and_not_reported_as_general(self):
        day = "2026-12-07"
        for overload in (False, True):
            df, _, info = self.plan([self.task(20, 3)], 2, 4, allow_overload=overload, daily_limits={day: 1})
            self.assertLessEqual(df[df["Дата"].astype(str) == day]["Часов"].sum(), 1.001)
        _, _, info = self.plan([self.task(4, 5)], 3, 6, daily_limits={day: 8})
        self.assertEqual(info["daily_limit"], 3)

    def test_week_preview_does_not_squeeze_far_task(self):
        df, _, _ = self.plan([self.task(20, 30)], 3, 7)
        self.assertLess(df["Часов"].sum(), 12)

    def test_excel_keeps_formula_like_name_as_text(self):
        df, _, _ = self.plan([self.task(1, 3, name="=1+1")], 2, 4)
        cell = load_workbook(BytesIO(export_excel(df))).active["D4"]
        self.assertEqual((cell.value, cell.data_type), ("=1+1", "s"))

if __name__ == "__main__":
    unittest.main()
