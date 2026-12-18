"""Deadline-aware learning plan: study, practice, spaced reviews and rest."""
from datetime import date, timedelta
from io import BytesIO
import math
import pandas as pd

WEEKDAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
REVIEW_MINUTES = {1: 10, 2: 15, 3: 20, 4: 30, 5: 45}
COLUMNS = ["Дата", "День", "Статус", "Задание", "Предмет", "Часов", "Дедлайн"]
INTENSIVE_CAP = 10.0
EPS = 1e-6

def _deadline(task):
    return date.fromisoformat(str(task["deadline"]))

def _task_start(task, today):
    raw = task.get("start_date")
    return max(today, date.fromisoformat(str(raw))) if raw else today

def _add(rows, day, status, task, hours, title=None):
    rows.append({"Дата": day, "День": WEEKDAYS[day.weekday()], "Статус": status,
                 "Задание": title or task["name"], "Предмет": task["subject"],
                 "Часов": round(hours, 3), "Дедлайн": str(task["deadline"]), "id": task["id"]})

def personal_limit(day, daily_limits):
    """Hours the user set for this date (or for this weekday), or None."""
    limits = daily_limits or {}
    value = limits.get(day.isoformat(), limits.get(str(day.weekday())))
    return None if value is None else max(0.0, float(value))

def suggest_end(tasks, hours_per_day, today=None, blocked_dates=None, daily_limits=None):
    """Last day the plan has to cover: the last deadline, or later if overdue work needs it."""
    today = today or date.today()
    if not tasks:
        return today
    end = max(today, max(_deadline(t) for t in tasks))
    if any(_deadline(t) < today for t in tasks):
        left = sum(float(t["hours"]) for t in tasks)
        blocked = set(blocked_dates or [])
        for offset in range(365):
            day = today + timedelta(days=offset)
            if day not in blocked:
                own = personal_limit(day, daily_limits)
                left -= float(hours_per_day) if own is None else own
            if left <= EPS:
                break
        end = max(end, day)
    return min(end, today + timedelta(days=364))

def build_schedule(tasks, hours_per_day, horizon, today=None, prefer_weekends=True,
                   allow_overload=False, return_details=False, start_date=None, end_date=None, blocked_dates=None, daily_limits=None):
    """Build a best-effort schedule. Never exceed stated hours unless explicitly allowed.

    Task hours represent primary study, not reviews. Extra review time is reserved
    separately and may be omitted when deadlines or capacity make it impossible.
    Personal limits for a date or weekday are always respected, even in intensive mode.
    """
    today = today or date.today()
    start_date = max(today, start_date or today)
    end_date = min(today + timedelta(days=horizon-1), end_date or today + timedelta(days=horizon-1))
    blocked_dates = set(blocked_dates or [])
    normal_limit = float(hours_per_day)
    if normal_limit <= 0 or horizon < 1:
        raise ValueError("Период и дневной лимит должны быть положительными")
    dates = [start_date + timedelta(days=i) for i in range(max(0, (end_date-start_date).days+1))]
    workable = [d for d in dates if d not in blocked_dates]
    latest = dates[-1] if dates else start_date

    ordered = [dict(t) for t in tasks if float(t.get("hours", 0)) > 0]
    for t in ordered:
        t["difficulty"] = max(1, min(5, int(t.get("difficulty", 3))))
    ordered.sort(key=lambda t: (_deadline(t), -t["difficulty"], -float(t["hours"])))
    remaining = {t["id"]: float(t["hours"]) for t in ordered}
    overdue = {t["id"] for t in ordered if _deadline(t) < today}
    # Overdue work has no reachable deadline, so it may fill the whole period,
    # but it must not push other tasks past deadlines that can still be met.
    due = {t["id"]: latest if t["id"] in overdue else _deadline(t) for t in ordered}
    begin = {t["id"]: max(start_date, _task_start(t, today)) for t in ordered}

    # Capacity is known past the visible period too: a one-week preview must not
    # squeeze a month of work into that week.
    last_day = max([latest] + list(due.values()))
    calendar = [start_date + timedelta(days=i) for i in range((last_day-start_date).days+1)]
    own_limit = {d: 0.0 if d in blocked_dates else personal_limit(d, daily_limits) for d in calendar}

    def capacities(limit):
        return {d: limit if own_limit[d] is None else own_limit[d] for d in calendar}

    warnings = []
    recommendations = []
    normal_capacity = capacities(normal_limit)
    for deadline in sorted({due[i] for i in due if i not in overdue and due[i] >= start_date}):
        required = sum(float(t["hours"]) for t in ordered
                       if t["id"] not in overdue and start_date <= due[t["id"]] <= deadline)
        possible = sum(h for d, h in normal_capacity.items() if d <= deadline)
        if required > possible + EPS:
            recommendations.append(
                f"До {deadline:%d.%m} нужно {required:g} ч, а свободно только {possible:g} ч. "
                "Посмотри вкладку «Оптимизированный», перенеси дедлайн или уменьши объём.")
    for task in ordered:
        if task.get("start_date") and date.fromisoformat(str(task["start_date"])) > _deadline(task):
            warnings.append(f"«{task['name']}»: начало позже дедлайна, занятие невозможно запланировать.")
    if overdue:
        warnings.append("Есть просроченные задания: они поставлены на ближайшее свободное время.")

    # Overload is a conscious choice and is capped to avoid absurd schedules.
    daily_limit = normal_limit
    if allow_overload:
        needed = normal_limit
        for first in set(begin.values()):
            for deadline in set(due.values()):
                if deadline < first:
                    continue
                required = sum(remaining[i] for i in due if begin[i] >= first and due[i] <= deadline)
                span = [own_limit[d] for d in calendar if first <= d <= deadline]
                free_days = span.count(None)
                if free_days:
                    needed = max(needed, (required - sum(h for h in span if h is not None)) / free_days)
        if needed > normal_limit + EPS:
            daily_limit = max(normal_limit, min(INTENSIVE_CAP, math.ceil(needed * 1.35 * 2) / 2))
    capacity = capacities(daily_limit)

    # through[d] = total capacity up to and including d, for quick range sums.
    through = {}
    total = 0.0
    for d in calendar:
        total += capacity[d]
        through[d] = total
    open_days = {}
    count = 0
    for d in calendar:
        count += capacity[d] > 0
        open_days[d] = count

    used = {d: 0.0 for d in dates}
    rows = []
    for day in workable:
        available = capacity[day]
        active = [t for t in ordered if remaining[t["id"]] > .001 and begin[t["id"]] <= day <= due[t["id"]]]
        if not active or available <= 0:
            continue
        deadlines = sorted({due[i] for i in due if remaining[i] > .001 and due[i] >= day})
        # must[D]: hours that have to be done today, otherwise work due by D
        # no longer fits into the days that are left.
        must = {}
        for deadline in deadlines:
            workload = sum(remaining[i] for i in due if day <= due[i] <= deadline)
            must[deadline] = workload - (through[deadline] - through[day])
        pace = max(sum(remaining[t["id"]] for t in active if due[t["id"]] <= deadline)
                   / max(1, open_days[deadline] - open_days[day] + 1) for deadline in deadlines)
        required = max(must.values())
        catching_up = any(t["id"] in overdue for t in active)
        imminent = catching_up or any(due[t["id"]] <= day + timedelta(days=3) for t in active)
        if (day.weekday() >= 5 and prefer_weekends and not imminent
                and required <= EPS and pace < daily_limit * .8):
            continue
        # Leave some slack on comfortable days, but use full capacity when necessary.
        budget = max(required, pace * 1.15, min(normal_limit, 1.5))
        budget = min(available, math.ceil(budget * 4 - EPS) / 4)
        if catching_up or pace >= daily_limit * .85:
            budget = available

        visited = set()

        def urgency(t):
            days_left = max(1, (due[t["id"]] - day).days + 1)
            demand = remaining[t["id"]] / days_left
            first_study_bonus = 0.8 if t["id"] not in visited and t["difficulty"] >= 4 else 0
            return (demand / max(daily_limit, .25) * 6
                    + t["difficulty"] * .5 + first_study_bonus
                    + (100 if t["id"] in overdue else 0)
                    - (0.7 if t["id"] in visited else 0)
                    - max(0, days_left - 3) * .03)

        def study(options, hours):
            """Give hours to the most urgent options; return how many were placed."""
            placed = 0.0
            while hours - placed > .0001:
                options = [t for t in options if remaining[t["id"]] > .001]
                if not options:
                    break
                task = max(options, key=urgency)
                chunk = min(remaining[task["id"]], hours - placed)
                _add(rows, day, "📚 Изучение", task, chunk)
                remaining[task["id"]] -= chunk
                used[day] += chunk
                placed += chunk
                visited.add(task["id"])
            return placed

        # First what cannot wait, nearest deadline first; then everything else.
        for deadline in deadlines:
            due_now = [t for t in active if due[t["id"]] <= deadline]
            done_now = sum(r["Часов"] for r in rows if r["Дата"] == day
                           and due[r["id"]] <= deadline)
            lacking = min(must[deadline] - done_now, available - used[day])
            if lacking > EPS:
                study(due_now, min(available - used[day], math.ceil(lacking * 4 - EPS) / 4))
        study(active, budget - used[day])

    # Schedule reviews of studied material, including unfinished long topics.
    # The date is relative to the first actual study session, so difficult
    # one-hour tasks still receive review opportunities before the deadline.
    for task in ordered:
        sessions = [r["Дата"] for r in rows if r["Статус"] == "📚 Изучение" and r["id"] == task["id"]]
        if not sessions:
            continue
        deadline = min(_deadline(task), latest)
        first = min(sessions)
        difficulty = task["difficulty"]
        gaps = (1, 3, 6, 10, 15, 21) if difficulty >= 4 else (
            (2, 6, 13, 21) if difficulty == 3 else (3, 10, 21))
        reviewed = set()
        for gap in gaps:
            target = first + timedelta(days=gap)
            if target > deadline:
                continue
            duration = REVIEW_MINUTES[difficulty] / 60
            # Review must not displace primary work or exceed capacity.
            choices = [d for d in workable if first < d <= deadline
                       and abs((d-target).days) <= 2
                       and used[d] + duration <= capacity[d] + 1e-8]
            if not choices:
                continue
            chosen = min(choices, key=lambda d: (
                abs((d-target).days) * 3
                + (1.5 if prefer_weekends and d.weekday() >= 5 else 0)
                + used[d] / daily_limit))
            if chosen in reviewed:
                continue
            reviewed.add(chosen)
            _add(rows, chosen, "🔁 Повторение", task, duration,
                 "Повторение: " + task["name"])
            used[chosen] += duration
    # Merge multiple study sessions of the same task on one day.
    merged = {}
    for row in rows:
        key = (row["Дата"], row["Статус"], row["id"])
        if key in merged:
            merged[key]["Часов"] = round(merged[key]["Часов"] + row["Часов"], 3)
        else:
            merged[key] = row.copy()
    rows = list(merged.values())
    busy = {r["Дата"] for r in rows}
    for day in dates:
        if day not in busy:
            blocked = day in blocked_dates
            rows.append({"Дата": day, "День": WEEKDAYS[day.weekday()],
                         "Статус": "⛔ Недоступен" if blocked else "🌿 Отдых",
                         "Задание": "Нет занятий (занятой день)" if blocked else "Свободный день",
                         "Предмет": "", "Часов": 0., "Дедлайн": ""})
    rows.sort(key=lambda r: (r["Дата"], 0 if r["Статус"] == "📚 Изучение" else 1))
    unplanned = [t["name"] for t in ordered if remaining[t["id"]] > .001]
    if not workable and ordered:
        warnings.append("В выбранном периоде нет доступных дней для занятий.")
    details = {"warnings": warnings, "recommendations": recommendations,
               "daily_limit": daily_limit, "unplanned_hours": round(sum(remaining.values()), 2)}
    result = pd.DataFrame(rows, columns=COLUMNS)
    return (result, unplanned, details) if return_details else (result, unplanned)

def export_excel(df):
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl", datetime_format="DD.MM.YYYY") as writer:
        output = df.copy()
        output["Дата"] = pd.to_datetime(output["Дата"])
        output.to_excel(writer, sheet_name="Учебный план", index=False, startrow=2)
        ws = writer.sheets["Учебный план"]
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(output.columns))
        title = ws.cell(1, 1, "МОЙ УЧЕБНЫЙ ПЛАН")
        title.font = Font(size=17, bold=True, color="FFFFFF")
        title.fill = PatternFill("solid", fgColor="162440")
        title.alignment = Alignment(horizontal="center")
        ws.row_dimensions[1].height = 34
        for cell in ws[3]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="274D79")
            cell.alignment = Alignment(horizontal="center")
        # Every date forms a visually distinct block, including multiple
        # subjects and reviews on the same day.
        last_day = None
        group_start = 4
        groups = []
        day_index = -1
        for row in ws.iter_rows(min_row=4):
            current_day = row[0].value.date() if hasattr(row[0].value, "date") else row[0].value
            if current_day != last_day:
                if last_day is not None:
                    groups.append((group_start, row[0].row - 1))
                group_start = row[0].row
                day_index += 1
                last_day = current_day
            status = row[2].value
            bg = ("F7DDE0" if status == "⛔ Недоступен" else
                  "DDF4E4" if status == "🌿 Отдых" else
                  "FFF0C8" if status == "🔁 Повторение" else
                  ("EAF1FA" if day_index % 2 == 0 else "FFFFFF"))
            for cell in row:
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    cell.data_type = "s"  # a task name must not become a formula
                cell.fill = PatternFill("solid", fgColor=bg)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if row[0].row == group_start:
                    cell.border = Border(top=Side(style="medium", color="42658D"))
            row[0].number_format = "DD.MM.YYYY"
            ws.row_dimensions[row[0].row].height = 28
        if last_day is not None:
            groups.append((group_start, ws.max_row))
        for first, last in groups:
            if last > first:
                ws.merge_cells(start_row=first, start_column=1, end_row=last, end_column=1)
                ws.merge_cells(start_row=first, start_column=2, end_row=last, end_column=2)
            for col in (1, 2):
                cell = ws.cell(first, col)
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.font = Font(bold=True, color="193B62", size=11)
        for i, width in enumerate([16, 19, 19, 35, 24, 12, 18], 1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:G{ws.max_row}"
    return buffer.getvalue()
