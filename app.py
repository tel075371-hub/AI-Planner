import json
import uuid
from datetime import date, datetime, timedelta
from html import escape as html_escape
from pathlib import Path
from zoneinfo import ZoneInfo
import logging
import re
import altair as alt
import streamlit.components.v1 as components
import pandas as pd
import streamlit as st
from ai_engine import LEVELS, clean_feedback, train_model, explain_many
from pixel_agent import (guess_intent, interpret_pixel, is_time_window, local_answer, offline_reply, parse_hours,
                         parse_minutes, parse_when, remember_facts, validate_task_fields)
from study_scheduler import WEEKDAYS, build_schedule, export_excel, personal_limit, suggest_end

st.set_page_config(page_title='AI Student Planner 2.0', page_icon='🎓', layout='wide')

def local_today():
    """Today for the user: the server may live in another time zone."""
    try:
        return datetime.now(ZoneInfo(st.context.timezone)).date()
    except Exception:  # time zone is unknown
        return date.today()

TODAY = local_today()
PAGE_ICONS = {'Главная':':material/home:','Мои задания':':material/checklist:','AI-анализ':':material/insights:',
              'Расписание':':material/calendar_month:'}
NAV_LABELS = {'Мои задания':'Задания','AI-анализ':'Анализ'}  # short names for the top bar
ACCENTS = {'Фиолетовый':('violet','#8B6FE0'),'Синий':('blue','#4A82DC'),'Зелёный':('green','#3C9A76'),'Малиновый':('pink','#CF5590')}
THEMES = {'Светлая':':material/light_mode:','Тёмная':':material/dark_mode:','Авто':':material/contrast:'}
DAYS_SHORT = ['Пн','Вт','Ср','Чт','Пт','Сб','Вс']
MONTHS = ['января','февраля','марта','апреля','мая','июня','июля','августа','сентября','октября','ноября','декабря']
st.markdown('<style>'+Path(__file__).with_name('styles.css').read_text(encoding='utf-8')+'</style>', unsafe_allow_html=True)

def accent_color(): return ACCENTS[st.session_state.get('ui_accent') or 'Фиолетовый'][1]

def bar_chart(labels, values, title='Часы', height=225):
    """Bars in the given order: st.bar_chart sorts text labels alphabetically."""
    data=pd.DataFrame({'label':list(labels),'value':[round(float(v),2) for v in values]})
    st.altair_chart(alt.Chart(data).mark_bar(color=accent_color(),cornerRadiusTopLeft=4,cornerRadiusTopRight=4).encode(
        x=alt.X('label:N',sort=None,title=None,axis=alt.Axis(labelAngle=0,labelLimit=110)),
        y=alt.Y('value:Q',title=title,axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip('label:N',title=' '),alt.Tooltip('value:Q',title=title)]).properties(height=height))

# ---- Text helpers ----
def hrs(value):
    """2.5 -> '2,5 ч'."""
    return f'{round(float(value),2):g}'.replace('.',',')+'\u00a0ч'

def plural(n, one, few, many):
    n=abs(int(n))
    if n%10==1 and n%100!=11: return one
    return few if 2<=n%10<=4 and not 12<=n%100<=14 else many

def soft(text):
    """Escaped text in which long words may break between syllables (browsers rarely know Russian ones)."""
    def split(match):
        return re.sub(r'(?i)(?<=[а-яё]{2})([аеёиоуыэюя][бвгджзйклмнпрстфхцчшщ]?)(?=[бвгджзклмнпрстфхцчшщ][аеёиоуыэюя][а-яё])',
                      '\\1\u00ad',match.group())
    return html_escape(re.sub(r'[А-Яа-яЁё]{10,}',split,str(text)))

def icon(name): return f'<span class="ico" aria-hidden="true">{name}</span>'

def subject_class(subject):
    """The same subject has the same colour on every page."""
    subjects=list(dict.fromkeys(t['subject'] for t in st.session_state.tasks))
    return f's{subjects.index(subject)%8}' if subject in subjects else 's6'

SUBJECT_ICONS = [(r'python|java|программ|информат|код|алгоритм|баз[аы] дан|веб|it','code'),
    (r'матем|алгебр|геометр|анализ|статист|вероятн|дискрет','calculate'),(r'физик|механик|электр','bolt'),(r'хими','science'),
    (r'биолог|эколог|анатом|медиц','biotech'),(r'истор|археол','account_balance'),(r'англ|немец|франц|язык|перевод','translate'),
    (r'литерат|чтен','menu_book'),(r'эконом|финанс|бухгал|маркет|менедж','trending_up'),(r'психол|философ|социол','psychology'),
    (r'географ|геолог','public'),(r'прав|юрид','gavel'),(r'дизайн|рисов|искусств|черчен','palette'),(r'музык','music_note'),
    (r'физ-?ра|физкульт|спорт|физическая культ','sports_soccer')]

def subject_icon(subject):
    name=str(subject).lower()
    if re.search(SUBJECT_ICONS[-1][0],name): return 'sports_soccer'  # before "физика"
    return next((symbol for words,symbol in SUBJECT_ICONS if re.search(r'\b('+words+')',name)),'book_2')

def subject_tag(subject):
    return f'<span class="tag {subject_class(subject)}">{icon(subject_icon(subject))} {soft(subject)}</span>'

# ---- Blocks used on several pages ----
def notice(items):
    """All messages of a page in one block; items are (tone, text), tone: bad, warn or info."""
    if items:
        tone=next(x for x in ('bad','warn','info') if any(t==x for t,_ in items))
        rows=''.join('<li>'+html_escape(re.sub(r'(\d)\.(\d+ ч)',r'\1,\2',text))+'</li>' for _,text in items)
        st.html(f'<div class="notice {tone}" role="status">{icon("info" if tone=="info" else "error")}<ul>{rows}</ul></div>')

def empty_state(symbol, title, text, label=None, key=None, on_click=None, args=()):
    with st.container(key='empty_'+(key or symbol)):
        st.html(f'<div class="empty">{icon(symbol)}<b>{html_escape(title)}</b><p>{html_escape(text)}</p></div>')
        if label:
            st.button(label,key=key,type='primary',on_click=on_click,args=args)

def progress_track(done, total, key):
    """The bar fills from its previous value, so the motion shows what has just changed."""
    share=round(done/total,4) if total else 0
    before=st.session_state.get('bar_'+key,0)
    st.session_state['bar_'+key]=share
    return (f'<div class="progress-track" role="progressbar" aria-label="Выполнено заданий" aria-valuemin="0" aria-valuemax="{total}" aria-valuenow="{done}">'
            f'<i style="--from:{before};--to:{share}"></i></div>')

def progress_bar(done, total, note=''):
    st.html(f'<div class="progress"><div class="progress-text"><b>{icon("task_alt")} Выполнено {done} из {total}</b><span>{html_escape(note)}</span></div>'
            f'{progress_track(done,total,"tasks")}</div>')

def stat(symbol, label, value, tone='', extra=''):
    return f'<div class="stat {tone}"><span class="chip">{icon(symbol)}</span><div><small>{label}</small><b>{value}</b>{extra}</div></div>'

def say(text, symbol='check_circle'):
    """A short message that survives the rerun after a change."""
    st.session_state.toast=(text,f':material/{symbol}:')

def session_kind(status):
    return 'blocked' if 'Недоступ' in status else 'rest' if 'Отдых' in status else 'review' if 'Повтор' in status else ''

def plan_items(entries):
    """Sessions of one day, coloured by subject."""
    items=[]
    for _,r in entries.iterrows():
        kind=session_kind(str(r['Статус']))
        if kind in ('rest','blocked'):
            items.append(f'<div class="plan-item off">{icon("spa" if kind=="rest" else "block")} {"Отдых" if kind=="rest" else "Без учёбы"}</div>')
        else:
            items.append(f'<div class="plan-item {subject_class(r["Предмет"])} {kind}" title="{html_escape(str(r["Задание"]))}">'
                         f'<b>{soft(r["Предмет"])}</b><em>{soft(r["Задание"])}</em>'
                         f'<span>{"Повторение · " if kind else ""}{hrs(r["Часов"])}</span></div>')
    return ''.join(items)

def plan_days(df, days, kind='week-grid'):
    cards=[]
    for d in days:
        now=d==TODAY
        cards.append(f'<div class="week-day{" today" if now else ""}"><div class="week-date"><b>{DAYS_SHORT[d.weekday()]} {d:%d.%m}</b>'
                     f'{"<small>сегодня</small>" if now else ""}</div><div class="week-items">{plan_items(df[df["Дата"]==d])}</div></div>')
    st.html(f'<div class="{kind}">{"".join(cards)}</div>')

def week_view(df, view_key):
    if df.empty:
        empty_state('event_busy','Занятий нет','В выбранном периоде нет учебных дней. Выбери другие даты.',key=None)
        return
    days=sorted(df['Дата'].unique())
    start=0
    if len(days)>7:
        start=st.selectbox('Неделя',list(range(0,len(days),7)),format_func=lambda x:days[x].strftime('%d.%m')+' — '+days[min(x+6,len(days)-1)].strftime('%d.%m'),key='week_'+view_key)
    plan_days(df,days[start:start+7])

# Each browser keeps its own private planner state. Never load shared tasks.json.
browser_storage = components.declare_component(
    "planner_browser_storage", path=str(Path(__file__).with_name("browser_storage"))
)
PREF_KEYS = ("plan_hours", "plan_auto_horizon", "plan_start",
             "plan_end", "plan_weekends", "arunaz_limits", "ui_theme", "ui_accent")

def to_date(value, default=None):
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return default

def to_number(value, default, low, high):
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return default

def clean_task(raw):
    """Repair a stored task so that one broken field cannot stop the whole site."""
    start = to_date(raw.get('start_date'), TODAY)
    deadline = to_date(raw.get('deadline'), max(start, TODAY))
    return {**raw, 'id': str(raw.get('id') or uuid.uuid4()), 'name': str(raw.get('name') or 'Без названия'),
            'subject': str(raw.get('subject') or 'Без предмета'),
            'start_date': min(start, deadline).isoformat(), 'deadline': deadline.isoformat(),
            'difficulty': int(to_number(raw.get('difficulty'), 3, 1, 5)),
            'hours': to_number(raw.get('hours'), 1., .5, 100.), 'done': bool(raw.get('done'))}

def look_marker():
    """CSS reads the theme and the accent from this empty element."""
    state = st.session_state
    dark = getattr(st.context.theme, 'type', None) == 'dark'
    st.html(f'<i class="look look-{"dark" if dark else "light"} look-{ACCENTS[state.get("ui_accent") or "Фиолетовый"][0]}"></i>')

if "_browser_loaded" not in st.session_state:
    result = browser_storage(mode="read", key="planner_storage", default=None)
    if result is None:
        st.stop()
    if result.get("kind") == "error":
        st.error("Не удалось прочитать данные браузера: " + result.get("message", ""))
        st.stop()
    stored = result.get("data") or {}
    tasks = stored.get("tasks")
    st.session_state.tasks = [clean_task(x) for x in tasks if isinstance(x, dict)] if isinstance(tasks, list) else []
    blocked = stored.get("blocked_days")
    st.session_state.blocked_days = [d for d in map(to_date, blocked if isinstance(blocked, list) else []) if d]
    st.session_state.plan_hours = int(to_number(stored.get("plan_hours"), 3, 1, 12))
    st.session_state.plan_auto_horizon = stored.get("plan_auto_horizon") is not False
    st.session_state.plan_weekends = stored.get("plan_weekends") is not False
    for key in ("plan_start", "plan_end"):
        if to_date(stored.get(key)):
            st.session_state[key] = to_date(stored[key])
    limits = stored.get("arunaz_limits")
    st.session_state.arunaz_limits = {str(k): to_number(v, 0., 0., 24.) for k,v in limits.items()
                                      if to_date(k) or k in list('0123456')} if isinstance(limits, dict) else {}
    st.session_state.priority_feedback = clean_feedback(stored.get("priority_feedback"))
    st.session_state.pixel_memory = stored.get("pixel_memory", {}) if isinstance(stored.get("pixel_memory"), dict) else {}
    saved_messages = stored.get("arunaz_messages")
    if isinstance(saved_messages, list):
        st.session_state.arunaz_messages = [m for m in saved_messages[-80:] if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)]
    st.session_state.ui_theme = stored.get("ui_theme") if stored.get("ui_theme") in THEMES else 'Светлая'
    st.session_state.ui_accent = stored.get("ui_accent") if stored.get("ui_accent") in ACCENTS else 'Фиолетовый'
    if result.get("page") in PAGE_ICONS:  # the same section after the page is refreshed
        st.session_state.main_page = result["page"]
    st.session_state._browser_loaded = True
    st.rerun()

# Changes proposed by Pixel are applied here: a widget's value cannot be set once the widget is drawn.
st.session_state.update(st.session_state.pop('pref_update', {}))
# Streamlit forgets a widget's value once the widget is off screen, so settings used
# to reset on every page change. Assigning the value again keeps it.
for key in PREF_KEYS:
    if key in st.session_state:
        st.session_state[key] = st.session_state[key]
st.session_state.plan_start = max(TODAY, st.session_state.get('plan_start', TODAY))
look_marker()

def browser_payload():
    payload = {"tasks": st.session_state.tasks,
               "blocked_days": [d.isoformat() for d in st.session_state.get("blocked_days", [])]}
    for key in PREF_KEYS:
        if key in st.session_state:
            value = st.session_state[key]
            payload[key] = value.isoformat() if isinstance(value, date) else value
    if isinstance(st.session_state.get("arunaz_messages"), list):
        payload["arunaz_messages"] = st.session_state.arunaz_messages[-80:]
    payload["priority_feedback"] = st.session_state.get("priority_feedback", [])
    payload["pixel_memory"] = st.session_state.get("pixel_memory", {})
    return payload

def days_left(t): return (date.fromisoformat(t['deadline'])-TODAY).days

def features(t): return [max(-10,min(90,days_left(t))),int(t['difficulty']),float(t['hours'])]

@st.cache_resource(max_entries=20, show_spinner='Готовлю модель приоритетов…')
def get_model(feedback_json):
    return train_model(json.loads(feedback_json))

LEVEL = LEVELS
LEVEL_CLASS = {0:'low',1:'mid',2:'high'}
LEVEL_ICONS = {0:'arrow_downward',1:'drag_handle',2:'arrow_upward'}
_analysis = {}

def analyse(t):
    """(level, confidence, reasons). All tasks are scored in one call, once per page run."""
    key = tuple(features(t))
    if key not in _analysis:
        rows = list({tuple(features(x)) for x in st.session_state.tasks} | {key})
        model = get_model(json.dumps(st.session_state.get('priority_feedback', []), sort_keys=True))
        _analysis.update(zip(rows, explain_many(model, rows)))
    return _analysis[key]

def priority(t): return analyse(t)[0]

def pending(): return [t for t in st.session_state.tasks if not t.get('done',False)]

def ranked(): return sorted(pending(),key=lambda t:(-priority(t),days_left(t),-int(t['difficulty'])))


def due_text(t):
    left=days_left(t)
    if left<-1: return f'просрочено на {-left} {plural(left,"день","дня","дней")}'
    return {-1:'просрочено на 1 день',0:'сегодня',1:'завтра'}.get(left) or f'через {left} {plural(left,"день","дня","дней")}'

def due_pill(t):
    left=days_left(t)
    tone='late' if left<0 else 'soon' if left<=2 else ''
    return f'<span class="due {tone}" title="Дедлайн {to_date(t["deadline"]):%d.%m.%Y}">{icon("local_fire_department" if left<=2 else "event")} {due_text(t)}</span>'

def task_html(t, extra=''):
    """Name, subject, deadline and hours of a task. The stripe on the left shows the priority."""
    done=bool(t.get('done'))
    return (f'<div class="task {"done" if done else LEVEL_CLASS[priority(t)]}"><div class="task-name">{soft(t["name"])}</div>'
            f'<div class="task-meta">{subject_tag(t["subject"])}{"" if done else due_pill(t)}<span>{icon("schedule")} {hrs(t["hours"])}</span><span>до {to_date(t["deadline"]):%d.%m.%Y}</span></div>{extra}</div>')

def plan_end_for(tasks):
    """End of a plan that covers every deadline and catches up on overdue work."""
    return suggest_end(tasks, st.session_state.plan_hours, TODAY,
                       st.session_state.blocked_days, st.session_state.arunaz_limits)

def limit_label(key):
    """'2026-12-20' -> '20.12', '5' -> 'каждая суббота'."""
    day = to_date(key)
    if day:
        return f'{day:%d.%m}'
    index = int(key)
    return ['каждый','каждый','каждая','каждый','каждая','каждая','каждое'][index]+' '+WEEKDAYS[index].lower()


def open_page(name, new_task=False):
    st.session_state.main_page=name
    st.session_state.adding_task=new_task

def ask_pixel(text=None):
    """Open the chat; with a text also send it, as if the user had typed it."""
    st.session_state.pixel_open=True
    if text:
        st.session_state.pixel_ask=text

def toggle_pixel(): st.session_state.pixel_open=not st.session_state.get('pixel_open',False)

def clear_chat():
    for key in ('arunaz_messages','pixel_pending','pixel_show_schedule','pixel_last_days','chat_clearing'):
        st.session_state.pop(key,None)
    st.session_state.pixel_memory={}

def settings_panel():
    """Only the look of the site: study settings are in the schedule, next to what they change."""
    st.html(f'<h3>{icon("palette")} Оформление</h3>')
    st.segmented_control('Тема',list(THEMES),format_func=lambda x:f'{THEMES[x]} {x}',required=True,key='ui_theme')
    st.segmented_control('Цвет',list(ACCENTS),required=True,key='ui_accent')

page=st.session_state.get('main_page')
if page not in PAGE_ICONS:
    page=st.session_state.main_page=next(iter(PAGE_ICONS))
with st.container(key='topbar',horizontal=True,vertical_alignment='center'):
    st.html(f'<div class="brand"><span class="chip">{icon("school")}</span><b>AI Planner</b></div>',width='content')
    with st.container(key='nav',horizontal=True):
        st.html(f'<i class="at-{list(PAGE_ICONS).index(page)}"></i>')
        for target,symbol in PAGE_ICONS.items():
            st.button(NAV_LABELS.get(target,target),icon=symbol,key='nav_'+target,type='primary' if page==target else 'secondary',on_click=open_page,args=(target,))
    with st.container(key='tools',horizontal=True,width='content',vertical_alignment='center'):
        st.button('Новое задание',icon=':material/add:',type='primary',key='tool_add',on_click=open_page,args=('Мои задания',True))
        st.button('Пиксель',icon=':material/smart_toy:',key='tool_pixel',help='Помощник Пиксель',on_click=toggle_pixel)
        with st.popover('Настройки',icon=':material/settings:',key='tool_settings',help='Настройки'):
            settings_panel()

def home_page():
    active=ranked()
    tasks=st.session_state.tasks
    st.title(f':material/wb_sunny: Сегодня, {TODAY.day} {MONTHS[TODAY.month-1]}')
    if not tasks:
        empty_state('school','Учись умнее. Успевай больше.','Добавь первое задание: планировщик сам разложит его по дням и подскажет, с чего начать.',
                    'Добавить задание','home_add',open_page,('Мои задания',True))
        return
    preview=pd.DataFrame()
    if active:
        preview,_,_=build_schedule(active,st.session_state.plan_hours,7,today=TODAY,
            prefer_weekends=st.session_state.plan_weekends,
            allow_overload=False,return_details=True,start_date=TODAY,end_date=TODAY+timedelta(days=6),
            blocked_dates=st.session_state.blocked_days,
            daily_limits=st.session_state.arunaz_limits)
    study=preview[preview['Часов']>0] if not preview.empty else preview
    today_rows=study[study['Дата']==TODAY] if not study.empty else study
    done=len(tasks)-len(active)
    late=sum(days_left(t)<0 for t in active)
    if late: last=stat('warning','Просрочено',f'{late} {plural(late,"задание","задания","заданий")}','bad')
    elif active: last=stat('flag','Ближайший срок',due_text(min(active,key=days_left)),'warn')
    else: last=stat('celebration','Долгов нет','всё сдано','ok')
    st.html('<div class="stats">'+stat('task_alt','Выполнено',f'{done} из {len(tasks)}','ok',progress_track(done,len(tasks),'home'))
            +stat('checklist','Осталось',f'{len(active)} {plural(len(active),"задание","задания","заданий")}')
            +stat('schedule','Работы на',hrs(sum(float(t['hours']) for t in active)),'info')+last+'</div>')
    left,right=st.container(key='home_top').columns(2,gap='medium')
    with left:
        head=f'<div class="panel-head"><h2>{icon("today")} Что делать сегодня</h2>'
        if len(today_rows):
            st.html(f'<section class="panel">{head}<span>{hrs(today_rows["Часов"].sum())}</span></div><div class="today-list">'+''.join(
                        f'<div class="today-row {subject_class(r["Предмет"])}"><span class="chip">{icon(subject_icon(r["Предмет"]))}</span><div><b>{soft(r["Задание"])}</b><small>{soft(r["Предмет"])}{" · повторение" if session_kind(str(r["Статус"])) else ""}</small></div><span>{hrs(r["Часов"])}</span></div>'
                        for _,r in today_rows.iterrows())+'</div></section>')
        else:
            if not active: text='Все задания выполнены. Можно отдыхать.'
            elif study.empty: text='На ближайшую неделю занятий нет.'
            else:
                r=study.iloc[0]
                text=f'Сегодня свободный день. Дальше по плану: {DAYS_SHORT[r["Дата"].weekday()]} {r["Дата"]:%d.%m}, {r["Предмет"]}, {hrs(r["Часов"])}.'
            st.html(f'<section class="panel">{head}</div><p class="calm">{icon("spa")} {html_escape(text)}</p></section>')
    with right, st.container(key='panel_urgent'):
        with st.container(key='head_urgent',horizontal=True,vertical_alignment='center',horizontal_alignment='distribute'):
            st.html(f'<h2>{icon("priority_high")} Срочные задания</h2>',width='content')
            st.button('Все',icon=':material/arrow_forward:',icon_position='right',type='tertiary',key='home_all_tasks',on_click=open_page,args=('Мои задания',))
        if active:
            st.html('<div class="task-list plain">'+''.join(task_html(t) for t in active[:3])+'</div>')
        else:
            st.html(f'<p class="calm">{icon("celebration")} Срочного нет.</p>')
    hours=[float(study[study['Дата']==TODAY+timedelta(days=i)]['Часов'].sum()) if not study.empty else 0. for i in range(7)]
    peak=max(max(hours),1.)
    tiles=[]
    for i,value in enumerate(hours):
        day=TODAY+timedelta(days=i)
        off=day in st.session_state.blocked_days or personal_limit(day,st.session_state.arunaz_limits)==0
        tiles.append(f'<div class="date-tile{" today" if i==0 else ""}"><small>{DAYS_SHORT[day.weekday()]}</small><strong>{day.day}</strong>'
                     f'<div class="load">{icon("spa") if off else ""}<i style="height:{round(100*value/peak)}%"></i></div><span>{"отдых" if off else hrs(value) if value else "—"}</span></div>')
    with st.container(key='head_week',horizontal=True,vertical_alignment='center',horizontal_alignment='distribute'):
        st.html(f'<h2>{icon("date_range")} Ближайшие 7 дней</h2>',width='content')
        st.button('Расписание',icon=':material/arrow_forward:',icon_position='right',type='tertiary',key='home_schedule',on_click=open_page,args=('Расписание',))
    st.html('<div class="date-strip">'+''.join(tiles)+'</div>')

def tasks_page():
    st.title(':material/checklist: Мои задания')
    tasks=st.session_state.tasks
    total=len(tasks)
    done_count=sum(bool(t.get('done')) for t in tasks)
    if tasks:
        with st.container(key='panel_tasks'):
            progress_bar(done_count,total,f'осталось {hrs(sum(float(t["hours"]) for t in pending()))}')
    with st.expander('Новое задание',icon=':material/add:',expanded=not tasks or st.session_state.get('adding_task',False)):
        with st.form('add', clear_on_submit=True):
            name=st.text_input('Задание',placeholder='Например, лабораторная №5')
            subject=st.text_input('Предмет',placeholder='Например, Python')
            c1,c2=st.columns(2)
            task_start=c1.date_input('Начало',format='DD.MM.YYYY',value=TODAY)
            deadline=c2.date_input('Дедлайн',format='DD.MM.YYYY',value=TODAY+timedelta(days=3))
            c3,c4=st.columns(2)
            difficulty=c3.select_slider('Сложность',options=[1,2,3,4,5],value=3)
            hours=c4.number_input('Часы',min_value=.5,max_value=100.,value=2.,step=.5)
            if st.form_submit_button('Добавить задание',type='primary',width='stretch'):
                if not name.strip() or not subject.strip():
                    st.error('Заполни задание и предмет.')
                elif task_start>deadline:
                    st.error('Начало не может быть позже дедлайна.')
                else:
                    st.session_state.tasks.append(dict(id=str(uuid.uuid4()),name=name.strip(),subject=subject.strip(),start_date=task_start.isoformat(),deadline=deadline.isoformat(),difficulty=difficulty,hours=float(hours),done=False))
                    st.session_state.adding_task=False
                    say('Задание добавлено')
                    st.rerun()
    if tasks:
        counts={'Активные':total-done_count,'Выполненные':done_count,'Все':total}
        view=st.segmented_control('Показать',list(counts),format_func=lambda x:f'{x} {counts[x]}',default='Активные',required=True,key='task_filter',label_visibility='collapsed')
        shown=[t for t in tasks if view=='Все' or bool(t.get('done'))==(view=='Выполненные')]
        if not shown:
            if view=='Выполненные':
                empty_state('task_alt','Пока ничего не выполнено','Когда закончишь задание, нажми «Готово», и оно появится здесь.')
            else:
                empty_state('task_alt','Все задания выполнены','Отличная работа. Новое задание можно добавить выше.')
        for t in sorted(shown,key=lambda x:x['deadline']):
            level='done' if t.get('done') else LEVEL_CLASS[priority(t)]
            with st.container(key=f'taskrow_{level}_{t["id"]}'):
                left, middle, right = st.columns([6,1.6,1.4],vertical_alignment='center')
                with left:
                    st.html(task_html(t))
                if middle.button('Вернуть' if t.get('done') else 'Готово',icon=':material/undo:' if t.get('done') else ':material/check:',key='toggle_'+t['id'],width='stretch'):
                    t['done']=not bool(t.get('done'))
                    if t['done']: say('Все задания выполнены!' if not pending() else 'Готово, отличная работа','celebration')
                    st.rerun()
                if right.button('Изменить',icon=':material/edit:',key='open_edit_'+t['id'],type='tertiary',width='stretch'):
                    st.session_state.task_deleting=None
                    st.session_state.task_editing=t['id'] if st.session_state.get('task_editing')!=t['id'] else None
                    st.rerun()
                if st.session_state.get('task_editing')==t['id']:
                    with st.form('edit_'+t['id']):
                        n=st.text_input('Название',value=t['name'])
                        subj=st.text_input('Предмет',value=t['subject'])
                        x1,x2=st.columns(2)
                        sd=x1.date_input('Начало',format='DD.MM.YYYY',value=date.fromisoformat(t['start_date']))
                        d=x2.date_input('Дедлайн',format='DD.MM.YYYY',value=date.fromisoformat(t['deadline']))
                        x3,x4=st.columns(2)
                        dif=x3.slider('Сложность',1,5,int(t['difficulty']))
                        h=x4.number_input('Часы',min_value=.5,max_value=100.,value=float(t['hours']),step=.5)
                        b1,b2=st.columns(2)
                        save_clicked=b1.form_submit_button('Сохранить',type='primary',width='stretch')
                        delete_clicked=b2.form_submit_button('Удалить',type='tertiary',width='stretch')
                        if save_clicked:
                            if not n.strip() or not subj.strip() or sd>d:
                                st.error('Проверь название, предмет и даты.')
                            else:
                                t.update(name=n.strip(),subject=subj.strip(),start_date=sd.isoformat(),deadline=d.isoformat(),difficulty=dif,hours=float(h))
                                st.session_state.task_editing=None
                                say('Изменения сохранены')
                                st.rerun()
                        if delete_clicked:
                            st.session_state.task_deleting=t['id']
                            st.rerun()
                    if st.session_state.get('task_deleting')==t['id']:
                        st.warning(f"Удалить задание «{t['name']}»? Вернуть его будет нельзя.")
                        d1,d2=st.columns(2)
                        if d1.button('Удалить навсегда',key='delete_yes_'+t['id'],type='primary',width='stretch'):
                            st.session_state.tasks=[x for x in st.session_state.tasks if x['id']!=t['id']]
                            st.session_state.task_editing=st.session_state.task_deleting=None
                            st.rerun()
                        if d2.button('Оставить задание',key='delete_no_'+t['id'],width='stretch'):
                            st.session_state.task_deleting=None
                            st.rerun()

def analysis_page():
    st.title(':material/insights: AI-анализ')
    tasks=ranked()
    if not tasks:
        empty_state('insights','Анализировать пока нечего','Добавь задание, и здесь появится порядок: что делать первым и почему.',
                    'Добавить задание','ai_add',open_page,('Мои задания',True))
    else:
        counts=[sum(priority(t)==i for t in tasks) for i in range(3)]
        soon=sum(days_left(t)<=3 for t in tasks)
        text=f'{len(tasks)} {plural(len(tasks),"задание","задания","заданий")} на {hrs(sum(float(t["hours"]) for t in tasks))}'
        text+=f', из них {soon} со сроком до 3 дней' if soon else ', срочных сроков нет'
        st.html(f'<section class="panel"><p class="summary">{icon("insights")} {text}.</p><div class="split" aria-hidden="true">'
                +''.join(f'<i class="{LEVEL_CLASS[i]}" style="flex:{counts[i]}"></i>' for i in (2,1,0) if counts[i])
                +'</div><div class="legend">'+''.join(f'<span><i class="{LEVEL_CLASS[i]}"></i>{LEVEL[i]} приоритет: {counts[i]}</span>' for i in (2,1,0))+'</div></section>')
        st.html(f'<h2 class="lone">{icon("format_list_numbered")} Что делать первым</h2>')
        def ranked_html(items, first):
            rows=[]
            for n,t in enumerate(items,first):
                level,confidence,reasons=analyse(t)
                why=f'<div class="why"><span class="level {LEVEL_CLASS[level]}">{icon(LEVEL_ICONS[level])} {LEVEL[level]}</span><span>{html_escape(reasons[0].upper()+reasons[1:])}. Уверенность модели {confidence:.0%}</span></div>'
                rows.append(f'<li><span class="rank">{n}</span>{task_html(t,why)}</li>')
            st.html('<ol class="ranked">'+''.join(rows)+'</ol>')
        ranked_html(tasks[:8],1)
        if len(tasks)>8:
            with st.expander(f'Ещё {len(tasks)-8}',icon=':material/list:'):
                ranked_html(tasks[8:],9)
        with st.expander('Часы по предметам',icon=':material/bar_chart:'):
            by_subject={}
            for t in tasks:
                by_subject[t['subject']]=by_subject.get(t['subject'],0)+float(t['hours'])
            bar_chart(by_subject.keys(),by_subject.values())
        with st.expander('Приоритет неверный? Поправь',icon=':material/edit:'):
            st.caption(f"Модель учится на твоих оценках. Сейчас их учтено: {len(st.session_state.priority_feedback)}. Они хранятся только в этом браузере.")
            chosen=st.selectbox('Задание для оценки',[t['id'] for t in tasks],format_func=lambda i:next(t['name'] for t in tasks if t['id']==i),key='ai_feedback_task')
            item=next(t for t in tasks if t['id']==chosen)
            corrected=st.selectbox('Правильный приоритет',[0,1,2],format_func=lambda i:LEVEL[i],key='ai_feedback_level')
            if st.button('Сохранить оценку'):
                ratings=[x for x in st.session_state.priority_feedback if x['task_id']!=item['id']]
                ratings.append({'task_id':item['id'],'features':features(item),'label':corrected})
                st.session_state.priority_feedback=ratings[-200:]
                st.session_state.feedback_saved=True
                st.rerun()
            if st.session_state.pop('feedback_saved',False):
                st.success('Оценка сохранена, приоритеты пересчитаны.')

def schedule_page():
    st.title(':material/calendar_month: Расписание')
    tasks=ranked()
    per_day=st.session_state.plan_hours
    def end_chosen(): st.session_state.plan_auto_horizon=False
    start_date=st.session_state.plan_start
    default_end=max(start_date,plan_end_for(tasks)) if tasks else start_date+timedelta(days=13)
    # Automatic mode follows the last deadline; picking an end date by hand switches it off.
    if st.session_state.plan_auto_horizon or 'plan_end' not in st.session_state:
        st.session_state.plan_end=default_end
    st.session_state.plan_end=max(start_date,min(st.session_state.plan_end,start_date+timedelta(days=364)))
    action_cols=st.container(key='cols2_actions').columns(3,gap='small')
    with action_cols[0].popover('Даты',icon=':material/calendar_month:',width='stretch'):
        c1,c2=st.columns(2)
        with c1:
            start_date=st.date_input('С',format='DD.MM.YYYY',min_value=TODAY,key='plan_start')
        with c2:
            end_date=st.date_input('По',format='DD.MM.YYYY',min_value=start_date,max_value=start_date+timedelta(days=364),key='plan_end',on_change=end_chosen)
        if not st.session_state.plan_auto_horizon:
            st.caption('Конец плана выбран вручную.')
            st.button('Сделать до последнего дедлайна',icon=':material/event_repeat:',width='stretch',key='plan_auto',on_click=lambda: st.session_state.update(plan_auto_horizon=True))
    prefer_weekends=st.session_state.plan_weekends
    with action_cols[1].popover('Отдых',icon=':material/spa:',width='stretch'):
        st.toggle('Отдыхать по выходным, если успеваю',key='plan_weekends')
        with st.form('schedule_block_range'):
            st.html('<b>Отдельные дни без учёбы</b>')
            bc1, bc2 = st.columns(2)
            block_start = bc1.date_input('С',format='DD.MM.YYYY',value=start_date, min_value=start_date, max_value=end_date, key='block_start')
            block_end = bc2.date_input('По',format='DD.MM.YYYY',value=start_date, min_value=start_date, max_value=end_date, key='block_end')
            if st.form_submit_button('Освободить дни',icon=':material/add:', type='primary'):
                if block_end < block_start:
                    st.error('Конец периода раньше начала.')
                else:
                    current = set(st.session_state.blocked_days)
                    for i in range((block_end-block_start).days+1):
                        current.add(block_start+timedelta(days=i))
                    st.session_state.blocked_days = sorted(current)
                    st.rerun()
        blocked_dates = sorted(d for d in st.session_state.blocked_days if start_date <= d <= end_date)
        if blocked_dates:
            st.caption('Дни без учёбы: '+', '.join(d.strftime('%d.%m') for d in blocked_dates))
            remove_day = st.selectbox('Вернуть учебный день', options=blocked_dates,
                format_func=lambda d: d.strftime('%d.%m'), key='schedule_unblock')
            c_remove, c_clear = st.columns(2)
            if c_remove.button('Вернуть день', width='stretch'):
                st.session_state.blocked_days.remove(remove_day)
                st.rerun()
            if c_clear.button('Очистить все', width='stretch'):
                st.session_state.blocked_days = []
                st.rerun()
    with action_cols[2].popover('Время',icon=':material/schedule:',width='stretch'):
        st.slider('Часов в день',1,12,key='plan_hours')
        with st.form('schedule_day_limit'):
            st.html('<b>Другое время в отдельный день</b>')
            lc1, lc2 = st.columns(2)
            limit_day = lc1.date_input('Дата',format='DD.MM.YYYY',value=start_date, min_value=start_date, max_value=end_date, key='limit_day')
            limit_hours = lc2.number_input('Часов', min_value=0., max_value=12., value=float(per_day), step=.5, key='limit_hours')
            if st.form_submit_button('Сохранить время', type='primary'):
                limits = dict(st.session_state.get('arunaz_limits', {}))
                limits[limit_day.isoformat()] = float(limit_hours)
                st.session_state.arunaz_limits = limits
                st.rerun()
        active_limits = {k:v for k,v in st.session_state.arunaz_limits.items()
                         if k in list('0123456') or start_date.isoformat()<=k<=end_date.isoformat()}
        if active_limits:
            st.caption('Свои часы: '+', '.join(f'{limit_label(k)} — {v:g} ч' for k,v in sorted(active_limits.items())))
            remove_limit = st.selectbox('Сбросить ограничение', sorted(active_limits),
                format_func=lambda k: f'{limit_label(k)} — {active_limits[k]:g} ч', key='schedule_limit_remove')
            if st.button('Сбросить время'):
                st.session_state.arunaz_limits = {k:v for k,v in st.session_state.arunaz_limits.items() if k!=remove_limit}
                st.rerun()
    if not tasks:
        empty_state('calendar_month','Расписание появится здесь','Добавь задание с дедлайном, и планировщик разложит часы по дням.',
                    'Добавить задание','schedule_add',open_page,('Мои задания',True))
    else:
        (regular, regular_missing, regular_info), (smart, smart_missing, smart_info) = [
            build_schedule(tasks, per_day, (end_date-TODAY).days+1, today=TODAY, prefer_weekends=prefer_weekends,
                allow_overload=overload, return_details=True, start_date=start_date, end_date=end_date,
                blocked_dates=st.session_state.blocked_days, daily_limits=st.session_state.arunaz_limits)
            for overload in (False, True)]
        tab1, tab2 = st.tabs([':material/person: Мой режим', ':material/auto_awesome: Оптимизированный'])
        for tab, df, missing, details, filename in [
            (tab1, regular, regular_missing, regular_info, 'study_plan_my_limit.xlsx'),
            (tab2, smart, smart_missing, smart_info, 'study_plan_optimized.xlsx')
        ]:
            with tab:
                messages=[]
                if missing:
                    messages.append(('bad',f"Не помещается {hrs(details['unplanned_hours'])}: {', '.join(missing)}. Прибавь часы в день или убери дни отдыха."))
                if end_date < default_end:
                    messages.append(('warn','Выбранный период короче планового. Часть заданий может не поместиться.'))
                if details['daily_limit'] > per_day:
                    messages.append(('warn',f"Здесь до {hrs(details['daily_limit'])} в день вместо {hrs(per_day)}. Это рекомендация, а не обязательство."))
                messages+=[('warn',m) for m in details['warnings']]
                if tab is tab1:
                    messages+=[('info',m) for m in details['recommendations']]
                st.html(f'<p class="plan-summary"><span>{icon("schedule")} <b>{hrs(round(df["Часов"].sum(),1))}</b> занятий</span><span>{icon("speed")} до {hrs(details["daily_limit"])} в день</span><span>{icon("date_range")} {start_date:%d.%m} — {end_date:%d.%m}</span></p>')
                notice(messages)
                week_view(df, filename)
                with st.expander('Таблица и график',icon=':material/table_chart:'):
                    st.dataframe(df, width='stretch', hide_index=True)
                    st.bar_chart(df.groupby('Дата')['Часов'].sum(),color=accent_color())
                st.download_button('Скачать Excel',icon=':material/download:', data=lambda df=df: export_excel(df),
                    file_name=filename,
                    mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    key=filename)

PAGES={'Главная':home_page,'Мои задания':tasks_page,'AI-анализ':analysis_page,'Расписание':schedule_page}
with st.container(key=f'page_{list(PAGES).index(page)}'):
    PAGES[page]()
if 'toast' in st.session_state:
    text,symbol=st.session_state.pop('toast')
    st.toast(text,icon=symbol)

# ---- Pixel: the assistant in a floating window, available on every page ----
def pixel_schedule(limits=None):
    active = ranked()
    if not active:
        return None, [], {'warnings': [], 'unplanned_hours': 0}
    horizon = (plan_end_for(active)-TODAY).days+1
    return build_schedule(active, st.session_state.plan_hours, horizon, today=TODAY,
        prefer_weekends=st.session_state.plan_weekends,
        return_details=True, blocked_dates=st.session_state.blocked_days,
        daily_limits=limits if limits is not None else st.session_state.arunaz_limits)

def pixel_context():
    task_rows = []
    for t in st.session_state.tasks:
        label, confidence, reasons = analyse(t)
        task_rows.append({**t, 'priority': LEVEL[label], 'confidence': round(float(confidence), 3),
                          'priority_factors': str(reasons), 'days_left': days_left(t)})
    return {'tasks': task_rows, 'today': f'{TODAY.isoformat()}, {WEEKDAYS[TODAY.weekday()]}',
            'total': len(task_rows), 'completed': sum(bool(t.get('done')) for t in task_rows),
            'settings': {'hours_per_day': st.session_state.plan_hours,
                         'prefer_weekends': st.session_state.plan_weekends,
                         'blocked_days': [str(d) for d in st.session_state.get('blocked_days', [])],
                         'daily_limits': st.session_state.get('arunaz_limits', {})},
            'memory': st.session_state.get('pixel_memory', {}),
            'available_pages': list(PAGE_ICONS)}

def pixel_read_action(intent, action, question):
    tasks = ranked()
    if intent == 'overview':
        total = len(st.session_state.tasks)
        done = sum(bool(t.get('done')) for t in st.session_state.tasks)
        return f'В твоём планировщике {total} заданий, выполнено {done}, осталось {total-done}. Разделы: {", ".join(PAGE_ICONS)}. Я всегда под рукой в углу экрана, а тема и цвет меняются вверху, в настройках.'
    if intent == 'settings':
        limits = st.session_state.get('arunaz_limits', {})
        own = '; '.join(f'{limit_label(k)} — {v:g} ч' for k,v in sorted(limits.items())) or 'нет'
        off = ', '.join(f'{d:%d.%m}' for d in st.session_state.blocked_days) or 'нет'
        return f"Сейчас установлено {st.session_state.plan_hours} ч в день. Свои часы по дням: {own}. Дни без учёбы: {off}."
    if intent in ('tasks', 'priority'):
        if not tasks:
            return 'Пока нет невыполненных заданий.'
        rows = []
        for t in tasks[:15]:
            label, confidence, reasons = analyse(t)
            line = f"- **{t['name']}** ({t['subject']}): {due_text(t)}, {hrs(t['hours'])}, приоритет {LEVEL[label].lower()}"
            if intent == 'priority':
                line += f'. Почему: {reasons}'
            rows.append(line)
        return ('Начни сверху. Я учёл срок, сложность и часы.\n\n' if intent=='priority' else 'Твои задания:\n\n') + '\n'.join(rows)
    if intent in ('schedule', 'export'):
        df, missing, details = pixel_schedule()
        if df is None or df.empty:
            return 'Пока нет заданий для построения расписания. Я могу добавить их по твоей просьбе.'
        q = question.lower().replace('ё','е')
        filtered = df
        dates = pd.to_datetime(df['Дата']).dt.date
        when = parse_when(question, TODAY)
        if when.get('range'):
            filtered = df[(dates >= when['range'][0]) & (dates <= when['range'][1])]
        elif when.get('dates'):
            filtered = df[dates.isin(when['dates'])]
        elif 'недел' in q:
            filtered = df[(dates >= TODAY) & (dates < TODAY+timedelta(days=7))]
        st.session_state.pixel_schedule_view = filtered
        st.session_state.pixel_show_schedule = True
        st.session_state.pixel_export = intent == 'export'
        if filtered['Часов'].sum() == 0:
            st.session_state.pixel_show_schedule = False
            return 'На это время занятий нет. Полное расписание доступно в разделе «Расписание».'
        note = ' Есть нераспределённые часы — подробности в разделе «Расписание».' if missing or details.get('unplanned_hours',0) else ''
        count = int((filtered['Часов']>0).sum())
        return f"Показываю план: {count} {plural(count,'занятие','занятия','занятий')}, {hrs(filtered['Часов'].sum())}.{note}"
    return action.get('reply') or 'Чем помочь с учебным планом?'

def describe(when):
    """Put the days found in the phrase into the proposal shown for confirmation."""
    if when.get('range'):
        return {'range_start': when['range'][0].isoformat(), 'range_end': when['range'][1].isoformat()}
    if when.get('weekdays'):
        return {'weekdays': when['weekdays']}
    if when.get('dates'):
        return {'dates': [d.isoformat() for d in when['dates']]}
    return {}


def pixel_hint(page):
    """One useful tip for this page, or None. It never opens the window, only marks the button."""
    tasks=ranked()
    if not st.session_state.tasks:
        return {'text':'Заданий пока нет. Добавим первое?','label':'Добавить задание','ask':'Добавить задание'}
    if not tasks:
        return None
    hints=[]
    late=[t for t in tasks if days_left(t)<0]
    if late:
        more=f' и ещё {len(late)-1}' if len(late)>1 else ''
        hints.append({'text':f'Просрочено: «{late[0]["name"]}»{more}.','label':'С чего начать?','ask':'Покажи приоритеты'})
    missing=pixel_schedule()[2].get('unplanned_hours',0)
    if missing>.01:
        more=st.session_state.plan_hours+1
        tip={'text':f'До дедлайнов не помещается {hrs(missing)}.','label':'Показать план','ask':'Покажи расписание'}
        if more<=12:
            tip.update(label=f'Заниматься {more} ч в день',ask=f'Поставь {more} часов в день')
        hints.insert(0 if page=='Расписание' else len(hints),tip)
    return hints[0] if hints else None

def pixel_reply(question):
    """Answer a message. Changes are only proposed here: pixel_confirm applies them."""
    try:
        gemini_key = st.secrets.get('GEMINI_API_KEY', '')
    except FileNotFoundError:  # no secrets file at all, e.g. a local run
        gemini_key = ''
    typing = st.empty()
    try:
        direct_reply = local_answer(question, st.session_state.pixel_memory)
        obvious = guess_intent(question)
        if direct_reply is not None:
            action = {'intent':'chat','reply':direct_reply,'fields':{}}
        elif gemini_key:
            try:
                typing.html('<div class="typing" role="status" aria-label="Пиксель думает"><i></i><i></i><i></i></div>')
                action = interpret_pixel(st.session_state.arunaz_messages, gemini_key, pixel_context())
            except RuntimeError:
                if obvious == 'chat':
                    raise
                # Gemini is down, but this command is clear without it.
                action = {'intent':obvious, 'reply':'', 'fields':{}}
        else:
            action = {'intent':obvious, 'reply':'', 'fields':{}}
        intent = action.get('intent','chat')
        # When Gemini takes a clear command for small talk, the command wins.
        if direct_reply is None and intent == 'chat' and obvious not in ('chat','tasks','priority','settings','overview'):
            intent = obvious
        note = ''
        if intent == 'set_availability':
            # Days and hours stated in the phrase take precedence over Gemini's guess.
            found = describe(parse_when(question, TODAY))
            if not found and re.search(r'эти дни|этот период|те дни|как я сказал|как говорил|снова', question.lower()):
                found = st.session_state.get('pixel_last_days') or {}
            if found:
                st.session_state.pixel_last_days = found
                action.update(found)
            minutes = parse_minutes(question)
            if minutes is not None:
                action['minutes'] = minutes
            if is_time_window(question):
                action['minutes'] = None
                note = ' Время с какого по какой час я не учитываю — только сколько всего минут можно заниматься в день. Укажи их в форме.'
        elif intent == 'set_preferences':
            fields = action.get('fields') or {}
            if not fields.get('hours_per_day') and parse_hours(question):
                fields['hours_per_day'] = parse_hours(question)
            action['fields'] = fields
        if intent in ('overview','tasks','schedule','priority','export','settings'):
            reply = pixel_read_action(intent, action, question)
        elif intent in ('create_task','edit_task','delete_task','complete_task','set_availability','set_preferences'):
            st.session_state.pixel_pending = action | {'intent':intent, 'key':uuid.uuid4().hex}
            reply = 'Проверь данные ниже и подтверди. Пока ничего не изменено.' + note
        elif intent == 'cancel':
            st.session_state.pop('pixel_pending', None)
            reply = 'Отменено. Данные не изменились.'
        elif intent == 'confirm':
            reply = 'Если есть предложенное изменение, нажми «Подтвердить» под карточкой — это защищает от случайных действий.'
        else:
            reply = action.get('reply') or offline_reply(question)
    except (RuntimeError, ValueError, TypeError) as exc:
        logging.getLogger('pixel').warning('Pixel could not answer: %s', exc)  # the reason is for the site owner
        reply = 'Сейчас не получилось ответить. Попробуй ещё раз чуть позже. Команды для плана работают и без этого.'
    typing.empty()
    return reply

def pixel_confirm():
    pending_action = st.session_state.get('pixel_pending')
    if pending_action:
        intent = pending_action['intent']
        fields = pending_action.get('fields') or {}
        st.markdown('**Проверь и подтверди**')
        tasks = st.session_state.tasks
        target_id = pending_action.get('task_id')
        target = next((t for t in tasks if t['id']==target_id), None)
        if intent in ('edit_task','delete_task','complete_task'):
            if not tasks:
                st.warning('Заданий пока нет.')
            else:
                ids = [t['id'] for t in tasks]
                selected_id = st.selectbox('Выбери задание', ids,
                    index=ids.index(target_id) if target_id in ids else 0,
                    format_func=lambda x: next((t['name']+' · '+t['subject'] for t in tasks if t['id']==x), x),
                    key='pixel_target_'+pending_action['key'])
                target = next(t for t in tasks if t['id']==selected_id)
        if intent in ('create_task','edit_task') and (intent=='create_task' or target):
            source = target if intent=='edit_task' else {}
            with st.form('pixel_task_'+pending_action['key']+str(target_id if intent=='create_task' else target['id'])):
                name = st.text_input('Название', value=str(fields.get('name') or source.get('name') or ''))
                subject = st.text_input('Предмет', value=str(fields.get('subject') or source.get('subject') or ''))
                start_default = to_date(fields.get('start_date') or source.get('start_date'), TODAY)
                end_default = to_date(fields.get('deadline') or source.get('deadline'), TODAY+timedelta(days=7))
                c1,c2 = st.columns(2)
                start = c1.date_input('Начало',format='DD.MM.YYYY',value=start_default)
                deadline = c2.date_input('Дедлайн',format='DD.MM.YYYY',value=end_default)
                c3,c4 = st.columns(2)
                difficulty = c3.slider('Сложность', 1, 5, int(to_number(fields.get('difficulty') or source.get('difficulty'), 3, 1, 5)))
                hours = c4.number_input('Часы', .5, 100., value=to_number(fields.get('hours') or source.get('hours'), 3., .5, 100.), step=.5)
                done = intent=='edit_task' and st.checkbox('Выполнено', value=bool(fields.get('done', source.get('done',False))))
                approved = st.form_submit_button('Подтвердить и сохранить', type='primary', width='stretch')
                if approved:
                    try:
                        validated = validate_task_fields({'name':name,'subject':subject,
                            'start_date':start.isoformat(),'deadline':deadline.isoformat(),
                            'difficulty':difficulty,'hours':hours,'done':done}, source)
                        if intent=='create_task':
                            validated['id'] = str(uuid.uuid4())
                            st.session_state.tasks.append(validated)
                        else:
                            target.update(validated)
                        st.session_state.pop('pixel_pending',None)
                        st.session_state.arunaz_messages.append({'role':'assistant','content':'Готово! Задание сохранено. Анализ и расписание теперь учитывают изменения.'})
                        st.rerun()
                    except (ValueError, TypeError, KeyError) as exc:
                        st.error('Проверь данные: '+str(exc))
        elif intent in ('delete_task','complete_task') and target:
            if intent=='delete_task':
                st.warning(f"Удалить задание «{target['name']}»? Это действие нельзя отменить.")
            else:
                st.info(f"Изменить статус задания «{target['name']}»?")
            if st.button('Подтвердить действие', type='primary', width='stretch', key='delete_yes_pixel' if intent=='delete_task' else 'pixel_task_confirm'):
                if intent=='delete_task':
                    st.session_state.tasks = [t for t in tasks if t['id']!=target['id']]
                else:
                    target['done'] = bool(fields.get('done', True))
                st.session_state.pop('pixel_pending',None)
                st.session_state.arunaz_messages.append({'role':'assistant','content':'Готово. Изменение применено.'})
                st.rerun()
        elif intent=='set_preferences':
            with st.form('pixel_preferences_'+pending_action['key']):
                st.caption('Настройки планировщика — применятся только после подтверждения.')
                f = pending_action.get('fields') or {}
                hours = st.slider('Часов в день', 1, 12,
                    int(to_number(f.get('hours_per_day'), st.session_state.plan_hours, 1, 12)))
                weekends = st.checkbox('По возможности оставлять выходные свободными',
                    value=bool(f.get('prefer_weekends',st.session_state.plan_weekends)))
                if st.form_submit_button('Сохранить настройки', type='primary', width='stretch'):
                    st.session_state.pref_update = {'plan_hours': hours, 'plan_weekends': weekends}
                    st.session_state.pop('pixel_pending',None)
                    st.session_state.arunaz_messages.append({'role':'assistant','content':'Настройки изменены. Расписание будет пересчитано.'})
                    st.rerun()
        elif intent=='set_availability':
            fields_day = (pending_action.get('fields') or {}).get('weekday')
            weekdays = pending_action.get('weekdays') or ([int(fields_day)] if str(fields_day) in list('0123456') else [])
            days = [d for d in map(to_date, pending_action.get('dates') or [pending_action.get('date')]) if d and d >= TODAY]
            range_start, range_end = to_date(pending_action.get('range_start')), to_date(pending_action.get('range_end'))
            modes = ['Дата','Период','Каждую неделю']
            default_mode = 1 if range_start and range_end else 2 if weekdays and not pending_action.get('dates') else 0
            mode = st.radio('Когда', modes, index=default_mode, horizontal=True, key='pixel_mode_'+pending_action['key'])
            with st.form('pixel_availability_'+pending_action['key']+str(modes.index(mode))):
                st.caption('0 минут = день без занятий. Ограничение учитывается при пересчёте расписания.')
                chosen_days = []
                if mode == 'Период':
                    c1,c2 = st.columns(2)
                    start_value = c1.date_input('С какого дня',format='DD.MM.YYYY',value=range_start or TODAY)
                    end_value = c2.date_input('По какой день (включительно)',format='DD.MM.YYYY',value=range_end or range_start or TODAY)
                elif mode == 'Каждую неделю':
                    weekdays = st.multiselect('Дни недели', list(range(7)), default=weekdays or [TODAY.weekday()],
                        format_func=lambda i: WEEKDAYS[i])
                elif len(days) > 1:
                    chosen_days = st.multiselect('Дни', days, default=days, format_func=lambda d: f'{d:%d.%m.%Y}, {WEEKDAYS[d.weekday()].lower()}')
                else:
                    chosen_days = [st.date_input('Дата',format='DD.MM.YYYY',value=days[0] if days else TODAY, min_value=TODAY)]
                raw_minutes = pending_action.get('minutes')
                minutes = st.number_input('Максимум минут в день', 0, 1440,
                    value=int(to_number(raw_minutes, st.session_state.plan_hours*60, 0, 1440)), step=15)
                approved = st.form_submit_button('Проверить и применить', type='primary', width='stretch')
            if approved:
                if mode == 'Период':
                    if end_value < start_value or (end_value-start_value).days > 365:
                        chosen_days = []
                        st.error('Проверь даты: конец периода должен быть не раньше начала, максимум 366 дней.')
                    else:
                        chosen_days = [start_value+timedelta(days=i) for i in range((end_value-start_value).days+1)]
                elif not (weekdays if mode == 'Каждую неделю' else chosen_days):
                    st.error('Выбери хотя бы один день.')
                keys = [str(i) for i in weekdays] if mode == 'Каждую неделю' else [d.isoformat() for d in chosen_days]
                if keys:
                    limits = {**st.session_state.arunaz_limits, **{k: minutes/60 for k in keys}}
                    _, missing, details = pixel_schedule(limits)
                    st.session_state.arunaz_limits = limits
                    st.session_state.pop('pixel_pending',None)
                    period_label = f'{start_value:%d.%m} — {end_value:%d.%m}' if mode == 'Период' else ', '.join(map(limit_label, keys))
                    reply = (f'Готово! Дни без учёбы: {period_label}.' if not minutes else f'Готово! До {minutes} минут в день: {period_label}.')+' Расписание пересчитано.'
                    if missing or details.get('unplanned_hours',0)>0.001:
                        reply += ' Но теперь часть часов не помещается до дедлайнов. Подробности в разделе «Расписание».'
                    st.session_state.arunaz_messages.append({'role':'assistant','content':reply})
                    st.rerun()
        st.button('Отменить предложение', key='pixel_cancel_pending', type='tertiary', width='stretch',
                  on_click=lambda: st.session_state.pop('pixel_pending',None))

def pixel_plan():
    """The schedule Pixel was asked for, right in the conversation."""
    shown=st.session_state.get('pixel_schedule_view')
    if not st.session_state.get('pixel_show_schedule') or shown is None or shown.empty:
        return
    days=sorted(shown['Дата'].unique())
    plan_days(shown,days[:7],'week-list')
    if len(days)>7:
        st.caption('Показаны первые 7 дней. Остальное в разделе «Расписание».')
    if st.session_state.get('pixel_export'):
        st.download_button('Скачать Excel',icon=':material/download:', data=lambda: export_excel(shown),
            file_name='pixel_schedule.xlsx', width='stretch',
            mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            key='pixel_download')

CHIP_ICONS={'Что на завтра':':material/today:','Добавить задание':':material/add_task:','Освободить выходные':':material/spa:'}

@st.fragment
def pixel_chat(page, hint):
    """A fragment: sending a message or opening the window does not recalculate the page behind it."""
    state=st.session_state
    if local_today()!=TODAY:  # the page was left open overnight
        st.rerun()
    if 'arunaz_messages' not in state:
        state.arunaz_messages=[{'role':'assistant','content':'Привет! Я Пиксель. Могу показать план, объяснить приоритеты, добавить или изменить задания и освободить день.'}]
    opened=state.get('pixel_open',False)
    if opened and hint:
        state.pixel_hint_seen=hint['text']
    marked=bool(hint) and not opened and state.get('pixel_hint_seen')!=hint['text']
    full=state.get('pixel_full',False)
    def resize(): state.pixel_full=not state.get('pixel_full',False)
    def bubble(index, message):
        with st.container(key=f'bubble_{message["role"]}_{index}'):
            st.markdown(message['content'])

    st.html(f'<i class="pixel-state{" pixel-open" if opened else ""}{" pixel-full" if full else ""}{" pixel-marked" if marked else ""}"></i>')
    with st.container(key='pixel_fab'):
        st.button('Закрыть Пикселя' if opened else 'Открыть Пикселя, есть подсказка' if marked else 'Открыть Пикселя',key='pixel_toggle',on_click=toggle_pixel)
    with st.container(key='pixel_window'):
        with st.container(key='pixel_head',horizontal=True,vertical_alignment='center'):
            st.html('<div class="pixel-title"><i class="pixel-face" aria-hidden="true"></i><div><b>Пиксель</b><small>Помощник по учёбе</small></div></div>')
            clear_slot=st.container(key='chat_clear_slot',width='content')
            st.button('Свернуть в окно' if full else 'На весь экран',icon=':material/close_fullscreen:' if full else ':material/open_in_full:',type='tertiary',key='pixel_resize',on_click=resize,width='content')
            st.button('Закрыть чат',icon=':material/close:',type='tertiary',key='pixel_close',on_click=toggle_pixel,width='content')
        log=st.container(key='pixel_log').container(key='pixel_thread')
        quick=st.container(key='pixel_quick',horizontal=True,gap='small')
        typed=st.chat_input('Напиши Пикселю…',key='pixel_input',max_chars=1000)
    question=typed or state.pop('pixel_ask',None)
    if question:
        state.pixel_show_schedule=False
        state.pop('chat_clearing',None)
        state.arunaz_messages.append({'role':'user','content':question})
        state.pixel_memory=remember_facts(state.get('pixel_memory',{}),question)
    with log:
        first=max(0,len(state.arunaz_messages)-35)
        for index,message in enumerate(state.arunaz_messages[first:],first):
            bubble(index,message)
        if question:
            state.arunaz_messages.append({'role':'assistant','content':pixel_reply(question)})
            bubble(len(state.arunaz_messages)-1,state.arunaz_messages[-1])
        pixel_plan()
        pixel_confirm()
    if len(state.arunaz_messages)>1:
        clear_slot.button('Очистить чат',icon=':material/delete_sweep:',type='tertiary',key='chat_clear',on_click=lambda: state.update(chat_clearing=True),width='content')
    if state.get('chat_clearing'):
        with quick:
            st.html('<p class="pixel-tip">Удалить переписку и то, что Пиксель о тебе запомнил? Задания останутся.</p>')
            st.button('Удалить',key='delete_yes_chat',on_click=clear_chat)
            st.button('Оставить',key='chat_keep',on_click=lambda: state.pop('chat_clearing',None))
    elif not state.get('pixel_pending'):
        with quick:
            chips=[('Что на завтра','Что на завтра'),('Добавить задание','Добавить задание'),('Освободить выходные','Освободить выходные')]
            if hint:
                st.html(f'<p class="pixel-tip">{icon("lightbulb")} {html_escape(hint["text"])}</p>')
                chips=[(hint['label'],hint['ask'])]+[c for c in chips if c[1]!=hint['ask']]
            for label,text in chips:
                st.button(label,icon=CHIP_ICONS.get(text,':material/bolt:'),key='chip_'+text,on_click=ask_pixel,args=(text,))
    # Save the final state after all actions of the page and the chat, not the state before them.
    browser_storage(mode='write',page=page,chat_open=opened,theme=state.get('ui_theme'),data=browser_payload(),key='planner_storage',default=None)

pixel_chat(page, pixel_hint(page))
