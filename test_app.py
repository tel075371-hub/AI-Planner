"""Runs every page of the site without a browser."""
import unittest
from datetime import date, timedelta
from pathlib import Path
from streamlit.testing.v1 import AppTest

PAGES = ['Главная', 'Мои задания', 'AI-анализ', 'Расписание']

def task(name, hours, days):
    return {'id': name, 'name': name, 'subject': 'Предмет', 'hours': float(hours), 'difficulty': 3,
            'start_date': min(date.today(), date.today()+timedelta(days=days)).isoformat(),
            'deadline': (date.today()+timedelta(days=days)).isoformat(), 'done': False}

class AppTests(unittest.TestCase):
    def open(self, tasks=()):
        app = AppTest.from_file(str(Path(__file__).with_name('app.py')), default_timeout=60)
        app.secrets['GEMINI_API_KEY'] = ''
        for key, value in {'_browser_loaded': True, 'tasks': list(tasks), 'blocked_days': [], 'plan_hours': 3,
                           'plan_auto_horizon': True, 'plan_weekends': True, 'arunaz_limits': {},
                           'priority_feedback': [], 'pixel_memory': {}, 'ui_theme': 'Светлая',
                           'ui_accent': 'Фиолетовый'}.items():
            app.session_state[key] = value
        return self.go(app, PAGES[0])

    def go(self, app, page):
        app.session_state['main_page'] = page
        return self.ok(app.run())

    def ok(self, app):
        self.assertFalse(app.exception, [e.message for e in app.exception])
        return app

    def button(self, app, label):
        return next(b for b in app.button if b.label == label)

    def test_pages_open(self):
        for tasks in ([], [task('Лаба', 8, 3), task('Экзамен', 10, 25), task('Долг', 4, -2)]):
            app = self.open(tasks)
            for page in PAGES:
                self.go(app, page)
                self.assertFalse([w.value for w in app.warning if 'Session State' in w.value])

    def test_settings_survive_page_change(self):
        app = self.go(self.open([task('Лаба', 8, 3)]), PAGES[3])
        app.slider(key='plan_hours').set_value(7)
        app.toggle(key='plan_weekends').set_value(False)
        self.ok(app.run())
        self.go(self.go(app, PAGES[0]), PAGES[3])
        self.assertEqual(app.slider(key='plan_hours').value, 7)
        self.assertFalse(app.toggle(key='plan_weekends').value)

    def test_end_date_can_be_chosen(self):
        app = self.go(self.open([task('Экзамен', 10, 25)]), PAGES[3])
        self.assertEqual(app.date_input(key='plan_end').value, date.today()+timedelta(days=25))
        chosen = date.today()+timedelta(days=10)
        self.ok(app.date_input(key='plan_end').set_value(chosen).run())
        self.assertEqual(app.date_input(key='plan_end').value, chosen)
        self.go(self.go(app, PAGES[0]), PAGES[3])
        self.assertEqual(app.date_input(key='plan_end').value, chosen)
        self.ok(app.button(key='plan_auto').click().run())
        self.assertEqual(app.date_input(key='plan_end').value, date.today()+timedelta(days=25))

    def test_delete_asks_first(self):
        app = self.go(self.open([task('Лаба', 8, 3)]), PAGES[1])
        self.ok(self.button(app, 'Изменить').click().run())
        self.ok(self.button(app, 'Удалить').click().run())
        self.assertEqual(len(app.session_state['tasks']), 1)
        self.ok(self.button(app, 'Удалить навсегда').click().run())
        self.assertEqual(app.session_state['tasks'], [])

    def test_rating_is_kept_per_visitor(self):
        app = self.go(self.open([task('Лаба', 8, 3)]), PAGES[2])
        self.ok(self.button(app, 'Сохранить оценку').click().run())
        self.assertEqual([x['task_id'] for x in app.session_state['priority_feedback']], ['Лаба'])

    def ask(self, app, text):
        self.ok(app.chat_input[0].set_value(text).run())
        return app.session_state['arunaz_messages'][-1]['content']

    def test_pixel_frees_several_days(self):
        for phrase in ('Освободи с 20 по 25 января', 'Освободи каждые выходные'):
            app = self.go(self.open([task('Экзамен', 10, 25)]), PAGES[0])
            self.ask(app, phrase)
            self.ok(self.button(app, 'Проверить и применить').click().run())
            limits = app.session_state['arunaz_limits']
            self.assertEqual(len(limits), 6 if 'января' in phrase else 2)
            self.assertEqual(set(limits.values()), {0})
            self.go(app, PAGES[3])

    def test_chat_is_on_every_page_and_stays_open(self):
        app = self.open([task('Лаба', 8, 3)])
        self.ok(app.button(key='pixel_toggle').click().run())
        for page in PAGES:
            self.go(app, page)
            self.assertIn('Привет! Могу', self.ask(app, 'привет'))
            self.assertTrue(app.session_state['pixel_open'])
        self.ok(app.button(key='pixel_close').click().run())
        self.assertFalse(app.session_state['pixel_open'])

    def test_chat_buttons_propose_and_only_confirm_changes(self):
        app = self.open([task('Лаба', 8, 3)])
        self.ok(app.button(key='chip_Освободить выходные').click().run())
        self.assertTrue(app.session_state['pixel_open'])
        self.assertEqual(app.session_state['arunaz_limits'], {})
        self.ok(self.button(app, 'Отменить предложение').click().run())
        self.assertNotIn('pixel_pending', app.session_state)
        self.ok(app.button(key='chip_Добавить задание').click().run())
        next(x for x in app.text_input if x.label == 'Название').set_value('Эссе')
        [x for x in app.text_input if x.label == 'Предмет'][-1].set_value('История')
        self.assertEqual(len(app.session_state['tasks']), 1)
        self.ok(self.button(app, 'Подтвердить и сохранить').click().run())
        self.assertEqual(app.session_state['tasks'][-1]['name'], 'Эссе')

    def test_hint_depends_on_page_and_data(self):
        def tips(app): return ' '.join(x.proto.body for x in app.get('html') if 'pixel-tip' in x.proto.body)
        self.assertIn('Заданий пока нет', tips(self.open()))
        self.assertEqual(tips(self.open([task('Лаба', 3, 9)])), '')
        app = self.open([task('Долг', 4, -2), task('Лаба', 60, 3)])
        self.assertIn('Просрочено', tips(app))
        self.assertIn('не помещается', tips(self.go(app, PAGES[3])))

    def test_chat_full_screen(self):
        def full(app): return any('pixel-full' in x.proto.body for x in app.get('html'))
        app = self.open([task('Лаба', 8, 3)])
        self.ok(app.button(key='tool_pixel').click().run())
        self.assertTrue(app.session_state['pixel_open'])
        self.ok(app.button(key='pixel_resize').click().run())
        self.assertTrue(full(app))
        self.ok(app.button(key='pixel_resize').click().run())
        self.assertFalse(full(app))

    def test_clearing_chat_asks_first(self):
        app = self.open([task('Лаба', 8, 3)])
        self.ask(app, 'привет')
        self.ok(app.run())
        self.ok(app.button(key='chat_clear').click().run())
        self.assertGreater(len(app.session_state['arunaz_messages']), 1)
        self.ok(app.button(key='delete_yes_chat').click().run())
        self.assertEqual(len(app.session_state['arunaz_messages']), 1)
        self.assertEqual(len(app.session_state['tasks']), 1)

    def test_user_text_is_escaped(self):
        app = self.open([task('<img src=x onerror=alert(1)>', 8, 1)])
        for page in PAGES:
            self.go(app, page)
            self.assertFalse([x for x in app.get('html') if '<img' in x.proto.body])

    def test_pixel_shows_tomorrow_and_settings(self):
        app = self.go(self.open([task('Лаба', 8, 3)]), PAGES[0])
        self.assertIn('Показываю', self.ask(app, 'Покажи завтра'))
        self.assertIn('3 ч в день', self.ask(app, 'настройки'))
        self.ask(app, 'Поставь 5 часов в день')
        self.ok(self.button(app, 'Сохранить настройки').click().run())
        self.assertEqual(app.session_state['plan_hours'], 5)

if __name__ == '__main__':
    unittest.main()
