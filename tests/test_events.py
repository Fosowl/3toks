"""Offline schedule tests with isolated local databases and fixed clocks."""
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from tests.test_agents_core import make_policy, menu_reply
from threetoks.agents.event import ACTIONS, _cancel, run
from threetoks.events import Event, parse_event, schedule

NOW = datetime(2030, 1, 1, 8)


class EventTest(unittest.TestCase):
    def setUp(self):
        """Keep the tests away from the user's scheduled prompts."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        location = patch('threetoks.events.user_config_dir', return_value=folder.name)
        location.start()
        self.addCleanup(location.stop)

    def test_conflicting_model_recurrence_does_not_create_a_task(self):
        """A mistaken daily field must not turn a single request into a series."""
        policy = make_policy([
            menu_reply(ACTIONS[0], ACTIONS),
            'daily|08:00|single|Give a weather update',
            menu_reply('once', ['once', 'daily', 'weekly']),
        ])
        result = run('Give a weather update tomorrow at 8', None, policy)
        self.assertIn('Nothing scheduled', result['answer'])
        with schedule() as queue:
            self.assertEqual(queue.pending(), [])

    def test_daily_time_already_passed(self):
        """Start at the next local occurrence, not immediately."""
        event = parse_event('daily|07:30|single|Say hello', NOW)
        self.assertEqual(event.due, datetime(2030, 1, 2, 7, 30))

    def test_invalid_times_and_commands_are_not_tasks(self):
        """Reject past, ambiguous or nonlocal timestamps and slash commands."""
        for line in ('once|2029-01-01T10:00|single|Hi', 'daily|25:00|single|Hi',
                     'once|08:00|single|Hi', 'daily|08:00|single|/quit',
                     'weekly|2031-02-02T09:00+02:00|single|Hi'):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_event(line, NOW)

    def test_claim_across_sessions_and_simultaneous_tasks(self):
        """Each prompt is available once, never before its deadline."""
        with schedule() as writer:
            first = writer.add(Event(NOW, 'once', 'First'))
            second = writer.add(Event(NOW, 'once', 'Second'))
        with schedule() as one, schedule() as two:
            self.assertIsNone(one.claim(NOW - timedelta(seconds=1)))
            self.assertEqual(one.claim(NOW), first)
            self.assertEqual(two.claim(NOW), second)
            self.assertIsNone(one.claim(NOW))

    def test_missed_weeks_run_once_and_keep_wall_time(self):
        """Do not replay missed intervals or drift with start delays."""
        late = NOW + timedelta(days=16, hours=3)
        with schedule() as queue:
            task = queue.add(Event(NOW, 'weekly', 'Read the news'))
            self.assertEqual(queue.claim(late), task)
            self.assertIsNone(queue.claim(late))
            self.assertEqual(queue.pending()[0].due, NOW + timedelta(weeks=3))

    def test_cancellation_requires_unambiguous_id(self):
        """A clock hour must not delete an unrelated task with that number."""
        with schedule() as queue:
            task = queue.add(Event(NOW, 'daily', 'Hello'))
            _cancel(queue, 'cancel the 1 pm reminder')
            _cancel(queue, 'cancel #1 and #2')
            self.assertEqual(queue.pending(), [task])
            _cancel(queue, f'cancel event #{task.number}')
            self.assertIsNone(queue.claim(NOW))


if __name__ == '__main__':
    unittest.main()
