"""Offline schedule tests with isolated local databases and fixed clocks."""
import tempfile
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

from threetoks.agents import default_agents
from threetoks.agents.router import route
from threetoks.messages import parse_message
from threetoks.services import Services
from threetoks.agents.event import _cancel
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

    def test_scheduled_quote_round_trip(self):
        """A literal message must not reach files or become a daily task."""
        task = 'at 5:55 pm today say "good afternoon", make a event'
        services = Services()
        specs = default_agents(services)
        agent = route(task, specs, None)
        with patch('threetoks.agents.event.datetime') as clock:
            clock.now.return_value = NOW
            agent.run(task, services, None)
        with schedule() as queue:
            self.assertIsNone(queue.claim(NOW))
            event = queue.claim(datetime(2030, 1, 1, 17, 55))
            self.assertEqual(event.due, datetime(2030, 1, 1, 17, 55))
            self.assertEqual(queue.pending(), [])
        ready = [s for s in specs if s.name != 'event']
        handler = route(event.prompt, ready, None)
        self.assertEqual(handler.run(event.prompt, services, None)['answer'], 'good afternoon')

    def test_past_today_is_not_tomorrow(self):
        """Do not silently move an explicit request to another day."""
        with self.assertRaisesRegex(ValueError, 'already passed'):
            parse_message('say "Morning" at 7 am today').schedule(NOW)

    def test_preserve_noon_midnight_and_message_content(self):
        """Clock conversion must not alter words or punctuation."""
        noon = parse_message('today at 12 pm say "Hello, Sam!"').schedule(NOW)
        midnight = parse_message('say "Hello" at 12:00 am tomorrow').schedule(NOW)
        self.assertEqual(noon.due, datetime(2030, 1, 1, 12))
        self.assertEqual(noon.prompt, 'say "Hello, Sam!"')
        self.assertEqual(midnight.due, datetime(2030, 1, 2))
        self.assertIsNone(parse_message('say "Hello" and turn on the light'))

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
