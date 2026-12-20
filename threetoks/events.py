"""Local wall-clock schedules. Each working directory has its own queue."""
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from pathlib import Path

from threetoks.config import user_config_dir

PERIOD_DAYS = {"daily": 1, "weekly": 7}


@dataclass(frozen=True)
class Event:
    """One prompt and its next local start time."""
    due: datetime
    repeat: str
    prompt: str
    number: int = 0

    def __str__(self) -> str:
        """Show the exact prompt and local time for the CLI and agent."""
        return f"#{self.number} · {self.due} · {self.repeat} · {self.prompt}"

    def following(self, now: datetime) -> datetime:
        """Return the first repeat after now, skipping missed intervals.

        Args: now (datetime): local clock at claim or registration.
        Returns: datetime on the original wall-clock cadence.
        """
        period = timedelta(days=PERIOD_DAYS[self.repeat])
        return self.due + ((now - self.due) // period + 1) * period


def parse_event(line: str, now: datetime) -> Event:
    """Turn the agent's four fields into a future prompt.

    Args: line (str): model output. now (datetime): local request time.
    Returns: Event without a database number.
    """
    repeat, when, mode, prompt = (part.strip() for part in line.split('|', 3))
    if mode not in ('single', 'plan'):
        raise ValueError('Expected single or plan')
    if not prompt or prompt.startswith('/') or not prompt.isprintable():
        raise ValueError('Expected a task, not a command')
    if mode == 'plan':
        prompt = 'Use the planner to ' + prompt
    if repeat == 'daily' and 'T' not in when:
        due = datetime.combine(now.date(), time.fromisoformat(when))
    elif repeat in ('once', 'daily', 'weekly') and 'T' in when:
        due = datetime.fromisoformat(when)
    else:
        raise ValueError('Expected a local date and time')
    if due.tzinfo is not None:
        raise ValueError('Use local time')
    if due <= now and repeat == 'daily' and 'T' not in when:
        due += timedelta(days=1)
    if due <= now:
        raise ValueError('Time has passed')
    return Event(due, repeat, prompt)


def has_pending() -> bool:
    """Check for startup work in this directory without creating a database."""
    if not _database_path().is_file():
        return False
    with schedule() as queue:
        return queue.db.execute('SELECT 1 FROM events WHERE folder=? LIMIT 1',
                                (queue.folder,)).fetchone() is not None


def _database_path() -> Path:
    """Return the shared location for startup checks and schedule changes."""
    return Path(user_config_dir()) / 'events.sqlite3'


@contextmanager
def schedule():
    """Open the user database on demand. Yield a queue for this directory."""
    path = _database_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        db.execute('''CREATE TABLE IF NOT EXISTS events (
            number INTEGER PRIMARY KEY AUTOINCREMENT, folder TEXT NOT NULL,
            due TEXT NOT NULL, repeat TEXT NOT NULL, prompt TEXT NOT NULL)''')
        yield Queue(db, str(Path.cwd()))


@dataclass
class Queue:
    """Commit each change before the CLI displays it or starts a task."""
    db: sqlite3.Connection
    folder: str

    def add(self, event: Event) -> Event:
        """Save a parsed event. Args: event (Event): agent request. Return the numbered Event."""
        with self.db:
            row = self.db.execute('INSERT INTO events(folder,due,repeat,prompt) VALUES (?,?,?,?)',
                                  (self.folder, event.due.isoformat(), event.repeat, event.prompt))
        assert row.lastrowid is not None
        return Event(event.due, event.repeat, event.prompt, row.lastrowid)

    def pending(self) -> list[Event]:
        """Return this directory's events in execution order for the agent."""
        rows = self.db.execute('SELECT due,repeat,prompt,number FROM events '
                               'WHERE folder=? ORDER BY due,number', (self.folder,))
        return [Event(datetime.fromisoformat(due), *fields) for due, *fields in rows]

    def delay(self, now: datetime) -> float:
        """Return seconds to the next start. Args: now (datetime): local clock."""
        due, = self.db.execute('SELECT min(due) FROM events WHERE folder=?',
                               (self.folder,)).fetchone()
        if due is None:
            return float('inf')
        return max(0.0, (datetime.fromisoformat(due) - now).total_seconds())

    def cancel(self, number: int) -> bool:
        """Delete one event. Args: number (int): user ID. Return True if removed."""
        with self.db:
            row = self.db.execute('DELETE FROM events WHERE folder=? AND number=?',
                                  (self.folder, number))
        return bool(row.rowcount)

    def claim(self, now: datetime) -> Event | None:
        """Claim at most one due prompt across concurrent sessions.

        Args: now (datetime): local clock from the passive loop.
        Returns: Event to run, or None when nothing is due.
        """
        with self.db:
            self.db.execute('BEGIN IMMEDIATE')
            row = self.db.execute('SELECT due,repeat,prompt,number FROM events '
                                  'WHERE folder=? AND due<=? ORDER BY due,number LIMIT 1',
                                  (self.folder, now.isoformat())).fetchone()
            if not row:
                return None
            event = Event(datetime.fromisoformat(row[0]), *row[1:])
            if event.repeat == 'once':
                self.db.execute('DELETE FROM events WHERE number=?', (event.number,))
            else:
                self.db.execute('UPDATE events SET due=? WHERE number=?',
                                (event.following(now).isoformat(), event.number))
            return event


if __name__ == '__main__':
    now = datetime(2030, 1, 1, 9)
    assert parse_event('daily|08:00|single|Say hello', now).due == datetime(2030, 1, 2, 8)
    print('smoke OK')
