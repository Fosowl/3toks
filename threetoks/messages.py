"""Literal 'say' commands. Neither the clock nor the message needs generation."""
from dataclasses import dataclass
from datetime import datetime, timedelta

from threetoks.events import Event

DAYS = ('today', 'tomorrow', 'daily', 'everyday', 'every day')


@dataclass(frozen=True)
class Message:
    """The quoted words and optional local clock instruction from a prompt."""
    text: str
    timing: str

    def schedule(self, now: datetime) -> Event:
        """Resolve a timed message without guessing a past time means daily.

        Args: now (datetime): local clock at registration.
        Returns: Event with an immediate literal prompt for the normal router.
        """
        day, clock = _split_clock(self.timing)
        due = datetime.combine(now.date(), _read_time(clock))
        daily = day in ('daily', 'everyday', 'every day')
        if day == 'tomorrow' or (due <= now and (daily or not day)):
            due += timedelta(days=1)
        if due <= now:
            raise ValueError('That time has already passed today. Nothing scheduled.')
        return Event(due, 'daily' if daily else 'once', f'say "{self.text}"')


def _split_clock(timing: str) -> tuple[str, str]:
    """Separate the day from a clock expression on either side of 'at'.

    Args: timing (str): lower-case timing clause from the user.
    Returns: tuple of day and clock strings.
    """
    for day in DAYS:
        if timing.startswith(day + ' '):
            return day, timing[len(day) + 1:].removeprefix('at ')
        if timing.endswith(' ' + day):
            return day, timing[:-len(day) - 1].removeprefix('at ')
    return '', timing.removeprefix('at ')


def _read_time(clock: str):
    """Read a local clock value, independent of the OS language.

    Args: clock (str): 24-hour time or 12-hour time with am or pm.
    Returns: datetime.time, or raises ValueError for invalid fields.
    """
    suffix = clock[-2:]
    if suffix in ('am', 'pm'):
        hour, _, minutes = clock[:-2].strip().partition(':')
        if not 1 <= int(hour) <= 12:
            raise ValueError('Expected an hour from 1 to 12.')
        hour24 = int(hour) % 12 + (12 if suffix == 'pm' else 0)
        clock = f'{hour24:02}:{minutes or "00"}'
    return datetime.strptime(clock, '%H:%M').time()


def _event_clause(tail: str) -> bool:
    """Recognize a separate event creation clause, not another action.

    Args: tail (str): text after the closing quote.
    Returns: bool indicating whether only event setup remains.
    """
    words = tail.split()
    return (len(words) in (2, 3) and words[0] in ('make', 'create', 'schedule', 'set')
            and words[-1] in ('event', 'reminder')
            and (len(words) == 2 or words[1] in ('a', 'an', 'the')))


def parse_message(task: str) -> Message | None:
    """Match a whole quoted command, not incidental mentions of 'say'.

    Args: task (str): unchanged user or scheduled prompt.
    Returns: Message for literal syntax, or None for natural-language routing.
    """
    before, quote, rest = task.partition('"')
    text, end, after = rest.partition('"')
    head = before.lower().strip(' ,').split()
    if not quote or not end or not text.strip() or not text.isprintable():
        return None
    if not head or head[-1] != 'say':
        return None
    prefix = ' '.join(head[:-1]).rstrip(',')
    suffix = after.lower().strip(' ,.!')
    if _event_clause(suffix) and prefix:
        suffix = ''
    if prefix and suffix:
        return None
    timing = prefix or suffix
    if timing and not timing.startswith(('at ', 'today at ', 'tomorrow at ', 'daily at ',
                                         'every day at ', 'everyday at ')):
        return None
    return Message(text, timing)


if __name__ == '__main__':
    message = parse_message('at 12 pm today say "Hello"')
    assert message and message.schedule(datetime(2030, 1, 1)).due.hour == 12
    print('smoke OK')
