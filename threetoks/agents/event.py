"""Manage future prompts. Never perform the underlying task here."""
from datetime import datetime

from threetoks.agents.base import AgentSpec
from threetoks.events import Queue, parse_event, schedule
from threetoks.nodes import Decision, MenuNode, ShortTextNode
from threetoks.render import Episode

DESCRIPTION = 'schedule future tasks and reminders, list or cancel scheduled events'
ACTIONS = ['schedule a new task', 'list scheduled events', 'cancel a scheduled event']
PREFIX = 'Manage scheduled prompts. Do not execute the task.'
FORMAT = '''Write ONE line: recurrence|time|mode|prompt. No other text.
Default to once. Use daily or weekly ONLY for explicit repetition. Convert to a 24-hour clock. Use local date for today. Omit date for daily. Mode is single or plan for multiple actions. Preserve quotes. Remove scheduling and event creation instructions. Do not invent missing fields.
Every morning at 6am greet me and check news -> daily|06:00|plan|Greet me and check news
Every Friday starting March 1 2030 at noon say hello -> weekly|2030-03-01T12:00|single|Say hello
Schedule an event for 3:25 pm on March 2 2030 to display "lunch break" -> once|2030-03-02T15:25|single|Display "lunch break"'''
REPEAT_PREFIX = 'Choose once unless repetition is explicitly requested.'


class ScheduleNode(ShortTextNode):
    """Use policy retries for malformed or incomplete schedule fields."""
    system = FORMAT
    reject_truncated = True

    def __init__(self, now: datetime):
        """Set the clock for validation. Args: now (datetime): local request time."""
        super().__init__('Return only recurrence|time|mode|prompt.', '', max_tokens=192)
        self.now = now

    def parse(self, text: str, perm: tuple[int, ...]) -> Decision:
        """Validate one completion before the policy accepts it.

        Args: text (str): model output. perm (tuple): unused option order.
        Returns: Decision with validated text, or an invalid decision.
        """
        line = str(super().parse(text, perm).value)
        try:
            parse_event(line, self.now)
        except (ValueError, OverflowError):
            return Decision(self.kind, None, text, valid=False)
        return Decision(self.kind, line, text, valid=True)


def _manage(queue: Queue, task: str, policy) -> str:
    """Use the model to select a schedule operation, not a task agent.

    Args: queue (Queue): open store. task (str): user text. policy (Policy): session model.
    Returns: str with saved details, pending prompts or an error.
    """
    episode = Episode(PREFIX, task)
    action = policy.decide(episode, MenuNode('Which operation?', ACTIONS, escape=False))
    if not action.valid:
        return 'Could not identify the event operation. Nothing changed.'
    if action.value == ACTIONS[1]:
        return '\n'.join(map(str, queue.pending())) or 'No scheduled events.'
    if action.value == ACTIONS[2]:
        return _cancel(queue, task)
    now = datetime.now().replace(microsecond=0)
    episode = Episode(f'Local time: {now:%A %Y-%m-%d %H:%M:%S}', task)
    decision = policy.decide(episode, ScheduleNode(now))
    if not decision.valid:
        return 'Nothing scheduled. Give a future local time and task (once, daily or weekly).'
    event = parse_event(decision.value, now)
    repeat = MenuNode('How often should this happen?', ['once', 'daily', 'weekly'],
                      escape=False)
    check = policy.decide(Episode(REPEAT_PREFIX, task), repeat)
    if not check.valid or check.value != event.repeat:
        return 'Nothing scheduled. Could not confirm the recurrence. Please specify it.'
    return f'Scheduled {queue.add(event)}\nUse /passive to run scheduled tasks.'


def _cancel(queue: Queue, task: str) -> str:
    """Require one explicit ID so the model cannot guess which event to delete.

    Args: queue (Queue): open store. task (str): original user request.
    Returns: str identifying the removed event or how to select one.
    """
    ids = [word[1:].rstrip('.,!?') for word in task.split() if word.startswith('#')]
    if len(ids) != 1 or not ids[0].isdecimal() or len(ids[0]) > 18:
        return 'List scheduled events, then specify one ID, e.g. cancel event #3.'
    number = int(ids[0])
    return f'Cancelled event #{number}.' if queue.cancel(number) else f'No event #{number}.'


def run(task: str, services, policy) -> dict:
    """Handle a top-level event request from the router.

    Args: task (str): user prompt. services (Services): unused. policy (Policy): live model.
    Returns: dict for the standard result panel.
    """
    with schedule() as queue:
        return {'agent': 'event', 'answer': _manage(queue, task, policy)}


SPEC = AgentSpec('event', DESCRIPTION, run)


if __name__ == '__main__':
    node = ScheduleNode(datetime(2030, 1, 1))
    assert node.parse('daily|08:00|single|Say hello', ()).valid
    assert not node.parse('once|yesterday|single|Say hello', ()).valid
    print('smoke OK')
