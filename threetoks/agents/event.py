"""Manage future prompts. Never perform the underlying task here."""
from datetime import datetime

from threetoks.agents.base import AgentSpec
from threetoks.events import Queue, parse_event, schedule
from threetoks.messages import parse_message
from threetoks.nodes import Decision, MenuNode, ShortTextNode
from threetoks.render import Episode

DESCRIPTION = 'schedule future tasks and reminders, list or cancel scheduled events'
ACTIONS = ['schedule a new task', 'list scheduled events', 'cancel a scheduled event']
PREFIX = 'Manage scheduled prompts. Do not execute the task.'
FORMAT = '''Write ONE line: recurrence|local time|mode|prompt to run now
Use 24-hour time. Keep every requested action, message and location in the prompt.
Remove scheduling instructions. Do not carry out the request or invent details.
For a missing time or unsupported recurrence write INVALID.
Mode is plan for multiple actions or single for one action.
Examples:
Every day at 7pm check the weather in Rome -> daily|19:00|single|Check the weather in Rome
On May 2 2031 at noon say hello -> once|2031-05-02T12:00|single|Say hello
Every week starting May 2 2031 at noon say hello -> weekly|2031-05-02T12:00|single|Say hello
For once or weekly include the full date of the next occurrence.
For daily use ONLY HH:MM. Write the task as a command for immediate execution. Strip all time and recurrence instructions.
Every morning at 6am greet me, turn on the lamp and check the news -> daily|06:00|plan|Give me a morning greeting, turn on the lamp and check the news.'''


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
    return _register(queue, event)


def _register(queue: Queue, event) -> str:
    """Save one validated task for the passive loop.

    Args: queue (Queue): open store. event (Event): parsed schedule.
    Returns: str with the ID, local time and prompt.
    """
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
        message = parse_message(task)
        if message and message.timing:
            event = message.schedule(datetime.now())
            return {'agent': 'event', 'answer': _register(queue, event)}
        return {'agent': 'event', 'answer': _manage(queue, task, policy)}


SPEC = AgentSpec('event', DESCRIPTION, run)


if __name__ == '__main__':
    node = ScheduleNode(datetime(2030, 1, 1))
    assert node.parse('daily|08:00|single|Say hello', ()).valid
    assert not node.parse('once|yesterday|single|Say hello', ()).valid
    print('smoke OK')
