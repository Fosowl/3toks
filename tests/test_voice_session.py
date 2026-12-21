"""Offline tests for the voice session and its TUI wiring."""
import tempfile
import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest import mock

from threetoks import tui
from threetoks.agents.base import AgentSpec
from threetoks.events import Event, schedule
from threetoks.config import SessionConfig, ThreetoksConfig
from threetoks.nodes import Decision
from threetoks.trace import Tracer
from threetoks.tui import ReplState, _cmd_voice, _next_line, _run_task
from threetoks.voice.session import (HEARD, IGNORED, VoiceSession,
                                     make_voice_session)
from threetoks.voice.stt import DIRECTED_OPTION, NOISE_OPTION


class FakeListener:
    def __init__(self, transcripts=()):
        self.transcripts = list(transcripts)
        self.started = False
        self.muted = None

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def mute(self):
        self.muted = True

    def unmute(self):
        self.muted = False

    def listen(self, timeout_s=None):
        return self.transcripts.pop(0) if self.transcripts else None


class FakeSpeaker:
    def __init__(self):
        self.on_start = None
        self.on_stop = None
        self.spoken = []

    def speak(self, text):
        self.spoken.append(text)


class FakePolicy:
    """decide() always picks the given option text."""

    def __init__(self, option):
        self.option = option
        self.tracer = Tracer(None)

    def decide(self, episode, node, think_budget=0):
        return Decision("menu", self.option, "1", valid=True)


class VoiceSessionTest(unittest.TestCase):
    def test_wires_mute_callbacks_and_starts_listener(self):
        listener, speaker = FakeListener(), FakeSpeaker()
        VoiceSession(listener, speaker)
        self.assertTrue(listener.started)
        self.assertEqual(speaker.on_start, listener.mute)  # bound methods
        self.assertEqual(speaker.on_stop, listener.unmute)

    def test_listen_returns_heard_for_directed_speech(self):
        session = VoiceSession(FakeListener(["what time is it"]), None)
        gated = session.listen(FakePolicy(DIRECTED_OPTION))
        self.assertEqual(gated, (HEARD, "what time is it"))

    def test_listen_flags_noise_as_ignored(self):
        session = VoiceSession(FakeListener(["random tv chatter"]), None)
        gated = session.listen(FakePolicy(NOISE_OPTION))
        self.assertEqual(gated, (IGNORED, "random tv chatter"))

    def test_listen_drops_echo_of_own_answer_silently(self):
        session = VoiceSession(FakeListener(["the light is now on"]), None)
        session.speaker = None
        session.speak("The light is now on.")
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION)))

    def test_quiet_tick_and_hallucination_return_none(self):
        session = VoiceSession(FakeListener(["hi"]), None)
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION)))
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION)))

    def test_speak_records_history_and_delegates(self):
        speaker = FakeSpeaker()
        session = VoiceSession(None, speaker)
        session.speak("Hello there.")
        session.speak("")
        self.assertEqual(speaker.spoken, ["Hello there."])
        self.assertFalse(session.hears)

    def test_close_stops_the_listener(self):
        listener = FakeListener()
        session = VoiceSession(listener, None)
        session.close()
        self.assertFalse(listener.started)


class VoiceDebugSinkTest(unittest.TestCase):
    """debug_sink traces one line per event; the return value is unchanged."""

    def test_debug_is_off_by_default(self):
        self.assertFalse(VoiceSession(FakeListener(), None).debug)
        self.assertTrue(VoiceSession(FakeListener(), None, debug=True).debug)

    def test_quiet_tick_emits_nothing(self):
        # A quiet tick fires twice a second; tracing it would be a flood.
        session = VoiceSession(FakeListener([]), None)
        traced = []
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION),
                                         traced.append))
        self.assertEqual(traced, [])

    def test_directed_speech_traces_the_raw_line_and_the_verdict(self):
        session = VoiceSession(FakeListener(["what time is it"]), None)
        traced = []
        gated = session.listen(FakePolicy(DIRECTED_OPTION), traced.append)
        self.assertEqual(gated, (HEARD, "what time is it"))
        self.assertEqual(traced, ["heard raw: 'what time is it'",
                                  "pertinence: directed"])

    def test_noise_traces_the_noise_verdict(self):
        session = VoiceSession(FakeListener(["tv chatter"]), None)
        traced = []
        gated = session.listen(FakePolicy(NOISE_OPTION), traced.append)
        self.assertEqual(gated, (IGNORED, "tv chatter"))
        self.assertEqual(traced[-1], "pertinence: noise")

    def test_gate_drop_is_traced_with_its_reason(self):
        session = VoiceSession(FakeListener(["hi"]), None)
        traced = []
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION),
                                         traced.append))
        self.assertEqual(traced, ["heard raw: 'hi'",
                                  "dropped (hallucination): 'hi'"])

    def test_echo_drop_names_echo(self):
        session = VoiceSession(FakeListener(["the light is now on"]), None)
        session.speak("The light is now on.")
        traced = []
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION),
                                         traced.append))
        self.assertTrue(any("dropped (echo)" in line for line in traced),
                        traced)

    def test_no_sink_keeps_the_return_contract(self):
        session = VoiceSession(FakeListener(["hi", "what time is it"]), None)
        self.assertIsNone(session.listen(FakePolicy(DIRECTED_OPTION)))
        self.assertEqual(session.listen(FakePolicy(DIRECTED_OPTION)),
                         (HEARD, "what time is it"))


class MakeVoiceSessionTest(unittest.TestCase):
    @staticmethod
    def _broken(_config):
        raise ImportError("extra not installed")

    def test_both_sides_down_raises_with_notes(self):
        with self.assertRaisesRegex(RuntimeError, "no voice capability"):
            make_voice_session(None, self._broken, self._broken)

    def test_one_side_up_returns_session_and_notes(self):
        session, notes = make_voice_session(None,
                                            lambda _: FakeListener(),
                                            self._broken)
        self.assertTrue(session.hears)
        self.assertIsNone(session.speaker)
        self.assertEqual(len(notes), 1)
        self.assertIn("3toks[tts]", notes[0])


def make_state(**overrides):
    fields = dict(services=SimpleNamespace(), specs=[], policy=FakePolicy("x"),
                  model="m", policy_factory=None, enabled=False)
    fields.update(overrides)
    return ReplState(**fields)


class CmdVoiceTest(unittest.TestCase):
    def test_bad_argument_shows_usage(self):
        self.assertIn("usage", _cmd_voice(make_state(), "loud"))

    def test_bare_reports_status_and_off_is_safe_when_absent(self):
        state = make_state()
        self.assertIn("voice is off", _cmd_voice(state, ""))
        self.assertIn("keyboard", _cmd_voice(state, "off"))

    def test_on_builds_a_session_and_off_closes_it(self):
        state = make_state()
        session = VoiceSession(FakeListener(), None)
        with mock.patch("threetoks.voice.session.make_voice_session",
                        return_value=(session, ["note"])) as factory:
            reply = _cmd_voice(state, "on")
        factory.assert_called_once_with(state.config.voice)
        self.assertIs(state.voice, session)
        self.assertIn("note", reply)
        _cmd_voice(state, "off")
        self.assertIsNone(state.voice)
        self.assertFalse(session.listener.started)

    def test_usage_names_the_debug_argument(self):
        self.assertIn("debug", _cmd_voice(make_state(), "loud"))

    def test_debug_toggles_on_the_live_session(self):
        state = make_state()
        state.voice = VoiceSession(FakeListener(), None)
        self.assertIn("voice debug on", _cmd_voice(state, "debug"))
        self.assertTrue(state.voice.debug)
        self.assertIn("voice debug off", _cmd_voice(state, "debug"))
        self.assertFalse(state.voice.debug)

    def test_debug_without_a_session_reports_voice_is_off(self):
        state = make_state()
        self.assertIn("voice is off", _cmd_voice(state, "debug"))
        self.assertIsNone(state.voice)

    def test_on_failure_surfaces_a_styled_message(self):
        state = make_state()
        with mock.patch("threetoks.voice.session.make_voice_session",
                        side_effect=RuntimeError("no voice capability: x")):
            reply = _cmd_voice(state, "on")
        self.assertIsNone(state.voice)
        self.assertIn("voice unavailable", reply)


class VoiceInputLoopTest(unittest.TestCase):
    def test_disabled_timer_keeps_listening_after_silence(self):
        """A zero timeout must not interrupt a quiet microphone."""
        listener = FakeListener([None, "what time is it"])
        state = make_state(voice=VoiceSession(listener), policy=FakePolicy(DIRECTED_OPTION),
                           config=ThreetoksConfig(session=SessionConfig(idle_timeout_s=0)))
        with mock.patch("threetoks.keys.is_interactive", return_value=True), \
                mock.patch.object(tui.time, "monotonic", side_effect=[0, 600, 601]):
            self.assertEqual(_next_line(state, None, "> ", [].append), "what time is it")

    def test_silence_pauses_mic_and_due_tasks_restore_it(self):
        """Resume listening after the full batch, without losing spoken answers."""
        listener, speaker = FakeListener(), FakeSpeaker()
        spec = AgentSpec("echo", "echo", lambda task, *_: {"answer": task})
        state = make_state(voice=VoiceSession(listener, speaker), specs=[spec])
        state.config = ThreetoksConfig(session=SessionConfig(idle_timeout_s=5))
        state.services.confirm_command = state.services.confirm_edit = None
        with mock.patch("threetoks.keys.is_interactive", return_value=True), \
                mock.patch.object(tui.time, "monotonic", side_effect=[0, 5]):
            _next_line(state, None, "> ", [].append)
        self.assertTrue(state.passive)
        self.assertFalse(listener.started)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch("threetoks.events.user_config_dir", return_value=folder), \
                mock.patch("threetoks.keys.Keyboard") as keyboard:
            with schedule() as queue:
                for task in ("first", "second"):
                    queue.add(Event(datetime(2000, 1, 1), "once", task))
            keyboard.return_value.__enter__.return_value.ready.side_effect = [False, False]
            shown = []
            tui._passive(state, shown.append)
        self.assertEqual(speaker.spoken, ["first", "second"], shown)
        self.assertFalse(state.passive)
        self.assertTrue(listener.started, shown)

    def test_next_line_uses_keyboard_without_voice(self):
        state = make_state()
        line = _next_line(state, lambda prompt: "typed", "> ", lambda _: None)
        self.assertEqual(line, "typed")

    def test_next_line_skips_gated_ticks_then_returns_the_transcript(self):
        state = make_state(policy=FakePolicy(DIRECTED_OPTION))
        state.voice = VoiceSession(
            FakeListener(["hi", "what time is it"]), None)  # "hi" is junk
        shown = []
        line = _next_line(state, None, "> ", shown.append)
        self.assertEqual(line, "what time is it")
        self.assertTrue(any("what time is it" in row for row in shown))

    def test_ignored_transcript_is_shown_then_listening_continues(self):
        state = make_state(policy=FakePolicy(NOISE_OPTION))
        state.voice = VoiceSession(FakeListener(["blah blah blah"]), None)
        state.running = True

        def stop_soon(row):
            shown.append(row)
            state.running = "ignored" not in row  # exit after the note

        shown = []
        line = _next_line(state, None, "> ", stop_soon)
        self.assertIsNone(line)
        self.assertTrue(any("ignored" in row for row in shown))

    def test_debug_mode_shows_raw_transcripts_and_gate_drops(self):
        state = make_state(policy=FakePolicy(DIRECTED_OPTION))
        state.voice = VoiceSession(FakeListener(["hi", "what time is it"]),
                                   None, debug=True)
        shown = []
        line = _next_line(state, None, "> ", shown.append)
        self.assertEqual(line, "what time is it")  # contract unchanged
        traced = [row for row in shown if "voice:" in row]
        self.assertTrue(any("heard raw: 'hi'" in row for row in traced),
                        traced)
        self.assertTrue(any("dropped (hallucination)" in row
                            for row in traced), traced)
        self.assertTrue(any("pertinence: directed" in row for row in traced),
                        traced)

    def test_without_debug_the_gate_trace_stays_hidden(self):
        state = make_state(policy=FakePolicy(DIRECTED_OPTION))
        state.voice = VoiceSession(FakeListener(["hi", "what time is it"]),
                                   None)
        shown = []
        line = _next_line(state, None, "> ", shown.append)
        self.assertEqual(line, "what time is it")
        self.assertFalse(any("voice:" in row for row in shown), shown)

    def test_ctrl_c_while_listening_falls_back_to_keyboard(self):
        class InterruptingListener(FakeListener):
            def listen(self, timeout_s=None):
                raise KeyboardInterrupt

        state = make_state()
        state.voice = VoiceSession(InterruptingListener(), None)
        line = _next_line(state, lambda prompt: "typed", "> ",
                          lambda _: None)
        self.assertEqual(line, "typed")
        self.assertIsNone(state.voice)

    def test_ctrl_c_keeps_speech_for_keyboard_and_passive_tasks(self):
        """Switch inputs without losing the speaker or reopening the microphone."""
        from threetoks.agents.base import AgentSpec
        listener, speaker = FakeListener(), FakeSpeaker()
        listener.listen = mock.Mock(side_effect=KeyboardInterrupt)
        state = make_state(voice=VoiceSession(listener, speaker))
        spec = AgentSpec("echo", "echo", lambda task, *_: {"answer": task})
        shown = []
        for line in ("first", "second"):
            typed = _next_line(state, lambda _: line, "> ", shown.append)
            self.assertFalse(listener.started)
            _run_task(state, typed, lambda *_: spec, shown.append)
        listener.listen.assert_called_once()
        state.passive = True
        _run_task(state, "scheduled", lambda *_: spec, shown.append)
        self.assertEqual(speaker.spoken, ["first", "second", "scheduled"])
        state.passive = False
        _cmd_voice(state, "on")
        self.assertTrue(listener.started)
        self.assertTrue(state.voice.hears)
        self.assertEqual(speaker.on_start, listener.mute)
        _cmd_voice(state, "off")
        self.assertIsNone(state.voice)

    def test_backend_error_while_listening_never_unwinds_the_repl(self):
        class DyingListener(FakeListener):
            def listen(self, timeout_s=None):
                raise RuntimeError("cannot reach http://llm: refused")

        state = make_state()
        state.voice = VoiceSession(DyingListener(), None)
        shown = []
        line = _next_line(state, lambda prompt: "typed", "> ", shown.append)
        self.assertEqual(line, "typed")  # session survived, keyboard next
        self.assertIsNone(state.voice)
        self.assertTrue(any("cannot reach" in row for row in shown))


class SpeakHookTest(unittest.TestCase):
    def test_run_task_speaks_the_answer_in_voice_mode(self):
        from threetoks.agents.base import AgentSpec
        spec = AgentSpec("stub", "stub agent",
                         lambda task, services, policy: {"answer": "42"})
        state = make_state(specs=[spec])
        speaker = FakeSpeaker()
        state.voice = VoiceSession(None, speaker)
        _run_task(state, "meaning of life",
                  lambda task, specs, policy: spec, lambda _: None)
        self.assertEqual(speaker.spoken, ["42"])


if __name__ == "__main__":
    unittest.main()
