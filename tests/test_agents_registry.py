"""Offline tests for the agent registry (default and optional agents)."""
import unittest

from threetoks.agents import (OPTIONAL_AGENT_NAMES, PLANNER_NAME, AgentSpec,
                              default_agents, optional_agents, with_planner)
from threetoks.services import Services


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.specs = default_agents(Services())

    def test_returns_all_builtin_specs(self):
        self.assertEqual(len(self.specs), 5)

    def test_all_are_agent_specs(self):
        self.assertTrue(all(isinstance(s, AgentSpec) for s in self.specs))

    def test_casual_is_first_router_fallback(self):
        self.assertEqual(self.specs[0].name, "casual")

    def test_names_are_the_expected_set_in_order(self):
        self.assertEqual([s.name for s in self.specs],
                         ["casual", "web", "files", "code", "event"])

    def test_names_are_unique(self):
        names = [s.name for s in self.specs]
        self.assertEqual(len(set(names)), len(names))

    def test_each_spec_has_description_and_callable_run(self):
        for spec in self.specs:
            self.assertTrue(spec.description)
            self.assertTrue(callable(spec.run))


class OptionalAgentsTest(unittest.TestCase):
    """Capability agents register only when their capability is wired."""

    def test_bare_services_register_nothing(self):
        self.assertEqual(optional_agents(Services(), "llava:7b"), [])

    def test_relay_registers_light_regardless_of_model(self):
        wired = Services(relay=object())
        names = [s.name for s in optional_agents(wired, "qwen2.5:1.5b")]
        self.assertEqual(names, ["light"])

    def test_camera_registers_look_only_for_vision_models(self):
        wired = Services(capture_frame=lambda: "b64")
        seeing = [s.name for s in optional_agents(wired, "llava:7b")]
        blind = [s.name for s in optional_agents(wired, "qwen2.5:1.5b")]
        self.assertEqual((seeing, blind), (["look"], []))

    def test_optional_agent_names_match_the_spec_names(self):
        wired = Services(relay=object(), capture_frame=lambda: "b64")
        names = tuple(s.name for s in optional_agents(wired, "llava:7b"))
        self.assertEqual(names, OPTIONAL_AGENT_NAMES)  # sync guard

    def test_optional_names_never_collide_with_defaults(self):
        defaults = {s.name for s in default_agents(Services())}
        self.assertFalse(defaults & set(OPTIONAL_AGENT_NAMES))


class WithPlannerTest(unittest.TestCase):
    """The planner comes last and plans only with the agents given."""

    def test_planner_is_last_and_plans_over_the_given_agents(self):
        specs = default_agents(Services())
        planned = with_planner(specs)
        self.assertEqual(planned[:-1], specs)
        self.assertEqual(planned[-1].name, PLANNER_NAME)
        self.assertEqual(planned[-1].run.specs, [s for s in specs if s.name != "event"])

    def test_a_single_agent_gets_no_planner(self):
        specs = default_agents(Services())[:1]
        self.assertEqual(with_planner(specs), specs)

    def test_planner_name_never_collides(self):
        names = {s.name for s in default_agents(Services())}
        self.assertNotIn(PLANNER_NAME, names | set(OPTIONAL_AGENT_NAMES))



if __name__ == "__main__":
    unittest.main()
