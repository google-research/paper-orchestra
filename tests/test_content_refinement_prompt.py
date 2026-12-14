import unittest

from methods.prompts.content_refinement_agent import (
    content_refinement_agent_system_prompt,
)


class ContentRefinementPromptTest(unittest.TestCase):
    """The refinement loop must not strip limitations the writer already stated."""

    def test_prompt_preserves_existing_limitations_and_scope(self):
        prompt = content_refinement_agent_system_prompt
        self.assertNotIn("Never explicitly state a limitation", prompt)
        self.assertIn("Do not invent new limitations", prompt)
        self.assertIn(
            "preserve existing limitation statements and scope qualifiers", prompt
        )

    def test_prompt_still_ignores_unavailable_experiments(self):
        prompt = content_refinement_agent_system_prompt
        self.assertIn("NOT in `experimental_log.md`", prompt)
        self.assertIn("new experiments", prompt)
        self.assertIn("ignore", prompt)


if __name__ == "__main__":
    unittest.main()
