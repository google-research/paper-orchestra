# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Checks that the refinement prompt does not undo limitations written earlier."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from methods.prompts.content_refinement_agent import content_refinement_agent_system_prompt
from methods.prompts.section_writing_agent import section_writing_agent_prompt


def test_refinement_prompt_no_longer_bans_limitations():
    assert "Never explicitly state a limitation" not in content_refinement_agent_system_prompt


def test_refinement_prompt_preserves_existing_limitations():
    prompt = content_refinement_agent_system_prompt.lower()
    assert "preserve" in prompt and "limitations" in prompt
    assert "scope qualifiers" in prompt
    assert "do not remove or weaken" in prompt
    assert "do not invent new limitations" in prompt


def test_section_writing_prompt_still_asks_for_limitations():
    assert "discuss the limitation" in section_writing_agent_prompt
