"""R1: the prompt text now rendered from prompts/ is byte-identical to what the Python code used to send.

tests/unit/fixtures/legacy_prompt_outputs.json holds what every prompt-sending code path produced (full composed prompts of
every mode, preference / language blocks, analyzer prompts, visual guidance and repair prompts, query rewriters, connector
follow-up, Groq nudge, compaction note, follow-up suggestions) while the strings still lived in Python. This test runs the same
scenarios (tests/unit/prompt_scenarios.py, fixed inputs, no model calls) and compares them, and checks that the scenarios render
every prompt that was moved out of Python."""

import json
from pathlib import Path

import pytest

import app.prompts.repository as repository
from tests.unit.prompt_scenarios import collect

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_prompt_outputs.json"
LEGACY = json.loads(FIXTURE.read_text(encoding="utf-8"))
RENDERED: set[str] = set()


@pytest.fixture(scope="module")
def current():
    original = repository.FilePromptRepository.render

    def recording(self, prompt_id, **variables):
        RENDERED.add(prompt_id)
        return original(self, prompt_id, **variables)

    repository.FilePromptRepository.render = recording
    repository.reset_prompt_repository()
    try:
        yield collect()
    finally:
        repository.FilePromptRepository.render = original
        repository.reset_prompt_repository()


@pytest.mark.parametrize("scenario", sorted(LEGACY))
def test_rendered_text_is_byte_identical_to_the_old_python_strings(current, scenario):
    assert current[scenario] == LEGACY[scenario]


def test_no_scenario_is_missing(current):
    assert set(current) == set(LEGACY)


def test_the_scenarios_render_every_prompt_moved_out_of_python(current):
    moved = {p for p in repository.get_prompt_repository().ids() if repository.get_prompt_repository().get(p).format != "yaml"}
    assert moved - RENDERED == set()
