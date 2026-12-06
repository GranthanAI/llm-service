"""
Prompt configuration paths and templates loader settings.
"""

from pathlib import Path

from pydantic import BaseModel, Field


def default_prompts_dir() -> Path:
    """`prompts/` at the repository root (/app/prompts in the image, where the Dockerfile copies it)."""
    return Path(__file__).resolve().parents[2] / "prompts"


class PromptConfig(BaseModel):
    prompts_dir: Path = Field(default_factory=default_prompts_dir)
