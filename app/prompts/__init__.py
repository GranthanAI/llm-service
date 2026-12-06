"""
Prompt Engine Package Exports.
Implements LLD v2.0 Section 17.

The exports are resolved lazily so that low-level modules (providers, tools, models) can import
`app.prompts.repository` without loading the prompt builder, which itself depends on them.
"""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "ComposedPrompt": "app.prompts.schemas",
    "PromptSection": "app.prompts.schemas",
    "PromptTemplateConfig": "app.prompts.schemas",
    "PromptBuilder": "app.prompts.builder",
    "PromptLoader": "app.prompts.loader",
    "PromptRegistry": "app.prompts.registry",
    "FilePromptRepository": "app.prompts.repository",
    "PromptRepository": "app.prompts.repository",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module 'app.prompts' has no attribute '{name}'")
    value = getattr(import_module(module), name)
    globals()[name] = value
    return value
