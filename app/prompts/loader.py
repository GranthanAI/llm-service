"""
Prompt Template YAML Loader.
Implements LLD v2.0 Section 17.1.

The loader parses and validates the legacy YAML templates (modes, system prompts, graph nodes, sections). When it is created
without an explicit directory it reads them through the process-wide prompt repository (app/prompts/repository.py), so the
prompts folder is parsed and validated in one place; with an explicit directory (tests, tools) it scans that directory itself.
"""

from pathlib import Path
from typing import Any

import structlog
import yaml

from app.config.logging import get_logger
from app.config.prompts import default_prompts_dir
from app.prompts.schemas import PromptTemplateConfig

logger = get_logger("prompt_loader")


class PromptLoader:
    """
    Loads and validates prompt YAML templates from disk.
    Supports mode-level templates and graph node fragments.
    """

    def __init__(
        self,
        prompts_dir: Path | None = None,
        logger_instance: structlog.stdlib.BoundLogger | None = None,
        repository: Any | None = None,
    ):
        self._explicit_dir = prompts_dir is not None
        self._repository = repository
        self.logger = logger_instance or logger
        if prompts_dir is not None:
            self.prompts_dir = prompts_dir
        elif repository is not None:
            self.prompts_dir = repository.root
        else:
            self.prompts_dir = default_prompts_dir()

    def _repo(self) -> Any | None:
        """The repository this loader reads through (None: it scans its own directory)."""
        if self._repository is not None:
            return self._repository
        if self._explicit_dir:
            return None
        from app.prompts.repository import get_prompt_repository

        return get_prompt_repository()

    @property
    def revision(self) -> int:
        """Changes when the prompt files changed (hot reload); constant otherwise."""
        repo = self._repo()
        return repo.check_revision() if repo is not None else 0

    def load_all(self) -> list[PromptTemplateConfig]:
        """All YAML templates: from the repository, or by scanning prompts_dir for .yaml / .yml files."""
        repo = self._repo()
        if repo is not None:
            return repo.templates()
        configs: list[PromptTemplateConfig] = []
        if not self.prompts_dir.exists():
            self.logger.warning("Prompts directory does not exist", path=str(self.prompts_dir))
            return configs

        for path in self.prompts_dir.rglob("*.yaml"):
            try:
                config = self.load_file(path)
                configs.append(config)
            except Exception as e:
                self.logger.error(
                    "Failed to load prompt template file", path=str(path), error=str(e)
                )

        for path in self.prompts_dir.rglob("*.yml"):
            try:
                config = self.load_file(path)
                configs.append(config)
            except Exception as e:
                self.logger.error(
                    "Failed to load prompt template file", path=str(path), error=str(e)
                )

        self.logger.info(
            "Loaded prompt templates", count=len(configs), directory=str(self.prompts_dir)
        )
        return configs

    def load_file(self, path: Path) -> PromptTemplateConfig:
        """Loads and validates a single YAML prompt template file."""
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Invalid YAML format in {path}: expected dictionary root")

        config = PromptTemplateConfig(**data)
        self._validate(config)
        return config

    def _validate(self, config: PromptTemplateConfig) -> None:
        """Validates configuration consistency."""
        if not config.name or not config.system:
            raise ValueError(f"Prompt template must specify 'name' and 'system': {config.name}")
        if not config.mode and not (config.graph and config.node):
            raise ValueError(
                f"Prompt template {config.name} must specify either 'mode' or both ('graph' and 'node')"
            )
