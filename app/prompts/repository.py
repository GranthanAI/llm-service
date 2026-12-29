"""One place for every prompt text the service sends to a model.

The prompts live in `prompts/` at the repository root, one file per prompt, so they can be edited without touching Python:

* `prompts/<area>/<name>.md`  a plain-text prompt with YAML front matter (id, version, variables, description);
* `prompts/<area>/<name>_vN.yaml`  the original mode / system / graph-node templates (same schema as before).

`PromptRepository` is the interface the code uses (`get(id)` and `render(id, **variables)`); `FilePromptRepository` is the
implementation that reads that folder. It is validated when it is created (which the service does at startup), so a broken
or missing prompt stops the service from starting instead of failing on the first request. See prompts/README.md.
"""

from __future__ import annotations

import re
import string
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import yaml

from app.config.logging import get_logger
from app.prompts.schemas import PromptTemplateConfig

logger = get_logger("prompt_repository")

Format = Literal["format", "plain", "yaml"]
_FRONT_MATTER = re.compile(r"\A---\n(?P<meta>.*?)\n---(?:\n|\Z)(?P<body>.*)\Z", re.DOTALL)
_ID = re.compile(r"\A[a-z0-9_]+\.[a-z0-9_]+\Z")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_VERSION_SUFFIX = re.compile(r"_v\d+\Z")
_META_KEYS = {"id", "version", "variables", "description", "format"}
_SUFFIXES = {".md", ".yaml", ".yml"}


class PromptError(Exception):
    """Base class of every prompt repository error."""


class PromptValidationError(PromptError):
    """The prompts folder is invalid (listed in the message, one problem per line). Raised at startup."""


class PromptNotFoundError(PromptError, KeyError):
    """No prompt has this id."""

    def __str__(self) -> str:  # KeyError would show repr(); show the message
        return str(self.args[0]) if self.args else ""


class PromptRenderError(PromptError):
    """The variables passed to render() do not match the prompt's declared variables."""


@dataclass(frozen=True)
class Prompt:
    id: str
    version: str
    variables: tuple[str, ...]
    description: str
    body: str                       # .md: the text after the front matter; .yaml: the `system` text
    path: Path
    format: Format = "format"       # "format" = Python str.format, "plain" = verbatim, "yaml" = legacy template file
    user_template: str | None = None
    config: PromptTemplateConfig | None = field(default=None, compare=False)

    def render(self, variables: dict[str, Any]) -> str:
        return self._render(self.body, variables)

    def render_user(self, variables: dict[str, Any]) -> str:
        if self.user_template is None:
            raise PromptRenderError(f"prompt '{self.id}' has no user_template")
        return self._render(self.user_template, variables)

    def _render(self, text: str, variables: dict[str, Any]) -> str:
        if self.format == "plain":
            if variables:
                raise PromptRenderError(f"prompt '{self.id}' takes no variables, got {sorted(variables)}")
            return text
        if self.format == "yaml":
            unknown = set(variables) - set(self.variables)
            if unknown:
                raise PromptRenderError(f"prompt '{self.id}' does not declare variables {sorted(unknown)}")
            return _PLACEHOLDER.sub(lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0), text)
        missing = set(self.variables) - set(variables)
        unknown = set(variables) - set(self.variables)
        if missing or unknown:
            raise PromptRenderError(
                f"prompt '{self.id}' needs variables {list(self.variables)}"
                + (f"; missing {sorted(missing)}" if missing else "") + (f"; unexpected {sorted(unknown)}" if unknown else ""))
        try:
            return string.Formatter().vformat(text, (), variables)
        except (KeyError, IndexError, ValueError, AttributeError) as exc:
            raise PromptRenderError(f"prompt '{self.id}' could not be rendered: {exc}") from exc


class PromptRepository(Protocol):
    """What the rest of the service depends on."""

    def get(self, prompt_id: str) -> Prompt: ...

    def render(self, prompt_id: str, **variables: Any) -> str: ...


def _field_names(text: str) -> set[str]:
    """Root variable names used by a str.format template (recursing into nested format specs). Raises ValueError."""
    names: set[str] = set()
    for _literal, name, spec, _conv in string.Formatter().parse(text):
        if name is None:
            continue
        root = re.split(r"[.\[]", name, maxsplit=1)[0]
        if not root or root.isdigit():
            raise ValueError("positional placeholders such as {} or {0} are not allowed; use named variables")
        names.add(root)
        if spec:
            names |= _field_names(spec)
    return names


def _area_and_name(root: Path, path: Path) -> tuple[str, str]:
    rel = path.relative_to(root)
    if len(rel.parts) != 2:
        raise ValueError("prompt files must be directly inside an area folder: prompts/<area>/<file>")
    return rel.parts[0], _VERSION_SUFFIX.sub("", path.stem) if path.suffix != ".md" else path.stem


def _parse_markdown(root: Path, path: Path) -> Prompt:
    text = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(text)
    if not match:
        raise ValueError("missing YAML front matter (the file must start with a '---' block)")
    meta = yaml.safe_load(match.group("meta"))
    if not isinstance(meta, dict):
        raise ValueError("front matter must be a YAML mapping")
    unknown_keys = set(meta) - _META_KEYS
    if unknown_keys:
        raise ValueError(f"unknown front matter keys {sorted(unknown_keys)}")
    for key in ("id", "version", "description"):
        if meta.get(key) in (None, ""):
            raise ValueError(f"front matter needs '{key}'")
    area, name = _area_and_name(root, path)
    prompt_id = str(meta["id"])
    if not _ID.match(prompt_id) or prompt_id != f"{area}.{name}":
        raise ValueError(f"id '{prompt_id}' must be '{area}.{name}' (folder name . file name)")
    fmt = meta.get("format", "format")
    if fmt not in ("format", "plain"):
        raise ValueError("format must be 'format' or 'plain'")
    declared = meta.get("variables") or []
    if not isinstance(declared, list) or not all(isinstance(v, str) for v in declared):
        raise ValueError("variables must be a list of names")
    if len(set(declared)) != len(declared):
        raise ValueError("variables lists a name twice")
    body = match.group("body")
    body = body[:-1] if body.endswith("\n") else body
    used = _field_names(body) if fmt == "format" else set()
    unused = sorted(set(declared) - used)
    undeclared = sorted(used - set(declared))
    problems = []
    if unused:
        problems.append(f"declared but not used in the body: {unused}")
    if undeclared:
        problems.append(f"used in the body but not declared: {undeclared}")
    if problems:
        hint = " (format 'plain' bodies are never formatted)" if fmt == "plain" and declared else ""
        raise ValueError("; ".join(problems) + hint)
    return Prompt(prompt_id, str(meta["version"]), tuple(declared), str(meta["description"]).strip(), body, path, fmt)


def _parse_yaml(root: Path, path: Path) -> Prompt:
    from app.prompts.loader import (
        PromptLoader,  # one YAML parser/validator for the legacy templates
    )

    config = PromptLoader(prompts_dir=root).load_file(path)
    area, name = _area_and_name(root, path)
    text = config.system + (config.user_template or "")
    undeclared = sorted(set(_PLACEHOLDER.findall(text)) - set(config.variables))
    if undeclared:
        raise ValueError(f"used but not declared in variables: {undeclared}")
    unused = sorted(set(config.variables) - set(_PLACEHOLDER.findall(text)))
    if unused:   # legacy mode templates list the context sections the builder fills in; informational only
        logger.debug("prompt declares variables its text does not use", path=str(path), variables=unused)
    return Prompt(f"{area}.{name}", str(config.version), tuple(config.variables), config.name, config.system, path, "yaml",
                  config.user_template, config)


class FilePromptRepository:
    """Reads and validates a prompts folder. Validation errors are collected and raised together (PromptValidationError)."""

    def __init__(self, root: Path, *, hot_reload: bool = False, required: Iterable[str] = ()):
        self.root = Path(root)
        self.hot_reload = hot_reload
        self.required = tuple(required)
        self._lock = threading.Lock()
        self._prompts: dict[str, Prompt] = {}
        self._signature: dict[Path, tuple[int, int]] = {}
        self.revision = 0
        self._load(strict=True)

    # ---- public ------------------------------------------------------------------------------------------------

    def get(self, prompt_id: str) -> Prompt:
        self._refresh()
        try:
            return self._prompts[prompt_id]
        except KeyError:
            raise PromptNotFoundError(f"no prompt with id '{prompt_id}' in {self.root}") from None

    def render(self, prompt_id: str, **variables: Any) -> str:
        return self.get(prompt_id).render(variables)

    def render_user(self, prompt_id: str, **variables: Any) -> str:
        return self.get(prompt_id).render_user(variables)

    def ids(self) -> list[str]:
        self._refresh()
        return sorted(self._prompts)

    def templates(self) -> list[PromptTemplateConfig]:
        """The legacy YAML templates (mode / system / graph-node / section), for PromptLoader and PromptRegistry."""
        self._refresh()
        return [p.config for p in self._prompts.values() if p.config is not None]

    def check_revision(self) -> int:
        """Bumps and returns `revision` when a file changed (hot reload only); callers compare it to what they last saw."""
        self._refresh()
        return self.revision

    # ---- loading -----------------------------------------------------------------------------------------------

    def _files(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        return sorted(p for p in self.root.rglob("*") if p.is_file() and p.suffix in _SUFFIXES and p.name.lower() != "readme.md")

    def _stat(self, files: list[Path]) -> dict[Path, tuple[int, int]]:
        out = {}
        for p in files:
            try:
                st = p.stat()
                out[p] = (st.st_mtime_ns, st.st_size)
            except OSError:
                pass
        return out

    def _load(self, strict: bool) -> bool:
        problems: list[str] = []
        prompts: dict[str, Prompt] = {}
        if not self.root.is_dir():
            problems.append(f"prompts directory does not exist: {self.root}")
        files = self._files()
        for path in files:
            try:
                prompt = _parse_markdown(self.root, path) if path.suffix == ".md" else _parse_yaml(self.root, path)
            except Exception as exc:  # noqa: BLE001 - every problem is reported with its file
                problems.append(f"{path.relative_to(self.root).as_posix()}: {exc}")
                continue
            if prompt.id in prompts:
                problems.append(f"{path.relative_to(self.root).as_posix()}: duplicate id '{prompt.id}' "
                                f"(also {prompts[prompt.id].path.relative_to(self.root).as_posix()})")
                continue
            prompts[prompt.id] = prompt
        problems += [f"missing prompt '{pid}' (the code needs it)" for pid in self.required if pid not in prompts]
        if problems:
            error = PromptValidationError(f"invalid prompts in {self.root}:\n  " + "\n  ".join(problems))
            if strict:
                raise error
            logger.error("prompt reload rejected, keeping the previous prompts", problems=problems)
            return False
        with self._lock:
            self._prompts = prompts
            self._signature = self._stat(files)
            self.revision += 1
        logger.info("prompts loaded", count=len(prompts), directory=str(self.root), hot_reload=self.hot_reload)
        return True

    def _refresh(self) -> None:
        if not self.hot_reload:
            return
        files = self._files()
        if self._stat(files) != self._signature:
            self._load(strict=False)
            with self._lock:   # a rejected edit is not retried until the files change again
                self._signature = self._stat(files)


# ---- the process-wide repository ------------------------------------------------------------------------------------

# Every id the code renders. A missing file for one of these stops the service at startup. tests/unit/test_prompt_repository.py
# checks that every literal id used in app/ is listed here and that prompts/README.md documents it.
REQUIRED_PROMPT_IDS: tuple[str, ...] = (
    "agent.connected_apps", "agent.refused_bad_args", "agent.refused_duplicate", "agent.refused_limit", "agent.system",
    "agent.last_resort", "agent.tools_unavailable",
    "analyzer.connected_apps_header", "analyzer.connector_rules", "analyzer.no_graph", "analyzer.no_memory",
    "analyzer.no_retrieval", "analyzer.system", "analyzer.system_no_tools",
    "connectors.action_pending", "connectors.followup_system", "connectors.followup_user", "connectors.result_header",
    "followups.followups",
    "language.hinglish_rules", "language.reminder_hinglish", "language.reminder_named", "language.rule_auto",
    "language.rule_hinglish", "language.rule_named",
    "modes.ask_files", "modes.code", "modes.deep_research", "modes.default", "modes.smart", "modes.tutor",
    "modes.web_search",
    "retrieval.query_rewrite_system", "retrieval.rewrite_user", "retrieval.section_header",
    "retrieval.partial_document", "retrieval.passages_only",
    "retrieval.weak_coverage_none", "retrieval.weak_coverage_weak", "retrieval.web_query_rewrite_system",
    "sections.anchors_header", "sections.compaction_note_header", "sections.custom_mode_intro",
    "sections.history_header", "sections.inherited_header", "sections.long_term_memory_header",
    "sections.preference_citations_hide", "sections.preference_length_balanced", "sections.preference_length_concise",
    "sections.preference_length_detailed", "sections.preference_personal_instructions",
    "sections.preference_tone_friendly", "sections.preference_tone_professional", "sections.preference_tone_simple",
    "sections.preferences_header", "sections.retrieved_history_header", "sections.summary_header",
    "sections.tool_failed", "sections.tool_no_results", "sections.tool_results_found", "sections.tool_results_header",
    "sections.tool_sources_missing",
    "smart.generation", "smart.planner",
    "system.base_system", "system.fallback_base_system", "system.fallback_safety_guardrail",
    "system.groq_no_tools_nudge", "system.safety_guardrail",
    "visual.guidance_manim", "visual.guidance_mermaid", "visual.guidance_requested",
    "visual.guidance_visuals_optional", "visual.repair_manim_rules", "visual.repair_mermaid_rules",
    "visual.repair_request",
)

_repository: FilePromptRepository | None = None
_repository_lock = threading.Lock()


def get_prompt_repository() -> FilePromptRepository:
    """The repository for settings.prompts_dir, created (and validated) on first use. The service calls it at startup."""
    global _repository
    with _repository_lock:
        if _repository is None:
            from app.config.settings import get_settings

            settings = get_settings()
            hot = settings.prompts_hot_reload
            if hot and settings.environment == "production":
                logger.warning("PROMPTS_HOT_RELOAD is ignored in production")
                hot = False
            _repository = FilePromptRepository(settings.prompts_dir, hot_reload=hot, required=REQUIRED_PROMPT_IDS)
        return _repository


def reset_prompt_repository() -> None:
    """Forget the process-wide repository (tests; or after the settings changed)."""
    global _repository
    with _repository_lock:
        _repository = None


def render_prompt(prompt_id: str, **variables: Any) -> str:
    """Render a prompt of the process-wide repository: the one call the service code uses."""
    return get_prompt_repository().render(prompt_id, **variables)
