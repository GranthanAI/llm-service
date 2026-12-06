"""FilePromptRepository: front matter, variable validation, ids, startup errors, hot reload, and the real prompts/ folder."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.prompts.loader import PromptLoader
from app.prompts.registry import PromptRegistry
from app.prompts.repository import (
    REQUIRED_PROMPT_IDS,
    FilePromptRepository,
    PromptNotFoundError,
    PromptRenderError,
    PromptValidationError,
    get_prompt_repository,
    reset_prompt_repository,
)

REAL = Path(__file__).resolve().parents[2] / "prompts"


def write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def md(prompt_id: str, body: str, variables: str = "[]", extra: str = "") -> str:
    return f"---\nid: {prompt_id}\nversion: 1\nvariables: {variables}\ndescription: test prompt\n{extra}---\n{body}"


def bump(path: Path) -> None:
    """Make the file's mtime differ even on a coarse-grained file system."""
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))


# ---- front matter and rendering -----------------------------------------------------------------------------------------


def test_markdown_front_matter_and_render(tmp_path):
    write(tmp_path, "area/hello.md", md("area.hello", "Hi {name}, {{literal}}\nsecond line\n", "[name]"))
    repo = FilePromptRepository(tmp_path)
    p = repo.get("area.hello")
    assert (p.id, p.version, p.variables, p.description, p.format) == ("area.hello", "1", ("name",), "test prompt", "format")
    assert p.body == "Hi {name}, {{literal}}\nsecond line"        # one trailing newline removed, nothing else
    assert repo.render("area.hello", name="Ann") == "Hi Ann, {literal}\nsecond line"


def test_body_is_kept_exactly_including_leading_blank_lines_and_spaces(tmp_path):
    write(tmp_path, "area/raw.md", md("area.raw", "\n  indented {\"json\": true}\n\n", extra="format: plain\n"))
    assert FilePromptRepository(tmp_path).render("area.raw") == "\n  indented {\"json\": true}\n"


def test_plain_format_is_never_formatted_and_takes_no_variables(tmp_path):
    write(tmp_path, "area/raw.md", md("area.raw", 'Reply {"done": true}', extra="format: plain\n"))
    repo = FilePromptRepository(tmp_path)
    assert repo.render("area.raw") == 'Reply {"done": true}'
    with pytest.raises(PromptRenderError):
        repo.render("area.raw", x=1)


def test_render_checks_the_variables(tmp_path):
    write(tmp_path, "area/hello.md", md("area.hello", "Hi {name}", "[name]"))
    repo = FilePromptRepository(tmp_path)
    with pytest.raises(PromptRenderError, match="missing"):
        repo.render("area.hello")
    with pytest.raises(PromptRenderError, match="unexpected"):
        repo.render("area.hello", name="a", other="b")
    with pytest.raises(PromptNotFoundError):
        repo.get("area.nope")


def test_a_value_containing_braces_is_not_formatted_again(tmp_path):
    write(tmp_path, "area/hello.md", md("area.hello", "Hi {name}", "[name]"))
    assert FilePromptRepository(tmp_path).render("area.hello", name="{x}") == "Hi {x}"


def test_legacy_yaml_templates_are_loaded_with_the_old_schema(tmp_path):
    write(tmp_path, "modes/default_v1.yaml", "name: default\nversion: '1.3'\nmode: default\nvariables: [user_name]\nsystem: |\n  Hello {user_name} {\"a\": 1}\n")
    write(tmp_path, "followups/ask_v1.yaml", "name: ask\nmode: followups\nengine: system\nvariables: [q]\nsystem: |\n  S {\"a\": 1}\nuser_template: |\n  Q: {q}\n")
    repo = FilePromptRepository(tmp_path)
    assert repo.ids() == ["followups.ask", "modes.default"]
    assert repo.get("modes.default").version == "1.3"
    assert repo.render("modes.default", user_name="Bo") == 'Hello Bo {"a": 1}\n'
    assert repo.render_user("followups.ask", q="why") == "Q: why\n"
    assert {c.name for c in repo.templates()} == {"default", "ask"}


# ---- validation -------------------------------------------------------------------------------------------------------


def test_declared_but_unused_variable_is_rejected(tmp_path):
    write(tmp_path, "area/x.md", md("area.x", "no variables here", "[name]"))
    with pytest.raises(PromptValidationError, match=r"declared but not used.*name"):
        FilePromptRepository(tmp_path)


def test_used_but_undeclared_variable_is_rejected(tmp_path):
    write(tmp_path, "area/x.md", md("area.x", "Hi {name} {other}", "[name]"))
    with pytest.raises(PromptValidationError, match=r"not declared.*other"):
        FilePromptRepository(tmp_path)


def test_positional_placeholder_and_bad_braces_are_rejected(tmp_path):
    write(tmp_path, "area/x.md", md("area.x", "Hi {}"))
    write(tmp_path, "area/y.md", md("area.y", "Hi {oops"))
    with pytest.raises(PromptValidationError) as err:
        FilePromptRepository(tmp_path)
    assert "x.md" in str(err.value) and "y.md" in str(err.value)       # every problem is listed


def test_undeclared_variable_in_a_yaml_template_is_rejected(tmp_path):
    write(tmp_path, "modes/default_v1.yaml", "name: default\nmode: default\nsystem: |\n  Hello {who}\n")
    with pytest.raises(PromptValidationError, match="not declared"):
        FilePromptRepository(tmp_path)


def test_duplicate_id_is_rejected(tmp_path):
    write(tmp_path, "modes/a_v1.yaml", "name: a\nmode: a\nsystem: x\n")
    write(tmp_path, "modes/a_v2.yaml", "name: a\nmode: a\nversion: '2'\nsystem: y\n")
    with pytest.raises(PromptValidationError, match="duplicate id 'modes.a'"):
        FilePromptRepository(tmp_path)


def test_id_must_match_the_path(tmp_path):
    write(tmp_path, "area/x.md", md("other.x", "body"))
    with pytest.raises(PromptValidationError, match="must be 'area.x'"):
        FilePromptRepository(tmp_path)


@pytest.mark.parametrize("text, message", [
    ("no front matter", "front matter"),
    ("---\nid: area.x\nversion: 1\n---\nbody", "description"),
    ("---\nid: area.x\nversion: 1\ndescription: d\ncolour: red\n---\nbody", "unknown front matter keys"),
    ("---\nid: area.x\nversion: 1\nvariables: [a, a]\ndescription: d\n---\n{a}", "twice"),
])
def test_bad_front_matter_is_rejected(tmp_path, text, message):
    write(tmp_path, "area/x.md", text)
    with pytest.raises(PromptValidationError, match=message):
        FilePromptRepository(tmp_path)


def test_missing_required_prompt_is_a_startup_error(tmp_path):
    write(tmp_path, "area/x.md", md("area.x", "body"))
    with pytest.raises(PromptValidationError, match="missing prompt 'area.needed'"):
        FilePromptRepository(tmp_path, required=["area.x", "area.needed"])


def test_missing_directory_is_a_startup_error(tmp_path):
    with pytest.raises(PromptValidationError, match="does not exist"):
        FilePromptRepository(tmp_path / "nope")


def test_readme_and_other_files_are_ignored(tmp_path):
    write(tmp_path, "README.md", "# not a prompt")
    write(tmp_path, "area/README.md", "# not a prompt")
    write(tmp_path, "area/.gitkeep", "")
    write(tmp_path, "area/x.md", md("area.x", "body"))
    assert FilePromptRepository(tmp_path).ids() == ["area.x"]


# ---- hot reload ---------------------------------------------------------------------------------------------------------


def test_edits_are_ignored_without_hot_reload(tmp_path):
    path = write(tmp_path, "area/x.md", md("area.x", "one"))
    repo = FilePromptRepository(tmp_path, hot_reload=False)
    write(tmp_path, "area/x.md", md("area.x", "two"))
    bump(path)
    assert repo.render("area.x") == "one" and repo.check_revision() == 1


def test_hot_reload_picks_up_edits_additions_and_keeps_the_old_text_when_an_edit_is_invalid(tmp_path):
    path = write(tmp_path, "area/x.md", md("area.x", "one"))
    repo = FilePromptRepository(tmp_path, hot_reload=True)
    assert repo.render("area.x") == "one"
    write(tmp_path, "area/x.md", md("area.x", "two"))
    bump(path)
    assert repo.render("area.x") == "two"
    write(tmp_path, "area/y.md", md("area.y", "new"))
    assert repo.render("area.y") == "new"
    write(tmp_path, "area/x.md", md("area.x", "broken {oops"))
    bump(path)
    assert repo.render("area.x") == "two"            # invalid edit rejected, the previous text stays


def test_registry_sees_a_hot_reloaded_mode_template(tmp_path):
    path = write(tmp_path, "modes/default_v1.yaml", "name: default\nmode: default\nsystem: one\n")
    repo = FilePromptRepository(tmp_path, hot_reload=True)
    registry = PromptRegistry(loader=PromptLoader(repository=repo))
    assert registry.get_mode_template("default").system.strip() == "one"
    write(tmp_path, "modes/default_v1.yaml", "name: default\nmode: default\nsystem: two\n")
    bump(path)
    assert registry.get_mode_template("default").system.strip() == "two"


# ---- settings and the real folder ----------------------------------------------------------------------------------------


def test_settings_default_points_at_the_repo_prompts_folder():
    from app.config.settings import LLMServiceConfig

    cfg = LLMServiceConfig()
    assert cfg.prompts_dir == REAL and cfg.prompts_hot_reload is False


@pytest.mark.parametrize("environment, hot", [("development", True), ("production", False)])
def test_process_wide_repository_follows_settings_and_ignores_hot_reload_in_production(tmp_path, monkeypatch, environment, hot):
    import app.config.settings as settings_module

    for pid in REQUIRED_PROMPT_IDS:
        area, name = pid.split(".")
        write(tmp_path, f"{area}/{name}_v1.yaml", "name: x\nmode: x\nvariables: []\nsystem: x\n")
    fake = SimpleNamespace(prompts_dir=tmp_path, prompts_hot_reload=True, environment=environment)
    monkeypatch.setattr(settings_module, "get_settings", lambda: fake)
    reset_prompt_repository()
    try:
        repo = get_prompt_repository()
        assert repo.root == tmp_path and repo.hot_reload is hot
        assert get_prompt_repository() is repo
    finally:
        reset_prompt_repository()


def test_the_real_prompts_folder_is_valid_and_has_every_required_prompt():
    repo = FilePromptRepository(REAL, required=REQUIRED_PROMPT_IDS)
    assert set(REQUIRED_PROMPT_IDS) <= set(repo.ids())


def test_every_prompt_is_documented_in_the_readme():
    readme = (REAL / "README.md").read_text(encoding="utf-8")
    repo = FilePromptRepository(REAL)
    assert [pid for pid in repo.ids() if f"`{pid}`" not in readme] == []
    assert "agent/" in readme and (REAL / "agent").is_dir()


def test_every_literal_prompt_id_in_the_code_exists_and_is_required():
    import re

    app = Path(__file__).resolve().parents[2] / "app"
    used = set()
    for path in app.rglob("*.py"):
        used |= set(re.findall(r"render_prompt\(\s*\"([a-z_]+\.[a-z_]+)\"\s*[,)]", path.read_text(encoding="utf-8")))
    assert used, "no render_prompt call found"
    repo = FilePromptRepository(REAL)
    assert used <= set(repo.ids())
    assert used <= set(REQUIRED_PROMPT_IDS)
    assert set(REQUIRED_PROMPT_IDS) <= set(repo.ids())


def test_no_prompt_text_is_left_in_the_python_code():
    import re

    app = Path(__file__).resolve().parents[2] / "app"
    hits = [str(p.relative_to(app)) for p in app.rglob("*.py") if re.search(r"You are|You decide|You fix|You suggest|You write|You rewrite",
                                                                              p.read_text(encoding="utf-8"))]
    assert hits == []


def test_every_markdown_prompt_renders_with_exactly_its_declared_variables():
    repo = FilePromptRepository(REAL)
    for pid in repo.ids():
        prompt = repo.get(pid)
        if prompt.format == "yaml":
            continue
        text = repo.render(pid, **{name: f"<{name}>" for name in prompt.variables})
        assert text.strip() and all(f"<{name}>" in text for name in prompt.variables), pid
