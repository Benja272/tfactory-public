"""Regression tests for skills/skill-sync/assets/sync.sh.

The script derives the repository root from its own location, so each test copies it
into a temporary repository with fixture skills and AGENTS.md files.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

SYNC_SCRIPT = Path(__file__).resolve().parents[2] / "skills" / "skill-sync" / "assets" / "sync.sh"

ROOT_AGENTS = """# Repository Guidelines

## Skills Reference

### Auto-invoke Skills

When performing these actions, ALWAYS invoke the corresponding skill FIRST:

| Action | Skill |
|--------|-------|
| Stale row | `stale-skill` |
"""

STRATEGIES_AGENTS = """# Custom Strategies

> For code examples, invoke: `tfactory-strategy`.

---

## Rules

- One rule.
"""


def _write_skill(repo: Path, name: str, metadata: str) -> None:
    skill_dir = repo / "skills" / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Fixture skill.\nmetadata:\n{metadata}---\n\n## Body\n"
    )


def _auto_invoke_rows(agents_file: Path) -> list[str]:
    lines = agents_file.read_text(encoding="utf-8").splitlines()
    start = lines.index("### Auto-invoke Skills")
    return [line for line in lines[start:] if line.startswith("| ") and line != "| Action | Skill |"]


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    script_dir = tmp_path / "skills" / "skill-sync" / "assets"
    script_dir.mkdir(parents=True)
    shutil.copy(SYNC_SCRIPT, script_dir / "sync.sh")
    (tmp_path / "AGENTS.md").write_text(ROOT_AGENTS)
    (tmp_path / "strategies").mkdir()
    (tmp_path / "strategies" / "AGENTS.md").write_text(STRATEGIES_AGENTS)

    _write_skill(
        tmp_path,
        "multi-action",
        '  scope:\n    - root\n  auto_invoke:\n    - "Action A"\n    - "Action B"\n',
    )
    _write_skill(
        tmp_path,
        "multi-scope",
        '  scope:\n    - root\n    - strategies\n  auto_invoke:\n    - "Creating a strategy"\n',
    )
    _write_skill(tmp_path, "scalar", '  scope: root\n  auto_invoke: "Scalar action"\n')
    return tmp_path


def _run_sync(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(repo / "skills" / "skill-sync" / "assets" / "sync.sh"), *args],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


class TestSkillSync:
    def test_root_table_lists_every_action_of_every_scoped_skill(self, repo: Path) -> None:
        result = _run_sync(repo)

        assert result.returncode == 0, result.stderr
        assert _auto_invoke_rows(repo / "AGENTS.md") == [
            "| Action A | `multi-action` |",
            "| Action B | `multi-action` |",
            "| Creating a strategy | `multi-scope` |",
            "| Scalar action | `scalar` |",
        ]

    def test_list_scope_reaches_the_sub_directory_agents_file(self, repo: Path) -> None:
        result = _run_sync(repo)

        assert result.returncode == 0, result.stderr
        assert "No AGENTS.md found" not in result.stdout
        strategies = repo / "strategies" / "AGENTS.md"
        assert _auto_invoke_rows(strategies) == ["| Creating a strategy | `multi-scope` |"]
        assert "## Rules" in strategies.read_text(encoding="utf-8")

    def test_second_run_is_a_no_op(self, repo: Path) -> None:
        _run_sync(repo)
        first = {p: p.read_text(encoding="utf-8") for p in repo.rglob("AGENTS.md")}

        check = _run_sync(repo, "--check")

        assert check.returncode == 0, check.stdout
        assert {p: p.read_text(encoding="utf-8") for p in repo.rglob("AGENTS.md")} == first
