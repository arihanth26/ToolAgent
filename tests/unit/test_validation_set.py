"""The validation-set builder accepts the template and rejects broken tasks."""

import sys

import yaml

from toolagent.common.io import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts/data"))
from validation_set import problems, sheet


def template() -> list[dict]:
    return yaml.safe_load((REPO_ROOT / "data/validation/tasks.template.yaml").read_text())


def test_template_is_valid():
    assert problems(template()) == []


def test_broken_tasks_are_reported():
    base = template()[0]
    bad = [
        base | {"id": "a", "author": ""},
        base | {"id": "b", "calls": []},
        base | {"id": "c", "request": "other", "calls": [{"name": "no_such_tool", "arguments": {}}]},
        base | {"id": "d", "request": "third", "behaviour": "guess"},
    ]
    found = " | ".join(problems(bad))
    for expected in ("missing author", "needs calls", "fails in the sandbox", "behaviour must be"):
        assert expected in found


def test_sheet_lists_every_tool():
    text = sheet()
    assert "github_list_workflow_runs" in text and "db_query" in text
