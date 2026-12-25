"""The issue list, document links and commit rules stay consistent."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ROOT / "docs" / "design"
DOCS = [*DESIGN.glob("*.md"), ROOT / "AGENTS.md", ROOT / "TODO.md"]


def issue_rows():
    lines = [x for x in (DESIGN / "ISSUES.md").read_text(encoding="utf-8").splitlines() if x.startswith("| ISS-")]
    rows = {x[2:10]: x.strip("| ").split(" | ") for x in lines}
    assert len(rows) == len(lines), "an issue id is used twice"
    return rows


def test_every_issue_row_is_complete_and_every_mentioned_issue_exists():
    rows = issue_rows()
    assert [i for i, cells in rows.items() if len(cells) != 8] == []
    mentioned = {i for doc in DOCS for i in re.findall(r"ISS-\d{4}", doc.read_text(encoding="utf-8"))}
    assert mentioned - set(rows) == set()


def test_document_links_point_to_files():
    broken = [f"{doc.name}: {link}" for doc in DOCS
              for link in re.findall(r"\]\(([^)#]+)[^)]*\)", doc.read_text(encoding="utf-8"))
              if not link.startswith("http") and not (doc.parent / link).exists()]
    assert broken == []


def test_the_scopes_in_the_rules_are_the_ones_that_are_checked():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        from check_commit_msg import SCOPES
    finally:
        sys.path.pop(0)
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    listed = re.search(r"\*\*Scopes \(optional\):\*\*(.*?)\. The list", text, re.S).group(1)
    assert tuple(s.strip() for s in listed.split(",")) == SCOPES


@pytest.mark.parametrize("message, accepted", [
    ("fix(viewer): keep the selection while scrolling", True),
    ("feat(api)!: rename the pages field", True),
    ("docs: add the design record", True),
    ("Updated files.", False),
    ("fix(unknown): something", False),
    ("feat(api): " + "x" * 100, False),
    ("fix(api): a change\n\nCo-Authored-By: Claude <noreply@anthropic.com>", False),
])
def test_commit_message_rules(message, accepted):
    script = ROOT / "scripts" / "check_commit_msg.py"
    result = subprocess.run([sys.executable, str(script), "--title", message], capture_output=True, text=True)
    assert (result.returncode == 0) == accepted, result.stderr
