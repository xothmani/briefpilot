from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md")), *sorted((ROOT / "data" / "knowledge").glob("*.md")),
        ROOT / ".env.example"]


def test_expected_documents_exist():
    names = {path.name for path in DOCS}
    assert {"README.md", "make_setup.md", "demo_script.md", "eval_report.md", ".env.example"} <= names


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_no_em_dash_in_docs(path):
    assert "—" not in path.read_text(encoding="utf-8")


def test_readme_covers_the_required_sections():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for expected in ["fictional demo data", "```mermaid", "## Guardrails", "## Business rules", "3 commands",
                     "## Evaluation", "## Limits", "HubSpot deal sync", "12% service fee", "demo assumption"]:
        assert expected in readme, expected


def test_env_example_documents_every_variable():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    source = (ROOT / "briefpilot" / "config.py").read_text(encoding="utf-8")
    import re
    for name in set(re.findall(r'get\("([A-Z_]+)"\)', source)):
        assert f"\n{name}=" in example, name
        index = example.index(f"\n{name}=")
        assert example[:index].rstrip().splitlines()[-1].startswith("#") or "\n#" in example[:index]
