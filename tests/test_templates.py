from pathlib import Path

import pytest
import yaml

GITHUB = Path(__file__).resolve().parents[1] / ".github"


@pytest.mark.parametrize("name", ["feature", "bug", "experiment"])
def test_issue_form(name):
    form = yaml.safe_load((GITHUB / "ISSUE_TEMPLATE" / f"{name}.yml").read_text())
    assert form["name"] and form["description"]
    fields = [f for f in form["body"] if f["type"] == "textarea"]
    assert len({f["id"] for f in fields}) == len(fields)
    assert any(f["validations"]["required"] for f in fields)
    assert all(f["attributes"]["label"] for f in fields)


def test_pr_review_sections():
    template = (GITHUB / "pull_request_template.md").read_text()
    for section in (
        "작업 내용",
        "확인 방법",
        "참고 사항",
        "체크리스트",
        "AI 변경 검토",
    ):
        assert f"## {section}" in template
