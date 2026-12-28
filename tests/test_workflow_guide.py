"""Keep the local-only command builder and checked quick start in the delivery."""

import re
from html.parser import HTMLParser
from pathlib import Path

GUIDE = Path(__file__).resolve().parents[1] / "WORKFLOW.html"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.targets = set()
        self.select = None
        self.recipes = []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if tag == "select":
            self.select = d["id"]
        if tag == "option" and self.select == "task":
            self.recipes.append(d["value"])
        if key := d.get("id"):
            assert key not in self.ids, f"Repeated DOM id {key}"
            self.ids.add(key)
        if href := d.get("href"):
            assert href.startswith("#")
            self.targets.add(href[1:])
        assert not ({"src", "action", "formaction"} & d.keys())

    def handle_endtag(self, tag):
        if tag == "select":
            self.select = None


def test_offline_guide_identifiers_copy_and_routes():
    text = GUIDE.read_text(encoding="utf-8")
    page = Page()
    page.feed(text)
    assert page.targets <= page.ids
    assert {"plots", "watch", "solve", "plan", "read", "export", "skill"} <= page.targets
    script = text.split("<script>")[1].split("</script>")[0]
    refs = set(re.findall(r'(?:byId|val|arg|positive|interval)\("([a-zA-Z]+)"\)', script))
    assert refs and refs <= page.ids
    assert set(page.recipes) == {
        "faceList",
        "cellList",
        "columns",
        "history",
        "frames",
        "faces",
        "slice",
        "cells",
        "catalog",
        "review",
        "log",
        "plot",
    }
    assert {"compare", "refCase", "refData", "moreFields", "band", "colors", "view", "chartView"} <= page.ids
    for flag in ("--viewer", "--reference", "--bounds", "--range", "--exceptions", "--bins", "--group-by", "--where", "--directions", "--track-faces", "--full-workbook"):
        assert flag in script
    assert "writeText(block.firstChild.textContent)" in script
    assert "default-src 'none'" in text
    assert not any(s in script for s in ("fetch(", ".innerHTML", "eval(", "localStorage", "XMLHttpRequest"))
    assert "--plan-sha256 $plan.plan_sha256" in text and "--plan-sha256 $next.plan_sha256" in text
    assert "--parent $run" in text
    assert "--review-sha256 $result.review_sha256" in text
