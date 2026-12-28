"""Check the local delivery recipe with small fixtures. No Git or proprietary inputs required."""

import csv
import io
import re
import zipfile

import pytest

from tools import build_handoff as pack


@pytest.mark.parametrize(
    "name", ["../note", "d:rel", "a//b", "/top", r"src\foo", "a/prn.txt", "a/..", "a./b", "a \n", "a\x00"]
)
def test_names_cannot_escape_or_alias(name):
    with pytest.raises(ValueError):
        pack.safe_name(name)


def test_nested_archive_strict_files_and_hashes(tmp_path):
    files = {"文件 1.txt": b"hello", "dir/outer.txt": b"text"}
    for scenario in ["correct", "changed", "missing", "extra", "link"]:
        with zipfile.ZipFile(tmp_path / scenario, "x") as z:
            z.writestr("folder/" + pack.SUMS, pack.sums(files))
            for name, data in files.items():
                if name.startswith("dir") and scenario == "missing":
                    continue
                if scenario == "link":
                    info = zipfile.ZipInfo("folder/" + name)
                    info.external_attr = 0o120777 << 16
                    z.writestr(info, data)
                else:
                    z.writestr("folder/" + name, b"bad" if scenario == "changed" else data)
            if scenario == "extra":
                z.writestr("folder/new", b"bad")
        with zipfile.ZipFile(tmp_path / scenario) as z:
            if scenario == "correct":
                assert pack.check_archive(z, "folder/") == {
                    name: pack.digest(data) for name, data in files.items()
                }
            else:
                with pytest.raises(ValueError):
                    pack.check_archive(z, "folder/")
    with pytest.raises(ValueError):
        pack.inventory(pack.sums({"A": b"1", "a": b"2"}))


def test_handoff_links_are_local_and_versioned():
    text = pack.render_landing(
        "beef" * 10, 2, 3, {"pytest": {"passed": 50, "skipped": 2}, "parity": {"tasks": 9, "files": 437}}
    ).decode()
    assert "@@" not in text and pack.VERSION in text and "beef" * 10 in text
    assert pack.SKILL in text and pack.BUNDLE in text
    assert "WorkflowSetup.exe" in text and "Open-Workflow.cmd" in text and "<script" not in text
    guide = (pack.ROOT / "WORKFLOW.html").read_text(encoding="utf-8")
    for link in re.findall('href="([^"]+)"', text):
        assert "://" not in link and not link.startswith(("/", "\\", ".."))
        page, _, anchor = link.partition("#")
        if anchor and page == "使用说明.html":
            assert f'id="{anchor}"' in guide
        elif anchor:
            assert page == "开发记录.html" and anchor in {"history", "checks"}
        if page.startswith("source/"):
            assert (pack.ROOT / page[7:]).exists()


def test_history_keeps_utf8_and_quotes_formula_like_subjects():
    head = "5" * 40
    data, count = pack.log_table(f"{head}\t2026-12-26T12:01:02+08:00\t=1+1, 工作流")
    assert count == 1
    assert list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))[-1] == [
        head,
        "2026-12-26T12:01:02+08:00",
        "'=1+1, 工作流",
    ]


def test_readable_report_reconciles_totals_and_links_code_to_local_history():
    commit = "7dfa9ae" + "0" * 33
    notes = (pack.ROOT / "DEVELOPMENT.md").read_bytes()
    csv_log, n = pack.log_table(f"{commit}\t2026-12-28T10:30:00+08:00\tTest <a> & <script>unsafe</script>")
    validation = {
        "version": pack.VERSION,
        "source_commit": commit,
        "commits": n,
        "pytest": {
            "passed": 11,
            "skipped": 2,
            "failed": 0,
            "total": 13,
            "按文件统计的跳过数": {"tests/test_x.py": 2},
            "补测说明": "补测结果",
            "跳过说明": "历史档案",
        },
        "parity": {
            "tasks": 1,
            "files": 4,
            "by_extension": {".png": 4},
            "口径": "全部文件",
            "groups": {"图表": {"tasks": 1, "files": 4, "checks": ["<img>"]}},
        },
    }
    page = pack.render_record(notes, csv_log, validation).decode()
    assert "@@" not in page
    assert "Test &lt;a&gt; &amp; &lt;script&gt;unsafe&lt;/script&gt;" in page
    assert "&lt;img&gt;" in page and "<img>" not in page
    assert 'href="#c-7dfa9ae"' in page and 'id="c-7dfa9ae"' in page
    assert "git clone" in page and "SOURCE_DATE_EPOCH" in page
    assert "fetch(" not in page and ".innerHTML" not in page
    assert set(re.findall('href="#([^"]+)"', page)) <= set(re.findall('id="([^"]+)"', page))
    validation["parity"]["files"] = 7
    with pytest.raises(ValueError, match="totals"):
        pack.render_record(notes, csv_log, validation)
    validation["source_commit"] = "2" * 40
    with pytest.raises(ValueError, match="history"):
        pack.render_record(notes, csv_log, validation)
