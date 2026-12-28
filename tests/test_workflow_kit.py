"""Offline delivery checks using a tiny console fixture. No native solver or private inputs."""

import hashlib
import io
import zipfile

import pytest

from tools import build_workflow_kit as kit


def _console(path, additions=None):
    content = {
        "AutoCFD/AutoCFD.exe": b"console test",
        "AutoCFD/README.md": (kit.ROOT / "CASE_PORTABLE.md").read_bytes(),
        "AutoCFD/LICENSE.txt": b"test notice",
        "AutoCFD/NOTICE.txt": b"test notice",
        "AutoCFD/THIRD-PARTY.txt": f"Fluent Auto CFD | Existing Case CLI {kit.VERSION}\n{kit.build_skill.scripts_identity(kit.ROOT)}\n".encode(),
        "AutoCFD/licenses/python.txt": b"python",
        "AutoCFD/_internal/runtime.dll": b"runtime",
        kit.TEMPLATE: (kit.ROOT / "fluent-auto-cfd/scripts/fluent_cfd/casework/face_view.html").read_bytes(),
        kit.SECTION: (kit.ROOT / "fluent-auto-cfd/scripts/fluent_cfd/casework/section_view.html").read_bytes(),
        kit.TABLE: (kit.ROOT / "fluent-auto-cfd/scripts/fluent_cfd/casework/table_view.html").read_bytes(),
        kit.REFERENCE: (kit.ROOT / "fluent-auto-cfd/references/field-visualization.md").read_bytes(),
        "AutoCFD/_internal/matplotlib/mpl-data/sample_data/eeg.dat": b"omit",
        "AutoCFD/fluent-auto-cfd/references/observations.md": (
            kit.ROOT / "fluent-auto-cfd/references/observations.md"
        ).read_bytes(),
    }
    content.update(additions or {})
    with zipfile.ZipFile(path, "x") as z:
        for key, value in content.items():
            if value is not None:
                z.writestr(key, value)
    return path


def test_joint_release_inventory_is_versioned_repeatable_and_self_contained(tmp_path):
    portable = _console(tmp_path / "console.zip")
    first = kit.build(portable, tmp_path / "独立 工作流")
    second = kit.build(portable, tmp_path / "rebuild")
    assert first.read_bytes() == second.read_bytes()
    with pytest.raises(FileExistsError):
        kit.build(portable, first.parent)
    with zipfile.ZipFile(first) as z:
        manifest = kit.PREFIX + "SHA256SUMS.txt"
        entries = {
            kit.PREFIX + rel: digest
            for digest, rel in (
                line.split("  ", 1)
                for line in z.read(manifest).decode("utf-8").splitlines()
            )
        }
        assert sorted(entries) == sorted(set(z.namelist()) - {manifest})
        for name, digest in entries.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == digest
            assert not name.endswith(".dat")
        assert (
            z.read(kit.PREFIX + kit.GUIDE) == (kit.ROOT / "WORKFLOW.html").read_bytes()
        )
        assert (
            z.read(kit.PREFIX + "Skill/build_skill.py")
            == (kit.ROOT / "tools/build_skill.py").read_bytes()
        )
        opener = z.read(kit.PREFIX + "Open-Workflow.cmd")
        assert opener.replace(b"\r\n", b"\n") == (kit.ROOT / "tools/Open-Workflow.cmd").read_bytes()
        assert b"\r\n" in opener and b"ExecutionPolicy" not in opener
        skill = kit.PREFIX + f"Skill/fluent-auto-cfd-{kit.VERSION}.zip"
        assert z.read(skill + ".sha256").startswith(
            hashlib.sha256(z.read(skill)).hexdigest().encode()
        )
        with zipfile.ZipFile(io.BytesIO(z.read(skill))) as payload:
            for module in (
                "history",
                "workbook",
                "review",
                "watch",
                "slices",
                "section_view",
                "table_view",
                "review_tables",
                "viewer_payload",
                "profiles",
                "frames",
                "catalog",
                "cell_zones",
                "cell_report",
                "field_pair",
                "time_stats",
                "face_plots",
                "face_maps",
                "face_directions",
                "flow_history",
                "table_plots",
                "table_data",
            ):
                assert (
                    f"fluent-auto-cfd/scripts/fluent_cfd/casework/{module}.py"
                    in payload.namelist()
                )


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("AutoCFD/_internal/model.cas.h5", b"private"),
        ("AutoCFD/_internal/private.trn", b"private"),
        ("AutoCFD/_internal/../path", b"outside"),
        ("AutoCFD/README.md", b"stale"),
        ("AutoCFD/fluent-auto-cfd/references/observations.md", b"stale"),
        ("AutoCFD/THIRD-PARTY.txt", b"previous"),
        (
            "AutoCFD/THIRD-PARTY.txt",
            f"Fluent Auto CFD | Existing Case CLI {kit.VERSION}\nWorkflow inputs SHA-256 stale".encode(),
        ),
        (kit.TABLE, None),
        (kit.TABLE, b"stale"),
        (kit.SECTION, None),
        (kit.SECTION, b"stale"),
        (kit.TEMPLATE, None),
        (kit.TEMPLATE, b"stale"),
        (kit.REFERENCE, None),
        ("AutoCFD/LICENSE.txt", None),
        ("AutoCFD/_internal/Runtime.DLL", b"conflict"),
        ("AutoCFD/user.dat", b"outside"),
    ],
)
def test_mismatched_or_unexpected_build_never_published(tmp_path, name, body):
    portable = _console(tmp_path / "console.zip", {name: body})
    out = tmp_path / "kit"
    with pytest.raises(ValueError):
        kit.build(portable, out)
    assert not list(out.iterdir())
