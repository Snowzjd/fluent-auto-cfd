"""Only one V221-evidenced translational shadow may be absent in the listing."""
import pytest

from fluent_cfd.mesh_check import parse_mesh
from test_mesh_check import hdf_transcript


def periodic():
    return (hdf_transcript()
            .replace("12 faces, 2 face zones", "20 faces, 4 face zones")
            .replace("18 nodes, 1 node zone", """4 quadrilateral periodic faces,  zone id: 6
        4 quadrilateral shadow faces,  zone id: 7
      18 nodes, 1 node zone""")
            .replace("Building...", "Building...\nSkipping zone span_plus (not referenced by grid).")
            .replace("total volume (m3): 4e-9", """total volume (m3): 4e-9
Checking periodic boundaries.
  Periodic zone   6: x-translation: min (m) = 0, max (m) = 0
                     y-translation: min (m) = 0.0012, max (m) = 0.0012
                     z-translation: min (m) = 0, max (m) = 0""")
            .replace("5 internal interior face", "5 internal interior face\n 6 span_minus periodic face"))


def test_one_shadow_accounted_for_without_fabricating_a_bc():
    info = parse_mesh(periodic(), double_pipe=False)
    assert info["periodic_readback"] == {"listed": "span_minus", "unlisted": "span_plus",
                                         "source_shadow_id": 7, "faces": 4, "translation_m": [0, .0012, 0]}
    assert "span_plus" not in info["zones"]


@pytest.mark.parametrize("original,changed", [
    ("Skipping zone", "Skipped zone"),
    ("quadrilateral shadow", "quadrilateral wall"),
    ("Periodic zone   6:", "Periodic zone   9:"),
    ("max (m) = 0.0012", "max (m) = 0.0011"),
    ("span_plus", "span_minus"),
    ("0.0012", "0"),
    ("span_minus periodic", "span_minus wall"),
])
def test_unconfirmed_omission_blocks_readback(original, changed):
    with pytest.raises(ValueError):
        parse_mesh(periodic().replace(original, changed), double_pipe=False)
