import hashlib
import json
import os
from pathlib import Path

import pytest

from fluent_cfd.mesh_input import bind_mesh, validate_identity


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_mesh(path, data=b'(0 "Fluent")\n(2 3)\n(10 (0 1 8 0 3))\n'):
    path.write_bytes(data)
    return path


def make_handoff(root):
    root.mkdir()
    data = b'(0 "Fluent")\n(2 3)\n'
    mesh = "source.msh"
    (root / mesh).write_bytes(data)
    journal = "fluent_check_mesh.jou"
    (root / journal).write_text('DONT EXECUTE THIS', encoding='ascii')
    manifest = {"schema": "am13-solver-handoff/v1", "case_name": "test",
                "mesh": {"file": mesh, "format": "fluent_msh", "size_bytes": len(data), "sha256": sha(data)},
                "inspection": {"status": "pass", "mesh_sha256": sha(data)}, "journal": journal}
    (root / "handoff-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    names = [mesh, journal, "handoff-manifest.json"]
    (root / "SHA256SUMS").write_text(''.join(f'{sha((root / name).read_bytes())}  {name}\n' for name in names), encoding='ascii')
    return data


def test_bare_ascii_and_binary_with_spaces(tmp_path):
    mesh = write_mesh(tmp_path / 'mesh with spaces.msh', b'(0 "test")\n(2 3)\n(2010 (0 1 2 0 3)(' + b'\x00\xff' + b'))')
    binding = bind_mesh(mesh)
    assert binding['format'] == 'fluent_msh'
    assert binding['sha256'] == sha(mesh.read_bytes())
    assert binding['unit'] is None
    validate_identity(binding)


def test_hdf_signature_and_reject_gmsh(tmp_path):
    hdf = write_mesh(tmp_path / 'mesh.msh.h5', b'\x89HDF\r\n\x1a\nrest')
    assert bind_mesh(hdf)['format'] == 'fluent_msh_h5'
    gmsh = write_mesh(tmp_path / 'bad.msh', b'$MeshFormat\n4.1 0 8\n$EndMeshFormat\n')
    with pytest.raises(ValueError, match='Gmsh'):
        bind_mesh(gmsh)
    write_mesh(hdf, b'not hdf')
    with pytest.raises(ValueError, match='HDF5'):
        bind_mesh(hdf)


def test_metadata_identity_unit_and_conflicts(tmp_path):
    mesh = write_mesh(tmp_path / 'mesh.msh')
    metadata = tmp_path / 'meta.json'
    metadata.write_text(json.dumps({'coordinate_unit': 'm', 'mesh_sha256': sha(mesh.read_bytes())}), encoding='utf-8')
    binding = bind_mesh(mesh, metadata=metadata, expected_sha256=sha(mesh.read_bytes()))
    assert binding['unit'] == 'm'
    validate_identity(binding)
    metadata.write_text(json.dumps({'unit': 'm', 'length_unit': 'mm'}), encoding='utf-8')
    with pytest.raises(ValueError, match='conflicting units'):
        bind_mesh(mesh, metadata=metadata)
    metadata.write_text(json.dumps({'mesh_sha256': 'f' * 64}), encoding='utf-8')
    with pytest.raises(ValueError, match='different mesh'):
        bind_mesh(mesh, metadata=metadata)
    with pytest.raises(ValueError, match='expected value'):
        bind_mesh(mesh, expected_sha256='f' * 64)


def test_handoff_inventory_and_tamper(tmp_path):
    root = tmp_path / 'handoff with spaces'
    data = make_handoff(root)
    binding = bind_mesh(root)
    assert binding['sha256'] == sha(data)
    assert binding['metadata']['handoff']['case_name'] == 'test'
    validate_identity(binding)
    (root / 'fluent_check_mesh.jou').write_text('changed', encoding='ascii')
    with pytest.raises(ValueError, match='checksum mismatch'):
        bind_mesh(root)


def test_mesh_modified_after_binding(tmp_path):
    mesh = write_mesh(tmp_path / 'mesh.msh')
    binding = bind_mesh(mesh)
    mesh.write_bytes(mesh.read_bytes() + b'changed')
    with pytest.raises(ValueError, match='changed'):
        validate_identity(binding)


def test_duplicate_json_keys_rejected(tmp_path):
    mesh = write_mesh(tmp_path / 'mesh.msh')
    metadata = tmp_path / 'meta.json'
    metadata.write_text('{"unit":"m","unit":"mm"}', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate JSON'):
        bind_mesh(mesh, metadata=metadata)


def test_real_local_inputs_if_present():
    directory = os.getenv('FLUENT_CFD_FIXTURES')
    if not directory:
        pytest.skip('set FLUENT_CFD_FIXTURES for optional local engineering fixtures')
    root = Path(directory)
    mesh = root / 'preset-DOUBLE-PIPE-CHT/DOUBLE-PIPE-CHT/fluent-bridge.msh'
    handoff = root / 'handoff-hdf-02'
    if not mesh.is_file() or not handoff.is_dir():
        pytest.skip('local engineering fixtures unavailable')
    result = bind_mesh(mesh, metadata=mesh.parent / 'bridge-manifest.json')
    assert result['sha256'] == '46a515d0046b8a97e113948bf489c202114e41fa17273b4438e1cfae5bac9948'
    assert result['unit'] == 'm'
    result = bind_mesh(handoff)
    assert result['sha256'] == '1bdc27c075b9cef5a14d87cb767c3213324ef6d89a6b3e96b20e1ab8e80ef04e'
    assert result['format'] == 'fluent_msh_h5'
