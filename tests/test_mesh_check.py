import pytest

from fluent_cfd.mesh_check import parse_mesh


def transcript():
    return '''> /file/read-case "input.msh"
Reading "input.msh"...
 50421 nodes.
 23040 mixed cells, zone 2.
 20480 mixed cells, zone 3.
 3840 mixed cells, zone 4.
 1152 mixed velocity-inlet faces, zone 5.
 1152 mixed pressure-outlet faces, zone 6.
 384 mixed wall faces, zone 7.
 1024 mixed velocity-inlet faces, zone 8.
 1024 mixed pressure-outlet faces, zone 9.
 1280 mixed wall faces, zone 10.
 66688 mixed interior faces, zone 11.
 59776 mixed interior faces, zone 12.
 10048 mixed interior faces, zone 13.
 1280 mixed wall faces, zone 14.
 1280 mixed wall faces, zone 15.
Done.
> /mesh/check
 x-coordinate: min (m) = -8.000000e-03, max (m) = 8.000000e-03
 y-coordinate: min (m) = -8.000000e-03, max (m) = 8.000000e-03
 z-coordinate: min (m) = 0.000000e+00, max (m) = 2.000000e-02
 minimum volume (m3): 1.901309e-11
 total volume (m3): 4.014782e-06
Done.
> /mesh/quality
Minimum Orthogonal Quality = 7.60609e-01 cell 8383
Maximum Cell Squish Index = 2.39391e-01 cell 8383
> /define/boundary-conditions/list-zones
 id name type material kind
 2 annulus_fluid fluid air cell
 3 inner_fluid fluid air cell
 4 tube_wall solid aluminum cell
 5 annulus_fluid_inlet velocity-inlet face
 6 annulus_fluid_outlet pressure-outlet face
 7 exterior:tube_wall wall aluminum face
 8 inner_fluid_inlet velocity-inlet face
 9 inner_fluid_outlet pressure-outlet face
 10 inner_tube_interface wall air face
 11 interior-annulus_fluid interior face
 12 interior-inner_fluid interior face
 13 interior-tube_wall interior face
 14 outer_tube_interface wall air face
 15 walls_annulus_fluid wall air face
 16 outer_tube_interface-shadow wall aluminum face
 17 inner_tube_interface-shadow wall aluminum face
> /solve/initialize/initialize-flow
> /report/volume-integrals/maximum inner_fluid annulus_fluid tube_wall () cell-equivolume-skew no
       Cell Equivolume Skew
                 tube_wall 0.03125
             annulus_fluid 0.03125
               inner_fluid 0.5
                       Net 0.5
> /report/volume-integrals/maximum inner_fluid annulus_fluid tube_wall () cell-equiangle-skew no
       Cell Equiangle Skew
                 tube_wall 0.03
             annulus_fluid 0.03
               inner_fluid 0.99
                       Net 0.99
> /exit yes
'''


def test_double_pipe_accepts_equivolume_skew_and_shadows():
    result = parse_mesh(transcript())
    assert result['node_count'] == 50421
    assert result['cell_count'] == 47360
    assert result['face_count'] == 145088
    assert result['min_orthogonal_quality'] == 0.760609
    assert result['max_equivolume_skew'] == 0.5
    assert result['zones']['inner_tube_interface']['count'] == 1280
    assert result['zones']['inner_tube_interface-shadow']['type'] == 'wall'


@pytest.mark.parametrize('before,after', [
    (' 50421 nodes.', ' 50420 nodes.'),
    (' 1280 mixed wall faces, zone 10.', ' 1279 mixed wall faces, zone 10.'),
    (' 4 tube_wall solid aluminum cell', ' 4 tube_wall fluid aluminum cell'),
    (' 17 inner_tube_interface-shadow wall aluminum face', ''),
    ('min (m) = -8.000000e-03', 'min (m) = -8.000000e-02'),
    ('minimum volume (m3): 1.901309e-11', 'minimum volume (m3): -1e-11'),
    ('Minimum Orthogonal Quality = 7.60609e-01', 'Minimum Orthogonal Quality = 0.14'),
    ('inner_fluid 0.5\n                       Net 0.5', 'inner_fluid 0.9\n                       Net 0.9'),
    ('cell-equivolume-skew no', 'cell-equiangle-skew no'),
])
def test_invalid_double_pipe_evidence_fails(before, after):
    assert before in transcript()
    with pytest.raises(ValueError):
        parse_mesh(transcript().replace(before, after, 1))


def test_first_zone_list_used():
    source = transcript()
    later = '''> /define/boundary-conditions/list-zones
 2 WRONG solid cell
> /exit yes
'''
    result = parse_mesh(source.replace('> /exit yes\n', later))
    assert result['zones']['annulus_fluid']['type'] == 'fluid'


def test_generic_mesh_does_not_enforce_double_pipe_quality_or_skew():
    source = '''> /file/read-mesh "other.msh"
Reading "other.msh"...
 8 nodes.
 1 hex cells, zone 1.
 6 wall faces, zone 2.
> /mesh/check
 x-coordinate: min (m) = 0, max (m) = 1
 y-coordinate: min (m) = 0, max (m) = 1
 z-coordinate: min (m) = 0, max (m) = 1
 minimum volume (m3): 1
 total volume (m3): 1
Done.
> /mesh/quality
Minimum Orthogonal Quality = 0.10 cell 1
> /define/boundary-conditions/list-zones
1 domain fluid cell
2 wall wall face
> /exit yes
'''
    result = parse_mesh(source, double_pipe=False)
    assert result['min_orthogonal_quality'] == 0.1
    assert result['zones']['domain']['type'] == 'fluid'
    assert 'max_equivolume_skew' not in result
    with pytest.raises(ValueError):
        parse_mesh(source)


def hdf_transcript():
    return '''> /file/read-case "../mesh.msh.h5"Fast-loading "hdfio.bin"
Done.
Reading from WORKSTATION:"C:/a folder/mesh.msh.h5" in NODE0 mode ...
  Reading mesh ...
      4 cells, 2 cell zones ...
        3 hexahedral cells,  zone id: 2
        1 mixed cells,  zone id: 3
      12 faces, 2 face zones ...
        4 quadrilateral wall faces,  zone id: 4
        8 mixed interior faces,  zone id: 5
      18 nodes, 1 node zone ...
Building...
Done.
> /mesh/check
 x-coordinate: min (m) = -0.01, max (m) = 0.01
 y-coordinate: min (m) = -0.01, max (m) = 0.01
 z-coordinate: min (m) = 0, max (m) = 0.02
 minimum volume (m3): 1e-9
 total volume (m3): 4e-9
Done.
> /mesh/quality
Minimum Orthogonal Quality = 0.42
> /define/boundary-conditions/list-zones
 id name type material kind
 2 fluid-domain fluid water cell
 3 solid-domain solid aluminum cell
 4 boundary wall water face
 5 internal interior face
> /exit yes
'''


def test_generic_hdf_summary_with_host_and_zone_ids():
    result = parse_mesh(hdf_transcript(), double_pipe=False)
    assert result['node_count'] == 18
    assert result['cell_count'] == 4
    assert result['face_count'] == 12
    assert result['zones']['solid-domain']['count'] == 1
    assert result['zones']['boundary']['count'] == 4


@pytest.mark.parametrize('before,after', [
    ('4 cells, 2 cell zones', '5 cells, 2 cell zones'),
    ('12 faces, 2 face zones', '12 faces, 3 face zones'),
    ('8 mixed interior faces,  zone id: 5', '8 mixed interior faces,  zone id: 4'),
    ('18 nodes, 1 node zone', '0 nodes, 1 node zone'),
    ('Reading from WORKSTATION:', 'Failure from WORKSTATION:'),
])
def test_invalid_hdf_census_rejected(before, after):
    with pytest.raises(ValueError):
        parse_mesh(hdf_transcript().replace(before, after, 1), double_pipe=False)


def test_hdf_summary_cannot_satisfy_double_pipe_by_adding_shadow_counts():
    source = transcript()
    source = source.replace(' 50421 nodes.', ' 50421 nodes, 1 node zone ...')
    source = source.replace(' 23040 mixed cells, zone 2.', ' 47360 cells, 3 cell zones ...\n 23040 mixed cells, zone id: 2')
    source = source.replace(' 20480 mixed cells, zone 3.', ' 20480 mixed cells, zone id: 3')
    source = source.replace(' 3840 mixed cells, zone 4.', ' 3840 mixed cells, zone id: 4')
    source = source.replace(' 1152 mixed velocity-inlet faces, zone 5.', ' 147648 faces, 13 face zones ...\n 1152 mixed velocity-inlet faces, zone id: 5')
    for zone in range(6, 16):
        source = source.replace(f'zone {zone}.', f'zone id: {zone}')
    source = source.replace(' 1280 mixed wall faces, zone id: 15',
                            ' 1280 mixed wall faces, zone id: 15\n 1280 mixed wall faces, zone id: 16\n 1280 mixed wall faces, zone id: 17')
    assert parse_mesh(source, double_pipe=False)['face_count'] == 147648
    with pytest.raises(ValueError, match='census'):
        parse_mesh(source)


@pytest.mark.parametrize('before,after', [
    ('Reading "input.msh"...', 'Reading failed'),
    ('Done.\n> /mesh/quality', 'Incomplete\n> /mesh/quality'),
    ('Minimum Orthogonal Quality = 7.60609e-01', 'Minimum Orthogonal Quality = nan'),
    ('total volume (m3): 4.014782e-06', 'total volume (m3): 0'),
])
def test_generic_requires_actual_mesh_evidence(before, after):
    assert before in transcript()
    with pytest.raises(ValueError):
        parse_mesh(transcript().replace(before, after, 1), double_pipe=False)
