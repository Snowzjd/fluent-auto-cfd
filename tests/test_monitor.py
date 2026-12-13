import pytest

from fluent_cfd.monitor import parse_reopen, parse_solve


def reports():
    mass = {
        'annulus_fluid_inlet': '0.0061052603', 'annulus_fluid_outlet': '-0.0061052678',
        'inner_fluid_inlet': '0.0025047222', 'inner_fluid_outlet': '-0.0025048528',
        'inner_tube_interface': '-0', 'inner_tube_interface-shadow': '-0',
        'outer_tube_interface': '-0', 'outer_tube_interface-shadow': '-0',
        'walls_annulus_fluid': '-0', 'exterior:tube_wall': '-0',
    }
    heat = {
        'annulus_fluid_inlet': '-127.68063', 'annulus_fluid_outlet': '118.64036',
        'inner_fluid_inlet': '157.1429', 'inner_fluid_outlet': '-148.2348',
        'inner_tube_interface': '-8.9883502', 'inner_tube_interface-shadow': '8.9883502',
        'outer_tube_interface': '8.990744', 'outer_tube_interface-shadow': '-8.990744',
        'walls_annulus_fluid': '-0', 'exterior:tube_wall': '-0',
    }
    result = '> /report/fluxes/mass-flow yes no\nMass Flow Rate [kg/s]\n'
    result += ''.join(f' {name} {value}\n' for name, value in mass.items())
    result += ' interior-annulus_fluid -0.11304604\n Net -1.381e-7\n'
    result += '> /report/fluxes/heat-transfer yes no\nTotal Heat Transfer Rate [W]\n'
    result += ''.join(f' {name} {value}\n' for name, value in heat.items())
    result += ' interior-annulus_fluid 15\n Net -0.13217\n'
    for name, temperature, pressure in (
        ('inner_fluid_inlet', '313.15', '1.5188271'),
        ('inner_fluid_outlet', '312.3009', '0'),
        ('annulus_fluid_inlet', '293.15', '2.2041637'),
        ('annulus_fluid_outlet', '293.50331', '0'),
    ):
        result += f'> /report/surface-integrals/mass-weighted-avg {name} () temperature no\nMass-Weighted Average\nStatic Temperature [K]\n{name} {temperature}\n'
        result += f'> /report/surface-integrals/area-weighted-avg {name} () pressure no\nArea-Weighted Average\nStatic Pressure [Pa]\n{name} {pressure}\n'
    return result


def iterate(start):
    result = '> /solve/iterate 10\n iter continuity x-velocity y-velocity z-velocity energy time/iter\n'
    for n in range(start, start + 10):
        result += f'{n} 1e-5 2e-6 3e-6 4e-6 5e-9 0:00:00 0\n'
    return result + reports()


def solve():
    return (iterate(1) + '> /solve/set/discretization-scheme/mom 1\n'
            + '> /solve/set/discretization-scheme/temperature 1\n'
            + '> /report/summary no\nother valid setup output\n' + iterate(11))


def reopen(path='final.dat.h5'):
    return ('> /file/read-case-data "final.cas.h5"\n'
            'Reading from HOST:"C:/results/final.dat.h5" in NODE0 mode ...\n'
            f'CFD_SAVED ((0 (unsteady? . #f) (data-file . initial.dat.h5)) (20 (unsteady? . #f) (data-file . {path})))\n'
            + reports() + '> /exit yes\n')


def test_native_solve_and_reopen_report_signed_values():
    residuals, monitors = parse_solve(solve(), expected=20, warmup=10)
    assert len(residuals) == 20
    assert [row['iteration'] for row in monitors] == [10, 20]
    assert monitors[-1] == parse_reopen(reopen(), expected=20)
    assert monitors[-1]['hot_q_wall'] == -8.9883502
    assert monitors[-1]['hot_q_shadow'] == 8.9883502
    assert monitors[-1]['cold_e_in'] == -127.68063


def test_duplicate_prior_residual_must_be_equal():
    source = solve().replace('11 1e-5', '10 1e-5 2e-6 3e-6 4e-6 5e-9 0:00:00 0\n11 1e-5')
    assert len(parse_solve(source, expected=20, warmup=10)[0]) == 20
    with pytest.raises(ValueError, match='repeated residual'):
        parse_solve(source.replace('10 1e-5 2e-6 3e-6 4e-6 5e-9 0:00:00 0\n11',
                                   '10 2e-5 2e-6 3e-6 4e-6 5e-9 0:00:00 0\n11'), expected=20, warmup=10)


@pytest.mark.parametrize('before,after', [
    ('7 1e-5 2e-6', '8 1e-5 2e-6'),
    ('7 1e-5 2e-6', '7 nan 2e-6'),
    ('> /solve/set/discretization-scheme/mom 1', '> /solve/set/discretization-scheme/mom 0'),
    ('> /solve/set/discretization-scheme/temperature 1', '> /solve/set/discretization-scheme/temperature 0'),
    ('inner_fluid_outlet 312.3009', 'inner_fluid_outlet nan'),
    ('> /report/fluxes/mass-flow yes no', '> /report/fluxes/mass-flow no'),
])
def test_invalid_solve_evidence_fails(before, after):
    with pytest.raises(ValueError):
        parse_solve(solve().replace(before, after, 1), expected=20, warmup=10)


@pytest.mark.parametrize('before,after,message', [
    (' Net -1.381e-7\n', '', 'mass flux report row for Net'),
    (' Net -0.13217\n', ' Net -0.13217\n Net NaN\n', 'heat flux report row for Net'),
    (' Net -0.13217\n', ' Net -0.13\n', 'heat flux Net disagrees'),
    (' exterior:tube_wall -0\n', ' exterior:tube_wall 1e-12\n', 'mass flux for wall'),
])
def test_native_flux_totals_are_required_for_solve_and_reopen(before, after, message):
    with pytest.raises(ValueError, match=message):
        parse_solve(solve().replace(before, after, 1), expected=20, warmup=10)
    with pytest.raises(ValueError, match=message):
        parse_reopen(reopen().replace(before, after, 1), expected=20)


def test_schemes_must_follow_warmup():
    source = solve().replace('> /solve/set/discretization-scheme/mom 1\n', '')
    source = '> /solve/set/discretization-scheme/mom 1\n' + source
    with pytest.raises(ValueError, match='warmup transition'):
        parse_solve(source, expected=20, warmup=10)


@pytest.mark.parametrize('path', ['final.dat.h5', '../results/final.dat.h5', '"C:/a path/final.dat.h5"'])
def test_reopen_saved_path_variants(path):
    assert parse_reopen(reopen(path), expected=20)['iteration'] == 20


@pytest.mark.parametrize('before,after', [
    ('(20 (unsteady? . #f)', '(19 (unsteady? . #f)'),
    ('(data-file . final.dat.h5)', '(data-file . other.dat.h5)'),
    ('> /exit yes', '> /solve/iterate 10\n> /exit yes'),
    ('Reading from HOST:', 'Failure from HOST:'),
])
def test_invalid_reopen_evidence_fails(before, after):
    with pytest.raises(ValueError):
        parse_reopen(reopen().replace(before, after, 1), expected=20)


def test_duplicate_or_missing_surface_report_fails():
    source = solve().replace('inner_fluid_outlet 312.3009\n', '', 1)
    with pytest.raises(ValueError):
        parse_solve(source, expected=20, warmup=10)
    source = solve().replace('inner_fluid_outlet 312.3009\n', 'inner_fluid_outlet 312.3009\ninner_fluid_outlet 312.3009\n', 1)
    with pytest.raises(ValueError):
        parse_solve(source, expected=20, warmup=10)


@pytest.mark.parametrize('before,after', [
    ('Mass Flow Rate [kg/s]', 'Mass Flow Rate [g/s]'),
    ('Total Heat Transfer Rate [W]', 'Total Heat Transfer Rate [kW]'),
    ('Static Temperature [K]', 'Static Temperature [C]'),
    ('Static Temperature [K]', 'Total Temperature [K]'),
    ('Static Pressure [Pa]', 'Static Pressure [kPa]'),
    ('Static Pressure [Pa]', 'Total Pressure [Pa]'),
    ('Mass Flow Rate [kg/s]', 'Total Mass Flow Rate [kg/s]'),
    ('Total Heat Transfer Rate [W]', 'Heat Transfer Rate [W]'),
])
def test_wrong_quantity_or_unit_is_rejected(before, after):
    assert before in solve()
    with pytest.raises(ValueError):
        parse_solve(solve().replace(before, after, 1), expected=20, warmup=10)
    with pytest.raises(ValueError):
        parse_reopen(reopen().replace(before, after, 1), expected=20)
