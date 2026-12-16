"""The pem options of softsandrp: min_porosity, co2_modulus, temperature, brine_density and salinity.

Defaults give the behaviour from before the options, except brine_density (default
'phase', a correction; 'mixture' gives the old behaviour).
"""
import numpy as np
import pytest
from CoolProp.CoolProp import PropsSI

from subsurface.rockphysics import softsandrp
from subsurface.rockphysics.softsandrp import co2_modulus_span_wagner, elasticproperties


def k_coolprop(p, t):
    rho = PropsSI('D', 'T', t + 273.15, 'P', p * 1e6, 'CO2')
    c = PropsSI('A', 'T', t + 273.15, 'P', p * 1e6, 'CO2')
    return rho * c ** 2 * 1e-6


def make_pem(**options):
    return elasticproperties(dict(options))


def cells(n=200, seed=1):
    """Random cells: brine + CO2, flow-simulator densities, p_ob > p."""
    rng = np.random.default_rng(seed)
    sg = np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.01, 0.9, n))
    press = rng.uniform(20.0, 36.0, n)
    data = dict(phases=['WAT', 'GAS'], saturations=[1.0 - sg, sg], pressure=press,
                porosity=rng.uniform(0.05, 0.4, n),
                dens=[rng.uniform(1000.0, 1030.0, n), rng.uniform(700.0, 950.0, n)],
                press_init=press)
    poverburden = press + rng.uniform(15.0, 30.0, n)
    return data, poverburden


def run(pem, poverburden, data, **kw):
    pem.overburden = poverburden
    pem.calc_props(data['phases'], data['saturations'], data['pressure'], data['porosity'],
                   dens=data['dens'], press_init=data['press_init'], **kw)
    return np.stack([pem.getBulkVel(), pem.getShearVel(), pem.getDens()])


def test_min_porosity_default_is_no_limit():
    # default None: no limit, every porosity is used as it is (also near zero and as a list)
    pem = make_pem()
    assert pem.min_porosity is None
    data, pob = cells()
    data['porosity'][:20] = np.linspace(1e-6, 0.04, 20)   # near-zero porosity
    # (porosity exactly 0 gives 0/0 in Gassmann without a limit; not tested)
    out = run(pem, pob, data)
    np.testing.assert_array_equal(pem.porosity, data['porosity'])
    as_list = run(make_pem(), pob, dict(data, porosity=list(data['porosity'])))
    np.testing.assert_array_equal(as_list, out)


def test_min_porosity_limits_only_the_low_cells():
    data, pob = cells()
    data['porosity'][:20] = np.linspace(1e-6, 0.04, 20)
    free = run(make_pem(), pob, data)
    pem = make_pem(min_porosity=0.05)
    floor = run(pem, pob, data)
    low = data['porosity'] < 0.05
    np.testing.assert_array_equal(pem.porosity, np.maximum(data['porosity'], 0.05))
    np.testing.assert_array_equal(floor[:, ~low], free[:, ~low])
    assert np.all(floor[0, low] < free[0, low])   # more pore space: softer, slower rock
    # the same as applying the limit to the porosity yourself
    data_floor = dict(data, porosity=np.maximum(data['porosity'], 0.05))
    np.testing.assert_array_equal(run(make_pem(), pob, data_floor), floor)
    # values outside (0, 1) are refused
    for value in (-0.01, 0.0, 1.0):
        with pytest.raises(ValueError, match='min_porosity'):
            make_pem(min_porosity=value)


@pytest.mark.parametrize('key,value', [('co2_modulus', 'peng_robinson'), ('temperature', 'opm')])
def test_unknown_option_raises(key, value):
    with pytest.raises(ValueError):
        make_pem(**{key: value})


def test_batzle_wang_co2_modulus_unchanged():
    # Batzle-Wang gives ~1200 MPa at 30 MPa and 37 C (Span-Wagner 378 MPa)
    k = make_pem()._phaseprops_Smeaheia('GAS', 30.0, 900.0)
    assert k == pytest.approx(1200.0, rel=5e-3)


def test_span_wagner_outside_table_raises():
    with pytest.raises(ValueError):
        co2_modulus_span_wagner(5.0, 37, 'fixed')


def test_defaults_are_the_original_options():
    pem = make_pem()
    assert pem.co2_modulus == 'batzle_wang' and pem.temperature == 'fixed'


@pytest.mark.parametrize('p,t,k_ref', [(25.0, 37.0, 311.0), (30.0, 37.0, 378.0), (30.0, 10.0, 600.0)])
def test_span_wagner_reference_values(p, t, k_ref):
    temperature = 'fixed' if t == 37.0 else 'cell'
    pem = make_pem(co2_modulus='span_wagner', temperature=temperature)
    k = pem._phaseprops_Smeaheia('GAS', p, 900.0, t=t)
    assert k == pytest.approx(k_ref, rel=5e-3)


def test_span_wagner_table_matches_coolprop():
    rng = np.random.default_rng(3)
    for p, t in zip(rng.uniform(15.0, 60.0, 25), rng.uniform(5.0, 75.0, 25)):
        assert co2_modulus_span_wagner(p, t, 'cell') == pytest.approx(k_coolprop(p, t), rel=2e-3)
    for p in rng.uniform(15.0, 60.0, 25):
        assert co2_modulus_span_wagner(p, 37, 'fixed') == pytest.approx(k_coolprop(p, 37.0), rel=1e-4)


def test_span_wagner_below_0_c_matches_coolprop():
    # Joule-Thomson cooling near an injector can take cells below 0 C (liquid CO2).
    for p, t in [(30.0, -2.0), (12.0, -25.0), (50.0, -10.0)]:
        assert co2_modulus_span_wagner(p, t, 'cell') == pytest.approx(k_coolprop(p, t), rel=2e-3)


def test_span_wagner_outside_temperature_table_clipped(monkeypatch):
    monkeypatch.setattr(softsandrp, '_CO2_T_CLIPPED', False)
    with pytest.warns(UserWarning, match='clipped'):
        k_hot = co2_modulus_span_wagner(30.0, 90.0, 'cell')
    assert k_hot == pytest.approx(co2_modulus_span_wagner(30.0, 80.0, 'cell'))
    assert co2_modulus_span_wagner(30.0, -40.0, 'cell') == pytest.approx(
        co2_modulus_span_wagner(30.0, -30.0, 'cell'))


def test_span_wagner_lowers_vp_only_with_co2():
    data, pob = cells()
    bw = run(make_pem(), pob, data)
    sw = run(make_pem(co2_modulus='span_wagner'), pob, data)
    co2 = np.asarray(data['saturations'][1]) > 0
    # brine only: Brie gives (K_b - K_g) * 1 + K_g, equal up to rounding
    np.testing.assert_allclose(sw[:, ~co2], bw[:, ~co2], rtol=1e-14)
    assert np.all(sw[0, co2] < bw[0, co2])
    np.testing.assert_array_equal(sw[1:], bw[1:])   # vs and rho do not depend on the CO2 modulus


@pytest.mark.parametrize('co2_modulus', ['batzle_wang', 'span_wagner'])
def test_cell_temperature_37_equals_fixed(co2_modulus):
    data, pob = cells()
    fixed = run(make_pem(co2_modulus=co2_modulus), pob, data)
    cell = run(make_pem(co2_modulus=co2_modulus, temperature='cell'), pob, data,
               temperature=np.full(data['pressure'].size, 37.0))
    np.testing.assert_allclose(cell, fixed, rtol=1e-12)


def test_cell_temperature_changes_the_result():
    data, pob = cells()
    n = data['pressure'].size
    fixed = run(make_pem(co2_modulus='span_wagner'), pob, data)
    warm = run(make_pem(co2_modulus='span_wagner', temperature='cell'), pob, data,
               temperature=np.full(n, 60.0))
    # the temperature reaches the fluid moduli of both phases: vp changes in every cell (brine
    # included, so a cell may get faster or slower); vs and rho do not depend on the moduli
    assert np.all(warm[0] != fixed[0])
    np.testing.assert_array_equal(warm[1:], fixed[1:])
    # warmer CO2 is softer (Span-Wagner), warmer brine is stiffer below ~70 C (Batzle-Wang)
    pem = make_pem(co2_modulus='span_wagner', temperature='cell')
    assert pem._phaseprops_Smeaheia('GAS', 30.0, 900.0, t=60.0) < pem._phaseprops_Smeaheia('GAS', 30.0, 900.0, t=37.0)
    assert pem._phaseprops_Smeaheia('WAT', 30.0, 1020.0, t=60.0) > pem._phaseprops_Smeaheia('WAT', 30.0, 1020.0, t=37.0)
    # in the cells with much CO2 the softer CO2 dominates: lower vp
    much_co2 = np.asarray(data['saturations'][1]) > 0.3
    assert np.all(warm[0, much_co2] < fixed[0, much_co2])


def test_temperature_argument_checked():
    data, pob = cells(n=10)
    with pytest.raises(ValueError, match="needs the cell temperatures"):
        run(make_pem(temperature='cell'), pob, data)
    with pytest.raises(ValueError, match="'fixed'"):
        run(make_pem(), pob, data, temperature=np.full(10, 37.0))
    with pytest.raises(ValueError, match='cell temperatures for'):
        run(make_pem(temperature='cell'), pob, data, temperature=np.full(9, 37.0))


def test_brine_density_default_is_phase():
    assert make_pem().brine_density == 'phase'


@pytest.mark.parametrize('co2_modulus', ['batzle_wang', 'span_wagner'])
def test_brine_density_phase_vs_mixture(co2_modulus):
    data, pob = cells()
    phase = run(make_pem(co2_modulus=co2_modulus), pob, data)
    mixture = run(make_pem(co2_modulus=co2_modulus, brine_density='mixture'), pob, data)
    co2 = np.asarray(data['saturations'][1]) > 0
    # brine only: the same density; 'mixture' only adds the (negligible) old salinity term
    np.testing.assert_allclose(phase[0, ~co2], mixture[0, ~co2], rtol=3e-5)
    # with CO2 the brine is denser than the mixture: stiffer brine, faster rock
    assert np.all(phase[0, co2] > mixture[0, co2])
    np.testing.assert_array_equal(phase[1:], mixture[1:])   # vs and rho do not use the moduli


def test_brine_modulus_uses_the_brine_density():
    pem = make_pem()
    k_b = pem._phaseprops_Smeaheia('WAT', 30.0, 1020.0)
    k_g = pem._phaseprops_Smeaheia('GAS', 30.0, 900.0)
    s_w = 0.7
    expected = (k_b - k_g) * s_w ** 5 + k_g
    k = pem._fluidprops_Brie(['WAT', 'GAS'], [s_w, 1 - s_w], 30.0, np.array([1020.0, 900.0]))
    assert k == pytest.approx(expected, rel=1e-14)
    # K_b = rho_b v_b^2: proportional to the brine density
    assert pem._phaseprops_Smeaheia('WAT', 30.0, 1010.0) / k_b == pytest.approx(1010.0 / 1020.0, rel=1e-14)


def test_unknown_brine_density_raises():
    with pytest.raises(ValueError, match='brine_density'):
        make_pem(brine_density='wood')


def test_salinity_default_and_range():
    assert make_pem().salinity == 0.035
    for value in (-0.01, 0.3):
        with pytest.raises(ValueError, match='salinity'):
            make_pem(salinity=value)


def test_salinity_sets_the_brine_velocity():
    # 30 MPa, 37 C: v_b 1608 m/s at 35 g/kg, 1573 m/s (pure water) at 0
    for salinity, v_ref in ((0.035, 1608.0), (0.0, 1572.8)):
        k = make_pem(salinity=salinity)._phaseprops_Smeaheia('WAT', 30.0, 1000.0)
        assert np.sqrt(k * 1e6 / 1000.0) == pytest.approx(v_ref, abs=0.1)


def test_salinity_changes_only_vp():
    data, pob = cells()
    salt = run(make_pem(), pob, data)
    fresh = run(make_pem(salinity=0.0), pob, data)
    assert np.all(fresh[0] < salt[0])
    np.testing.assert_array_equal(fresh[1:], salt[1:])
