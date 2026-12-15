"""The pem options of softsandrp: min_porosity and co2_modulus.

Defaults give the behaviour from before the options.
"""
import numpy as np
import pytest
from CoolProp.CoolProp import PropsSI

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


@pytest.mark.parametrize('key,value', [('co2_modulus', 'peng_robinson')])
def test_unknown_option_raises(key, value):
    with pytest.raises(ValueError):
        make_pem(**{key: value})


def test_batzle_wang_co2_modulus_unchanged():
    # Batzle-Wang gives ~1200 MPa at 30 MPa and 37 C (Span-Wagner 378 MPa)
    k = make_pem()._phaseprops_Smeaheia('GAS', 30.0, 900.0)
    assert k == pytest.approx(1200.0, rel=5e-3)


def test_span_wagner_outside_table_raises():
    with pytest.raises(ValueError):
        co2_modulus_span_wagner(5.0, 37)


def test_defaults_are_the_original_options():
    pem = make_pem()
    assert pem.co2_modulus == 'batzle_wang'


@pytest.mark.parametrize('p,t,k_ref', [(25.0, 37.0, 311.0), (30.0, 37.0, 378.0), (30.0, 10.0, 600.0)])
def test_span_wagner_reference_values(p, t, k_ref):
    pem = make_pem(co2_modulus='span_wagner')
    k = pem._phaseprops_Smeaheia('GAS', p, 900.0, t=t)
    assert k == pytest.approx(k_ref, rel=5e-3)


def test_span_wagner_table_matches_coolprop():
    rng = np.random.default_rng(3)
    for p, t in zip(rng.uniform(15.0, 60.0, 10), rng.uniform(5.0, 75.0, 10)):
        assert co2_modulus_span_wagner(p, t) == pytest.approx(k_coolprop(p, t), rel=1e-4)


def test_span_wagner_lowers_vp_only_with_co2():
    data, pob = cells()
    bw = run(make_pem(), pob, data)
    sw = run(make_pem(co2_modulus='span_wagner'), pob, data)
    co2 = np.asarray(data['saturations'][1]) > 0
    # brine only: Brie gives (K_b - K_g) * 1 + K_g, equal up to rounding
    np.testing.assert_allclose(sw[:, ~co2], bw[:, ~co2], rtol=1e-14)
    assert np.all(sw[0, co2] < bw[0, co2])
    np.testing.assert_array_equal(sw[1:], bw[1:])   # vs and rho do not depend on the CO2 modulus
