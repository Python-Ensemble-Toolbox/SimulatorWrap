"""The pem options of softsandrp: min_porosity.

Defaults give the behaviour from before the options.
"""
import numpy as np
import pytest

from subsurface.rockphysics.softsandrp import elasticproperties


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
