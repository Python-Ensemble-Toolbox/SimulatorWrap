"""Descriptive description."""

__author__ = {'TM', 'TB', 'ML'}

# standardrp.py
import numpy as np
import sys
import warnings
import multiprocessing as mp
from CoolProp.CoolProp import PropsSI # http://coolprop.org/#high-level-interface-example
import CoolProp.CoolProp as CP
# Density of carbon dioxide at 100 bar and 25C # Smeaheia 37 degrees C
#rho_co2 = PropsSI('D', 'T', 298.15, 'P', 100e5, 'CO2')
from numpy.random import poisson

# internal load
from misc.system_tools.environ_var import OpenBlasSingleThread  # Single threaded OpenBLAS runs

CO2_MODULUS_OPTIONS = ('batzle_wang', 'span_wagner')
TEMPERATURE_OPTIONS = ('fixed', 'cell')
T_FIXED = 37  # deg C, the fixed PEM temperature (default t of the fluid functions)
BRINE_DENSITY_OPTIONS = ('phase', 'mixture')
BRINE_DENSITY = 'phase'  # default brine_density
SALINITY = 0.035  # default salinity (mass fraction)

# Span-Wagner CO2 modulus, tabulated once per process, since a CoolProp call per cell is slow.
# p from 8 MPa (above the critical 7.38 MPa: one phase at every T) to 80 MPa, step 0.05 MPa;
# T -30 - 80 C, step 0.5 C. Below 0 C since the expansion of CO2 near an injector cools it below the
# injection temperature (Joule-Thomson); CO2 is then liquid. The 2-D table (p, T), which takes
# longer to build, is only made with temperature 'cell'; with 'fixed' a 1-D table in p at T_FIXED.
CO2_P_TAB = np.linspace(8.0, 80.0, 1441)
CO2_T_TAB = np.linspace(-30.0, 80.0, 221)
_CO2_K_TAB = {}
_CO2_T_CLIPPED = False  # set when a temperature outside CO2_T_TAB has been clipped (warn once)


def co2_modulus_table(t=None):
    """K = rho c^2 (MPa) of CO2 (Span & Wagner 1996, CoolProp HEOS) on CO2_P_TAB at temperature t
    (deg C), or on CO2_P_TAB x CO2_T_TAB if t is None."""
    key = 'pT' if t is None else float(t)
    if key not in _CO2_K_TAB:
        if t is None:
            pp, tt = np.meshgrid(CO2_P_TAB, CO2_T_TAB, indexing='ij')
        else:
            pp, tt = CO2_P_TAB, np.full(CO2_P_TAB.shape, float(t))
        rho = PropsSI('D', 'T', tt.ravel() + 273.15, 'P', pp.ravel() * 1e6, 'CO2')
        c = PropsSI('A', 'T', tt.ravel() + 273.15, 'P', pp.ravel() * 1e6, 'CO2')
        _CO2_K_TAB[key] = (rho * c ** 2 * 1e-6).reshape(pp.shape)
    return _CO2_K_TAB[key]


def co2_modulus_span_wagner(press, t, temperature='fixed'):
    """CO2 bulk modulus (MPa) at pressure press (MPa) and temperature t (deg C), interpolated in
    the Span-Wagner table: linear in p at the fixed temperature ('fixed'), bilinear in p and T
    ('cell'). With 'cell', T outside CO2_T_TAB is clipped to the table, with a warning (once per
    process)."""
    p, t = float(press), float(t)
    if not CO2_P_TAB[0] <= p <= CO2_P_TAB[-1]:
        raise ValueError(f'CO2 table covers {CO2_P_TAB[0]}-{CO2_P_TAB[-1]} MPa; got p = {p} MPa')
    if temperature == 'fixed':
        return float(np.interp(p, CO2_P_TAB, co2_modulus_table(t)))
    if not CO2_T_TAB[0] <= t <= CO2_T_TAB[-1]:
        global _CO2_T_CLIPPED
        if not _CO2_T_CLIPPED:
            warnings.warn(f'CO2 table covers {CO2_T_TAB[0]} - {CO2_T_TAB[-1]} C; got T = {t} C, '
                          f'clipped to the table (warned once per process)', stacklevel=2)
            _CO2_T_CLIPPED = True
        t = min(max(t, CO2_T_TAB[0]), CO2_T_TAB[-1])
    K = co2_modulus_table()
    i = min(int((p - CO2_P_TAB[0]) / (CO2_P_TAB[1] - CO2_P_TAB[0])), CO2_P_TAB.size - 2)
    j = min(int((t - CO2_T_TAB[0]) / (CO2_T_TAB[1] - CO2_T_TAB[0])), CO2_T_TAB.size - 2)
    a = (p - CO2_P_TAB[i]) / (CO2_P_TAB[i + 1] - CO2_P_TAB[i])
    b = (t - CO2_T_TAB[j]) / (CO2_T_TAB[j + 1] - CO2_T_TAB[j])
    return float((1 - a) * (1 - b) * K[i, j] + a * (1 - b) * K[i + 1, j]
                 + (1 - a) * b * K[i, j + 1] + a * b * K[i + 1, j + 1])


class elasticproperties:
    """
    Calculate elastic properties from standard
    rock-physics models, specifically following Batzle
    and Wang, Geophysics, 1992, for fluid properties, and
    Report 1 in Abul Fahimuddin's thesis at University of
    Bergen (2010) for other properties. The CO2 bulk
    modulus can instead follow Span and Wagner, J. Phys.
    Chem. Ref. Data, 1996 (option co2_modulus below).

    Options (keys in the pem block of the toml)
    -------------------------------------------
    min_porosity : float, optional
        Lower limit of the porosity. Default: no limit, as before. Cells below get min_porosity
        in the dry-rock moduli, density and Gassmann. Without a limit, porosity exactly 0 gives
        0/0 in Gassmann (NaN), and a near-zero porosity gives the pure mineral.
    co2_modulus : {'batzle_wang', 'span_wagner'}, optional
        CO2 bulk modulus. 'span_wagner' is recommended: K = rho c^2 (adiabatic) from the Span &
        Wagner (1996) equation of state for CO2, via CoolProp (HEOS); the tables cover 8-80 MPa
        (and -30 - 80 C with temperature 'cell'; a cell temperature outside is clipped to the
        table, with a warning). 'batzle_wang' (default, as before): Batzle & Wang's
        (1992) correlation for hydrocarbon gas, with the gravity of CO2; it gives 2.3-3.2 times
        too high a modulus for CO2 at 25-35 MPa and 37 C.
    temperature : {'fixed', 'cell'}, optional
        Temperature of the fluid properties. 'fixed' (default, as before): T_FIXED = 37 C in all
        cells, the reservoir temperature of Smeaheia, for which this PEM was made. 'cell': the
        temperature of each cell (TEMP from the flow simulator, passed to calc_props by
        flow_rock.calc_pem), for CO2 and brine.
    brine_density : {'phase', 'mixture'}, optional
        Density in the brine modulus K_b = rho_b v_b^2. 'phase' (default): the brine density of
        the flow simulator (dens in calc_props) as it is. 'mixture': the old behaviour, to
        reproduce older results: the density of the fluid mixture (brine + gas), plus Batzle &
        Wang's salinity term for rho_b, which was added in g/cm3 to a density in kg/m3
        (negligible). In CO2 cells the brine modulus is then 0.2-6 % too low (S_g 0.02-0.5) and
        vp up to ~0.5 % too low (Brie weights the brine with S_w^5).
    salinity : float, optional
        Salt mass fraction of the brine in Batzle & Wang's brine velocity. Default 0.035
        (35 g/kg), as before. Should match the flow model, e.g. 0 for a deck without SALINITY.
        With brine_density 'phase' it only sets v_b.

    Example
    -------
    >>> porosity = 0.2
    ... pressure = 5
    ... phases = ["Oil","Water"]
    ... saturations = [0.3, 0.5]
    ...
    ... satrock = Elasticproperties()
    ... satrock.calc_props(phases, saturations, pressure, porosity)
    """

    def __init__(self, input_dict):
        self.dens = None
        self.bulkmod = None
        self.shearmod = None
        self.bulkvel = None
        self.shearvel = None
        self.bulkimp = None
        self.shearimp = None
        # The overburden for each grid cell must be
        # specified as values on an .npz-file whose
        # name is given in input_dict.
        self.input_dict = input_dict
        self._extInfoInputDict()

    def _extInfoInputDict(self):
        # The key word for the file name in the
        # dictionary must read "overburden"
        if 'overburden' in self.input_dict:
            obfile = self.input_dict['overburden']
            npzfile = np.load(obfile)
            # The values of overburden must have been
            # stored on file using:
            # np.savez(<file name>,
            # obvalues=<overburden values>)
            self.overburden = npzfile['obvalues']
            npzfile.close()
        #else:
        #    # Norne litho pressure equation in Bar
        #    P_litho = -49.6 + 0.2027 * Z + 6.127e-6 * Z ** 2  # Using e-6 for scientific notation
        #    # Convert reservoir pore pressure from Bar to MPa
        #    P_litho *= 0.1
        #    self.overburden = P_litho

        if 'baseline' in self.input_dict:
            self.baseline = self.input_dict['baseline']  # 4D baseline
        if 'parallel' in self.input_dict:
            self.parallel = self.input_dict['parallel']

        # Options (see the class docstring)
        self.co2_modulus = str(self.input_dict.get('co2_modulus', 'batzle_wang')).lower()
        if self.co2_modulus not in CO2_MODULUS_OPTIONS:
            raise ValueError(f"pem co2_modulus = '{self.co2_modulus}'; choose from {CO2_MODULUS_OPTIONS}")
        self.temperature = str(self.input_dict.get('temperature', 'fixed')).lower()
        if self.temperature not in TEMPERATURE_OPTIONS:
            raise ValueError(f"pem temperature = '{self.temperature}'; choose from {TEMPERATURE_OPTIONS}")
        self.brine_density = str(self.input_dict.get('brine_density', BRINE_DENSITY)).lower()
        if self.brine_density not in BRINE_DENSITY_OPTIONS:
            raise ValueError(f"pem brine_density = '{self.brine_density}'; choose from {BRINE_DENSITY_OPTIONS}")
        self.salinity = float(self.input_dict.get('salinity', SALINITY))
        if not 0.0 <= self.salinity < 0.3:
            raise ValueError(f"pem salinity = {self.salinity} (mass fraction); must be in [0, 0.3)")
        value = self.input_dict.get('min_porosity')
        self.min_porosity = None if value is None else float(value)
        if self.min_porosity is not None and not 0.0 < self.min_porosity < 1.0:
            raise ValueError(f"pem min_porosity = {self.min_porosity}; must be in (0, 1)")

    def _filter(self):
        bulkmod = self.bulkimp
        self.bulkimp = bulkmod.flatten()

    def setup_fwd_run(self, state):
        """
        Setup the input parameters to be used in the PEM simulator. Parameters can be an ensemble or a single array.
        State is set as an attribute of the simulator, and the correct value is determined in self.pem.calc_props()

        Parameters
        ----------
        state : dict
            Dictionary of input parameters or states.

        Changelog
        ---------
        - KF 11/12-2018
        """
        # self.inv_state = {}
        # list_pem_param =[el for el in [foo for foo in self.pem['garn'].keys()] + [foo for foo in self.filter.keys()] +
        #                 [foo for foo in self.__dict__.keys()]]

        # list_tot_param = state.keys()
        # for param in list_tot_param:
        #    if param in list_pem_param or (param.split('_')[-1] in ['garn', 'rest']):
        #        self.inv_state[param] = state[param]

        pass

    def calc_props(self, phases, saturations, pressure,
                   porosity, dens = None, wait_for_proc=None, ntg=None, Rs=None, press_init=None, ensembleMember=None,
                   temperature=None):
        # temperature: cell temperatures (deg C, active cells), required with the option
        # temperature = 'cell' and not allowed with 'fixed' (37 C)
        ###

        #
        if not isinstance(phases, list):
            phases = [phases]
        if not isinstance(saturations, list):
            saturations = [saturations]
        if not isinstance(pressure, list) and \
                type(pressure).__module__ != 'numpy':
            pressure = [pressure]
        if not isinstance(porosity, list) and \
                type(porosity).__module__ != 'numpy':
            porosity = [porosity]
        #
        # Load "overburden" pressures into local variable to
        # comply with remaining code parts
        poverburden = self.overburden

        # Lower limit of the porosity (pem option min_porosity; default: no limit)
        if getattr(self, 'min_porosity', None) is not None:
            porosity = np.maximum(porosity, self.min_porosity)

        # debug
        self.pressure = pressure
        self.peff = poverburden - pressure
        self.porosity = porosity

        if press_init is None:
            p_init = self.p_init
        else:
            p_init = press_init

        # Average number of contacts that each grain has with surrounding grains
        coordnumber = self._coordination_number()

        # porosity value separating the porous media's mechanical and acoustic behaviour
        phicritical = self._critical_porosity()


        # Check that no. of phases is equal to no. of
        # entries in saturations list
        #
        assert (len(saturations) == len(phases))
        #
        # Make saturation a Numpy array (so that we
        # can easily access the values for each
        # phase at one grid cell)
        #
        # Transpose makes it a no. grid cells x phases
        # array
        saturations = np.array(saturations).T
        #
        # Check if we actually inputted saturation values
        # for a single grid cell. If yes, we redefine
        # saturations to get it on the correct form (no.
        # grid cells x phases array).
        #
        if saturations.ndim == 1:
            saturations = \
                np.array([[x] for x in saturations]).T
        #
        # Loop over all grid cells and calculate the
        # various saturated properties
        #
        self.phases = phases

        self.dens = np.zeros(len(saturations[:, 0]))
        self.bulkmod = np.zeros(len(saturations[:, 0]))
        self.shearmod = np.zeros(len(saturations[:, 0]))
        self.bulkvel = np.zeros(len(saturations[:, 0]))
        self.shearvel = np.zeros(len(saturations[:, 0]))
        self.bulkimp = np.zeros(len(saturations[:, 0]))
        self.shearimp = np.zeros(len(saturations[:, 0]))

        if ntg is None:
            ntg = [None for _ in range(len(saturations[:, 0]))]
        if Rs is None:
            Rs = [None for _ in range(len(saturations[:, 0]))]
        if p_init is None:
            p_init = [None for _ in range(len(saturations[:, 0]))]


        n_cells = saturations.shape[0]
        if dens is not None:
            assert (len(dens) == len(phases))
            # Transpose makes it a no. grid cells x phases array
            dens = np.array(dens).T

        #
        denss, bulks, shears = self._solidprops_Johansen()

        # Fluid temperature per cell: only passed on with temperature = 'cell', so that the
        # default ('fixed') calls the fluid functions exactly as before (t = T_FIXED)
        if getattr(self, 'temperature', 'fixed') == 'cell':
            if temperature is None:
                raise ValueError("pem temperature = 'cell' needs the cell temperatures (TEMP) in calc_props")
            cell_t = np.asarray(temperature, dtype=float).ravel()
            if cell_t.size != n_cells:
                raise ValueError(f'{cell_t.size} cell temperatures for {n_cells} cells')
            t_kw = [{'t': float(tc)} for tc in cell_t]
        else:
            if temperature is not None:
                raise ValueError("cell temperatures given, but pem temperature = 'fixed' (37 C); "
                                 "set ['temperature', 'cell'] in the pem block")
            t_kw = [{}] * n_cells

        # Per-cell results of the loop; the saturated properties are computed for all cells at
        # once after the loop (same expressions, element by element)
        densf_arr = np.empty(n_cells, dtype=float)
        bulkf_arr = np.empty(n_cells, dtype=float)
        peff_arr = np.empty(n_cells, dtype=float)
        bulkd_arr = np.empty(n_cells, dtype=float)
        sheard_arr = np.empty(n_cells, dtype=float)

        for i in range(n_cells):
            #
            # Calculate fluid properties
            #
            if dens is None:
                densf_SI = self._fluid_densSIprop(self.phases,
                                          saturations[i, :], pressure[i], **t_kw[i])
                bulkf_Brie = self._fluidprops_Brie(self.phases, saturations[i, :], pressure[i], densf_SI,
                                                   **t_kw[i])
                densf, bulkf = \
                    self._fluidprops_Wood(self.phases,
                                          saturations[i, :], pressure[i], Rs[i])
            else:
                densf = self._fluid_dens(saturations[i, :], dens[i, :])
                # each phase its own density (default), or the mixture density for all ('mixture')
                fdens = densf if getattr(self, 'brine_density', BRINE_DENSITY) == 'mixture' else dens[i, :]
                bulkf = self._fluidprops_Brie(self.phases, saturations[i, :], pressure[i], fdens, **t_kw[i])
            densf_arr[i] = densf
            bulkf_arr[i] = bulkf
            #
            # Calculate dry rock moduli
            #
            peff_arr[i] = self._effective_pressure(poverburden[i], pressure[i])
            bulkd_arr[i], sheard_arr[i] = \
                self._dryrockmoduli_Smeaheia(coordnumber, phicritical, porosity[i], peff_arr[i], bulks, shears)

        # -------------------------------
        # Calculate saturated properties
        # -------------------------------
        porosity = np.asarray(porosity, dtype=float)
        #
        # Density (kg/m3)
        #
        self.dens[:] = porosity * densf_arr + (1 - porosity) * denss
        #
        # Moduli (MPa)
        #
        self.bulkmod[:] = bulkd_arr + (1 - bulkd_arr / bulks) ** 2 / (
            porosity / bulkf_arr + (1 - porosity) / bulks - bulkd_arr / (bulks ** 2)
        )
        self.shearmod[:] = sheard_arr
        #
        # Velocities (km/s -> m/s)
        #
        self.bulkvel[:] = 1000 * np.sqrt((np.abs(self.bulkmod) + 4 * self.shearmod / 3) / self.dens)
        self.shearvel[:] = 1000 * np.sqrt(self.shearmod / self.dens)
        #
        # Impedance (m/s)*(kg/m3)
        #
        self.bulkimp[:] = self.dens * self.bulkvel
        self.shearimp[:] = self.dens * self.shearvel



    def getMatchProp(self, petElProp):
        if petElProp.lower() == 'density':
            self.match_prop = self.getDens()
        elif petElProp.lower() == 'bulk_modulus':
            self.match_prop = self.getBulkMod()
        elif petElProp.lower() == 'shear_modulus':
            self.match_prop = self.getShearMod()
        elif petElProp.lower() == 'bulk_velocity':
            self.match_prop = self.getBulkVel()
        elif petElProp.lower() == 'shear_velocity':
            self.match_prop = self.getShearVel()
        elif petElProp.lower() == "bulk_impedance":
            self.match_prop = self.getBulkImp()
        elif petElProp.lower() == 'shear_impedance':
            self.match_prop = self.getShearImp()
        else:
            print("\nError in getMatchProp method")
            print("No model output type selected for "
                  "data match.")
            print("Legal model output types are "
                  "(case insensitive):")
            print("Density, bulk modulus, shear "
                  "modulus, bulk velocity,")
            print("shear velocity, bulk impedance, "
                  "shear impedance")
            sys.exit(1)
        return self.match_prop

    def getDens(self):
        return self.dens

    def getBulkMod(self):
        return self.bulkmod

    def getShearMod(self):
        return self.shearmod

    def getBulkVel(self):
        return self.bulkvel

    def getShearVel(self):
        return self.shearvel

    def getBulkImp(self):
        return self.bulkimp

    def getShearImp(self):
        return self.shearimp

    def getOverburdenP(self):
        return self.overburden

    def getPressure(self):
        return self.pressure

    def getPeff(self):
        return self.peff

    def getPorosity(self):
        return self.porosity
    #
    # ===================================================
    # Fluid properties start
    # ===================================================
    #
    def _fluid_densSIprop(self, phases, fsats, press, t= 37, CO2 = None):

        conv2Pa = 1e6  # MPa to Pa
        ta = t + 273.15 # absolute temp in K
         # fluid densities
        fdens = 0.0

        for i in range(len(phases)):
            #
            # Calculate mixture properties by summing
            # over individual phase properties
            #

            var = phases[i]
            if var == 'GAS' and CO2 is None:
                pdens = PropsSI('D', 'T', ta, 'P', press * conv2Pa, 'Methane')
            elif var == 'GAS' and CO2 is True:
                pdens = PropsSI('D', 'T', ta, 'P', press * conv2Pa, 'CO2')
            elif var == 'OIL':
                CP.get_global_param_string('predefined_mixtures').split(',')[0:6]
                #pdens = CP.PropsSI('D', 'T', ta, 'P', press * conv2Pa, 'Ekofisk.mix')
                pdens = CP.PropsSI('D', 'T', ta, 'P', press * conv2Pa, 'butane')
            elif var == 'WAT':
                pdens = PropsSI('D', 'T|liquid', ta, 'P', press * conv2Pa, 'Water')

            fdens = fdens + fsats[i] * abs(pdens)

        return fdens

    def _fluidprops_Wood(self, fphases, fsats, fpress, Rs=None):
        #
        # Calculate fluid density and bulk modulus
        #
        #
        # Input
        #       fphases - fluid phases present; Oil
        #                 and/or Water and/or Gas
        #       fsats   - fluid saturation values for
        #                 fluid phases in "fphases"
        #       fpress  - fluid pressure value (MPa)
        #       Rs      - Gas oil ratio. Default value None

        #
        # Output
        #       fdens - density of fluid mixture for
        #               pressure value "fpress" inherited
        #               from phaseprops)
        #       fbulk - bulk modulus of fluid mixture for
        #               pressure value "fpress" (unit
        #               inherited from phaseprops)
        #
        # -----------------------------------------------
        #
        fdens = 0.0
        fbinv = 0.0

        for i in range(len(fphases)):
            #
            # Calculate mixture properties by summing
            # over individual phase properties
            #
            pdens, pbulk = self._phaseprops(fphases[i],
                                            fpress, Rs)
            fdens = fdens + fsats[i]*abs(pdens)
            fbinv = fbinv + fsats[i]/abs(pbulk)
        fbulk = 1.0/fbinv
        #
        return fdens, fbulk
    #
    # ---------------------------------------------------
    #

    def _fluid_dens(self, fsatsp, fdensp):
        fdens = sum(fsatsp * fdensp)
        return fdens

    def _fluidprops_Brie(self, fphases, fsats, fpress, fdens, Rs=None, e = 5, t = T_FIXED):
        #
        # Calculate fluid density and bulk modulus BRIE et al. 1995
        # Assumes two phases liquid and gas
        #
        # Input
        #       fphases - fluid phases present; Oil
        #                 and/or Water and/or Gas
        #       fsats   - fluid saturation values for
        #                 fluid phases in "fphases"
        #       fdens   - fluid density for given pressure and temperature
        #       fpress  - fluid pressure value (MPa)
        #       Rs      - Gas oil ratio. Default value None
        #       e       - Brie's exponent (e= 5 Utsira sand filled with brine and CO2
        #                 Figure 7 in Carcione et al. 2006 "Physics and Seismic Modeling
        #                 for Monitoring CO 2 Storage"

        #
        # Output
        #       fbulk - bulk modulus of fluid mixture for
        #               pressure value "fpress" (unit
        #               inherited from phaseprops)
        #
        # -----------------------------------------------
        #


        # fdens: one density for all phases, or one per phase (same order as fphases)
        for i in range(len(fphases)):
            #
            fdens_i = fdens[i] if np.ndim(fdens) else fdens
            if fphases[i].lower() in ["oil", "wat"]:
                fsatsl = fsats[i]
                pbulkl = self._phaseprops_Smeaheia(fphases[i], fpress, fdens_i, Rs, t=t)
            elif fphases[i].lower() in ["gas"]:
                pbulkg = self._phaseprops_Smeaheia(fphases[i], fpress, fdens_i, Rs, t=t)


        fbulk = (pbulkl - pbulkg) * (fsatsl)**e + pbulkg

        #
        return fbulk
    #
    # ---------------------------------------------------
    #
    @staticmethod
    def pseudo_p_t(pres, t, gs):
        """Calculate the pseudoreduced temperature and pressure according to Thomas et al. 1970.

        Parameters
        ----------
        pres : float or array-like
            Pressure in MPa
        t : float or array-like
            Temperature in °C
        gs : float
            Gas gravity

        Returns
        -------
        float or array-like
            Ta: absolute temperature
            Ppr:pseudoreduced pressure
            Tpr:pseudoreduced temperature
        """

        # convert the temperature to absolute temperature
        ta = t + 273.15
        p_pr = pres / (4.892 - 0.4048 * gs)
        t_pr = ta / (94.72 + 170.75 * gs)
        return ta, p_pr, t_pr
    #
    # ---------------------------------------------------
    #
    @staticmethod
    def dz_dp(p_pr, t_pr):
        """Values for dZ/dPpr obtained from equation 10b in Batzle and Wang (1992).
        """
        # analytic
        dz_dp = (0.03 + 0.00527 * (3.5 - t_pr) ** 3) + 0.109 * (3.85 - t_pr) ** 2 * 1.2 * p_pr ** 0.2 * -(
                    0.45 + 8 * (0.56 - 1 / t_pr) ** 2) / t_pr * np.exp(
            -(0.45 + 8 * (0.56 - 1 / t_pr) ** 2) * p_pr ** 1.2 / t_pr)

        # numerical approximation
        # dzdp= 1.938783*P_pr**0.2*(1 - 0.25974025974026*T_pr)**2*(-8*(0.56 - 1/T_pr)**2 - 0.45)*
        # np.exp(P_pr**1.2*(-8*(0.56 - 1/T_pr)**2 - 0.45)/T_pr)/T_pr + 0.22595125*(1 - 0.285714285714286*T_pr)**3
        # + 0.03
        return dz_dp
    #
    #-----------------------------------------------------------
    #
    def _phaseprops_Smeaheia(self, fphase, press, fdens, Rs=None, t = T_FIXED, CO2 = True):
        #
        # Calculate properties for a single fluid phase
        #
        #
        # Input
        #       fphase - fluid phase; Oil, Water or Gas
        #       press  - fluid pressure value (MPa)
        #       fdens  - fluid density (kg/m3)
        #       t      - temperature in degrees C
        #
        # Output
        #       pbulk - bulk modulus of fluid phase
        #               "fphase" for pressure value
        #               "press" (MPa)
        #
        # -----------------------------------------------
        # References
        #         ----------
        #             Xu, H. (2006). Calculation of CO2 acoustic properties using Batzle-Wang equations. Geophysics, 71(2), F21-F23.
        #         """

        if fphase.lower() == "wat": # refers to pure water or brine
            #Compute the bulk modulus of pure water as a function of temperature and pressure
            #using Batzle and Wang (1992).
            # press is a scalar (one cell per call from calc_props); np.any was slow here
            if press > 100:
                print('pressures above about 100 MPa-> inaccurate estimations of water velocity')
            w = np.array([[1.40285e+03, 1.52400e+00, 3.43700e-03, -1.19700e-05],
                          [4.87100e+00, -1.11000e-02, 1.73900e-04, -1.62800e-06],
                          [-4.78300e-02, 2.74700e-04, -2.13500e-06, 1.23700e-08],
                          [1.48700e-04, -6.50300e-07, -1.45500e-08, 1.32700e-10],
                          [-2.19700e-07, 7.98700e-10, 5.23000e-11, -4.61400e-13]])
            # v_w = sum(w[i, j] * t ** i * press ** j for i in range(5) for j in range(4))  (m/s)
            v_w = np.dot(t ** np.arange(5), w @ press ** np.arange(4))
            K_w = fdens * v_w ** 2 * 1e-6
            if CO2 is True: # refers to brine
                salinity = getattr(self, 'salinity', SALINITY)  # mass fraction (pem option salinity)
                s1 = 1170 - 9.6 * t + 0.055 * t ** 2 - 8.5e-5 * t ** 3 + 2.6 * press - 0.0029 * t * press - 0.0476 * press ** 2
                s15 = 780 - 10 * press + 0.16 * press ** 2
                s2 = -820
                v_b = v_w + s1 * salinity + s15 * salinity ** 1.5 + s2 * salinity ** 2
                if getattr(self, 'brine_density', BRINE_DENSITY) == 'mixture':
                    # as before: Batzle & Wang's salinity term (g/cm3) added to fdens (kg/m3)
                    x = 300 * press - 2400 * press * salinity + t * (80 + 3 * t - 3300 * salinity - 13 * press + 47 * press * salinity)
                    rho_b = fdens + salinity * (0.668 + 0.44 * salinity + 1e-6 * x)
                else:
                    # the flow simulator's brine density already holds its salt; the term above
                    # converts pure water to brine and would count the salt twice
                    rho_b = fdens
                pbulk = rho_b * v_b ** 2 * 1e-6
            else:
                pbulk = K_w

        elif fphase.lower() == "gas" and CO2 is True and getattr(self, 'co2_modulus', 'batzle_wang') == 'span_wagner':
            # CO2, K = rho c^2 from Span & Wagner (1996) (option co2_modulus = 'span_wagner')
            pbulk = co2_modulus_span_wagner(press, t, getattr(self, 'temperature', 'fixed'))

        elif fphase.lower() == "gas" and CO2 is True: # refers to CO2 (Batzle-Wang, default)
            R = 8.3145  # J.mol-1K-1 gas constant for CO2
            gs = 1.5189  # Specific gravity #https://www.engineeringtoolbox.com/specific-gravities-gases-d_334.html
            ta, p_pr, t_pr = self.pseudo_p_t(press, t, gs)

            E = 0.109 * (3.85 - t_pr) ** 2 * np.exp(-(0.45 + 8 * (0.56 - 1 / t_pr) ** 2) * p_pr ** 1.2 / t_pr)
            Z = (0.03 + 0.00527 * (3.5 - t_pr) ** 3) * p_pr + (0.642 * t_pr - 0.007 * t_pr ** 4 - 0.52) + E
            rho = 28.8 * gs * press / (Z * R * ta) # g/cm3

            r_0 = 0.85 + 5.6 / (p_pr + 2) + 27.1 / (p_pr + 3.5) ** 2 - 8.7 * np.exp(-0.65 * (p_pr + 1))
            dz_dp = self.dz_dp(p_pr, t_pr)
            pbulk = press / (1 - p_pr * dz_dp / Z) * r_0

            #pbulk_test = self.test_new_implementation(press)
            #print(np.max(pbulk-pbulk_test))

        elif fphase.lower() == "gas": # refers to Methane
            gs = 0.5537 #https://www.engineeringtoolbox.com/specific-gravities-gases-d_334.html
            R = 8.3145  # J.mol-1K-1 gas constant
            ta, p_pr, t_pr = self.pseudo_p_t(press, t, gs)
            E = 0.109 * (3.85 - t_pr) ** 2 * np.exp(-(0.45 + 8 * (0.56 - 1 / t_pr) ** 2) * p_pr ** 1.2 / t_pr)
            Z = (0.03 + 0.00527 * (3.5 - t_pr) ** 3) * p_pr + (0.642 * t_pr - 0.007 * t_pr ** 4 - 0.52) + E
            rho = 28.8 * gs * press / (Z * R * ta) # g/cm3

            r_0 = 0.85 + 5.6 / (p_pr + 2) + 27.1 / (p_pr + 3.5) ** 2 - 8.7 * np.exp(-0.65 * (p_pr + 1))
            dz_dp = self.dz_dp(p_pr, t_pr)
            pbulk = press / (1 - p_pr * dz_dp / Z) * r_0

        elif fphase.lower() == "oil": #pure oil
            # Estimate the oil bulk modulus at specific temperature and pressure.
            v = 2096 * (fdens / (2600 - fdens)) ** 0.5 - 3.7 * t + 4.64 * press + 0.0115 * (
                        4.12 * (1080 / fdens - 1) ** 0.5 - 1) * t * press
            pbulk = fdens * v ** 2


        #
        return pbulk

    #
    def test_new_implementation(self, press):
        # Values from .DATA file for Smeaheia (converted to MPa)
        press_range = np.array(
            [0.101, 0.885, 1.669, 2.453, 3.238, 4.022, 4.806, 5.590, 6.2098, 7.0899, 7.6765, 8.2630, 8.8495, 9.4359,
             10.0222, 10.6084, 11.1945, 14.7087, 17.6334, 20.856, 23.4695, 27.5419])  # Example pressures in MPa
        Bo_values = np.array(
            [1.07365, 0.11758, 0.05962, 0.03863, 0.02773, 0.02100, 0.01639, 0.01298, 0.010286, 0.007578, 0.005521,
             0.003314, 0.003034, 0.002919, 0.002851, 0.002802, 0.002766, 0.002648, 0.002599, 0.002566, 0.002546,
             0.002525])  # Example formation volume factors in m^3/kg

        # Calculate numerical derivative of Bo with respect to Pressure
        dBo_dP = - np.gradient(Bo_values, press_range)
        # Calculate isothermal compressibility (van der Waals)
        compressibility = (1 / Bo_values) * dBo_dP  # Resulting array of compressibility values
        bulk_mod = 1 / compressibility
        
        # Find the index of the closest pressure value in b
        closest_index = (np.abs(press_range - press)).argmin()

        # Extract the corresponding value from a
        pbulk_test = bulk_mod[closest_index]
        return pbulk_test

    def _phaseprops(self, fphase, press, Rs=None):
        #
        # Calculate properties for a single fluid phase
        #
        #
        # Input
        #       fphase - fluid phase; Oil, Water or Gas
        #       press  - fluid pressure value (MPa)
        #
        # Output
        #       pdens - phase density of fluid phase
        #               "fphase" for pressure value
        #               "press" (kg/m³)
        #       pbulk - bulk modulus of fluid phase
        #               "fphase" for pressure value
        #               "press" (MPa)
        #
        # -----------------------------------------------
        #
        if fphase.lower() == "oil":
            coeffsrho = (0.8, 829.9)
            coeffsbulk = (10.42, 995.79)
        elif fphase.lower() == "wat":
            coeffsrho = (0.3, 1067.3)
            coeffsbulk = (9.0, 2807.6)
        elif fphase.lower() == "gas":
            coeffsrho = (4.7, 13.4)
            coeffsbulk = (2.75, 0.0)
        else:
            print("\nError in phaseprops method")
            print("Illegal fluid phase name.")
            print("Legal fluid phase names are (case "
                  "insensitive): Oil, Wat, and Gas.")
            sys.exit(1)
        #
        # Assume simple linear pressure dependencies.
        # Coefficients are inferred from
        # plots in Batzle and Wang, Geophysics, 1992,
        # (where I set the temperature to be 100 degrees
        # Celsius, Note also that they give densities in
        # g/cc). The resulting straight lines do not fit
        # the data extremely well, but they should
        # be sufficiently accurate for the purpose of
        # this project.
        #
        pdens = coeffsrho[0]*press + coeffsrho[1]
        pbulk = coeffsbulk[0]*press + coeffsbulk[1]
        #
        return pdens, pbulk

    #
    # =======================
    # Fluid properties end
    # =======================
    #

    #
    # =========================
    # Solid properties start
    # =========================
    #
    def _solidprops_Johansen(self):
        #
        # Calculate bulk and shear solid rock (mineral)
        # moduli by averaging Hashin-Shtrikman bounds
        #
        #
        # Input
        #       poro -porosity
        #
        # Output
        #       denss  - solid rock density (kg/m³)
        #       bulks  - solid rock bulk modulus (unit MPa)
        #       shears - solid rock shear modulus (unit MPa)
        #
        # -----------------------------------------------
        #
        #
        # Solid rock (mineral) density. (Note
        # that this is often termed \rho_dry, and not
        # \rho_s)

        denss = 2650 # Density of mineral/solid rock kg/m3

        #
        bulks = 37 # (GPa)
        shears = 44 # (GPa)
        bulks *= 1000  # Convert from GPa to MPa
        shears *= 1000
        #
        return denss, bulks, shears
    #
    #
    # =======================
    # Solid properties end
    # =======================
    #
    def _coordination_number(self):
        # Applies for granular media
        # Average number of contacts that each grain has with surrounding grains
        # Coordnumber = 6; simple cubic packing
        # Coordnumber = 12; hexagonal close packing
        # Needed for Hertz-Mindlin model
        # Smeaheia number (Tuhin)
        coordnumber = 9

        return coordnumber
    #
    def _critical_porosity(self):
        # For most porous media there exists a critical  porosity
        # phi_critical, that seperates their mechanical and acoustic behaviour into two domains.
        # For porosities below phi_critical the mineral grains are oad bearing, for values above the grains are
        # suspended in the fluids which are load-bearing
        # Needed for Hertz-Mindlin model
        # Smeaheia number (Tuhin)
        phicritical = 0.36

        return phicritical
    #
    def _effective_pressure(self, poverb, pfluid):

        # Input
        #       poverb - overburden pressure (MPa)
        #       pfluid - fluid pressure (MPa)

        peff = poverb - pfluid

        if peff < 0:
            print("\nError in _hertzmindlin method")
            print("Negative effective pressure (" + str(peff) +
              "). Setting effective pressure to 0.01")
            peff = 0.01



        return peff

    # ============================
    # Dry rock properties start
    # ============================
    #
    def _dryrockmoduli_Smeaheia(self, coordnumber, phicritical, poro, peff, bulks, shears):
        #
        #
        # Calculate bulk and shear dry rock moduli,

        #
        # Input
        #       poro   - porosity
        #       peff   - effective pressure overburden - fluid pressure (MPa)
        #       bulks  - bulk solid (mineral) rock bulk
        #                modulus (MPa)
        #       shears - solid rock (mineral) shear
        #                modulus (MPa)
        #
        # Output
        #       bulkd  - dry rock bulk modulus (unit
        #                inherited from hertzmindlin and
        #                variable; bulks)
        #       sheard - dry rock shear modulus (unit
        #                inherited from hertzmindlin and
        #                variable; shears)
        #
        # -----------------------------------------------
        #
        # Calculate Hertz-Mindlin moduli
        #
        bulkhm, shearhm = self._hertzmindlin_Mavko(peff, bulks, shears, coordnumber, phicritical)

        if shearhm > 50000:
            print(f"WARNING: Hertz-Mindlin shear modulus seems too high {shearhm}, peff {peff}")

        #if poro / phicritical > 0.95:
        #    print(f"WARNING: Porosity very close to critical porosity: {phicritical}")
        poro_ratio = min(poro / phicritical, 0.90)
        #
        bulkd = 1 / ((poro_ratio) / (bulkhm + 4 / 3 * shearhm) +
                     (1 - poro_ratio) / (bulks + 4 / 3 * shearhm)) - 4 / 3 * shearhm

        psi = (9 * bulkhm + 8 * shearhm) / (bulkhm + 2 * shearhm)

        sheard = 1 / ((poro_ratio) / (shearhm + 1 / 6 * psi * shearhm) +
                     (1 - poro_ratio) / (shears + 1 / 6 * psi * shearhm)) - 1 / 6 * psi * shearhm

        #return K_dry, G_dry
        return bulkd, sheard


            #
    # ---------------------------------------------------
    #

    def _hertzmindlin_Mavko(self, peff, bulks, shears, coordnumber, phicritical):
        #
        # Calculate bulk and shear Hertz-Mindlin moduli
        # adapted from Tuhins kode and "The rock physics handbook", pp247
        #
        #
        # Input
        #       p_eff       - effective pressure
        #       bulks       - bulk solid (mineral) rock bulk
        #                     modulus (MPa)
        #       shears      - solid rock (mineral) shear
        #                     modulus (MPa)
        #       coordnumber - average number of contacts that each grain has with surrounding grains
        #       phicritical - critical porosity
        #
        # Output
        #       bulkhm  - Hertz-Mindlin bulk modulus
        #                 (MPa)
        #       shearhm - Hertz-Mindlin shear modulus
        #                 (MPa)
        #
        # -----------------------------------------------
        #


        poisson = (3 * bulks - 2 * shears) / (6 * bulks + 2 * shears)

        bulkhm = ((coordnumber ** 2 * (1 - phicritical) ** 2 * shears ** 2 * peff) /
                (18 * np.pi ** 2 * (1 - poisson) ** 2)) ** (1 / 3)
        shearhm = (5 - 4 * poisson) / (10 - 5 * poisson) * \
               ((3 * coordnumber ** 2 * (1 - phicritical) ** 2 * shears ** 2 * peff) /
                (2 * np.pi ** 2 * (1 - poisson) ** 2)) ** (1 / 3)

        #poisson = (3 * bulks - 2 * shears) / (6 * bulks + 2 * shears)
        #print(f"  Calculated Poisson's ratio: {poisson}")  # Should be ~0.1-0.3

        # Check the terms in the formula:
        #term1 = coordnumber ** 2 * (1 - phicritical) ** 2 * shears ** 2 * peff
        #term2 = 18 * np.pi ** 2 * (1 - poisson) ** 2
        #print(f"  Numerator term: {term1}")
        #print(f"  Denominator term: {term2}")
        #print(f"  Ratio: {term1 / term2}")
        #print(f"  Cube root: {(term1 / term2) ** (1 / 3)}")

        #
        return bulkhm, shearhm


    # ===========================
    # Dry rock properties end
    # ===========================


if __name__ == '__main__':
    #
    # Example input with two phases and three grid cells
    #
    porosity = [0.34999999, 0.34999999, 0.34999999]
#    pressure = [ 29.29150963, 29.14003944, 28.88845444]
    pressure = [29.3558, 29.2625, 29.3558]
#    pressure = [ 25.0, 25.0, 25.0]
    phases = ["Oil", "Wat"]
#    saturations = [[0.72783828, 0.66568458, 0.58033288],
#                   [0.27216172, 0.33431542, 0.41966712]]
    saturations = [[0.6358, 0.5755, 0.6358],
                   [0.3641, 0.4245, 0.3641]]
#    saturations = [[0.4, 0.5, 0.6],
#                   [0.6, 0.5, 0.4]]
    petElProp = "bulk velocity"
    input_dict = {}
    input_dict['overburden'] = 'overb.npz'

    print("\nInput:")
    print("porosity, pressure:", porosity, pressure)
    print("phases, saturations:", phases, saturations)
    print("petElProp:", petElProp)
    print("input_dict:", input_dict)

    satrock = elasticproperties(input_dict)

    print("overburden:", satrock.overburden)

    satrock.calc_props(phases, saturations, pressure,
                       porosity)

    print("\nOutput from calc_props:")
    print("Density:", satrock.getDens())
    print("Bulk modulus:", satrock.getBulkMod())
    print("Shear modulus:", satrock.getShearMod())
    print("Bulk velocity:", satrock.getBulkVel())
    print("Shear velocity:", satrock.getShearVel())
    print("Bulk impedance:", satrock.getBulkImp())
    print("Shear impedance:", satrock.getShearImp())

    satrock.getMatchProp(petElProp)

    print("\nOutput from getMatchProp:")
    print("Model output selected for data match:",
          satrock.match_prop)
