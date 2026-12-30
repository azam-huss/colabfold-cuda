"""Pure-CPU unit tests for omm/tools/validate.py, omm/ref/prolate.py, and omm/ref/nonbonded.py."""
from contextlib import contextmanager, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import types
import unittest
from unittest import mock
import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REF_DIR = TOOLS_DIR.parent / "ref"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def fake_openmm_env():
    """Minimal pure-CPU stub of openmm, openmm.unit, systems, and omm_openmm for testing validate.main()."""
    events = {"plugin_nb": 0, "plugin_int": [], "stock_int": [], "barostat": 0, "contexts": 0}

    class Quantity:
        def __init__(self, val):
            self.val = float(val)

        def value_in_unit(self, _unit):
            return self.val

        def __mul__(self, other):
            return Quantity(self.val * (other.val if isinstance(other, Quantity) else other))

        def __rmul__(self, other):
            return Quantity((other.val if isinstance(other, Quantity) else other) * self.val)

        def __rtruediv__(self, other):
            return Quantity((other.val if isinstance(other, Quantity) else other) / self.val)

        def __pow__(self, other):
            return Quantity(self.val ** other)

    class NonbondedForce:
        def __init__(self):
            self.dispersion = False

        def setUseDispersionCorrection(self, flag):
            self.dispersion = bool(flag)

    class PluginNonbondedForce:
        def __init__(self, nb):
            events["plugin_nb"] += 1
            self.nb = nb

    class MonteCarloBarostat:
        def __init__(self, p, T, freq):
            events["barostat"] += 1

    class FakeSystem:
        def __init__(self):
            self._forces = [NonbondedForce()]

        def getForces(self):
            return list(self._forces)

        def addForce(self, force):
            self._forces.append(force)

        def removeForce(self, idx):
            self._forces.pop(idx)

        def getNumParticles(self):
            return 10

        def getNumConstraints(self):
            return 0

        def getParticleMass(self, _i):
            return Quantity(12.0)

    class StockIntegrator:
        def __init__(self, T, friction, dt):
            events["stock_int"].append(friction.val if isinstance(friction, Quantity) else float(friction))
            self.steps = []

        def setFriction(self, f):
            self.friction = f

        def step(self, n):
            self.steps.append(n)

    class PluginIntegrator:
        def __init__(self, T, friction, dt):
            events["plugin_int"].append(float(friction))
            self.steps = []

        def step(self, n):
            self.steps.append(n)

    class FakeState:
        def getPositions(self):
            return [(0.0, 0.0, 0.0)] * 10

        def getVelocities(self):
            return [(0.0, 0.0, 0.0)] * 10

        def getPotentialEnergy(self):
            return Quantity(-100.0)

        def getKineticEnergy(self):
            return Quantity(50.0)

        def getPeriodicBoxVolume(self):
            return Quantity(1.0)

    class FakeContext:
        def __init__(self, system, integ, platform, props):
            events["contexts"] += 1

        def setPositions(self, pos):
            pass

        def setVelocities(self, vel):
            pass

        def setVelocitiesToTemperature(self, T, seed):
            pass

        def getState(self, **kwargs):
            return FakeState()

    class FakePlatform:
        @staticmethod
        def getPlatformByName(name):
            return name

    unit_mod = types.ModuleType("openmm.unit")
    for uname in ("bar", "kelvin", "picosecond", "picoseconds", "dalton", "kilojoule_per_mole", "nanometer"):
        setattr(unit_mod, uname, Quantity(1.0))

    mm_mod = types.ModuleType("openmm")
    mm_mod.unit = unit_mod
    mm_mod.Platform = FakePlatform
    mm_mod.NonbondedForce = NonbondedForce
    mm_mod.MonteCarloBarostat = MonteCarloBarostat
    mm_mod.LangevinMiddleIntegrator = StockIntegrator
    mm_mod.Context = FakeContext

    systems_mod = types.ModuleType("systems")
    systems_mod.make = lambda *args, **kwargs: (FakeSystem(), [(0.0, 0.0, 0.0)] * 10, None)

    omm_openmm_mod = types.ModuleType("omm_openmm")
    omm_openmm_mod.NonbondedForce = PluginNonbondedForce
    omm_openmm_mod.LangevinMiddleIntegrator = PluginIntegrator

    saved_path = list(sys.path)
    try:
        with mock.patch.dict(
            sys.modules,
            {
                "openmm": mm_mod,
                "openmm.unit": unit_mod,
                "systems": systems_mod,
                "omm_openmm": omm_openmm_mod,
            },
        ):
            yield events
    finally:
        sys.path[:] = saved_path


class OmmValidateAndRefTests(unittest.TestCase):
    def test_validate_rejects_nan_and_fixes_step_count(self):
        val = load_module("omm_validate_under_test", TOOLS_DIR / "validate.py")
        # Exact multiple must not add an extra reporting interval.
        self.assertEqual(val.ommmd_steps(steps=1000, equil=200, sample=100), 1200)
        self.assertEqual(val.ommmd_steps(steps=1050, equil=200, sample=100), 1300)

        nan_stdout = (
            "120 degrees of freedom\n"
            "t 1.0 ps  potential -100.0 kJ/mol  temperature 300.0 K  total -50.0\n"
            "t 2.0 ps  potential -nan kJ/mol  temperature nan K  total nan\n"
            "t 3.0 ps  potential -99.0 kJ/mol  temperature 301.0 K  total -49.0\n"
        )
        with self.assertRaises(ValueError):
            val.parse_ommmd_output(nan_stdout, equil_ps=0.5)

        ok_stdout = (
            "120 degrees of freedom\n"
            "t 1.0 ps  potential -100.0 kJ/mol  temperature 300.0 K  total -50.0\n"
            "t 2.0 ps  potential -99.5 kJ/mol  temperature 300.5 K  total -49.5\n"
        )
        t, E, PE, T, rho, nd = val.parse_ommmd_output(ok_stdout, equil_ps=0.5)
        self.assertEqual(nd, 120)
        self.assertIsNone(rho)
        np.testing.assert_allclose(t, [0.5, 1.5])
        np.testing.assert_allclose(E, [-50.0, -49.5])

    def test_validate_cli_arms_strip_dedup_and_reject_invalid(self):
        val = load_module("omm_validate_under_test", TOOLS_DIR / "validate.py")

        # Unknown and empty arm entries must fail closed instead of silently running stock OpenMM.
        for bad_arms in ("omm_int", "", "   ", ",", "omm,", ",stock", "omm,,stock"):
            with self.subTest(bad_arms=bad_arms):
                with fake_openmm_env() as events:
                    with self.assertRaises(SystemExit) as cm:
                        val.main(["nve", f"--arms={bad_arms}", "--ps=4", "--equil-ps=1", "--sample-ps=1"])
                    self.assertIn("omm+int", str(cm.exception))
                    self.assertEqual(events["contexts"], 0)

        # Whitespace-padded valid arms must strip cleanly (no silent stock fallback on " omm+int").
        buf = io.StringIO()
        with fake_openmm_env() as events, redirect_stdout(buf):
            val.main(["nve", "--arms=omm, omm+int, stock", "--ps=4", "--equil-ps=1", "--sample-ps=1"])
        self.assertEqual(events["plugin_nb"], 2)
        self.assertEqual(events["plugin_int"], [1.0, 0.0])
        self.assertEqual(events["barostat"], 0)
        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("dhfr omm NVE"))
        self.assertTrue(lines[1].startswith("dhfr omm+int NVE"))
        self.assertTrue(lines[2].startswith("dhfr stock NVE"))

        # Duplicate arms are deduplicated while preserving order.
        buf = io.StringIO()
        with fake_openmm_env() as events, redirect_stdout(buf):
            val.main(["nvt", "--arms=stock, omm, stock", "--ps=4", "--equil-ps=1", "--sample-ps=1"])
        self.assertEqual(events["plugin_nb"], 1)
        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("dhfr stock NVT"))
        self.assertTrue(lines[1].startswith("dhfr omm NVT"))

    def test_validate_cli_npt_explicit_ommmd_rejected_default_preserved(self):
        val = load_module("omm_validate_under_test", TOOLS_DIR / "validate.py")

        # Explicitly asking for omm-md under NPT must fail with SystemExit instead of silently exiting 0.
        for bad_arms in ("omm-md", " omm-md ", "omm-md,omm"):
            with self.subTest(bad_arms=bad_arms):
                with fake_openmm_env() as events:
                    with self.assertRaises(SystemExit) as cm:
                        val.main(["npt", f"--arms={bad_arms}", "--ps=4", "--equil-ps=1", "--sample-ps=1"])
                    self.assertIn("omm-md has no barostat", str(cm.exception))
                    self.assertEqual(events["contexts"], 0)

        # Default npt (no --arms) still omits omm-md and runs omm + stock cleanly.
        buf = io.StringIO()
        with fake_openmm_env() as events, redirect_stdout(buf):
            val.main(["npt", "--ps=4", "--equil-ps=1", "--sample-ps=1"])
        self.assertEqual(events["plugin_nb"], 1)
        self.assertEqual(events["barostat"], 2)
        lines = [line.strip() for line in buf.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[0].startswith("dhfr omm NPT"))
        self.assertTrue(lines[1].startswith("dhfr stock NPT"))

    def test_validate_cli_numeric_schedule_validation(self):
        val = load_module("omm_validate_under_test", TOOLS_DIR / "validate.py")

        bad_argvs = [
            ["nve", "--arms=stock", "--dt=0"],
            ["nve", "--arms=stock", "--dt=-2"],
            ["nve", "--arms=stock", "--dt=nan"],
            ["nve", "--arms=stock", "--dt=inf"],
            ["nve", "--arms=stock", "--dt=1e-320"],
            ["nve", "--arms=stock", "--dt=1e-308", "--ps=1e10"],
            ["nve", "--arms=stock", "--ps=0"],
            ["nve", "--arms=stock", "--ps=-1"],
            ["nve", "--arms=stock", "--ps=nan"],
            ["nve", "--arms=stock", "--ps=inf"],
            ["nve", "--arms=stock", "--sample-ps=0"],
            ["nve", "--arms=stock", "--sample-ps=-1"],
            ["nve", "--arms=stock", "--sample-ps=nan"],
            ["nve", "--arms=stock", "--sample-ps=inf"],
            ["nve", "--arms=stock", "--equil-ps=-1"],
            ["nve", "--arms=stock", "--equil-ps=nan"],
            ["nve", "--arms=stock", "--equil-ps=inf"],
            ["nve", "--arms=stock", "--sample-ps=0.0005", "--dt=2"],
            ["nve", "--arms=stock", "--ps=0.0005", "--sample-ps=0.0005", "--dt=2"],
            ["nve", "--arms=stock", "--ps=0.5", "--sample-ps=1", "--dt=2"],
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                with fake_openmm_env() as events:
                    with self.assertRaises(SystemExit):
                        val.main(argv)
                    self.assertEqual(events["contexts"], 0)

        # Valid small zero-equilibration omm-md invocation must continue to work cleanly.
        ok_proc = mock.Mock(
            returncode=0,
            stdout=(
                "120 degrees of freedom\n"
                "t 0.002 ps  potential -100.0 kJ/mol  temperature 300.0 K  total -50.0\n"
                "t 0.004 ps  potential -99.5 kJ/mol  temperature 300.5 K  total -49.5\n"
            ),
            stderr="",
        )
        buf = io.StringIO()
        with mock.patch.object(val.subprocess, "run", return_value=ok_proc) as run_mock, redirect_stdout(buf):
            val.main(["nve", "--arms= omm-md ", "--dt=2", "--ps=0.004", "--sample-ps=0.002", "--equil-ps=0"])
        cmd = run_mock.call_args.args[0]
        self.assertIn("--steps=2", cmd)
        self.assertIn("--report=1", cmd)
        self.assertIn("--friction=0", cmd)
        self.assertIn("dhfr omm-md NVE", buf.getvalue())

    def test_prolate_cache_keys_degree_and_preserves_nan(self):
        if str(REF_DIR) not in sys.path:
            sys.path.insert(0, str(REF_DIR))
        prolate = load_module("omm_prolate_under_test", REF_DIR / "prolate.py")
        prolate._fits.clear()
        p6 = prolate.psi0_poly(8.0, deg=6)
        p12 = prolate.psi0_poly(8.0, deg=12)
        self.assertEqual(len(p6), 7)
        self.assertEqual(len(p12), 13)

        self.assertTrue(np.isnan(prolate.psi0(8.0, np.nan)))
        self.assertTrue(np.isnan(prolate.psi0_exact(8.0, np.nan)))
        pr = prolate.Prolate(8.0)
        self.assertTrue(np.isnan(pr.dpsi(np.nan)))

    def test_nonbonded_rejects_non_cubic_box_and_handles_neg_tiny_coord(self):
        if str(REF_DIR) not in sys.path:
            sys.path.insert(0, str(REF_DIR))
        esp_mod = load_module("omm_esp_under_test", REF_DIR / "esp.py")
        nb = load_module("omm_nonbonded_under_test", REF_DIR / "nonbonded.py")
        esp = esp_mod.ESP(L=3.0, rc=0.9, c=6.0, P=4, c1=6.0, nf=16)

        base = dict(
            N=2,
            rc=0.9,
            pos=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
            q=np.array([1.0, -1.0]),
            sig=np.array([0.3, 0.3]),
            eps=np.array([0.5, 0.5]),
            ei=np.array([], dtype=np.int32),
            ej=np.array([], dtype=np.int32),
            eqq=np.array([], dtype=np.float64),
            esig=np.array([], dtype=np.float64),
            eeps=np.array([], dtype=np.float64),
        )

        # Non-cubic box must raise ValueError instead of silently using box[0].
        orth = dict(base, box=np.array([3.0, 4.0, 5.0]))
        with self.assertRaises(ValueError):
            nb.nonbonded(orth, esp)

        # Coordinate -1e-17 wraps via np.mod(-1e-17, 3.0) == 3.0 which crashes cKDTree without boundary clamp.
        edge = dict(base, box=np.array([3.0, 3.0, 3.0]), pos=np.array([[-1e-17, 0.0, 0.0], [0.5, 0.0, 0.0]]))
        E, F, parts, npairs = nb.nonbonded(edge, esp)
        self.assertTrue(np.isfinite(E))
        self.assertTrue(np.all(np.isfinite(F)))
        self.assertEqual(npairs, 1)


if __name__ == "__main__":
    unittest.main()
