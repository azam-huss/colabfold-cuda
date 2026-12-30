#!/usr/bin/env python3
"""Pure-Python unit tests for omm/bench_openmm.py and omm/openmm/omm_openmm.py."""
import contextlib
import ctypes
import importlib.util
import io
import os
import sys
import types
import unittest
from unittest import mock

OMM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _make_openmm_stubs():
    class OpenMMException(Exception):
        pass

    class NonbondedForce:
        def __init__(self, ptr=0x1000):
            self.this = ptr

    class Context:
        def __init__(self, ptr=0x2000):
            self.this = ptr

    class HarmonicBondForce:
        def __init__(self, ptr=0x3000):
            self.this = ptr

    openmm = types.ModuleType("openmm")
    openmm.OpenMMException = OpenMMException
    openmm.NonbondedForce = NonbondedForce
    openmm.Context = Context
    openmm.HarmonicBondForce = HarmonicBondForce
    openmm.Platform = types.SimpleNamespace(
        loadPluginsFromDirectory=lambda _d: None,
        getPluginLoadFailures=lambda: [],
    )
    openmm.XmlSerializer = types.SimpleNamespace(deserialize=lambda xml: xml)
    unit = types.ModuleType("openmm.unit")
    openmm.unit = unit
    np_stub = types.ModuleType("numpy")
    return {"openmm": openmm, "openmm.unit": unit, "numpy": np_stub}, openmm


def _load_module(name, path, extra_modules):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, extra_modules):
        spec.loader.exec_module(mod)
    return mod


class BenchOpenmmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stubs, cls.mm = _make_openmm_stubs()
        cls.bench = _load_module("_tested_bench_openmm", os.path.join(OMM_DIR, "bench_openmm.py"), stubs)

    def test_arm_choices_accept_all_valid_and_reject_typos(self):
        for arm in ("stock", "omm", "omm+int", "cupo", "cupo-pme", "cupo-stock"):
            with self.subTest(arm=arm):
                a = self.bench.parse_args([f"--arm={arm}"])
                self.assertEqual(a.arm, arm)
        for bad in ("omm-int", "cupo2", "pme", ""):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    self.bench.parse_args([f"--arm={bad}"])
                self.assertNotEqual(ctx.exception.code, 0)

    def test_omm_list_accepts_valid_including_zero(self):
        self.assertEqual(
            self.bench.parse_omm_list("0.1,0.2,1024"),
            {"skin": 0.1, "skin_h": 0.2, "overflow": 1024},
        )
        self.assertEqual(
            self.bench.parse_omm_list("0,0,0"),
            {"skin": 0.0, "skin_h": 0.0, "overflow": 0},
        )
        a = self.bench.parse_args(["--arm=omm", "--omm-list=0.08, 0.15, 0"])
        self.assertEqual(a.omm_list_kw, {"skin": 0.08, "skin_h": 0.15, "overflow": 0})

    def test_omm_list_rejects_bad_count_nonfinite_negative_and_nonnumeric(self):
        bad_values = (
            "",
            "0.1,0.2",
            "0.1,0.2,1024,99",
            "0.1,,1024",
            "nan,0.2,0",
            "0.1,inf,0",
            "0.1,-inf,0",
            "-0.1,0.2,0",
            "0.1,-0.2,0",
            "0.1,0.2,-1",
            "0.1,0.2,1.5",
            "abc,0.2,0",
        )
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    self.bench.parse_omm_list(bad)
                with contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as ctx:
                        self.bench.parse_args([f"--omm-list={bad}"])
                    self.assertNotEqual(ctx.exception.code, 0)


class OmmOpenmmTypeGuardTests(unittest.TestCase):
    def setUp(self):
        self.stubs, self.mm = _make_openmm_stubs()
        self.mod = _load_module(
            "_tested_omm_openmm",
            os.path.join(OMM_DIR, "openmm", "omm_openmm.py"),
            self.stubs,
        )

    def test_nonbonded_force_guards_type_and_null_handle_before_load(self):
        with mock.patch.object(self.mod, "load", side_effect=AssertionError("load should not run")):
            with self.assertRaises(ValueError):
                self.mod.NonbondedForce(self.mm.Context())
            with self.assertRaises(ValueError):
                self.mod.NonbondedForce(self.mm.HarmonicBondForce())
            with self.assertRaises(TypeError):
                self.mod.NonbondedForce(self.mm.NonbondedForce(ptr=0))

    def test_update_parameters_rejects_swapped_wrong_or_null_args_before_load(self):
        nb = self.mm.NonbondedForce(0x1111)
        ctx = self.mm.Context(0x2222)
        other = self.mm.HarmonicBondForce(0x3333)
        null_nb = self.mm.NonbondedForce(0)
        null_ctx = self.mm.Context(0)
        with mock.patch.object(self.mod, "load", side_effect=AssertionError("load should not run")):
            for args in ((ctx, nb), (other, ctx), (nb, other), (nb, None), (None, ctx), (null_nb, ctx), (nb, null_ctx)):
                with self.subTest(args=args):
                    with self.assertRaises(TypeError):
                        self.mod.updateParametersInContext(*args)

    def test_context_only_entry_points_reject_wrong_types_before_load(self):
        nb = self.mm.NonbondedForce(0x1111)
        other = self.mm.HarmonicBondForce(0x3333)
        null_ctx = self.mm.Context(0)
        for fn_name in ("barostat_state", "tune_list", "list_tuned", "native_loop"):
            fn = getattr(self.mod, fn_name)
            for bad in (nb, other, None, object(), null_ctx):
                with self.subTest(fn=fn_name, bad=type(bad).__name__):
                    with mock.patch.object(self.mod, "load", side_effect=AssertionError("load should not run")):
                        with self.assertRaises(TypeError):
                            fn(bad)

    def test_valid_handles_forward_expected_pointers_to_ctypes(self):
        nb = self.mm.NonbondedForce(0x1234)
        ctx = self.mm.Context(0x5678)
        calls = {}

        class FakeLib:
            def ommUpdateParametersInContext(self, f_ptr, c_ptr, _err, _n, src):
                calls["update"] = (f_ptr.value, c_ptr.value, src)
                return 0

            def ommBarostatState(self, c_ptr, _out, _err, _n):
                calls["barostat"] = c_ptr.value
                return 2

            def ommTuneList(self, c_ptr, _err, _n):
                calls["tune"] = c_ptr.value
                return 0

            def ommListTuned(self, c_ptr, _err, _n):
                calls["tuned"] = c_ptr.value
                return 0

            def ommNativeLoop(self, c_ptr, _err, _n):
                calls["native"] = c_ptr.value
                return 0

        with mock.patch.object(self.mod, "load"), mock.patch.object(ctypes, "CDLL", return_value=FakeLib()):
            self.mod.updateParametersInContext(nb, ctx)
            self.assertIsNone(self.mod.barostat_state(ctx))
            self.mod.tune_list(ctx)
            self.assertTrue(self.mod.list_tuned(ctx))
            self.assertEqual(self.mod.native_loop(ctx), (True, ""))

        self.assertEqual(calls["update"], (0x1234, 0x5678, 0))
        self.assertEqual(calls["barostat"], 0x5678)
        self.assertEqual(calls["tune"], 0x5678)
        self.assertEqual(calls["tuned"], 0x5678)
        self.assertEqual(calls["native"], 0x5678)


if __name__ == "__main__":
    unittest.main()
