import contextlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_gate(argv=None, platform="linux", cuda_baseline=None, metal_baseline=None):
    repo = HERE.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import gate_baseline
    spec = importlib.util.spec_from_file_location("rfd4p_gate_under_test", HERE / "gate.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", argv or [str(HERE / "gate.py")]), \
         mock.patch.object(sys, "platform", platform), \
         mock.patch.object(gate_baseline, "cuda_baseline",
                           return_value=cuda_baseline or str(HERE / "gate-baseline.json")), \
         mock.patch.object(gate_baseline, "baseline",
                           return_value=metal_baseline or str(HERE / "gate-baseline.m2.json")):
        spec.loader.exec_module(mod)
    return mod


gate = load_gate()


class Rfd4pGateTests(unittest.TestCase):
    def test_held_rejects_nan_metrics(self):
        want = {"residues": 72, "atoms": 500, "caca_mean": 3.8, "caca_min": 3.7, "motif_rmsd": 0.4}
        self.assertTrue(gate.held(dict(want), want))
        for key in ("caca_mean", "caca_min", "motif_rmsd"):
            bad = dict(want)
            bad[key] = float("nan")
            self.assertFalse(gate.held(bad, want), f"NaN {key} must fail held()")

    def test_signature_marks_nan_steps_and_motif_rmsd(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdb = os.path.join(tmp, "bad.pdb")
            metrics = os.path.join(tmp, "bad.metrics.json")
            with open(pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      3  CA  ALA A   3         nan   0.000   0.000  1.00  0.00           C\n")
            with open(metrics, "w") as f:
                f.write('{"metrics": {"design_motif_allatom_rmsd.rmsd": NaN}}')
            sig = gate.signature(pdb, metrics)
            self.assertTrue(math.isnan(sig["caca_mean"]))
            self.assertTrue(math.isnan(sig["caca_min"]))
            self.assertTrue(math.isnan(sig["motif_rmsd"]))

    def test_cleanup_preserves_sibling_prefix_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "structure.pdb")
            extra = os.path.join(tmp, "structure_2.pdb")
            sibling = os.path.join(tmp, "structure-fold.pdb")
            for p in (out, extra, sibling):
                open(p, "w").close()
            gate.cleanup_outputs(out)
            self.assertFalse(os.path.exists(out))
            self.assertFalse(os.path.exists(extra))
            self.assertTrue(os.path.exists(sibling))

    def test_validate_only_rejects_unknown_target(self):
        gate.validate_only(["designs", "fold", "examples-binder"])
        with self.assertRaises(SystemExit):
            gate.validate_only(["not-a-real-case"])

    def test_write_refuses_a_nan_coverage_case_and_keeps_the_baseline(self):
        # A coverage case's NaN CA-CA was recorded, and json.dump(allow_nan=False) then raised half way through a
        # baseline file it had already truncated.
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.json"), "w").write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()
            baseline = os.path.join(tmp, "baseline.json")
            before = json.dumps({"chains": {"atoms": 2, "residues": 2}, "fold": {"atoms": 1}}, indent=1)
            open(baseline, "w").write(before)

            def fake_design(bundle, job, out, *flags, metrics=None):
                with open(out, "w") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                    f.write("ATOM      2  CA  ALA A   2         nan   0.000   0.000  1.00  0.00           C\n")
                return "", 0

            argv = ["gate.py", "--write", "--only=chains", f"--weights={tmp}"]
            with mock.patch.object(gate, "BASELINE", baseline), mock.patch.object(gate, "TMP", tmp), \
                    mock.patch.object(gate, "BINARY", sys.executable), mock.patch.object(gate, "design", fake_design), \
                    mock.patch.object(gate, "job_path", lambda job: job), mock.patch.object(gate.sys, "argv", argv):
                with self.assertRaises(SystemExit) as e:
                    gate.main()
            self.assertEqual(e.exception.code, 1)
            self.assertEqual(open(baseline).read(), before)


    def test_checks_fail_on_nonzero_exit_codes(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.json"), "w").write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()

            def write_chain(path, shift=0.0):
                with open(path, "w") as f:
                    f.write(f"ATOM      1  CA  ALA A   1    {shift:8.3f}   0.000   0.000  1.00  0.00           C\n")
                    f.write(f"ATOM      2  CA  ALA A   2    {shift + 3.8:8.3f}   0.000   0.000  1.00  0.00           C\n")

            def fake_design(bundle, job, out, *flags, metrics=None):
                gate.cleanup_outputs(out, metrics)
                if out.endswith("pair.pdb"):
                    with open(out, "w") as f:
                        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                        f.write("ATOM      2  CA  ALA B   1       3.800   0.000   0.000  1.00  0.00           C\n")
                    return "", 1
                if out.endswith("pair.cif"):
                    with open(out, "w") as f:
                        f.write("ATOM 1 C CA . ALA A 1 1 ? 0 0 0 1 0\n")
                        f.write("ATOM 2 C CA . ALA B 2 1 ? 3.8 0 0 1 0\n")
                    return "", 1
                if out.endswith("campaign.pdb"):
                    write_chain(out, 0.0)
                    write_chain(os.path.join(tmp, "campaign_2.pdb"), 1.0)
                    write_chain(os.path.join(tmp, "campaign_3.pdb"), 2.0)
                    return "", 1
                with open(out, "w") as f:
                    for i in range(1, 73):
                        f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000   0.000  1.00  0.00           C\n")
                return "generated 72 residues, 72 atoms\n", 1

            argv = ["gate.py", "--only=checks", f"--weights={tmp}"]
            with mock.patch.object(gate, "TMP", tmp), mock.patch.object(gate, "BINARY", sys.executable), \
                    mock.patch.object(gate, "design", fake_design), mock.patch.object(gate, "job_path", lambda job: job), \
                    mock.patch.object(gate.sys, "argv", argv):
                with self.assertRaises(SystemExit) as e:
                    gate.main()
            self.assertEqual(e.exception.code, 1)

    def test_designs_check_ignores_stale_sibling_campaign_files(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "config.json"), "w").write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()
            # Unrelated sibling file matching campaign*.pdb must not be counted as a design output.
            stale = os.path.join(tmp, "campaign-stale.pdb")
            with open(stale, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       9.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2      12.800   0.000   0.000  1.00  0.00           C\n")

            def write_chain(path, shift):
                with open(path, "w") as f:
                    f.write(f"ATOM      1  CA  ALA A   1    {shift:8.3f}   0.000   0.000  1.00  0.00           C\n")
                    f.write(f"ATOM      2  CA  ALA A   2    {shift + 3.8:8.3f}   0.000   0.000  1.00  0.00           C\n")

            def fake_design(bundle, job, out, *flags, metrics=None):
                gate.cleanup_outputs(out, metrics)
                if out.endswith("pair.pdb"):
                    with open(out, "w") as f:
                        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                        f.write("ATOM      2  CA  ALA B   1       3.800   0.000   0.000  1.00  0.00           C\n")
                    return "", 0
                if out.endswith("pair.cif"):
                    with open(out, "w") as f:
                        f.write("ATOM 1 C CA . ALA A 1 1 ? 0 0 0 1 0\n")
                        f.write("ATOM 2 C CA . ALA B 2 1 ? 3.8 0 0 1 0\n")
                    return "", 0
                if out.endswith("campaign.pdb"):
                    # Only write 2 files: must fail even though campaign-stale.pdb exists.
                    write_chain(out, 0.0)
                    write_chain(os.path.join(tmp, "campaign_2.pdb"), 1.0)
                    return "", 0
                with open(out, "w") as f:
                    for i in range(1, 73):
                        f.write(f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000   0.000  1.00  0.00           C\n")
                return "generated 72 residues, 72 atoms\n", 0

            argv = ["gate.py", "--only=checks", f"--weights={tmp}"]
            with mock.patch.object(gate, "TMP", tmp), mock.patch.object(gate, "BINARY", sys.executable), \
                    mock.patch.object(gate, "design", fake_design), mock.patch.object(gate, "job_path", lambda job: job), \
                    mock.patch.object(gate.sys, "argv", argv):
                with self.assertRaises(SystemExit) as e:
                    gate.main()
            self.assertEqual(e.exception.code, 1)

    def test_only_flag_rejects_empty_missing_and_duplicate_values(self):
        # parse_only() itself, and its own message: main() exits for many other reasons (no weights, no binary, a
        # failed case), so a SystemExit from main() cannot tell a refused --only from one that was let through.
        for bad_argv, why in (
            (["gate.py", "--only="], "invalid --only"),
            (["gate.py", "--only=,"], "invalid --only"),
            (["gate.py", "--only", "bogus"], "--only requires a value"),
            (["gate.py", "--only=fold", "--only=bogus"], "duplicate --only"),
        ):
            with self.assertRaisesRegex(SystemExit, why, msg=f"expected exit for {bad_argv}"):
                gate.parse_only(bad_argv)


    def test_glob_metacharacters_in_tmp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            bracket = os.path.join(tmp, "run[1]")
            sibling = os.path.join(tmp, "run1")
            os.makedirs(bracket)
            os.makedirs(sibling)
            b_pdb = os.path.join(bracket, "campaign_2.pdb")
            s_pdb = os.path.join(sibling, "campaign_2.pdb")
            b_met = os.path.join(bracket, "fold.metrics_2.json")
            s_met = os.path.join(sibling, "fold.metrics_2.json")
            for p in (b_pdb, s_pdb, b_met, s_met):
                open(p, "w").close()
            out = os.path.join(bracket, "campaign.pdb")
            met = os.path.join(bracket, "fold.metrics.json")
            self.assertEqual(gate.design_outputs(out), [b_pdb])
            gate.cleanup_outputs(out, met)
            self.assertFalse(os.path.exists(b_pdb))
            self.assertFalse(os.path.exists(b_met))
            self.assertTrue(os.path.exists(s_pdb))
            self.assertTrue(os.path.exists(s_met))

    def test_held_inclusive_decimal_tolerance_boundaries(self):
        for key, base, edge, beyond in (
            ("caca_mean", 3.80, 3.82, 3.821),
            ("caca_min", 3.80, 3.90, 3.901),
            ("motif_rmsd", 0.50, 0.55, 0.551),
        ):
            with self.subTest(key=key):
                self.assertTrue(gate.held({key: edge}, {key: base}))
                self.assertFalse(gate.held({key: beyond}, {key: base}))

    def test_cuda_baseline_resolved_on_non_metal(self):
        repo = HERE.parent
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        import gate_baseline
        for argv, want_write in ((["gate.py"], False), (["gate.py", "--write"], True)):
            with self.subTest(write=want_write):
                spec = importlib.util.spec_from_file_location("rfd4p_gate_cuda_check", HERE / "gate.py")
                assert spec is not None and spec.loader is not None
                mod = importlib.util.module_from_spec(spec)
                with mock.patch.object(sys, "argv", argv), \
                     mock.patch.object(sys, "platform", "linux"), \
                     mock.patch.object(gate_baseline, "cuda_baseline",
                                       return_value=str(HERE / "gate-baseline.h100.json")) as cb:
                    spec.loader.exec_module(mod)
                cb.assert_called_once_with(str(HERE), write=want_write)
                self.assertEqual(mod.BASELINE, str(HERE / "gate-baseline.h100.json"))

    def test_write_atomic_cleans_part_on_failure_and_preserves_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w") as f:
                f.write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()
            baseline = os.path.join(tmp, "baseline.json")
            before = json.dumps({"chains": {"atoms": 2, "residues": 2}}, indent=1) + "\n"
            with open(baseline, "w") as f:
                f.write(before)

            def fake_design(bundle, job, out, *flags, metrics=None):
                with open(out, "w") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                    f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                return "", 0

            argv = ["gate.py", "--write", "--only=chains", f"--weights={tmp}"]
            with mock.patch.object(gate, "BASELINE", baseline), mock.patch.object(gate, "TMP", tmp), \
                 mock.patch.object(gate, "BINARY", sys.executable), mock.patch.object(gate, "design", fake_design), \
                 mock.patch.object(gate, "job_path", lambda job: job), mock.patch.object(gate.sys, "argv", argv), \
                 mock.patch.object(gate.os, "replace", side_effect=OSError("disk full")), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(OSError):
                gate.main()
            with open(baseline) as f:
                self.assertEqual(f.read(), before)
            self.assertFalse(os.path.exists(baseline + ".part"))

    def test_write_only_non_baseline_arm_does_not_write_empty_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w") as f:
                f.write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()

            def write_chain(path, shift):
                with open(path, "w") as f:
                    f.write(f"ATOM      1  CA  ALA A   1    {shift:8.3f}   0.000   0.000  1.00  0.00           C\n")
                    f.write(f"ATOM      2  CA  ALA A   2    {shift + 3.8:8.3f}   0.000   0.000  1.00  0.00           C\n")

            def fake_design(bundle, job, out, *flags, metrics=None):
                gate.cleanup_outputs(out, metrics)
                if out.endswith("pair.pdb"):
                    with open(out, "w") as f:
                        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                        f.write("ATOM      2  CA  ALA B   1       3.800   0.000   0.000  1.00  0.00           C\n")
                    return "", 0
                if out.endswith("pair.cif"):
                    with open(out, "w") as f:
                        f.write("ATOM 1 C CA . ALA A 1 1 ? 0 0 0 1 0\n")
                        f.write("ATOM 2 C CA . ALA B 2 1 ? 3.8 0 0 1 0\n")
                    return "", 0
                if out.endswith("campaign.pdb"):
                    write_chain(out, 0.0)
                    write_chain(os.path.join(tmp, "campaign_2.pdb"), 1.0)
                    write_chain(os.path.join(tmp, "campaign_3.pdb"), 2.0)
                    return "", 0
                with open(out, "w") as f:
                    f.writelines(
                        f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000   0.000  1.00  0.00           C\n"
                        for i in range(1, 73)
                    )
                return "generated 72 residues, 72 atoms\n", 0

            missing = os.path.join(tmp, "gate-baseline.h100.json")
            argv = ["gate.py", "--write", "--only=checks", f"--weights={tmp}"]
            with mock.patch.object(gate, "BASELINE", missing), mock.patch.object(gate, "TMP", tmp), \
                 mock.patch.object(gate, "BINARY", sys.executable), mock.patch.object(gate, "design", fake_design), \
                 mock.patch.object(gate, "job_path", lambda job: job), mock.patch.object(gate.sys, "argv", argv), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(SystemExit) as e:
                gate.main()
            self.assertEqual(e.exception.code, 0)
            self.assertFalse(os.path.exists(missing))

            existing = os.path.join(tmp, "gate-baseline.existing.json")
            before = '{"fold": {"atoms": 1}}\n'
            with open(existing, "w") as f:
                f.write(before)
            with mock.patch.object(gate, "BASELINE", existing), mock.patch.object(gate, "TMP", tmp), \
                 mock.patch.object(gate, "BINARY", sys.executable), mock.patch.object(gate, "design", fake_design), \
                 mock.patch.object(gate, "job_path", lambda job: job), mock.patch.object(gate.sys, "argv", argv), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(SystemExit) as e:
                gate.main()
            self.assertEqual(e.exception.code, 0)
            with open(existing) as f:
                self.assertEqual(f.read(), before)

    def test_option_rejects_missing_empty_and_duplicate_values(self):
        with mock.patch.object(gate.sys, "argv", ["gate.py"]):
            self.assertEqual(gate.option("weights", "/default"), "/default")
        with mock.patch.object(gate.sys, "argv", ["gate.py", "--weights=/tmp/w"]):
            self.assertEqual(gate.option("weights", "/default"), "/tmp/w")
        for bad_argv, pattern in (
            (["gate.py", "--weights", "/tmp/w"], "requires a value"),
            (["gate.py", "--weights="], "requires a value"),
            (["gate.py", "--weights=/a", "--weights=/b"], "duplicate --weights"),
            (["gate.py", "--weights=/a", "--weights"], "duplicate --weights"),
        ):
            with self.subTest(argv=bad_argv), mock.patch.object(gate.sys, "argv", bad_argv), \
                 self.assertRaisesRegex(SystemExit, pattern):
                gate.option("weights", "")

    def test_non_ca_nan_inf_and_malformed_coords_fail_case_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid = os.path.join(tmp, "valid.pdb")
            with open(valid, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                f.write("HETATM    3  O   HOH B   1       5.000   1.000   2.000  1.00  0.00           O\n")
            sig_ok = gate.signature(valid, None)
            self.assertNotIn("coords", sig_ok)
            self.assertTrue(gate.held(sig_ok, {"residues": 3, "atoms": 3, "caca_mean": 3.8, "caca_min": 3.8}))

            bad_lines = (
                ("hetatm_nan", "HETATM    3  O   HOH B   1         nan   0.000   0.000  1.00  0.00           O\n"),
                ("sidechain_inf", "ATOM      3  CB  ALA A   1         inf   0.000   0.000  1.00  0.00           C\n"),
                ("hetatm_stars", "HETATM    3  C1  LIG B   1    ********   0.000   0.000  1.00  0.00           C\n"),
                ("ca_stars", "ATOM      3  CA  ALA A   3    ********   0.000   0.000  1.00  0.00           C\n"),
                ("truncated", "ATOM      3  CB  ALA A   1       1.000\n"),
            )
            with open(os.path.join(tmp, "config.json"), "w") as f:
                f.write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()
            for label, bad_line in bad_lines:
                with self.subTest(label=label):
                    pdb = os.path.join(tmp, f"{label}.pdb")
                    with open(pdb, "w") as f:
                        f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                        f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                        f.write(bad_line)
                    sig = gate.signature(pdb, None)
                    self.assertIn("coords", sig)
                    self.assertTrue(math.isnan(sig["coords"]))
                    self.assertFalse(gate.held(sig, {"residues": sig["residues"], "atoms": sig["atoms"]}))

                    baseline = os.path.join(tmp, f"base-{label}.json")

                    def fake_design(bundle, job, out, *flags, metrics=None, line=bad_line):
                        with open(out, "w") as f:
                            f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                            f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
                            f.write(line)
                        return "", 0

                    argv = ["gate.py", "--write", "--only=chains", f"--weights={tmp}"]
                    with mock.patch.object(gate, "BASELINE", baseline), mock.patch.object(gate, "TMP", tmp), \
                         mock.patch.object(gate, "BINARY", sys.executable), \
                         mock.patch.object(gate, "design", fake_design), \
                         mock.patch.object(gate, "job_path", lambda job: job), \
                         mock.patch.object(gate.sys, "argv", argv), \
                         contextlib.redirect_stdout(io.StringIO()), \
                         self.assertRaises(SystemExit) as e:
                        gate.main()
                    self.assertEqual(e.exception.code, 1)
                    self.assertFalse(os.path.exists(baseline))

    def test_checks_designs3_rejects_short_caca_step_and_non_ca_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "config.json"), "w") as f:
                f.write("{}")
            open(os.path.join(tmp, "w.bin.zst"), "w").close()

            def run_checks_with(campaign_writer):
                def fake_design(bundle, job, out, *flags, metrics=None):
                    gate.cleanup_outputs(out, metrics)
                    if out.endswith("pair.pdb"):
                        with open(out, "w") as f:
                            f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                            f.write("ATOM      2  CA  ALA B   1       3.800   0.000   0.000  1.00  0.00           C\n")
                        return "", 0
                    if out.endswith("pair.cif"):
                        with open(out, "w") as f:
                            f.write("ATOM 1 C CA . ALA A 1 1 ? 0 0 0 1 0\n")
                            f.write("ATOM 2 C CA . ALA B 2 1 ? 3.8 0 0 1 0\n")
                        return "", 0
                    if out.endswith("campaign.pdb"):
                        campaign_writer(out)
                        return "", 0
                    with open(out, "w") as f:
                        f.writelines(
                            f"ATOM  {i:5d}  CA  ALA A{i:4d}       0.000   0.000   0.000  1.00  0.00           C\n"
                            for i in range(1, 73)
                        )
                    return "generated 72 residues, 72 atoms\n", 0

                argv = ["gate.py", "--only=checks", f"--weights={tmp}"]
                with mock.patch.object(gate, "TMP", tmp), mock.patch.object(gate, "BINARY", sys.executable), \
                     mock.patch.object(gate, "design", fake_design), \
                     mock.patch.object(gate, "job_path", lambda job: job), \
                     mock.patch.object(gate.sys, "argv", argv), \
                     contextlib.redirect_stdout(io.StringIO()), \
                     self.assertRaises(SystemExit) as e:
                    gate.main()
                return e.exception.code

            def write_short_step(out):
                # Mean CA-CA is (2.5 + 5.1) / 2 = 3.8 A (within 3.4-4.1), but min step is 2.5 <= 2.8.
                for idx, path in enumerate((out, os.path.join(tmp, "campaign_2.pdb"), os.path.join(tmp, "campaign_3.pdb"))):
                    with open(path, "w") as f:
                        f.write(f"ATOM      1  CA  ALA A   1    {idx:8.3f}   0.000   0.000  1.00  0.00           C\n")
                        f.write(f"ATOM      2  CA  ALA A   2    {idx + 2.5:8.3f}   0.000   0.000  1.00  0.00           C\n")
                        f.write(f"ATOM      3  CA  ALA A   3    {idx + 7.6:8.3f}   0.000   0.000  1.00  0.00           C\n")

            self.assertEqual(run_checks_with(write_short_step), 1)

            def write_non_ca_nan(out):
                for idx, path in enumerate((out, os.path.join(tmp, "campaign_2.pdb"), os.path.join(tmp, "campaign_3.pdb"))):
                    with open(path, "w") as f:
                        f.write(f"ATOM      1  CA  ALA A   1    {idx:8.3f}   0.000   0.000  1.00  0.00           C\n")
                        f.write(f"ATOM      2  CA  ALA A   2    {idx + 3.8:8.3f}   0.000   0.000  1.00  0.00           C\n")
                        if idx == 2:
                            f.write("HETATM    3  O   HOH B   1         nan   0.000   0.000  1.00  0.00           O\n")

            self.assertEqual(run_checks_with(write_non_ca_nan), 1)


if __name__ == "__main__":
    unittest.main()
