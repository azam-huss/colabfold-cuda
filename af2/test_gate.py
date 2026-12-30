"""Pure-CPU unit tests for af2/gate.py guards."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load_gate():
    repo = HERE.parent
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import gate_baseline
    spec = importlib.util.spec_from_file_location("af2_gate_under_test", HERE / "gate.py")
    mod = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, "argv", [str(HERE / "gate.py")]), \
         mock.patch.object(gate_baseline, "cuda_baseline", return_value=str(HERE / "gate-baseline.json")), \
         mock.patch.object(gate_baseline, "baseline", return_value=str(HERE / "gate-baseline.json")):
        spec.loader.exec_module(mod)
    return mod


class Af2GateTests(unittest.TestCase):
    def setUp(self):
        self.gate = load_gate()

    def test_run_oracle_rejects_nan_even_with_valid_other_pass(self):
        out = (
            "  evoformer block 0 pair       relRMS 1.000e-06\n"
            "  evoformer pair               relRMS 2.000e-06\n"
            "  atom37 positions             relRMS 3.000e-06\n"
            "  atom37 positions             relRMS nan\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            with mock.patch.object(
                self.gate.subprocess, "run",
                return_value=subprocess.CompletedProcess(["cf-af2"], 0, out, ""),
            ):
                got, err = self.gate.run_oracle("data-x", 2, "w", fast=False, per_pass=False)
        self.assertIsNone(got)
        self.assertIsNotNone(err)
        self.assertIn("nan", err)

    def test_run_fold_checks_score_returncode_and_empty_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            pdb = Path(tmp) / "6mrr.pdb"

            def fake_fail_with_rmsd(cmd, **kwargs):
                if cmd[0].endswith("cf-af2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500\n1 passes, 12.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 2, "CA RMSD 0.40 A\n", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_fail_with_rmsd):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)

            def fake_fail_empty(cmd, **kwargs):
                if cmd[0].endswith("cf-af2"):
                    pdb.write_text("END\n", encoding="utf-8")
                    return subprocess.CompletedProcess(cmd, 0, "mean pLDDT 90.00 pTM 0.8500\n1 passes, 12.0 ms\n", "")
                return subprocess.CompletedProcess(cmd, 1, "", "")

            with mock.patch.object(self.gate.subprocess, "run", side_effect=fake_fail_empty):
                got = self.gate.run_fold("6mrr", [], ["ref.pdb"])
            self.assertIn("error", got)
            self.assertIn("exit 1", got["error"])

    def test_main_handles_none_ms_and_exact_plddt_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            # 64.01 - 63.51 == 0.5000000000000071 in IEEE 754 float64
            baseline.write_text(json.dumps({"6mrr": {"rmsd": 10.000, "plddt": 63.51, "ptm": "0.8000"}}), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            got = {"rmsd": 10.100, "plddt": 64.01, "ptm": "0.8000", "ms": None}
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr"]), \
                 mock.patch.object(self.gate, "run_fold", return_value=got):
                self.gate.main()

    def test_write_does_not_overwrite_baseline_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = {"6mrr": {"rmsd": 1.0, "plddt": 90.0, "ptm": "0.8000"}}
            baseline.write_text(json.dumps(original), encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            with mock.patch.object(sys, "argv", ["gate.py", "--only=6mrr", "--write"]), \
                 mock.patch.object(self.gate, "run_fold", return_value={"error": "failed"}):
                with self.assertRaises(SystemExit) as cm:
                    self.gate.main()
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(json.loads(baseline.read_text(encoding="utf-8")), original)

    def test_write_only_non_fold_arm_does_not_write_empty_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            missing = Path(tmp) / "gate-baseline.h100.json"
            self.gate.BASELINE = str(missing)

            def fake_refusal(cmd, **kwargs):
                if any("--model=model_3_ptm" in a for a in cmd):
                    return subprocess.CompletedProcess(cmd, 1, "", "no template embedder")
                return subprocess.CompletedProcess(cmd, 1, "", "at most four template slots")

            with mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=refusals"]), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_refusal), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertFalse(missing.exists())

            existing = Path(tmp) / "gate-baseline.existing.json"
            original = '{"6mrr": {"plddt": 90.0, "ptm": "0.8000", "rmsd": 1.0}}\n'
            existing.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(existing)
            with mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=refusals"]), \
                 mock.patch.object(self.gate.subprocess, "run", side_effect=fake_refusal), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.gate.main()
            self.assertEqual(existing.read_text(encoding="utf-8"), original)

    def test_write_cleans_part_on_serialization_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "gate-baseline.json"
            original = '{"6mrr": {"plddt": 90.0, "ptm": "0.8000", "rmsd": 1.0}}\n'
            baseline.write_text(original, encoding="utf-8")
            self.gate.BASELINE = str(baseline)
            got = {"rmsd": 1.0, "plddt": float("nan"), "ptm": "0.8000", "ms": 10.0}
            with mock.patch.object(sys, "argv", ["gate.py", "--write", "--only=6mrr"]), \
                 mock.patch.object(self.gate, "run_fold", return_value=got), \
                 contextlib.redirect_stdout(io.StringIO()), \
                 self.assertRaises(ValueError):
                self.gate.main()
            self.assertEqual(baseline.read_text(encoding="utf-8"), original)
            self.assertFalse(Path(str(baseline) + ".part").exists())

    def test_multi_arm_startup_timeout_reaps_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.gate.TMP = tmp
            for name in ("6mrr", "5caj-seq-model3"):
                (Path(tmp) / f"{name}.pdb").write_text(
                    "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n",
                    encoding="utf-8",
                )

            class HungProc:
                def __init__(self):
                    self.rc = None
                    self.killed = False
                    self.waits = []
                def poll(self):
                    return self.rc
                def wait(self, timeout=None):
                    self.waits.append(timeout)
                    if timeout is not None:
                        raise subprocess.TimeoutExpired(["cf-af2"], timeout)
                    self.rc = -9
                    return -9
                def kill(self):
                    self.killed = True

            proc = HungProc()
            import served
            with mock.patch.object(served, "weights", return_value=["/fake/w"]), \
                 mock.patch.object(self.gate.subprocess, "run",
                                   return_value=subprocess.CompletedProcess(["feat"], 0, "", "")), \
                 mock.patch.object(self.gate.subprocess, "Popen", return_value=proc):
                problems = self.gate.multi_arm(startup_timeout=0.05)
            self.assertEqual(len(problems), 1)
            self.assertIn("did not start", problems[0])
            self.assertTrue(proc.killed)
            self.assertEqual(proc.waits, [60, None])

    def test_multi_arm_handles_corrupt_done_missing_output_compare_error_and_valid(self):
        import served
        for mode, expect_substr in (
            ("corrupt_done", "invalid exit status"),
            ("missing_output", "missing output"),
            ("compare_oserror", "disk error"),
            ("valid", None),
        ):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                self.gate.TMP = tmp
                atom = "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
                for name in ("6mrr", "5caj-seq-model3"):
                    (Path(tmp) / f"{name}.pdb").write_text(atom, encoding="utf-8")

                def fake_popen(cmd, cwd=None, stdout=None, stderr=None, cur_mode=mode, cur_atom=atom, cur_tmp=tmp):
                    assert stdout is not None
                    stdout.write("lane0: serving \nlane1: serving \n")
                    stdout.flush()
                    root = Path(cur_tmp) / "multi"
                    for k, name in enumerate(("6mrr", "5caj-seq-model3")):
                        done = root / f"jobs-{k}" / "000.done"
                        if cur_mode == "corrupt_done" and k == 0:
                            done.write_text("not-an-int\n", encoding="utf-8")
                        else:
                            done.write_text("0\n", encoding="utf-8")
                            if not (cur_mode == "missing_output" and k == 0):
                                (root / f"{name}.pdb").write_text(cur_atom, encoding="utf-8")
                    return mock.Mock(poll=lambda: None, wait=lambda *a: 0)

                def fake_run(cmd, **kwargs):
                    if "--multi" in cmd:
                        return subprocess.CompletedProcess(cmd, 1, "", "unknown flag")
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                cmp_patch = (
                    mock.patch.object(served, "compare", side_effect=OSError("disk error"))
                    if mode == "compare_oserror"
                    else mock.patch.object(served, "compare", return_value=(0.0, 0.0))
                )
                with mock.patch.object(served, "weights", return_value=["/fake/w"]), \
                     mock.patch.object(self.gate.subprocess, "run", side_effect=fake_run), \
                     mock.patch.object(self.gate.subprocess, "Popen", side_effect=fake_popen), \
                     cmp_patch, contextlib.redirect_stdout(io.StringIO()):
                    problems = self.gate.multi_arm(startup_timeout=5)
                if expect_substr is None:
                    self.assertEqual(problems, [])
                else:
                    self.assertTrue(any(expect_substr in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
