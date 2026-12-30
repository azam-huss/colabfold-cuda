import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import designability


FAKE_SERVER = """import os, sys, time
jobs = sys.argv[1]
print("serving", flush=True)
while True:
    if os.path.exists(os.path.join(jobs, "~quit.job")):
        open(os.path.join(jobs, "quit_seen"), "w").write("yes")
        sys.exit(0)
    for name in sorted(os.listdir(jobs)):
        if name.endswith(".job") and not name.startswith("~"):
            stem = os.path.join(jobs, name[:-4])
            open(stem + ".log", "w").write("simulated fold failure\\n")
            open(stem + ".done", "w").write("1\\n")
            os.remove(os.path.join(jobs, name))
    time.sleep(0.01)
"""


class DesignabilityServerCleanupTests(unittest.TestCase):
    def test_failed_job_checks_exit_code_and_quits_resident_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "ef2")
            jobs = os.path.join(root, "jobs")
            os.makedirs(jobs)
            server_py = os.path.join(tmp, "fake_server.py")
            with open(server_py, "w") as f:
                f.write(FAKE_SERVER)
            design_pdb = os.path.join(tmp, "design.pdb")
            with open(design_pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")

            with self.assertRaises(RuntimeError) as ctx:
                designability.refold_designs(
                    [sys.executable, server_py, jobs],
                    root,
                    jobs,
                    [("off", 1, design_pdb)],
                    cwd=tmp,
                )
            self.assertIn("failed (exit 1", str(ctx.exception))
            self.assertTrue(os.path.exists(os.path.join(jobs, "quit_seen")))

    def test_relative_paths_resolve_to_absolute_for_repo_cwd_subprocesses(self):
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                seen = []

                def fake_run(cmd, cwd=None, **kw):
                    seen.append(cmd)
                    return subprocess.CompletedProcess(cmd, 1, "", "stop")

                argv = [
                    "designability.py", "rel-out", "64:1",
                    "--weights=rel-w", "--ef2-trunk=rel-trunk", "--ef2-tower=rel-tower",
                ]
                with mock.patch.object(designability.subprocess, "run", side_effect=fake_run), \
                        mock.patch.object(sys, "argv", argv):
                    with self.assertRaises(SystemExit):
                        designability.main()
                cmd = seen[0]
                for prefix in ("--job=", "--weights=", "--out="):
                    val = next(a.split("=", 1)[1] for a in cmd if a.startswith(prefix))
                    self.assertTrue(os.path.isabs(val), f"{prefix}{val}")
                job_val = next(a.split("=", 1)[1] for a in cmd if a.startswith("--job="))
                self.assertEqual(Path(job_val).parent, Path(td).resolve() / "rel-out")
            finally:
                os.chdir(old_cwd)

    def test_rmsd_rejects_empty_mismatched_and_nonfinite(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            designability.rmsd(np.zeros((0, 3)), np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            designability.rmsd(np.zeros((2, 0)), np.zeros((2, 0)))
        with self.assertRaises(ValueError):
            designability.rmsd(np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0]))
        with self.assertRaises(ValueError):
            designability.rmsd(pts, pts[:1])
        with self.assertRaises(ValueError):
            designability.rmsd(pts, np.array([[np.nan, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        with self.assertRaises(ValueError):
            designability.rmsd(pts, np.array([[np.inf, 0.0, 0.0], [1.0, 0.0, 0.0]]))
        huge = np.array([[1e200, 0.0, 0.0], [-1e200, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            designability.rmsd(huge, huge)
        shifted = pts + np.array([5.0, -3.0, 2.0])
        self.assertAlmostEqual(designability.rmsd(pts, shifted), 0.0, places=6)

    def test_refold_designs_startup_timeout_terminates_hung_server(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = os.path.join(tmp, "ef2")
            jobs = os.path.join(root, "jobs")
            os.makedirs(jobs)
            hung_py = os.path.join(tmp, "hung_server.py")
            with open(hung_py, "w") as f:
                f.write("import time\ntime.sleep(60)\n")
            design_pdb = os.path.join(tmp, "design.pdb")
            with open(design_pdb, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n")

            with self.assertRaises(RuntimeError) as ctx:
                designability.refold_designs(
                    [sys.executable, hung_py],
                    root,
                    jobs,
                    [("off", 1, design_pdb)],
                    cwd=tmp,
                    startup_timeout=0.05,
                )
            self.assertIn("did not start within", str(ctx.exception))

    def test_parse_spec_validation(self):
        self.assertEqual(designability.parse_spec("64:2,100:3"), [(64, 2), (100, 3)])
        for bad in ("100:0", "0:2", "-5:2", "100:-1", "100:2,100:3", "100", "100:2:3", "100:x", ""):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    designability.parse_spec(bad)

    def test_empty_arm_flag_omitted_and_stale_designs_cleaned_literally(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "run[1]"
            out_dir.mkdir()
            sibling = Path(td) / "run1"
            sibling.mkdir()
            stale_main = out_dir / "off-100.pdb"
            stale_extra = out_dir / "off-100_2.pdb"
            keep_longer = out_dir / "off-1000.pdb"
            keep_sibling = sibling / "off-100.pdb"
            for p in (stale_main, stale_extra, keep_longer, keep_sibling):
                p.write_text("STALE\n")

            seen = []

            def fake_run(cmd, cwd=None, **kw):
                seen.append((cmd, stale_main.exists(), stale_extra.exists()))
                return subprocess.CompletedProcess(cmd, 1, "", "stop")

            argv = ["designability.py", str(out_dir), "100:1", "--arm-flag="]
            with mock.patch.object(designability.subprocess, "run", side_effect=fake_run), \
                    mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    designability.main()

            cmd, main_existed, extra_existed = seen[0]
            self.assertNotIn("", cmd)
            self.assertFalse(main_existed)
            self.assertFalse(extra_existed)
            self.assertTrue(keep_longer.exists())
            self.assertTrue(keep_sibling.exists())


if __name__ == "__main__":
    unittest.main()
