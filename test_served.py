"""Pure-CPU unit tests for served.py lifecycle, reap, startup timeout, and edge cases."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import served


class ServedTests(unittest.TestCase):
    def test_empty_cases_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p_srv = served.served("af3", ["cf-af3"], [], tmp)
            self.assertTrue(p_srv)
            p_bat = served.batched("af3", ["cf-af3"], [], tmp)
            self.assertTrue(p_bat)
            self.assertGreater(served.batch_arm("af3", [], tmp), 0)

    def test_split_hands_a_featuriser_only_what_it_reads(self):
        flags = ["--model=m", "--sequence=ACD", "--seed=1", "--recycles=0", "--samples=5"]
        with tempfile.NamedTemporaryFile() as ccd, mock.patch.object(served, "CCD", ccd.name):
            got = {port: served.split(flags, port) for port in served.FEATURISER_TOO}
        for port, own in (("af3", ["--seed=1"]), ("af2", ["--seed=1", "--recycles=0"]), ("ef2", []), ("bioemu2", [])):
            dictionary = [] if port == "af2" else [f"--ccd={ccd.name}"]
            self.assertEqual(got[port][0], ["--sequence=ACD", *own, *dictionary])
            self.assertEqual(got[port][1], ["--seed=1", "--recycles=0", "--samples=5"])

    def test_split_preserves_explicit_ccd_without_appending_default(self):
        flags = ["--model=m", "--sequence=ACD", "--ccd=/custom/components.cif", "--seed=1"]
        with tempfile.NamedTemporaryFile() as ccd, mock.patch.object(served, "CCD", ccd.name):
            for port in served.FEATURISER_TOO:
                inputs, fold = served.split(flags, port)
                ccd_flags = [f for f in inputs if f.startswith("--ccd=")]
                self.assertEqual(ccd_flags, ["--ccd=/custom/components.cif"], port)
                self.assertNotIn(f"--ccd={ccd.name}", inputs)
                self.assertEqual(fold, ["--seed=1"])

    def test_compare_reports_non_finite_coordinates(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.pdb")
            warm = os.path.join(tmp, "warm.pdb")
            with open(cold, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2       3.800   0.000   0.000  1.00  0.00           C\n")
            with open(warm, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
                f.write("ATOM      2  CA  ALA A   2         nan   0.000   0.000  1.00  0.00           C\n")
            got = served.compare(cold, warm)
            self.assertIsInstance(got, str)
            self.assertIn("non-finite", got)

    def test_served_reaps_killed_server_and_times_out_startup(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.pdb")
            with open(cold, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")

            class HungProc:
                def __init__(self, *args, **kwargs):
                    self.rc = None
                    self.killed = False
                    self.waits = []

                def poll(self):
                    return self.rc

                def wait(self, timeout=None):
                    self.waits.append(timeout)
                    if timeout is not None:
                        raise subprocess.TimeoutExpired(["cf-af3"], timeout)
                    self.rc = -9
                    return self.rc

                def kill(self):
                    self.killed = True

            proc_holder = []

            def fake_popen(*args, **kwargs):
                p = HungProc(*args, **kwargs)
                proc_holder.append(p)
                return p

            ok_feat = subprocess.CompletedProcess(["feat"], 0, "", "")
            with mock.patch.object(served.subprocess, "run", return_value=ok_feat), \
                    mock.patch.object(served.subprocess, "Popen", side_effect=fake_popen):
                problems = served.served("af3", ["cf-af3"], [("c1", ["feat", "{dir}"], [], cold)], tmp, startup_timeout=0.05)

            self.assertEqual(len(problems), 1)
            self.assertIn("did not start", problems[0])
            self.assertEqual(len(proc_holder), 1)
            self.assertTrue(proc_holder[0].killed)
            self.assertEqual(proc_holder[0].waits, [60, None])
            self.assertEqual(proc_holder[0].poll(), -9)

    def test_served_checks_shutdown_after_successful_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = Path(tmp) / "cold.pdb"
            cold.touch()

            def start(cmd, stdout, **kwargs):
                stdout.write("serving\n")
                stdout.flush()
                jobs = Path(cmd[-1].split("=", 1)[1])
                for i in range(2):
                    (jobs / f"{i:03d}.done").write_text("0\n")
                    (jobs.parent / f"case-{i}.pdb").touch()
                return proc

            for status, wait, expected in ((None, [0], None), (23, [], "23"), (None, [17], "17"),
                                           (None, [subprocess.TimeoutExpired("server", 60), -9], "timeout")):
                with self.subTest(expected=expected):
                    proc = mock.Mock()
                    proc.poll.return_value = status
                    proc.wait.side_effect = wait
                    with mock.patch.object(served.subprocess, "run", return_value=mock.Mock(returncode=0)), \
                            mock.patch.object(served.subprocess, "Popen", side_effect=start), \
                            mock.patch.object(served, "check_outputs", return_value=("ok", [])):
                        problems = served.served("af3", ["server"], [("case", ["feat"], [], cold)], tmp)
                    if expected is None:
                        self.assertEqual(problems, [])
                    else:
                        self.assertEqual(len(problems), 1)
                        self.assertIn(expected, problems[0])
                    if expected == "timeout":
                        proc.kill.assert_called_once_with()
                        self.assertEqual(proc.wait.call_args_list, [mock.call(60), mock.call()])

    def test_served_handles_corrupt_done_file_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.pdb")
            with open(cold, "w") as f:
                f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")

            class FakeProc:
                def __init__(self, cmd, cwd=None, stdout=None, stderr=None):
                    self.rc = None
                    stdout.write("serving\n")
                    stdout.flush()
                    jobs_dir = [a.split("=", 1)[1] for a in cmd if a.startswith("--serve=")][0]
                    for k in (0, 1):
                        (Path(jobs_dir) / f"{k:03d}.done").touch()

                def poll(self):
                    return self.rc

                def wait(self, timeout=None):
                    self.rc = 0
                    return 0

                def kill(self):
                    self.rc = -9

            ok_feat = subprocess.CompletedProcess(["feat"], 0, "", "")
            with mock.patch.object(served.subprocess, "run", return_value=ok_feat), \
                    mock.patch.object(served.subprocess, "Popen", side_effect=FakeProc):
                problems = served.served("af3", ["cf-af3"], [("c1", ["feat", "{dir}"], [], cold)], tmp)

            self.assertEqual(len(problems), 2)
            self.assertTrue(all("invalid exit status" in p for p in problems))

    def test_cif_atoms_terminators_and_column_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            cif = os.path.join(tmp, "ok.cif")
            with open(cif, "w") as f:
                f.write(
                    "DATA_test\n"
                    "LOOP_\n"
                    "_atom_site.group_PDB\n"
                    "_atom_site.label_atom_id\n"
                    "_atom_site.label_comp_id\n"
                    "_atom_site.label_asym_id\n"
                    "_atom_site.auth_seq_id\n"
                    "_atom_site.Cartn_x\n"
                    "_atom_site.Cartn_y\n"
                    "_atom_site.Cartn_z\n"
                    "ATOM CA ALA A 1 1.0 2.0 3.0\n"
                    "STOP_\n"
                    "GLOBAL_\n"
                    "SAVE_frame\n"
                    "ATOM CA GLY A 2 4.0 5.0 6.0\n"
                )
            rows = served.atoms(cif)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0], (("CA", "ALA", "A", "1"), 1.0, 2.0, 3.0))

            extra = os.path.join(tmp, "extra.cif")
            with open(extra, "w") as f:
                f.write(
                    "data_bad\n"
                    "loop_\n"
                    "_atom_site.group_PDB\n"
                    "_atom_site.Cartn_x\n"
                    "_atom_site.Cartn_y\n"
                    "_atom_site.Cartn_z\n"
                    "ATOM 1.0 2.0 3.0 EXTRA\n"
                )
            with self.assertRaisesRegex(ValueError, "malformed _atom_site row"):
                served.atoms(extra)

    def test_primary_confidence_parity_and_suffixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cold = os.path.join(tmp, "cold.CIF")
            warm = os.path.join(tmp, "warm.pdb")
            for path in (cold, warm):
                with open(path, "w") as f:
                    f.write("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")
            # Uppercase .CIF is part of the stem and the native writer emits PDB.
            self.assertEqual(served._split_ext(cold), (cold, ""))
            suffix = "_confidences.json"
            with open(warm[:-4] + suffix, "w") as f:
                f.write("{}")
            self.assertTrue(served.check_outputs("af3", [], cold, warm)[1])
            with open(cold + suffix, "w") as f:
                f.write("{}")
            with mock.patch.object(served.json, "load", side_effect=AssertionError("full matrix parsed")):
                self.assertEqual(served.check_outputs("af3", [], cold, warm)[1], [])
            with open(cold + suffix, "w") as f:
                f.write("{ }")
            self.assertIn(suffix + " differs from its cold fold", served.check_outputs("af3", [], cold, warm)[1])

    def test_server_and_job_counts(self):
        # Keep paths for the comparisons so the expected set is visible even if a file is missing.
        def paths(server, job):
            with mock.patch.object(served, "compare", return_value=(0., 0.)) as cmp, \
                    mock.patch.object(served.os.path, "exists", return_value=False):
                _, errors = served.check_outputs("af3", [*job, "--confidence=none"], "c.pdb", "s.pdb", server)
                self.assertEqual(errors, [])
                return [call.args[0] for call in cmp.call_args_list]

        self.assertEqual(paths(["--samples=2", "--seeds=1,2"], ["--defaults", "--seed=4"]),
                         ["c.pdb", "c_sample0.pdb", "c_sample1.pdb"])
        self.assertEqual(paths(["--samples=3"], ["--samples=1", "--seeds=3,4", "--seed=9"]),
                         ["c.pdb", "c_seed3_sample0.pdb", "c_seed4_sample0.pdb"])
        self.assertEqual(paths(["--family=boltz2"], ["--defaults"]), ["c.pdb"])
        self.assertEqual(paths([], ["--af3-defaults"]), ["c.pdb"] + [f"c_sample{k}.pdb" for k in range(5)])

    def test_relative_tmp_resolves_to_absolute_for_repo_cwd_subprocesses(self):
        with tempfile.TemporaryDirectory() as td:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                cold = Path(td) / "cold.pdb"
                cold.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n")

                batch_cmds = []

                def fake_batch_run(cmd, cwd=None, **kw):
                    batch_cmds.append(cmd)
                    return subprocess.CompletedProcess(cmd, 1, "", "stop")

                with mock.patch.object(served.subprocess, "run", side_effect=fake_batch_run):
                    served.batched("af3", ["cf-af3"], [("c1", [], str(cold))], "rel-tmp")
                batch_arg = next(a.split("=", 1)[1] for a in batch_cmds[0] if a.startswith("--batch="))
                self.assertTrue(os.path.isabs(batch_arg), batch_arg)
                self.assertEqual(Path(batch_arg).parent.parent, Path(td).resolve() / "rel-tmp")

                feat_cmds, serve_cmds = [], []

                def fake_feat_run(cmd, cwd=None, **kw):
                    feat_cmds.append(cmd)
                    return subprocess.CompletedProcess(cmd, 0, "", "")

                def fake_popen(cmd, cwd=None, stdout=None, **kw):
                    serve_cmds.append(cmd)
                    return mock.Mock(poll=lambda: 1, wait=lambda *a: 1)

                with mock.patch.object(served.subprocess, "run", side_effect=fake_feat_run), \
                        mock.patch.object(served.subprocess, "Popen", side_effect=fake_popen):
                    served.served("af3", ["cf-af3"], [("c1", ["feat", "{dir}"], [], str(cold))], "rel-tmp")
                self.assertTrue(os.path.isabs(feat_cmds[0][1]), feat_cmds[0])
                serve_arg = next(a.split("=", 1)[1] for a in serve_cmds[0] if a.startswith("--serve="))
                self.assertTrue(os.path.isabs(serve_arg), serve_arg)
                self.assertEqual(Path(serve_arg).parent.parent, Path(td).resolve() / "rel-tmp")
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
