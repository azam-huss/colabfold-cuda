"""Pure-CPU unit tests for dev/fastcc/setup.sh argument validation and arch normalization.

Run from the repository root: python3 -m unittest dev/fastcc/test_setup.py
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[2]
SETUP_SH = REPO / "dev" / "fastcc" / "setup.sh"


def _find_bash():
    if os.name == "nt":
        candidates = [
            Path(r"C:\Program Files\Git\bin\bash.exe"),
            Path(r"C:\Program Files\Git\usr\bin\bash.exe"),
        ]
        git = shutil.which("git")
        if git:
            git_root = Path(git).resolve().parents[1]
            candidates.extend([git_root / "bin" / "bash.exe", git_root / "usr" / "bin" / "bash.exe"])
        for cand in candidates:
            if cand.is_file():
                return str(cand)
        found = shutil.which("bash")
        if found and "system32" not in found.lower():
            return found
        return None
    return shutil.which("bash")


def _to_shell_path(bash, path):
    p = str(path)
    if os.name != "nt":
        return p
    r = subprocess.run([bash, "-c", 'cygpath -u "$1"', "_", p], capture_output=True, text=True, check=True)
    return r.stdout.strip()


class FastccSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = _find_bash()
        if not cls.bash:
            raise unittest.SkipTest("bash not found")
        cls.setup_sh = _to_shell_path(cls.bash, SETUP_SH)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.tmp_sh = _to_shell_path(self.bash, self.tmp)
        self.tmpdir = self.tmp / "tmp"
        self.tmpdir.mkdir()
        self.tmpdir_sh = _to_shell_path(self.bash, self.tmpdir)
        self.cuda1 = self._make_fake_cuda("cuda1")
        self.cuda1_bin_sh = _to_shell_path(self.bash, self.cuda1 / "bin")

    def _make_fake_cuda(self, name):
        root = self.tmp / name
        (root / "bin").mkdir(parents=True)
        (root / "lib64").mkdir()
        (root / "extras" / "CUPTI" / "include").mkdir(parents=True)
        nvcc = root / "bin" / "nvcc"
        nvcc.write_text("#!/bin/sh\necho fake-nvcc\n", encoding="utf-8", newline="\n")
        ptxas = root / "bin" / "ptxas"
        ptxas.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8", newline="\n")
        if os.name != "nt":
            nvcc.chmod(0o755)
            ptxas.chmod(0o755)
        return root

    def _run_bash(self, script, extra_path=None, cwd=None):
        env = dict(os.environ)
        for k in list(env):
            if k.startswith("FASTCC_"):
                del env[k]
        env["TMPDIR"] = self.tmpdir_sh
        prefix = extra_path if extra_path is not None else self.cuda1_bin_sh
        full_script = f'export PATH="{prefix}:$PATH"\n{script}'
        return subprocess.run(
            [self.bash, "-c", full_script],
            capture_output=True,
            text=True,
            cwd=str(cwd or self.tmp),
            env=env,
            timeout=30,
        )

    def test_missing_and_empty_cache_dir_rejected(self):
        workdir = self.tmp / "empty_cwd"
        workdir.mkdir()
        for label, call in (
            ("missing $1", f'source "{self.setup_sh}"'),
            ("empty $1", f'source "{self.setup_sh}" ""'),
            ("empty $1 with arch", f'source "{self.setup_sh}" "" 90'),
            ("too many args", f'source "{self.setup_sh}" "{self.tmp_sh}/cache" 90 extra'),
        ):
            with self.subTest(case=label):
                r = self._run_bash(
                    f"""
set -u
orig_path="$PATH"
rc=0
{call} || rc=$?
if [ "$rc" -eq 0 ]; then
  echo "UNEXPECTED_OK"
  exit 0
fi
[ "$PATH" = "$orig_path" ] || {{ echo "PATH_MUTATED"; exit 99; }}
[ -z "${{FASTCC_DIR:-}}" ] || {{ echo "FASTCC_DIR_SET"; exit 98; }}
[ -z "${{FASTCC_BIN:-}}" ] || {{ echo "FASTCC_BIN_SET"; exit 97; }}
[ -z "${{FASTCC_REAL:-}}" ] || {{ echo "FASTCC_REAL_SET"; exit 96; }}
exit "$rc"
""",
                    cwd=workdir,
                )
                self.assertNotEqual(r.returncode, 0, f"{label} should fail: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertNotIn("UNEXPECTED_OK", r.stdout)
                self.assertNotIn("unbound variable", r.stderr)
                self.assertIn("usage:", r.stderr.lower())
                self.assertEqual(list(workdir.iterdir()), [], "failed setup must not pollute cwd")

        # Direct execution (not sourced) should also exit non-zero cleanly without bash 'return' warning.
        r_exec = subprocess.run(
            [self.bash, self.setup_sh],
            capture_output=True,
            text=True,
            cwd=str(workdir),
            timeout=30,
        )
        self.assertNotEqual(r_exec.returncode, 0)
        self.assertNotIn("can only `return'", r_exec.stderr)
        self.assertNotIn("can only 'return'", r_exec.stderr)
        self.assertIn("usage:", r_exec.stderr.lower())

    def test_valid_archs_normalize_fake_nvidia_smi(self):
        cases = [
            ("75", "7.5"),
            ("80", "8.0"),
            ("86", "8.6"),
            ("89", "8.9"),
            ("90", "9.0"),
            ("90a", "9.0"),
            ("sm_90", "9.0"),
            ("sm_90a", "9.0"),
            ("9.0", "9.0"),
            ("100", "10.0"),
            ("100a", "10.0"),
            ("100f", "10.0"),
            ("sm_100a", "10.0"),
            ("10.0", "10.0"),
            ("120", "12.0"),
            ("120a", "12.0"),
            ("120f", "12.0"),
            ("sm_120a", "12.0"),
            ("12.0", "12.0"),
            ("121a", "12.1"),
            ("12.1", "12.1"),
        ]
        for arch, expected in cases:
            with self.subTest(arch=arch):
                r = self._run_bash(
                    f"""
set -eu
source "{self.setup_sh}" "{self.tmp_sh}/cache_{arch}" "{arch}"
[ "$(command -v nvcc)" = "$FASTCC_BIN/nvcc" ]
[ "$(command -v nvidia-smi)" = "$FASTCC_BIN/nvidia-smi" ]
cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)
other=$(nvidia-smi -L)
printf 'CAP=%s\\nOTHER=%s\\n' "$cap" "$other"
"""
                )
                self.assertEqual(r.returncode, 0, f"arch={arch} failed: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertIn(f"CAP={expected}\n", r.stdout)
                self.assertIn("OTHER=\n", r.stdout)

    def test_omitted_or_empty_arch_creates_no_fake_nvidia_smi(self):
        for label, extra_arg in (("omitted", ""), ("empty", ' ""')):
            with self.subTest(case=label):
                r = self._run_bash(
                    f"""
set -eu
source "{self.setup_sh}" "{self.tmp_sh}/cache_no_arch"{extra_arg}
[ "$(command -v nvcc)" = "$FASTCC_BIN/nvcc" ]
[ ! -e "$FASTCC_BIN/nvidia-smi" ]
"""
                )
                self.assertEqual(r.returncode, 0, f"{label} failed: stdout={r.stdout!r} stderr={r.stderr!r}")

        # Re-sourcing without arch after sourcing with arch removes fake nvidia-smi from FASTCC_BIN.
        r_resrc = self._run_bash(
            f"""
set -eu
source "{self.setup_sh}" "{self.tmp_sh}/cache_re" 90a
old_bin="$FASTCC_BIN"
[ -x "$old_bin/nvidia-smi" ]
source "{self.setup_sh}" "{self.tmp_sh}/cache_re"
[ "$FASTCC_BIN" != "$old_bin" ]
[ ! -e "$FASTCC_BIN/nvidia-smi" ]
case ":$PATH:" in *":$old_bin:"*) echo "OLD_BIN_STILL_ON_PATH"; exit 1 ;; esac
"""
        )
        self.assertEqual(r_resrc.returncode, 0, f"re-source failed: stdout={r_resrc.stdout!r} stderr={r_resrc.stderr!r}")

    def test_invalid_archs_rejected_without_mutating_state(self):
        bad_archs = [
            "abc",
            "9",
            "9.0.1",
            "90b",
            "12.34",
            "90aa",
            "sm_9.0",
            "9.0a",
            "0",
            "00",
            "0.0",
            "1234",
            "90;echo_pwn",
        ]
        for bad in bad_archs:
            with self.subTest(bad=bad):
                r = self._run_bash(
                    f"""
set -u
source "{self.setup_sh}" "{self.tmp_sh}/good_cache" 80 || exit 90
snap_path="$PATH"
snap_dir="$FASTCC_DIR"
snap_bin="$FASTCC_BIN"
snap_real="$FASTCC_REAL"
rc=0
source "{self.setup_sh}" "{self.tmp_sh}/bad_cache" '{bad}' || rc=$?
if [ "$rc" -eq 0 ]; then
  echo "UNEXPECTED_OK"
  exit 0
fi
[ "$PATH" = "$snap_path" ] || {{ echo "PATH_MUTATED"; exit 99; }}
[ "$FASTCC_DIR" = "$snap_dir" ] || {{ echo "DIR_MUTATED"; exit 98; }}
[ "$FASTCC_BIN" = "$snap_bin" ] || {{ echo "BIN_MUTATED"; exit 97; }}
[ "$FASTCC_REAL" = "$snap_real" ] || {{ echo "REAL_MUTATED"; exit 96; }}
[ ! -e "{self.tmp_sh}/bad_cache" ] || {{ echo "BAD_CACHE_CREATED"; exit 95; }}
exit "$rc"
"""
                )
                self.assertNotEqual(r.returncode, 0, f"bad={bad!r} should fail: stdout={r.stdout!r} stderr={r.stderr!r}")
                self.assertNotIn("UNEXPECTED_OK", r.stdout)
                self.assertNotIn("MUTATED", r.stdout)
                self.assertNotIn("BAD_CACHE_CREATED", r.stdout)
                self.assertIn("invalid arch", r.stderr.lower())

    def test_cache_dir_with_spaces_and_relative_path(self):
        r = self._run_bash(
            f"""
set -eu
source "{self.setup_sh}" "{self.tmp_sh}/my cache dir" 90a
[ -d "{self.tmp_sh}/my cache dir" ]
[ "$FASTCC_DIR" = "{self.tmp_sh}/my cache dir" ]
[ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)" = "9.0" ]

cd "{self.tmp_sh}"
source "{self.setup_sh}" "rel cache dir" 120a
[ -d "{self.tmp_sh}/rel cache dir" ]
[ "$FASTCC_DIR" = "{self.tmp_sh}/rel cache dir" ]
[ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)" = "12.0" ]

mkdir -p "{self.tmp_sh}/old_dir" "{self.tmp_sh}/cur_dir"
cd "{self.tmp_sh}/old_dir"
cd "{self.tmp_sh}/cur_dir"
source "{self.setup_sh}" "-" 80
[ -d "{self.tmp_sh}/cur_dir/-" ]
[ "$FASTCC_DIR" = "{self.tmp_sh}/cur_dir/-" ]
[ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)" = "8.0" ]
"""
        )
        self.assertEqual(r.returncode, 0, f"spaces test failed: stdout={r.stdout!r} stderr={r.stderr!r}")

    def test_resourcing_picks_up_new_nvcc_and_leaves_no_temp_vars(self):
        cuda2 = self._make_fake_cuda("cuda2")
        cuda2_bin_sh = _to_shell_path(self.bash, cuda2 / "bin")
        r = self._run_bash(
            f"""
set -eu
source "{self.setup_sh}" "{self.tmp_sh}/c1"
first_real="$FASTCC_REAL"
first_bin="$FASTCC_BIN"
export PATH="{cuda2_bin_sh}:$PATH"
source "{self.setup_sh}" "{self.tmp_sh}/c2"
[ "$FASTCC_REAL" != "$first_real" ]
case "$FASTCC_REAL" in */cuda2/bin/nvcc) ;; *) echo "WRONG_REAL=$FASTCC_REAL"; exit 1 ;; esac
case ":$PATH:" in *":$first_bin:"*) echo "OLD_BIN_LEFT"; exit 1 ;; esac
[ -z "${{_r:-}}" ] && [ -z "${{_w:-}}" ] && [ -z "${{_fastcc_cc:-}}" ]

# Glob metacharacters in FASTCC_BIN must be matched literally when stripping PATH.
export FASTCC_BIN="/fake/bin[1]/*glob"
export PATH="$FASTCC_BIN:/fake/bin1/xglob:$FASTCC_BIN:$PATH"
source "{self.setup_sh}" "{self.tmp_sh}/c3"
case ":$PATH:" in *":/fake/bin[1]/*glob:"*) echo "GLOB_BIN_LEFT"; exit 1 ;; esac
case ":$PATH:" in *":/fake/bin1/xglob:"*) ;; *) echo "UNRELATED_PATH_STRIPPED"; exit 1 ;; esac
"""
        )
        self.assertEqual(r.returncode, 0, f"re-source nvcc switch failed: stdout={r.stdout!r} stderr={r.stderr!r}")

    def test_missing_nvcc_fails_cleanly_without_mutating_state(self):
        r = self._run_bash(
            f"""
set -u
export PATH="/usr/bin:/bin"
if command -v nvcc >/dev/null 2>&1; then
  echo "SKIP_SYSTEM_NVCC"
  exit 0
fi
orig_path="$PATH"
rc=0
source "{self.setup_sh}" "{self.tmp_sh}/no_nvcc_cache" 90 || rc=$?
if [ "$rc" -eq 0 ]; then
  echo "UNEXPECTED_OK"
  exit 0
fi
[ "$PATH" = "$orig_path" ] || {{ echo "PATH_MUTATED"; exit 99; }}
[ -z "${{FASTCC_DIR:-}}" ] || {{ echo "FASTCC_DIR_SET"; exit 98; }}
exit "$rc"
""",
            extra_path="/usr/bin",
        )
        # Only skip if system nvcc was genuinely present in /usr/bin:/bin.
        if r.returncode == 0 and r.stdout.strip() == "SKIP_SYSTEM_NVCC":
            self.skipTest("system nvcc present in /usr/bin:/bin")
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("UNEXPECTED_OK", r.stdout)
        self.assertIn("nvcc not found", r.stderr)

    def test_zsh_source_if_available(self):
        zsh = shutil.which("zsh")
        if not zsh:
            self.skipTest("zsh not installed")
        env = dict(os.environ)
        for k in list(env):
            if k.startswith("FASTCC_"):
                del env[k]
        env["TMPDIR"] = self.tmpdir_sh
        r = subprocess.run(
            [
                zsh,
                "-c",
                f"""
setopt nounset errexit
export PATH="{self.cuda1_bin_sh}:$PATH"
source "{self.setup_sh}" "{self.tmp_sh}/zsh cache" sm_90a
[ "$(command -v nvcc)" = "$FASTCC_BIN/nvcc" ]
[ "$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader)" = "9.0" ]
""",
            ],
            capture_output=True,
            text=True,
            cwd=str(self.tmp),
            env=env,
            timeout=30,
        )
        self.assertEqual(r.returncode, 0, f"zsh test failed: stdout={r.stdout!r} stderr={r.stderr!r}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
