"""Pure-CPU CLI regression tests for grad/boltz2_sym_oracle.py and grad/protenix_perm_oracle.py."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

GRAD_DIR = Path(__file__).resolve().parent

STUB_FILES = {
    "torch/__init__.py": """
import numpy as np

float32 = np.float32
int64 = np.int64


class Tensor:
    def __init__(self, data, dtype=None):
        arr = data._arr if isinstance(data, Tensor) else np.asarray(data, dtype=dtype)
        self._arr = np.array(arr, dtype=dtype if dtype is not None else arr.dtype, copy=True)

    def __getitem__(self, item):
        return Tensor(self._arr[item])

    def double(self):
        return Tensor(self._arr.astype(np.float64))

    def numpy(self):
        return self._arr


def tensor(data, dtype=None):
    return Tensor(data, dtype=dtype)
""",
    "boltz/__init__.py": "",
    "boltz/data/__init__.py": "",
    "boltz/data/const.py": """
ref_symmetries = {}
ref_atoms = {}
""",
    "boltz/data/mol.py": """
import numpy as np
import torch


def get_chain_symmetries(cropped):
    n_atoms = int(sum(int(t["atom_num"]) for t in cropped.tokens))
    coords = cropped.structure.atoms["coords"][:n_atoms]
    mask = cropped.structure.atoms["is_present"][:n_atoms]
    return {
        "all_coords": torch.tensor(coords, dtype=torch.float32),
        "all_resolved_mask": torch.tensor(mask.astype(np.float32), dtype=torch.float32),
        "crop_to_all_atom_map": torch.tensor(np.arange(n_atoms, dtype=np.int64)),
        "chain_swaps": [[]],
    }


def minimum_lddt_symmetry_coords(pred, batch, idx):
    return batch["all_coords"], batch["all_resolved_mask"]
""",
    "biotite/__init__.py": "",
    "biotite/structure/__init__.py": """
import numpy as np


class BondList:
    def __init__(self, atom_count, bonds):
        self.atom_count = atom_count
        self.bonds = bonds


class AtomArray:
    def __init__(self, length):
        self._len = length
        self.coord = np.zeros((length, 3), dtype=np.float32)
        self.chain_id = np.array([""] * length, dtype=object)
        self.res_id = np.zeros(length, dtype=np.int64)
        self.res_name = np.array([""] * length, dtype=object)
        self.atom_name = np.array([""] * length, dtype=object)
        self.hetero = np.zeros(length, dtype=bool)
        self._annots = {}

    def __len__(self):
        return self._len

    def set_annotation(self, name, values):
        self._annots[name] = values
        setattr(self, name, values)

    def get_annotation(self, name):
        return self._annots[name]
""",
    "configs/__init__.py": "",
    "configs/configs_base.py": """
perm_configs = {
    "chain_permutation": {"configs": {}},
    "atom_permutation": {"global_align_wo_symmetric_atom": False},
}
""",
    "protenix/__init__.py": "",
    "protenix/data/__init__.py": "",
    "protenix/data/core/__init__.py": "",
    "protenix/data/core/parser.py": """
class AddAtomArrayAnnot:
    @staticmethod
    def add_ref_info_and_res_perm(crop):
        return crop
""",
    "protenix/data/core/featurizer.py": """
class Featurizer:
    def get_atom_permutation_list(self):
        return [[i] for i in range(len(self.cropped_atom_array))]

    @staticmethod
    def get_gt_full_complex_features(atom_array, cropped_atom_array, get_cropped_asym_only=False):
        return {}, {}
""",
    "protenix/utils/__init__.py": "",
    "protenix/utils/permutation/__init__.py": "",
    "protenix/utils/permutation/chain_permutation/__init__.py": """
from . import heuristic


def run(pred, feats, label_full, permute_label=True, **cfg):
    return {}, {"has_sym_chain": False}, None, None
""",
    "protenix/utils/permutation/chain_permutation/heuristic.py": """
import random
""",
    "protenix/utils/permutation/atom_permutation.py": """
def run(pred_coord, true_coord, true_coord_mask, ref_space_uid, atom_perm_list,
        permute_label=True, global_align_wo_symmetric_atom=False):
    return {}, {"N_res_permuted": 0, "N_res_with_symmetry": 0}, None
""",
}


def write_stubs(root):
    for rel, content in STUB_FILES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.lstrip("\n"), encoding="utf-8")


def write_boltz2_entry(case_dir):
    case_dir.mkdir(parents=True, exist_ok=True)
    np.array([1.0, 1.0], dtype=np.float64).tofile(case_dir / "dims.bin")
    np.array([[0.0, 0.0, 1.0, 0.0, 0.0]], dtype=np.float64).tofile(case_dir / "tok.bin")
    (case_dir / "names.txt").write_text("CA\n", encoding="utf-8")
    np.array([[1.0, 2.0, 3.0]], dtype=np.float64).tofile(case_dir / "xt.bin")
    np.array([1.0], dtype=np.float64).tofile(case_dir / "gm.bin")
    (case_dir / "perms.txt").write_text("", encoding="utf-8")


def add_boltz2_crop(case_dir, name):
    crop_dir = case_dir / name
    crop_dir.mkdir(parents=True, exist_ok=True)
    np.array([0.0], dtype=np.float64).tofile(crop_dir / "keep.bin")
    (crop_dir / "standard.txt").write_text("ALA\n", encoding="utf-8")
    np.array([[1.0, 2.0, 3.0]], dtype=np.float64).tofile(crop_dir / "xp.bin")
    np.array([[1.0, 2.0, 3.0]], dtype=np.float64).tofile(crop_dir / "ours_xt.bin")
    np.array([1.0], dtype=np.float64).tofile(crop_dir / "ours_gm.bin")


def write_protenix_entry(case_dir):
    case_dir.mkdir(parents=True, exist_ok=True)
    np.array([1.0, 1.0], dtype=np.float64).tofile(case_dir / "dims.bin")
    # asym, ent, ri, lig, dna, rna, aat, moltok, csl
    np.array([[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float64).tofile(case_dir / "tok.bin")
    (case_dir / "names.txt").write_text("CA\n", encoding="utf-8")
    np.array([[1.0, 2.0, 3.0]], dtype=np.float64).tofile(case_dir / "xt.bin")
    np.array([1.0], dtype=np.float64).tofile(case_dir / "gm.bin")
    (case_dir / "perms.txt").write_text("", encoding="utf-8")


def add_protenix_case(case_dir, name):
    sub = case_dir / name
    sub.mkdir(parents=True, exist_ok=True)
    np.array([0.0], dtype=np.float64).tofile(sub / "keep.bin")
    (sub / "ours.txt").write_text(f"spatial 0\nanchor 0\ncandidates 0\nlabel {name}\n", encoding="utf-8")
    np.array([[1.0, 2.0, 3.0]], dtype=np.float64).tofile(sub / "xp.bin")
    np.array([[1.0, 2.0, 3.0]], dtype=np.float64).tofile(sub / "ours_xt.bin")
    np.array([1.0], dtype=np.float64).tofile(sub / "ours_gm.bin")


class PermOraclesCliTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.stubs = self.tmp / "stubs"
        write_stubs(self.stubs)

    def _run_oracle(self, script_name, case_dir):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = str(self.stubs) + (os.pathsep + existing if existing else "")
        return subprocess.run(
            [sys.executable, str(GRAD_DIR / script_name), str(case_dir)],
            capture_output=True,
            text=True,
            env=env,
        )

    def test_boltz2_fails_when_no_crop_directories_exist(self):
        for with_sibling in (False, True):
            with self.subTest(with_sibling=with_sibling):
                case_dir = self.tmp / f"boltz_empty_{int(with_sibling)}"
                write_boltz2_entry(case_dir)
                if with_sibling:
                    (case_dir / "crop_summary.txt").write_text("not a directory\n", encoding="utf-8")
                    (case_dir / "crop_backup").mkdir()
                proc = self._run_oracle("boltz2_sym_oracle.py", case_dir)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertNotIn("PASS", proc.stdout)

    def test_boltz2_ignores_non_dir_and_non_numeric_siblings_and_sorts_numerically(self):
        case_dir = self.tmp / "boltz_sibling"
        write_boltz2_entry(case_dir)
        for name in ("crop10", "crop0", "crop2"):
            add_boltz2_crop(case_dir, name)
        (case_dir / "crop_summary.txt").write_text("summary\n", encoding="utf-8")
        (case_dir / "crop_backup").mkdir()
        proc = self._run_oracle("boltz2_sym_oracle.py", case_dir)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)
        lines = [line.split()[0] for line in proc.stdout.splitlines() if line.startswith("crop")]
        self.assertEqual(lines, ["crop0:", "crop2:", "crop10:"])

    def test_protenix_fails_when_no_case_directories_exist(self):
        for with_sibling in (False, True):
            with self.subTest(with_sibling=with_sibling):
                case_dir = self.tmp / f"protenix_empty_{int(with_sibling)}"
                write_protenix_entry(case_dir)
                if with_sibling:
                    (case_dir / "case_notes.txt").write_text("notes\n", encoding="utf-8")
                    (case_dir / "case_backup").mkdir()
                proc = self._run_oracle("protenix_perm_oracle.py", case_dir)
                self.assertNotEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertNotIn("PASS", proc.stdout)

    def test_protenix_ignores_non_dir_and_non_numeric_siblings_and_sorts_numerically(self):
        case_dir = self.tmp / "protenix_sibling"
        write_protenix_entry(case_dir)
        for name in ("case10", "case0", "case2"):
            add_protenix_case(case_dir, name)
        (case_dir / "case_notes.txt").write_text("notes\n", encoding="utf-8")
        (case_dir / "case_backup").mkdir()
        proc = self._run_oracle("protenix_perm_oracle.py", case_dir)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("PASS", proc.stdout)
        lines = [line.split()[0] for line in proc.stdout.splitlines() if line.startswith("case")]
        self.assertEqual(lines, ["case0", "case2", "case10"])


if __name__ == "__main__":
    unittest.main()
