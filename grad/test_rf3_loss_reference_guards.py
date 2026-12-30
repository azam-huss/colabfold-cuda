#!/usr/bin/env python3
"""Pure-Python regression tests for grad/rf3_loss_reference.py guard fixes."""
import contextlib
import importlib.util
import io
import os
import struct
import sys
import tempfile
import types
import unittest
from unittest import mock

GRAD_DIR = os.path.dirname(os.path.abspath(__file__))
if GRAD_DIR not in sys.path:
    sys.path.insert(0, GRAD_DIR)


def _write_f64(path, values):
    with open(path, "wb") as f:
        f.write(struct.pack(f"<{len(values)}d", *[float(v) for v in values]))


def _make_stub_modules(pae32_value=0.0):
    """Build minimal torch / rf3 / biotite / atomworks stubs (using real numpy if installed)."""
    try:
        import numpy as np
        if not hasattr(np, "fromfile"):
            raise ModuleNotFoundError("partial numpy stub")
        extra = {}
    except ModuleNotFoundError:
        import array
        import math

        class _Arr:
            def __init__(self, data, shape=None):
                if isinstance(data, _Arr):
                    self._flat = list(data._flat)
                    self.shape = data.shape if shape is None else shape
                elif isinstance(data, list) and data and isinstance(data[0], list):
                    def _shape(x):
                        if not isinstance(x, list):
                            return ()
                        return (len(x),) + (_shape(x[0]) if x else ())
                    def _flatten(x):
                        if isinstance(x, list):
                            out = []
                            for y in x:
                                out.extend(_flatten(y))
                            return out
                        return [x]
                    self.shape = _shape(data)
                    self._flat = _flatten(data)
                else:
                    self._flat = list(data)
                    self.shape = (len(self._flat),) if shape is None else shape

            def _nested(self):
                def build(vals, shp):
                    if len(shp) <= 1:
                        return list(vals)
                    stride = 1
                    for d in shp[1:]:
                        stride *= d
                    return [build(vals[i * stride:(i + 1) * stride], shp[1:]) for i in range(shp[0])]
                return build(self._flat, self.shape)

            def reshape(self, *shp):
                if len(shp) == 1 and isinstance(shp[0], tuple):
                    shp = shp[0]
                shp = list(shp)
                if -1 in shp:
                    known = 1
                    for d in shp:
                        if d != -1:
                            known *= d
                    shp[shp.index(-1)] = len(self._flat) // known
                return _Arr(list(self._flat), tuple(shp))

            def astype(self, typ):
                return _Arr([typ(x) for x in self._flat], self.shape)

            def copy(self):
                return _Arr(list(self._flat), self.shape)

            def __len__(self):
                return self.shape[0]

            def __iter__(self):
                return iter(self._nested())

            def _apply_unary(self, fn):
                return _Arr([fn(x) for x in self._flat], self.shape)

            def _apply_bin(self, other, fn):
                if isinstance(other, _Arr):
                    return _Arr([fn(a, b) for a, b in zip(self._flat, other._flat)], self.shape)
                return _Arr([fn(a, other) for a in self._flat], self.shape)

            def __gt__(self, other): return self._apply_bin(other, lambda a, b: a > b)
            def __ne__(self, other): return self._apply_bin(other, lambda a, b: a != b)
            def __or__(self, other): return self._apply_bin(other, lambda a, b: bool(a) or bool(b))
            def __sub__(self, other): return self._apply_bin(other, lambda a, b: a - b)
            def __add__(self, other): return self._apply_bin(other, lambda a, b: a + b)
            def __pow__(self, other): return self._apply_bin(other, lambda a, b: a ** b)
            def __invert__(self): return self._apply_unary(lambda a: not bool(a))

            def sum(self):
                return sum(self._flat)

            def max(self):
                return max(self._flat) if self._flat else 0.0

            def __getitem__(self, idx):
                nested = self._nested()
                if isinstance(idx, _Arr):
                    idx = idx._nested()
                if isinstance(idx, tuple):
                    if len(idx) == 2 and isinstance(idx[0], slice) and isinstance(idx[1], int):
                        return _Arr([row[idx[1]] for row in nested[idx[0]]])
                    cur = nested
                    for part in idx:
                        cur = cur[int(part)]
                    return _Arr(cur) if isinstance(cur, list) else cur
                if isinstance(idx, list):
                    if idx and isinstance(idx[0], bool):
                        picked = [v for v, m in zip(nested, idx) if m]
                        return _Arr(picked)
                    return _Arr([nested[int(i)] for i in idx])
                val = nested[idx]
                return _Arr(val) if isinstance(val, list) else val

            def __setitem__(self, idx, val):
                if isinstance(idx, _Arr):
                    mask = idx._flat
                    if len(self.shape) == 2:
                        cols = self.shape[1]
                        for r, flag in enumerate(mask):
                            if flag:
                                for c in range(cols):
                                    self._flat[r * cols + c] = val
                    else:
                        for i, flag in enumerate(mask):
                            if flag:
                                self._flat[i] = val
                elif isinstance(idx, tuple) and len(idx) == 2 and len(self.shape) == 3:
                    r, c = int(idx[0]), int(idx[1])
                    cols, depth = self.shape[1], self.shape[2]
                    base = (r * cols + c) * depth
                    src = val._flat if isinstance(val, _Arr) else list(val)
                    self._flat[base:base + depth] = src
                elif isinstance(idx, int):
                    if len(self.shape) == 2:
                        cols = self.shape[1]
                        src = val._flat if isinstance(val, _Arr) else list(val)
                        self._flat[idx * cols:(idx + 1) * cols] = src
                    else:
                        self._flat[idx] = val

        np = types.ModuleType("numpy")
        np.float64 = float
        np.int64 = int
        np.nan = float("nan")
        np.array = lambda x: _Arr(x)
        np.asarray = lambda x, dtype=None: _Arr([dtype(v) for v in x._flat], x.shape) if isinstance(x, _Arr) and dtype else (x if isinstance(x, _Arr) else _Arr(x))
        np.zeros = lambda shp: _Arr([0.0] * (math.prod(shp) if isinstance(shp, tuple) else shp), shp if isinstance(shp, tuple) else (shp,))
        np.abs = lambda x: x._apply_unary(abs) if isinstance(x, _Arr) else abs(x)
        np.sqrt = math.sqrt
        np.sum = lambda x: x.sum() if isinstance(x, _Arr) else sum(x)
        np.nan_to_num = lambda x: x._apply_unary(lambda v: 0.0 if (isinstance(v, float) and math.isnan(v)) else v)
        np.argsort = lambda x: sorted(range(len(x)), key=lambda i: x._flat[i])
        np.where = lambda cond, a, b: _Arr([a if c else b for c in cond._flat], cond.shape)
        np.cumsum = lambda x: _Arr([sum(x._flat[:i + 1]) for i in range(len(x._flat))])
        np.concatenate = lambda seqs: _Arr([v for s in seqs for v in (s._flat if isinstance(s, _Arr) else s)])

        def _fromfile(path, dtype=float):
            with open(path, "rb") as f:
                raw = f.read()
            arr = array.array("d")
            arr.frombytes(raw)
            return _Arr(list(arr))

        def _bincount(x, minlength=0):
            vals = [int(v) for v in (x._flat if isinstance(x, _Arr) else x)]
            sz = max(minlength, (max(vals) + 1) if vals else 0)
            out = [0] * sz
            for v in vals:
                out[v] += 1
            return _Arr(out)

        def _vectorize(fn):
            def _call(arr):
                return _Arr([fn(v) for v in arr._flat], arr.shape)
            return _call

        np.fromfile = _fromfile
        np.bincount = _bincount
        np.vectorize = _vectorize
        extra = {"numpy": np}

    class _Tensor:
        def __init__(self, data, requires_grad=False):
            self._arr = np.asarray(data)
            self.requires_grad = requires_grad
            self.grad = None

        def clone(self):
            return _Tensor(self._arr.copy(), requires_grad=self.requires_grad)

        def requires_grad_(self, flag=True):
            self.requires_grad = flag
            return self

        def float(self):
            return self.clone()

        def long(self):
            return self.clone()

        def numpy(self):
            return self._arr

        def item(self):
            return float(self._arr._flat[0]) if hasattr(self._arr, "_flat") else float(self._arr.flat[0])

        def backward(self):
            pass

        def sum(self):
            return _Tensor([float(np.sum(self._arr))])

        def reshape(self, *shp):
            return _Tensor(self._arr.reshape(*shp))

        def __len__(self):
            return len(self._arr)

        def __gt__(self, other):
            return _Tensor(self._arr > other)

        def __invert__(self):
            return _Tensor(~self._arr)

        def __mul__(self, other):
            return _Tensor(self._arr)

        def __truediv__(self, other):
            return _Tensor([float(np.sum(self._arr)) / max(float(other), 1e-12)])

        def __add__(self, other):
            return _Tensor(self._arr)

        def __int__(self):
            return int(self.item())

        def __float__(self):
            return float(self.item())

        def __getitem__(self, idx):
            if idx is None:
                return _Tensor([self._arr.tolist() if hasattr(self._arr, "tolist") else self._arr._nested()])
            if isinstance(idx, _Tensor):
                idx = idx._arr
            if isinstance(idx, tuple) and idx[0] is None:
                return self[None]
            val = self._arr[idx]
            if hasattr(val, "shape") and val.shape:
                return _Tensor(val)
            return val

        def __setitem__(self, idx, val):
            if isinstance(idx, _Tensor):
                idx = idx._arr
            if isinstance(val, _Tensor):
                val = val._arr
            if isinstance(idx, tuple) and len(idx) == 2 and isinstance(idx[1], slice):
                return
            if isinstance(idx, tuple):
                idx = tuple(int(p) if isinstance(p, _Tensor) else p for p in idx)
            self._arr[idx] = val

    torch = types.ModuleType("torch")
    torch.float64 = "float64"
    torch.float32 = "float32"
    torch.bool = bool
    torch.long = int
    torch.set_default_dtype = lambda _dt: None
    torch.tensor = lambda v, dtype=None, requires_grad=False: _Tensor(v, requires_grad=requires_grad)
    torch.zeros = lambda *shp, dtype=None: _Tensor(np.zeros(shp if len(shp) > 1 else shp[0]))
    torch.arange = lambda n: _Tensor(list(range(n)))
    torch.nan_to_num = lambda t: _Tensor(np.nan_to_num(t.numpy()))
    torch.nn = types.SimpleNamespace(CrossEntropyLoss=lambda reduction="none": None)

    class _DiffusionLoss:
        def __init__(self, **_kw):
            pass

        def __call__(self, _inp, pred, _gt):
            xv = pred["X_L"]
            xv.grad = _Tensor(np.zeros(xv.numpy().shape))
            return _Tensor([0.0]), {"smoothed_lddt_loss": 0.0}

    def _distogram_loss(lg, _xr, _mr, _ce):
        lg.grad = _Tensor(np.zeros(lg.numpy().shape))
        return _Tensor([0.0])

    class _SubunitSym:
        def _resolve_subunits(self, _mol_ent, _mol_iid, _idx, xg, gm, _xs):
            return xg[None], gm[None]

    class _ResSym:
        def __call__(self, _pred, li, _groups):
            return li

    class _ConfLoss:
        eps = 1e-8

        def __init__(self, **_kw):
            pass

        def __call__(self, _f, pred, _gt):
            for k in ("plddt", "exp_resolved", "pde", "pae"):
                t = pred[k]
                t.grad = _Tensor(np.zeros(t.numpy().shape))
            # Provide gradients on caller's tensors via hook below if needed.
            return _Tensor([0.0]), {
                "plddt_loss": 0.0,
                "pde_loss": 0.0,
                "exp_resolved_loss": 0.0,
                "pae_loss": pae32_value,
            }

        def calc_pae(self, _li, _x, _xg, _gm, lpa64, _frame_idx):
            lpa64.grad = _Tensor(np.zeros(lpa64.numpy().shape))
            return _Tensor([0.0]), lpa64, _Tensor([1.0])

        def cce(self, _lg, _b):
            return _Tensor([0.0])

    rf3 = types.ModuleType("rf3")
    rf3_loss = types.ModuleType("rf3.loss")
    rf3_af3 = types.ModuleType("rf3.loss.af3_losses")
    rf3_af3.DiffusionLoss = _DiffusionLoss
    rf3_af3.distogram_loss = _distogram_loss
    rf3_af3.SubunitSymmetryResolution = _SubunitSym
    rf3_af3.ResidueSymmetryResolution = _ResSym
    rf3_conf = types.ModuleType("rf3.loss.af3_confidence_loss")
    rf3_conf.ConfidenceLoss = _ConfLoss
    rf3_chem = types.ModuleType("rf3.chemical")
    rf3_chem.NHEAVY = 36

    class _AtomArray:
        def __init__(self, n):
            self.n = n
            self._ann = {}

        def set_annotation(self, k, v):
            self._ann[k] = v

        def get_annotation(self, k):
            return self._ann[k]

    biotite = types.ModuleType("biotite")
    biotite_struc = types.ModuleType("biotite.structure")
    biotite_struc.AtomArray = _AtomArray
    biotite.structure = biotite_struc

    atomworks = types.ModuleType("atomworks")
    aw_ml = types.ModuleType("atomworks.ml")
    aw_t = types.ModuleType("atomworks.ml.transforms")
    aw_unres = types.ModuleType("atomworks.ml.transforms.featurize_unresolved_residues")
    aw_unres.place_unresolved_token_atoms_on_token_representative_atom = lambda arr, **_kw: arr
    aw_unres.place_unresolved_token_on_closest_resolved_token_in_sequence = lambda arr, **_kw: arr

    mods = {
        **extra,
        "torch": torch,
        "rf3": rf3,
        "rf3.loss": rf3_loss,
        "rf3.loss.af3_losses": rf3_af3,
        "rf3.loss.af3_confidence_loss": rf3_conf,
        "rf3.chemical": rf3_chem,
        "biotite": biotite,
        "biotite.structure": biotite_struc,
        "atomworks": atomworks,
        "atomworks.ml": aw_ml,
        "atomworks.ml.transforms": aw_t,
        "atomworks.ml.transforms.featurize_unresolved_residues": aw_unres,
    }
    return mods


def _write_minimal_case(d, n=2, dense=2):
    A = n * dense
    vals = [0.0] * 12
    vals[9] = 1.0
    vals[10] = n
    vals[11] = dense
    _write_f64(os.path.join(d, "values.bin"), vals)
    _write_f64(os.path.join(d, "rf3Values.bin"), [0.0, 0.0, 0.0, 0.0])
    # One atom per token at slot 0 of each token.
    exists = [1.0, 0.0] * n
    _write_f64(os.path.join(d, "exists.bin"), exists)
    # 7 columns per token: is_dna, is_rna, is_lig, is_mod, asymId, aatype, pad
    tok = []
    for t in range(n):
        tok.extend([0.0, 0.0, 0.0, 0.0, float(t + 1), 0.0, 0.0])
    _write_f64(os.path.join(d, "tok.bin"), tok)
    _write_f64(os.path.join(d, "x.bin"), [0.0] * (A * 3))
    _write_f64(os.path.join(d, "xt.bin"), [0.0] * (A * 3))
    _write_f64(os.path.join(d, "gm.bin"), [1.0] * A)
    _write_f64(os.path.join(d, "dxRf3.bin"), [0.0] * (A * 3))
    _write_f64(os.path.join(d, "rep.bin"), exists)
    _write_f64(os.path.join(d, "lD65.bin"), [0.0] * (n * n * 65))
    _write_f64(os.path.join(d, "gD65.bin"), [0.0] * (n * n * 65))
    _write_f64(os.path.join(d, "names.bin"), [0.0] * (A * 4))
    _write_f64(os.path.join(d, "gmS.bin"), [1.0] * A)
    _write_f64(os.path.join(d, "rf3Start.bin"), [0.0] * (A * 3))


def _write_sym_files(d, n=2, dense=2, with_entity=True, entity_vals=None):
    A = n * dense
    _write_f64(os.path.join(d, "symX.bin"), [0.0] * (A * 3))
    _write_f64(os.path.join(d, "symSub.bin"), [0.0] * (A * 3))
    _write_f64(os.path.join(d, "symSubGm.bin"), [1.0] * A)
    _write_f64(os.path.join(d, "symRes.bin"), [0.0] * (A * 3))
    _write_f64(os.path.join(d, "symResGm.bin"), [1.0] * A)
    # One group with 1 permutation of length 2 referencing dense slots 0 and 2.
    _write_f64(os.path.join(d, "symGroups.bin"), [1.0, 2.0, 0.0, 2.0])
    if with_entity:
        _write_f64(os.path.join(d, "entity.bin"), entity_vals if entity_vals is not None else [1.0] * n)


def _run_rf3_ref(case_dir, pae32_value=0.0):
    path = os.path.join(GRAD_DIR, "rf3_loss_reference.py")
    mods = _make_stub_modules(pae32_value=pae32_value)
    spec = importlib.util.spec_from_file_location("_tested_rf3_ref", path)
    mod = importlib.util.module_from_spec(spec)
    out = io.StringIO()
    with mock.patch.dict(sys.modules, mods), \
            mock.patch.object(sys, "argv", [path, case_dir]), \
            contextlib.redirect_stdout(out):
        try:
            spec.loader.exec_module(mod)
            code = 0
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else 1
    return code, out.getvalue()


class TestRf3LossReferenceGuards(unittest.TestCase):
    def test_sym_without_entity_bin_raises_clear_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_minimal_case(tmp)
            _write_sym_files(tmp, with_entity=False)
            with self.assertRaises(FileNotFoundError) as ctx:
                _run_rf3_ref(tmp)
            self.assertIn("entity.bin", str(ctx.exception))

    def test_sym_with_wrong_entity_length_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_minimal_case(tmp)
            _write_sym_files(tmp, with_entity=True, entity_vals=[1.0])
            with self.assertRaises(ValueError) as ctx:
                _run_rf3_ref(tmp)
            self.assertIn("entity.bin", str(ctx.exception))

    def test_sym_without_rf3conf_defines_slot_at_and_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_minimal_case(tmp)
            _write_sym_files(tmp, with_entity=True)
            self.assertFalse(os.path.exists(os.path.join(tmp, "rf3Conf.bin")))
            code, out = _run_rf3_ref(tmp)
            self.assertEqual(code, 0, out)
            self.assertIn("PASS", out)

    def test_zero_pae32_does_not_raise_zero_division(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_minimal_case(tmp, n=2, dense=2)
            A = 4
            _write_f64(os.path.join(tmp, "rf3Conf.bin"), [0.0, 0.0, 0.0, 0.0])
            # Frame rows: [has, f0, f1, f2, ca] using valid dense slots 0 and 2.
            _write_f64(os.path.join(tmp, "rf3Frames.bin"), [1, 0, 0, 0, 0, 1, 2, 2, 2, 2])
            _write_f64(os.path.join(tmp, "lPl50.bin"), [0.0] * (A * 50))
            _write_f64(os.path.join(tmp, "lRs2.bin"), [0.0] * (A * 2))
            _write_f64(os.path.join(tmp, "lPde64.bin"), [0.0] * (4 * 64))
            _write_f64(os.path.join(tmp, "lPae64.bin"), [0.0] * (4 * 64))
            _write_f64(os.path.join(tmp, "gPl50.bin"), [0.0] * (A * 50))
            _write_f64(os.path.join(tmp, "gRs2.bin"), [0.0] * (A * 2))
            _write_f64(os.path.join(tmp, "gPde64.bin"), [0.0] * (4 * 64))
            _write_f64(os.path.join(tmp, "gPae64.bin"), [0.0] * (4 * 64))

            # Patch ConfidenceLoss to populate gradients on lpl/lrs/lpd as well.
            mods = _make_stub_modules(pae32_value=0.0)
            torch_mod = mods["torch"]
            orig_cls = mods["rf3.loss.af3_confidence_loss"].ConfidenceLoss

            class _GradConfLoss(orig_cls):
                def __call__(self, _f, pred, _gt):
                    tot, parts = super().__call__(_f, pred, _gt)
                    tot._targets = [pred["plddt"], pred["exp_resolved"], pred["pde"]]
                    return tot, parts

            mods["rf3.loss.af3_confidence_loss"].ConfidenceLoss = _GradConfLoss
            path = os.path.join(GRAD_DIR, "rf3_loss_reference.py")
            spec = importlib.util.spec_from_file_location("_tested_rf3_ref_pae0", path)
            mod = importlib.util.module_from_spec(spec)
            orig_tensor_cls = type(torch_mod.tensor([0.0]))
            created = []
            orig_init = orig_tensor_cls.__init__
            orig_req = orig_tensor_cls.requires_grad_

            def _track_init(self, *a, **kw):
                orig_init(self, *a, **kw)
                if getattr(self, "requires_grad", False):
                    created.append(self)

            def _track_req(self, flag=True):
                res = orig_req(self, flag)
                if flag:
                    created.append(self)
                return res

            def _backward(self):
                for t in created:
                    if t.grad is None:
                        t.grad = torch_mod.zeros(*t.numpy().shape)

            out = io.StringIO()
            with mock.patch.dict(sys.modules, mods), \
                    mock.patch.object(orig_tensor_cls, "__init__", _track_init), \
                    mock.patch.object(orig_tensor_cls, "requires_grad_", _track_req), \
                    mock.patch.object(orig_tensor_cls, "backward", _backward), \
                    mock.patch.object(sys, "argv", [path, tmp]), \
                    contextlib.redirect_stdout(out):
                try:
                    spec.loader.exec_module(mod)
                    code = 0
                except SystemExit as exc:
                    code = exc.code if isinstance(exc.code, int) else 1
            self.assertEqual(code, 0, out.getvalue())
            self.assertIn("PAE, RF3 in float32", out.getvalue())
            self.assertIn("rel 0.00e+00", out.getvalue())


if __name__ == "__main__":
    unittest.main()
