"""CPU-only regression tests ensuring af3/score.py rejects non-finite CA coordinates."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import score


def ca_line(chain, num, x, y=0.0, z=0.0, name="ALA", ins=" ", alt=" "):
    def fmt(val):
        return f"{val:>8}" if isinstance(val, str) else f"{val:8.3f}"

    return (
        f"ATOM  {1:5}  CA {alt}{name:>3} {chain}{num:4}{ins}   "
        f"{fmt(x)}{fmt(y)}{fmt(z)}  1.00 20.00           C\n"
    )


class ScoreNonFiniteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def _run_main(self, argv):
        buf = StringIO()
        with patch.object(sys, "argv", ["score.py", *argv]), redirect_stdout(buf):
            try:
                score.main()
                return 0, buf.getvalue()
            except SystemExit as exc:
                return exc.code, buf.getvalue()

    def test_unpaired_nonfinite_pred_ca_fails_in_monomer_mode(self):
        ref = self.tmp / "ref.pdb"
        ref.write_text(
            ca_line("A", 1, 0.0, 0.0, 0.0, "ALA")
            + ca_line("A", 2, 3.8, 0.0, 0.0, "VAL")
            + ca_line("A", 3, 3.8, 3.8, 0.0, "LEU"),
            encoding="utf-8",
        )
        for bad_label, bad_val in (("nan", "nan"), ("inf", "inf"), ("ninf", "-inf")):
            pred = self.tmp / f"pred_{bad_label}.pdb"
            # Residue 4 (GLY) is unpaired against ref, so kabsch_rmsd alone never sees it.
            pred.write_text(
                ref.read_text(encoding="utf-8") + ca_line("A", 4, bad_val, 0.0, 0.0, "GLY"),
                encoding="utf-8",
            )
            for use_np in (score.np, None):
                with self.subTest(bad=bad_label, numpy=use_np is not None):
                    saved_np = score.np
                    try:
                        score.np = use_np
                        with self.assertRaisesRegex(ValueError, "non-finite"):
                            self._run_main([str(pred), str(ref)])
                    finally:
                        score.np = saved_np

    def test_unpaired_nonfinite_ca_fails_in_complex_mode(self):
        ref = self.tmp / "complex_ref.pdb"
        ref.write_text(
            ca_line("A", 1, 0.0, 0.0, 0.0, "ALA")
            + ca_line("A", 2, 3.8, 0.0, 0.0, "VAL")
            + ca_line("A", 3, 3.8, 3.8, 0.0, "LEU")
            + ca_line("B", 1, 0.0, 0.0, 5.0, "SER")
            + ca_line("B", 2, 3.8, 0.0, 5.0, "THR")
            + ca_line("B", 3, 3.8, 3.8, 5.0, "ASN"),
            encoding="utf-8",
        )
        pred_nan = self.tmp / "complex_pred_nan.pdb"
        pred_nan.write_text(
            ref.read_text(encoding="utf-8") + ca_line("B", 4, "nan", 0.0, 5.0, "GLY"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self._run_main([str(pred_nan), str(ref), "A,B"])

        ref_inf = self.tmp / "complex_ref_inf.pdb"
        ref_inf.write_text(
            ref.read_text(encoding="utf-8") + ca_line("A", 4, 0.0, "inf", 0.0, "GLY"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self._run_main([str(ref), str(ref_inf), "A,B"])

    def test_ca_chains_and_steps_reject_nonfinite(self):
        bad_pdb = self.tmp / "bad.pdb"
        bad_pdb.write_text(
            ca_line("A", 1, 0.0, 0.0, 0.0) + ca_line("A", 2, 0.0, 0.0, "nan"),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            score._ca_chains(bad_pdb)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            score.ca(bad_pdb)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            score._steps([[0.0, 0.0, 0.0], [float("nan"), 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            score._steps([[0.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            score._steps([[-1e308, 0.0, 0.0], [1e308, 0.0, 0.0]])

    def test_valid_finite_monomer_and_complex_smoke(self):
        mono = self.tmp / "mono.pdb"
        mono.write_text(
            ca_line("A", 1, 0.0, 0.0, 0.0, "ALA")
            + ca_line("A", 2, 3.8, 0.0, 0.0, "VAL")
            + ca_line("A", 3, 3.8, 3.8, 0.0, "LEU"),
            encoding="utf-8",
        )
        code, out = self._run_main([str(mono), str(mono)])
        self.assertEqual(code, 0)
        self.assertIn("CA RMSD 0.000 A over 3", out)
        self.assertIn("CA-CA median 3.800 min 3.800 max 3.800", out)

        cplx = self.tmp / "cplx.pdb"
        cplx.write_text(
            mono.read_text(encoding="utf-8")
            + ca_line("B", 1, 0.0, 0.0, 5.0, "SER")
            + ca_line("B", 2, 3.8, 0.0, 5.0, "THR"),
            encoding="utf-8",
        )
        code, out = self._run_main([str(cplx), str(cplx), "A,B"])
        self.assertEqual(code, 0)
        self.assertIn("complex CA RMSD 0.000 A over 5", out)
        self.assertIn("CA-CA median 3.800", out)


if __name__ == "__main__":
    unittest.main()
