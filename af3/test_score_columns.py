"""CPU-only regression tests for fixed-column PDB coordinate overflow and named parse errors in af3/score.py."""
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import score


def ca_line(chain, num, x, y=0.0, z=0.0, name="ALA", ins=" ", alt=" ", tail="  1.00 20.00           C"):
    def fmt(val):
        return f"{val:>8}" if isinstance(val, str) else f"{val:8.3f}"

    return (
        f"ATOM  {1:5}  CA {alt}{name:>3} {chain}{num:4}{ins}   "
        f"{fmt(x)}{fmt(y)}{fmt(z)}{tail}\n"
    )


class ScorePdbColumnTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_valid_boundary_and_short_54_col_lines_roundtrip(self):
        pdb = self.tmp / "valid.pdb"
        pdb.write_text(
            ca_line("A", 1, 9999.999, 1234.567, 2345.678)
            + ca_line("A", 2, -999.999, -999.999, -999.999)
            + ca_line("A", 3, 1.250, -2.500, 3.750, tail=""),
            encoding="utf-8",
        )
        got = score.ca(pdb, "A")
        self.assertEqual(got[1][1], [9999.999, 1234.567, 2345.678])
        self.assertEqual(got[2][1], [-999.999, -999.999, -999.999])
        self.assertEqual(got[3][1], [1.250, -2.500, 3.750])

    def test_rejects_shifted_8p3f_coordinate_overflow(self):
        cases = [
            ("x_10000", ca_line("A", 7, 10000.001, 1234.567, 2345.678)),
            ("x_neg_1000", ca_line("A", 7, -1000.001, 1234.567, 2345.678)),
            ("x_1e20", ca_line("A", 7, 1e20, 0.0, 0.0)),
            ("z_10000", ca_line("A", 7, 1.0, 2.0, 10000.001)),
            ("z_1e20", ca_line("A", 7, 1.0, 2.0, 1e20)),
            ("x_10000_notail", ca_line("A", 7, 10000.001, 1234.567, 2345.678, tail="")),
        ]
        for label, line in cases:
            with self.subTest(case=label):
                pdb = self.tmp / f"{label}.pdb"
                pdb.write_text(line, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"chain 'A' residue 7"):
                    score._ca_chains(pdb)

    def test_reports_named_parse_error_for_asterisks_and_truncated_line(self):
        stars = self.tmp / "stars.pdb"
        stars.write_text(ca_line("B", 42, "********", 0.0, 0.0, ins="A"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"invalid CA coordinate.*chain 'B' residue 42A"):
            score._ca_chains(stars)

        trunc = self.tmp / "trunc.pdb"
        trunc.write_text("ATOM      1  CA  ALA C   9       1.000   2.000\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"truncated CA ATOM record.*chain 'C' residue 9"):
            score._ca_chains(trunc)

    def test_nonfinite_or_incomplete_record(self):
        pdb = self.tmp / "bad.pdb"
        for val in ("nan", "-inf", "1e999"):
            with self.subTest(value=val):
                pdb.write_text(ca_line("A", 8, 0.0, val, 0.0, ins="B"), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, r"non-finite coordinates.*chain 'A' residue 8B"):
                    score._ca_chains(pdb)
        pdb.write_text("ATOM      1  CA  ALA\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"truncated CA ATOM record"):
            score._ca_chains(pdb)

    def test_existing_crystal_fixtures_parse_cleanly(self):
        fixtures = HERE.parent / "fixtures"
        pdbs = sorted(fixtures.glob("*.pdb"))
        self.assertGreaterEqual(len(pdbs), 1)
        for pdb in pdbs:
            with self.subTest(fixture=pdb.name):
                chains = score._ca_chains(pdb)
                self.assertGreater(len(chains), 0)


if __name__ == "__main__":
    unittest.main()
