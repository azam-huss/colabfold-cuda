"""CPU-only parsing and EOF edge-case regressions for dev/fastbuild/cw_kernels.py."""
from pathlib import Path
import sys
import unittest

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import cw_kernels as ck


class PtxHeaderOnlyTests(unittest.TestCase):
    def test_header_only_ptx_without_trailing_newline(self):
        raw = b".version 8.0\n.target sm_89\n.address_size 64"
        head, toks = ck.ptx_parse(raw)
        self.assertEqual(head, raw)
        self.assertEqual(toks, [])
        assembled, ndef, nmod, shared = ck.assemble([ck.Part(raw)])
        self.assertEqual((ndef, nmod, shared), (0, 0, 0))
        self.assertEqual(assembled, raw)

    def test_header_only_ptx_with_newline_round_trips_exact_bytes(self):
        for raw in (
            b".version 8.0\n.target sm_89\n.address_size 64\n",
            b".version 8.0\n.target sm_89\n.address_size 64\n\n",
        ):
            with self.subTest(raw=raw):
                assembled, ndef, nmod, shared = ck.assemble([ck.Part(raw)])
                self.assertEqual((ndef, nmod, shared), (0, 0, 0))
                self.assertEqual(assembled, raw)

    def test_normal_ptx_with_kernel_def_still_round_trips(self):
        raw = (
            b".version 8.0\n.target sm_89\n.address_size 64\n\n"
            b"\t// .globl\tk\n\n"
            b".visible .entry k()\n{\n\tret;\n}\n\n"
        )
        assembled, ndef, nmod, shared = ck.assemble([ck.Part(raw)])
        self.assertEqual((ndef, nmod, shared), (1, 0, 0))
        self.assertEqual(assembled, raw)


class ModuleParseBoundsAndEofTests(unittest.TestCase):
    def test_malformed_attributes_line_raises_refuse_not_cross_line_or_value_error(self):
        # Without end-of-line bounding, buf.index(b' = ', pos) scans into the next line.
        cross_line = (
            b"attributes #0 { nounwind }\n"
            b"@g = internal constant i32 0\n"
        )
        with self.assertRaises(ck.Refuse):
            ck.Module(cross_line)

        # Without any subsequent ' = ', buf.index raised unhandled ValueError instead of Refuse.
        no_eq = b"attributes #0 { nounwind }\n"
        with self.assertRaises(ck.Refuse):
            ck.Module(no_eq)

        # Non-numeric or empty attribute group ID must also be refused.
        for bad in (b"attributes # = { nounwind }\n", b"attributes #abc = { nounwind }\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(ck.Refuse):
                    ck.Module(bad)

    def test_malformed_type_line_raises_refuse(self):
        for bad in (
            b"% = type { i32 }\n",
            b"%bad_no_type\n%ok = type { i32 }\n",
            b"%bad_eq = { i32 }\n",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ck.Refuse):
                    ck.Module(bad)

    def test_define_at_eof_without_trailing_newline(self):
        ir_no_nl = (
            b'target triple = "nvptx64-nvidia-cuda"\n'
            b"define void @k() {\n"
            b"  ret void\n"
            b"}"
        )
        ir_nl = ir_no_nl + b"\n"
        m_no_nl = ck.Module(ir_no_nl)
        m_nl = ck.Module(ir_nl)
        self.assertEqual(m_no_nl.roots, [b"k"])
        self.assertEqual(m_no_nl.cut_text(b"k"), m_nl.cut_text(b"k"))
        self.assertTrue(m_no_nl.cut_text(b"k").endswith(b"\n"))
        self.assertEqual(m_no_nl.key(b"k", b"base"), m_nl.key(b"k", b"base"))

    def test_final_metadata_and_attr_at_eof_without_trailing_newline(self):
        ir_no_nl = (
            b'target triple = "nvptx64-nvidia-cuda"\n'
            b"define void @k() #0 {\n"
            b"  ret void, !dbg !0\n"
            b"}\n"
            b"attributes #0 = { nounwind }\n"
            b"!0 = !{i32 1}"
        )
        ir_nl = ir_no_nl + b"\n"
        m_no_nl = ck.Module(ir_no_nl)
        m_nl = ck.Module(ir_nl)
        cut = m_no_nl.cut_text(b"k")
        self.assertEqual(cut, m_nl.cut_text(b"k"))
        self.assertTrue(cut.endswith(b"\n"))
        self.assertEqual(m_no_nl.key(b"k", b"base"), m_nl.key(b"k", b"base"))
        # Re-parsing the cut text must succeed cleanly without concatenated items.
        self.assertEqual(ck.Module(cut).roots, [b"k"])

    def test_used_at_eof_without_trailing_newline_does_not_concatenate(self):
        ir_no_nl = (
            b"define void @k() {\n"
            b"  ret void\n"
            b"}\n"
            b'@llvm.used = appending global [1 x i8*] [i8* bitcast (void ()* @k to i8*)], section "llvm.metadata"'
        )
        m = ck.Module(ir_no_nl)
        cut = m.cut_text(b"k")
        self.assertTrue(cut.endswith(b"\n"))
        self.assertEqual(ck.Module(cut).roots, [b"k"])

    def test_unterminated_define_still_refused(self):
        with self.assertRaises(ck.Refuse):
            ck.Module(b"define void @k() {\n  ret void\n")


if __name__ == "__main__":
    unittest.main()
