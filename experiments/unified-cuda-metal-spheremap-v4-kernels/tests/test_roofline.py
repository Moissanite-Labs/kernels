"""Check byte accounting, resource limits and saved predictions."""
import csv
from fractions import Fraction
import io
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))
import roofline as roof  # noqa: E402

RTX, H200, UNIFIED = roof.DEVICES


class WireCost(unittest.TestCase):
    def test_lut_groups(self):
        for b in (3, 4):
            for n in (1, 63, 64, 65, 10**9):
                p = roof.packet(f"LUT-{b}", n)
                self.assertEqual(p.size, 24 + ((n + 63) // 64) * (8*b + 2))
                self.assertEqual(p.tail_bits, 0)
        self.assertEqual(roof.packet("LUT-3").size, 406_250_024)
        self.assertEqual(roof.packet("LUT-4").size, 531_250_024)

    def test_w80_tail_and_group_switch(self):
        for b in (3, 4):
            for n in (1, 12, 25, 9995, 9996, 9997, 9999, 10000, 10001, 10**9):
                p = roof.packet(f"W80-{b}", n)
                group = (12 if b == 3 else 6) if p.padded_weights < 10000 else (6 if b == 3 else 4)
                self.assertEqual(2 * p.pairs_per_id, group)
                self.assertEqual(p.padded_weights % group, 0)
                self.assertTrue(n <= p.padded_weights < n + group)
                code_bits = (p.padded_weights // group) * 7 + (p.padded_weights // 2) * 3
                self.assertEqual((p.size - 340) * 8, code_bits + p.tail_bits)
                self.assertTrue(0 <= p.tail_bits < 8)
        self.assertEqual(roof.packet("W80-3", 12).tail_bits, 7)
        self.assertEqual(roof.packet("W80-4", 10000).tail_bits, 4)
        self.assertEqual(roof.packet("W80-4").size, 406_250_340)
        self.assertEqual(roof.packet("W80-3").size, 333_333_674)

    def test_uint32_and_invalid_layouts(self):
        for b in (3, 4):
            self.assertEqual(roof.packet(f"W80-{b}", 2**32 - 4).padded_weights, 2**32 - 4)
            for n in (0, -1, True, 13.5, 2**32 - 3, 2**32 - 1, 2**32):
                with self.assertRaises(ValueError):
                    roof.packet(f"W80-{b}", n)
        with self.assertRaises(ValueError):
            roof.packet("W80")


class Ceilings(unittest.TestCase):
    def test_dense_capacity_floor(self):
        # 14B at four bits exceeds six GiB. Preferring a hot subset cannot
        # reduce misses when all weights are needed for every token.
        r = roof.predict(RTX, "14B", "LUT-4", miss_fraction=0)
        self.assertEqual(r["miss_B"], 7_437_500_336 - 6 * 2**30)
        self.assertEqual(r["pcie_s"], Fraction(995_049_392, 24 * 10**9))
        self.assertEqual(r["device_B"], 7_437_500_336 + 995_049_392)
        self.assertEqual(roof.predict(RTX, "14B", "LUT-3")["miss_B"], 0)
        self.assertEqual(roof.predict(RTX, "14B", "LUT-4", reserve_gib=1)["miss_B"], 0)

    def test_sparse_partial_residency(self):
        r = roof.predict(RTX, "35B-A3B", "LUT-4")
        self.assertEqual(r["active_B"], 3 * 531_250_024)
        self.assertEqual(r["total_B"], 35 * 531_250_024)
        missing = r["total_B"] - 6 * 2**30
        self.assertTrue(35 * (r["miss_B"] - 1) < 3 * missing <= 35 * r["miss_B"])
        self.assertEqual(r["serial_ceiling_tok_s_decimal"], "21.337892")
        hot = roof.predict(RTX, "35B-A3B", "LUT-4", miss_fraction=0)
        self.assertEqual(hot["miss_B"], 0)
        self.assertGreater(hot["serial_ceiling_tok_s"], r["serial_ceiling_tok_s"])

    def test_unified_and_forced_transfer(self):
        u = roof.predict(UNIFIED, "8B", "W80-4", miss_fraction=1)
        self.assertEqual((u["pcie_s"], u["miss_B"], u["pcie_B_s"]), (0, 0, 0))
        self.assertEqual(u["serial_ceiling_tok_s"], Fraction(400 * 10**9, 8 * 406_250_340))
        slow = roof.predict(H200, "8B", "W80-4", miss_fraction=1, efficiency=Fraction(1, 2),
                            pcie_gbps=Fraction(65, 2))
        self.assertEqual(slow["miss_B"], slow["active_B"])
        self.assertEqual(slow["pcie_s"], Fraction(2 * slow["active_B"], 65 * 10**9))
        self.assertEqual(slow["device_s"], Fraction(4 * slow["active_B"], 4800 * 10**9))

    def test_invalid_inputs(self):
        tiny = roof.Device("test", 4 * 2**30, 10**11, True)
        with self.assertRaises(ValueError):
            roof.predict(tiny, "8B", "LUT-4")
        for kwargs in (dict(reserve_gib=8), dict(reserve_gib=-1), dict(efficiency=0),
                       dict(efficiency=Fraction(11, 10)), dict(pcie_gbps=0),
                       dict(miss_fraction=2), dict(miss_fraction=-1), dict(efficiency=0.5)):
            out = io.StringIO()
            with self.assertRaises(ValueError):
                roof.write_csv(out, **kwargs)
            self.assertEqual(out.getvalue(), "")

    def test_all_rows_and_saved_report(self):
        out = io.StringIO()
        roof.write_csv(out)
        self.assertEqual(out.getvalue().encode(), (ROOT / "results" / "roofline.csv").read_bytes())
        rows = list(csv.DictReader(io.StringIO(out.getvalue())))
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({(r["device"], r["workload"], r["codec"]) for r in rows}), 36)
        for r in rows:
            read, host = Fraction(r["device_s"]), Fraction(r["pcie_s"])
            serial, overlap = Fraction(r["serial_ceiling_tok_s"]), Fraction(r["overlap_ceiling_tok_s"])
            self.assertEqual(serial * (read + host), 1)
            self.assertEqual(overlap * max(read, host), 1)
            self.assertTrue(0 < serial <= overlap <= Fraction(r["local_peak_tok_s"]))
            self.assertEqual(int(r["device_B"]), int(r["active_B"]) + int(r["miss_B"]))
            self.assertLessEqual(abs(serial - Fraction(r["serial_ceiling_tok_s_decimal"])),
                                 Fraction(1, 2_000_000))


if __name__ == "__main__":
    unittest.main()
