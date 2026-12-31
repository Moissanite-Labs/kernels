"""Exercise draft selection, rollback lengths and telemetry without a GPU."""

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from v4_turbo.lookup import check_parity, commit_length, draft, index
from v4_turbo.telemetry import Sample, energy


class Tests(unittest.TestCase):
    def test_policy(self):
        prefix = list(range(12))
        earlier = list(range(20, 27))
        later = list(range(30, 37))
        table = index(prefix + earlier + prefix[-4:] + later, 8)
        self.assertEqual(draft(table, prefix), earlier)
        self.assertEqual(draft(table, prefix[-4:]), later)
        self.assertIsNone(draft(table, prefix[-3:]))
        self.assertIsNone(draft(index(prefix[:10], 8), prefix[:4]))

    def test_rollback(self):
        p = list(range(7))
        for i in range(8):
            v = p[:i] + [91] * (8 - i)
            n = commit_length(p, v)
            self.assertEqual(n, i + 1)
            self.assertEqual(v[:n], p[:i] + [91])
        with self.assertRaises(ValueError):
            commit_length(p, p)

    def test_parity(self):
        check_parity([5, 3], [5, 3])
        for other in ([5, 4], [5], [5, 3, 4]):
            with self.assertRaises(RuntimeError):
                check_parity([5, 3], other)

    def test_power(self):
        samples = [Sample(t / 100, 50 + t, 60, 1, 1, 0, 90) for t in range(101)]
        row = energy(samples, 0.005, 0.995, 10, "test")
        self.assertAlmostEqual(row["nvml_avg_power_w"], 100)
        self.assertAlmostEqual(row["energy_j_per_tok"], 9.9)
        with self.assertRaises(RuntimeError):
            energy(samples[:2] + samples[-2:], 0, 1, 10, "test")

    def test_sources_and_cli(self):
        for path in [*ROOT.glob("*.py"), *(ROOT / "v4_turbo").glob("*.py")]:
            compile(path.read_bytes(), path.name, "exec")
        help_text = subprocess.check_output(
            [sys.executable, "-I", "-B", str(ROOT / "generate_v4_turbo.py"), "--help"],
            text=True,
        )
        self.assertIn("--verify-parity", help_text)
        self.assertIn("suffix-pld", help_text)

    def test_import(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("Install requirements.txt for the tensor runtime import")
        import torch

        from v4_turbo import chunk, decode, native

        self.assertFalse(torch.cuda.is_initialized())
        self.assertEqual(decode.WIDTH, 8)
        self.assertTrue(callable(chunk.chunked))
        self.assertEqual(native.library.cache_info().currsize, 0)


if __name__ == "__main__":
    unittest.main()
