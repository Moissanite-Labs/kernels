"""CPU fixtures only. These tests never certify model fidelity or GPU performance."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import copy

import torch
from transformers import AutoModelForCausalLM, Lfm3Config

import factorial
import lut4
import ridge

torch.set_num_threads(2)


class Fixture(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)

    def test_structure(self):
        probe = json.loads((HERE / "results/preflight.json").read_text())
        self.assertEqual(probe["native_meta"]["cls"], "Lfm3ForCausalLM")
        self.assertEqual(probe["final_norm"], lut4.NORM)
        expected = {
            f"layers.{i}.{name}"
            for i, kind in enumerate(probe["layers"])
            for block in lut4.groups(kind)
            for name in block
        }
        self.assertEqual(set(probe["linears"]), expected)
        self.assertEqual(len(expected), 153)
        self.assertTrue(all(w % 64 == 0 for _, w in probe["linears"].values()))
        self.assertEqual(
            sum(h * w // 64 for h, w in probe["linears"].values()), 22910464
        )

    def test_inputs(self):
        data = json.loads((HERE / "results/sources.json").read_text())
        self.assertEqual(
            [data[k]["rows"] for k in ("train", "wiki", "math", "arc")],
            [36718, 4358, 1319, 1172],
        )
        probe = json.loads((HERE / "results/preflight.json").read_text())
        self.assertTrue(probe["teacher"]["ok"] and probe["tokenizer"]["ok"])
        self.assertTrue(
            all(
                probe["files"][k]["bytes"] > 0
                for k in (
                    "config.json",
                    "model.safetensors",
                    "LICENSE",
                    "tokenizer.json",
                    "tokenizer_config.json",
                )
            )
        )
        overlap = json.loads((HERE / "results/overlap.json").read_text())
        self.assertEqual(overlap["status"], "verified")
        self.assertEqual(overlap["tokens"], 16384)
        self.assertEqual(
            [w["kind"] for w in overlap["windows"]], (["prose"] * 3 + ["code"]) * 16
        )
        self.assertEqual(set(overlap["splits"]), {"wiki", "long", "math", "arc"})
        for counts in list(overlap["tests"].values()) + list(
            overlap["splits"].values()
        ):
            self.assertEqual(
                (counts["common_8grams"], counts["common_64chars"]), (0, 0)
            )

    def test_measurements(self):
        from telemetry import Sample, energy

        samples = [Sample(i / 100, 10 + i, 50, 0, 0, 2) for i in range(101)]
        out = energy(samples, 0.0, 1.0, 120, "fixture")
        self.assertAlmostEqual(out["nvml_avg_power_w"], 60)
        self.assertAlmostEqual(out["energy_j_per_tok"], 0.5)
        self.assertAlmostEqual(out["energy_tok_per_j"], 2)
        self.assertAlmostEqual(out["energy_wh_run"], 1 / 60)
        with self.assertRaises(ValueError):
            energy(samples[1:], 0.0, 1.0, 120, "fixture")

    def test_score(self):
        from score import row

        r = row(torch.tensor([[0.5, 2, 1], [0.25, 0, 0]], dtype=torch.float64))
        self.assertEqual(r["nll"], 1.0)
        self.assertAlmostEqual(r["ppl"], 2.718281828459045)
        self.assertEqual(r["top1_pct"], 50)
        self.assertEqual(r["kl"], 0.375)

    def test_transform(self):
        x = torch.randn(10, 64, dtype=torch.float64)
        torch.testing.assert_close(x, lut4.fwht(lut4.fwht(x)))

    def test_rounded_pair(self):
        a = torch.arange(0, 0x7C00, dtype=torch.int16).view(torch.float16)
        for gain in (
            torch.rand_like(a, dtype=torch.float32) - 0.5,
            0.25 * torch.ones_like(a),
        ):
            s, n = lut4.fold_pair(a, gain)
            d = s.double() - a.double()
            self.assertTrue(torch.equal(d, a.double() - n.double()))
            self.assertTrue((d.abs() <= 0.25 * a.double()).all())
            self.assertTrue((d * gain >= 0).all())
        with self.assertRaises(ValueError):
            lut4.fold_pair(a, torch.full_like(a, float("nan")))

    def test_ridge(self):
        z = torch.randn(4, 160, 7, dtype=torch.float64)
        e = torch.randn(4, 160, 1, dtype=torch.float64)
        gram = z.mT @ z
        cross = (z.mT @ e).squeeze(-1)
        sols = ridge.solve(gram, cross)
        self.assertEqual(sols.shape, (4, 7, 12))
        eye = torch.eye(7, dtype=z.dtype)
        avg = torch.ones_like(eye) / 7
        tau = gram.sum((1, 2))[:, None, None]
        for i, (a, b) in enumerate(ridge.grid(7)):
            d = sols[:, :, i]
            if b is None:
                self.assertTrue(
                    torch.equal(d, d.mean(1, True).expand_as(d))
                    or torch.allclose(d, d.mean(1, True))
                )
                if a is None:
                    self.assertEqual(d.abs().max(), 0)
                else:
                    torch.testing.assert_close(
                        d[:, 0], cross.sum(1) / ((1 + a) * tau.flatten())
                    )
            else:
                normal = gram + tau * (b * (eye - avg) + (a or 0) * avg) / 7
                resid = (normal @ d.unsqueeze(-1)).squeeze(-1) - cross
                if a is None:
                    torch.testing.assert_close(d.sum(1), torch.zeros(4, dtype=z.dtype))
                    resid = resid - resid.mean(1, True)
                torch.testing.assert_close(resid, torch.zeros_like(resid))

    def test_folds(self):
        x = torch.randn(48, 5, 128)
        p = lut4.Packed(4, 128, 100, "cpu")
        w = torch.randn(4, 128)
        p.quantize(w)
        y = x @ w.T
        d, cost, base = ridge.fit(p, x, y)
        self.assertEqual(tuple(d.shape), (4, 2, 12))
        self.assertEqual(tuple(cost.shape), (4, 12))
        torch.testing.assert_close(cost[:, 0], torch.zeros_like(base))
        torch.testing.assert_close(
            base,
            (p(x) - y).double().square().reshape(4, -1).sum(1),
            rtol=1e-5,
            atol=1e-5,
        )

    @torch.no_grad()
    def test_tiny_local_roundtrip(self):
        c = Lfm3Config(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=3,
            layer_types=["conv", "full_attention", "sliding_attention"],
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            bos_token_id=1,
            pad_token_id=0,
            eos_token_id=2,
            sliding_window=8,
        )
        model = AutoModelForCausalLM.from_config(c, dtype=torch.bfloat16).eval()
        frozen = {
            k: v.clone()
            for k, v in model.state_dict().items()
            if v.ndim != 2 or k in ("lm_head.weight", "model.embed_tokens.weight")
        }
        teacher = copy.deepcopy(model)
        lut4.replace(model, True)
        self.assertEqual(sum(isinstance(m, lut4.Packed) for m in model.modules()), 21)
        for k, v in frozen.items():
            self.assertTrue(torch.equal(v, model.state_dict()[k]))
        ids = torch.arange(16).unsqueeze(0)
        first = model(ids, use_cache=False).logits
        self.assertTrue(torch.isfinite(first).all())
        with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as tmp:
            path = Path(tmp) / "fixture.safetensors"
            lut4.serialize(model, path)
            restored = lut4.load_packed(c, path)
            self.assertIs(restored.model.embed_tokens.weight, restored.lm_head.weight)
            self.assertTrue(torch.equal(first, restored(ids, use_cache=False).logits))

        labels = torch.randint(0, c.vocab_size, (64, 8))
        arms, selection = factorial.calibrate(teacher, model, labels)
        self.assertEqual(len(selection["ridge"]), 21)
        self.assertEqual(len(selection["R"]["cv"]), 9)
        self.assertEqual(len(selection["SR"]["cv"]), 27)
        self.assertIn(selection["winner"], ("S", "S+R"))
        with tempfile.TemporaryDirectory(dir=Path.home() / ".cache") as tmp:
            path = Path(tmp) / "fixture.safetensors"
            records = []
            for changes in arms.values():
                state = model.state_dict()
                for k, v in changes.items():
                    state[k].copy_(v)
                lut4.serialize(model, path)
                with path.open("rb") as f:
                    prefix = f.read(8)
                    records.append(
                        (
                            path.stat().st_size,
                            prefix,
                            f.read(int.from_bytes(prefix, "little")),
                        )
                    )
                self.assertTrue(
                    torch.isfinite(model(ids, use_cache=False).logits).all()
                )
            self.assertEqual(len(set(records)), 1)
        for k in arms["A"]:
            a, s, n, r, sr = [arms[t][k] for t in ("A", "S", "N_scale", "R", "S+R")]
            if k == lut4.NORM:
                self.assertTrue(torch.equal(a, s) and torch.equal(a, n))
            else:
                self.assertTrue(torch.equal(r, a) and torch.equal(sr, s))
                self.assertTrue(
                    torch.equal(n.double() - a.double(), a.double() - s.double())
                )

    def test_contrasts(self):
        c = factorial.contrasts({"A": 13, "S": 10, "R": 9, "S+R": 5, "N_scale": 17})
        self.assertEqual(c["interaction"], -1)
        self.assertEqual(c["total"], c["scale"] + c["readout"] + c["interaction"])

    def test_no_weights(self):
        self.assertFalse(
            [
                p
                for p in HERE.rglob("*")
                if p.suffix
                in {
                    ".safetensors",
                    ".pt",
                    ".bin",
                    ".slqi",
                    ".slqw",
                    ".slhs",
                    ".slgb",
                    ".gguf",
                }
            ]
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
