"""CPU tests, including a real packed tile and independent dense reference solves."""

import os, sys, unittest, ast
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load, save

HERE = Path(__file__).resolve().parent
RELEASE = Path(os.environ.get("DORY_BASELINE_DIR", HERE / "baseline/Dory-2.0-4B-SphereMap-v4-LUT4"))
sys.path[:0] = [str(HERE), str(RELEASE)]
import ridge
import dory_lut4_v4 as runtime
import json


def tile():
    recipe = json.loads((RELEASE / "config.json").read_text())["lut4_config"]
    key = "model.layers.0.mixer.q_proj"
    with safe_open(RELEASE / "model.safetensors", framework="pt", device="cpu") as f:
        q = f.get_tensor(key + ".qindices_u4")[:16]
        s = f.get_tensor(key + ".scales_f16")[:16]
    d = runtime.diagonal(q.size(1) * 2, recipe["diagonal_seeds"][key], "cpu").half()
    lut = torch.tensor(recipe["books"][key], dtype=torch.float16)
    return q, s, d, lut


class Tests(unittest.TestCase):
    def test_packed_runtime(self):
        from runtime_files import runtime_files, LOADER, DECODER
        import hashlib

        base = json.loads((HERE / "results/pre.json").read_text())
        digest = "d" * 64
        patched = runtime_files(RELEASE, base, digest)
        self.assertEqual(set(patched), {LOADER, DECODER})
        for name, code in patched.items():
            compile(code, name, "exec")
        tree = ast.parse(patched[LOADER])
        tiles = [
            n.value
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "tile" for t in n.targets)
        ]
        self.assertEqual(len(tiles), 1)
        self.assertEqual(ast.literal_eval(tiles[0].body), 8192)
        self.assertEqual(ast.literal_eval(tiles[0].orelse), 512)
        self.assertIn(digest.encode(), patched[DECODER])
        self.assertIn(
            hashlib.sha256(patched[LOADER]).hexdigest().encode(), patched[DECODER]
        )
        self.assertNotIn(base["packed/model.safetensors"].encode(), patched[DECODER])
        base["packed/" + LOADER] = "0" * 64
        with self.assertRaises(ValueError):
            runtime_files(RELEASE, base, digest)

    def test_json_fit(self):
        from data import verify_record

        rows = json.loads((HERE / "results/fit_M.json").read_text())
        norm = json.loads((HERE / "results/fit.json").read_text())["norm"]["M"]
        for saved, fields in ((rows, ("pair", "etas")), (norm, ("steps", "penalties"))):
            live = {k: dict(row) for k, row in saved.items()}
            for row in live.values():
                for key in fields:
                    row[key] = tuple(row[key])
            self.assertNotEqual(live, saved)
            verify_record(live, saved, "fit")
            row[fields[0]] = (999,)
            with self.assertRaisesRegex(ValueError, fields[0]):
                verify_record(live, saved, "fit")
        key = next(iter(rows))
        for field, value in (
            ("changed", 0),
            ("index", False),
            ("rms_delta", rows[key]["rms_delta"] + 1e-15),
            ("base_sse", float("nan")),
        ):
            with self.assertRaises(ValueError):
                verify_record({**rows, key: {**rows[key], field: value}}, rows, "fit")
        with self.assertRaises(ValueError):
            verify_record({}, rows, "fit")

    def test_release_thresholds(self):
        from rules import release_thresholds

        fit = json.loads((HERE / "results/fit.json").read_text())
        q, best = fit["quality"], fit["best"]
        self.assertTrue(release_thresholds(q, best))
        for key, factor in (("eval_in", 0.701), ("eval_ood", 0.751), ("arc", 0.831)):
            current = q[key][best]
            saved = current["kl"]
            current["kl"] = q[key]["A"]["kl"] * factor
            self.assertFalse(release_thresholds(q, best))
            current["kl"] = saved
        q["eval_in"][best]["ppl"] = 21.01631
        self.assertFalse(release_thresholds(q, best))

    def test_rule(self):
        from rules import select

        rows = {k: [[0.03, 0.03]] * 8 for k in ("P", "M", "P+N", "M+N")}
        self.assertEqual(select(rows)["best"], "M")
        rows["P+N"] = [[0.01, 0.03]] * 8
        self.assertEqual(select(rows)["best"], "M")
        rows["P+N"] = [[0.01, 0.029]] * 8
        self.assertEqual(select(rows)["best"], "P+N")
        rows["M+N"] = [[0.02, 0.02]] * 8
        self.assertEqual(select(rows)["best"], "M+N")
        rows["M"] = [[float("nan"), 0.02]] * 8
        with self.assertRaises(ValueError):
            select(rows)

    def test_anchored_gate(self):
        from rules import fidelity, KEYS

        def row(ppl, kl, top=90):
            return dict(ppl=ppl, kl=kl, top1_pct=top, windows=[[0, kl]] * 8)

        scores = {
            k: dict(
                A=row(5, 0.05),
                teacher=row(6, 0),
                Null=row(5, 0.06),
                M=row(5.01, 0.02, 91),
            )
            for k in KEYS
        }
        scores["eval_in"]["teacher"]["ppl"] = 4
        scores["eval_in"]["M"]["ppl"] = 4.9

        def ok():
            return all(v["passed"] for v in fidelity(scores, "M").values())

        self.assertTrue(ok())
        scores["arc"]["M"]["ppl"] = 5.016
        self.assertFalse(ok())
        scores["arc"]["M"]["ppl"] = 4.9
        scores["arc"]["M"]["windows"][4] = [0, 0.05]
        self.assertFalse(ok())
        scores["arc"]["M"]["windows"][4] = [0, 0.03]
        self.assertTrue(ok())
        scores["arc"]["Null"]["kl"] = 0.05
        self.assertFalse(ok())

    def test_calibration_design(self):
        import audit

        d = audit.read(HERE / "results/corpus.json")
        self.assertTrue(audit.design(d))
        d["indices"]["holdout"][0] = d["indices"]["M"][0]
        with self.assertRaises(ValueError):
            audit.design(d)

    def test_full_shard_roundtrip(self):
        import os

        with os.fdopen(os.memfd_create("sample"), "w+b") as f:
            tensor = torch.tensor([[0.25, -0.0]], dtype=torch.float16)
            f.write(save({"sample.scales_f16": tensor}))
            f.flush()
            with safe_open(
                Path("/proc/self/fd") / str(f.fileno()), framework="pt"
            ) as handle:
                self.assertTrue(
                    torch.equal(
                        handle.get_tensor("sample.scales_f16").view(torch.uint8),
                        tensor.view(torch.uint8),
                    )
                )

    def test_integrals(self):
        from meter import integrate

        samples = [(i / 100, 30.0 + i, 60, 0, 0, 500, 95) for i in range(101)]
        r = integrate(samples, 0.125, 0.875, 60)
        self.assertAlmostEqual(r["nvml_avg_power_w"], 80.0)
        self.assertAlmostEqual(r["energy_j_per_tok"], 1.0)
        self.assertAlmostEqual(r["energy_wh_run"], 1 / 60)
        self.assertAlmostEqual(r["energy_tok_per_j"], 1.0)

    def test_macro(self):
        torch.manual_seed(16005)
        x = torch.randn(8, 512, 128)
        y = torch.randn(8, 512, 4)
        w = torch.randn(4, 128)
        gate = torch.randn(2, 4)
        g, r, s = ridge.block_stats(x, w, gate, y)
        z = ridge.groups(x, w) * gate.T.repeat_interleave(256, 1)[None, :, :, None]
        e = y.transpose(1, 2) - z.sum(-1)
        torch.testing.assert_close(g, (z.mT @ z).sum(0), rtol=1.0e-5, atol=0.05)
        torch.testing.assert_close(
            r, ((z.mT @ e.unsqueeze(-1)).sum(0)).squeeze(-1), rtol=1.0e-5, atol=0.05
        )
        torch.testing.assert_close(s, e.square().sum(dtype=torch.double))

    def test_proposals(self):
        from readout import folds

        stats = torch.rand(8, 3, 23, dtype=torch.float64)
        result = folds(stats)
        self.assertEqual(result.shape, (8, 13, 23))
        self.assertTrue(torch.equal(result[:, 0], torch.ones_like(result[:, 0])))
        for j in range(8):
            changed = stats.clone()
            changed[j] *= 100
            self.assertTrue(torch.equal(result[j], folds(changed)[j]))
            self.assertEqual(result[j, 1].unique().numel(), 1)

    def test_duplicate(self):
        from corpus import grams

        ids = tuple(range(50))
        self.assertEqual(len(grams(ids, 8)), 43)
        self.assertTrue(grams(ids, 8).isdisjoint(grams(tuple(range(43, 80)), 8)))
        self.assertFalse(grams(ids, 8).isdisjoint(grams(tuple(range(42, 80)), 8)))

    def setUp(self):
        torch.manual_seed(16005)

    def test_groups(self):
        q, s, d, lut = tile()
        x = torch.randn(8, 5, 3072).bfloat16()
        w = runtime.expand(q, s, d, lut, torch.bfloat16)
        z = ridge.groups(x, w)
        torch.testing.assert_close(
            z.sum(-1).transpose(1, 2), x.float() @ w.float().T, atol=2e-5, rtol=1e-5
        )
        # Exact powers of two isolate group indexing from FP16 rounding.
        g = torch.ones_like(s)
        g[::2, ::3] = 0.5
        g[1::2, 1::3] = 2
        altered = runtime.expand(q, s * g, d, lut, torch.bfloat16)
        torch.testing.assert_close(
            (z * g[None, :, None, :]).sum(-1).transpose(1, 2),
            x.float() @ altered.float().T,
            atol=2e-5,
            rtol=1e-5,
        )

        key = "model.layers.0.mixer.z_proj"
        with safe_open(
            RELEASE / "model.safetensors", framework="pt", device="cpu"
        ) as f:
            raw = f.get_tensor(key + ".qweight_i8")[:16]
            scale = f.get_tensor(key + ".scales_f16")[:16]
        original = runtime.expand(raw, scale, None, lut, torch.bfloat16)
        shifted = runtime.expand(raw, scale * g, None, lut, torch.bfloat16)
        partial = ridge.groups(x, original)
        torch.testing.assert_close(
            (partial * g[None, :, None, :]).sum(-1).transpose(1, 2),
            x.float() @ shifted.float().T,
            atol=2e-5,
            rtol=1e-5,
        )

    def test_loo(self):
        z = torch.randn(8, 2, 32, 6, dtype=torch.double)
        y = torch.randn(8, 2, 32, dtype=torch.double)

        def slopes(x, e):
            G = ridge.exclusions(x.mT @ x)
            r = ridge.exclusions((x.mT @ e.unsqueeze(-1)).squeeze(-1))
            return ridge.solve(G, r).view(9, 2, 6, -1)

        base = slopes(z, y)
        for i in range(8):
            v, e = z.clone(), y.clone()
            # Perturb all four visits of the same window together.
            v[i] *= 1000
            e[i] += 42
            self.assertTrue(torch.equal(slopes(v, e)[i], base[i]))
            keep = torch.arange(8) != i
            x = z[keep, 0].reshape(-1, 6)
            t = y[keep, 0].flatten()
            G = x.T @ x
            r = x.T @ t
            tau = G.sum()
            u = torch.ones(6, dtype=torch.double) / 6
            for j, (a, b) in enumerate(ridge.GRID):
                if b is None:
                    ref = (
                        torch.zeros_like(u)
                        if a is None
                        else torch.ones_like(u) * r.sum() / ((1 + a) * tau)
                    )
                else:
                    M = G + b * tau * torch.eye(6, dtype=torch.double) / 6
                    if a is None:
                        M = torch.cat((M, u[None, :]))
                        M = torch.cat((M, torch.cat((u, u.new_zeros(1)))[:, None]), 1)
                        ref = torch.linalg.solve(M, torch.cat((r, r.new_zeros(1))))[:6]
                    else:
                        ref = torch.linalg.solve(
                            M + (a - b) * tau * torch.outer(u, u), r
                        )
                torch.testing.assert_close(base[i, 0, :, j], ref, rtol=1e-9, atol=1e-10)

    def test_scores(self):
        z = torch.randn(8, 4, 32, 6, dtype=torch.double)
        target = torch.randn(8, 32, 4).double()
        loss, _, _ = ridge.cv_chunk(z, target)
        e = target.transpose(1, 2) - z.sum(-1)
        for i in range(8):
            ids = torch.arange(8) != i
            v = z[ids]
            r = e[ids]
            d = ridge.solve(
                (v.mT @ v).sum(0), (v.mT @ r.unsqueeze(-1)).sum(0).squeeze(-1)
            )
            pred = z[i] @ d.clamp(-0.25, 0.25)
            expected = (pred.square() - 2 * pred * e[i, :, :, None]).sum(
                (0, 1), dtype=torch.double
            )
            torch.testing.assert_close(loss[i], expected, atol=1e-10, rtol=1e-10)

    def test_null(self):
        delta = torch.randn(96, 48)
        p = ridge.shuffled(delta, torch.Generator().manual_seed(16005))
        self.assertTrue(
            torch.equal(p.flatten().sort().values, delta.flatten().sort().values)
        )
        self.assertFalse(torch.equal(p, delta))

    def test_fold(self):
        s = torch.tensor([[0, 2**-20, 2**-14, 2.0, 2.0]], dtype=torch.float16)
        g = torch.tensor([[0.8, 0.8, 0.8, -1.0, 2.0]])
        self.assertEqual(ridge.fold(s, g).tolist(), [[0, 2**-20, 2**-14, 1.5, 2.5]])
        for v in [float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                ridge.fold(s, g * v)
        with self.assertRaises(ValueError):
            ridge.fold(torch.full_like(s, 65504), g)

    def test_bit_exact_reload(self):
        q, s, d, lut = tile()
        f = ridge.fold(s, 1 + 0.05 * torch.randn_like(s.float()))
        packed = dict(q=q.clone(), s=f, d=d, lut=lut)
        reloaded = load(save(packed))
        x = torch.randn(8, 3072).bfloat16()

        def logits(t):
            return x @ runtime.expand(t["q"], t["s"], t["d"], t["lut"], x.dtype).T

        for k, v in packed.items():
            self.assertTrue(
                torch.equal(v.view(torch.uint8), reloaded[k].view(torch.uint8))
            )
        self.assertEqual((logits(packed) - logits(reloaded)).abs().max().item(), 0.0)

    def test_no_bare_assertions(self):
        for path in HERE.glob("*.py"):
            self.assertFalse(
                any(
                    isinstance(n, ast.Assert)
                    for n in ast.walk(ast.parse(path.read_text()))
                )
            )


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main(verbosity=2)
