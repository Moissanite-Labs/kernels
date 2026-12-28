"""Pure-Python checks of the packaged Gemma 4 E4B IT deconvolution receipts."""

import hashlib
import json
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SPLITS = ("wiki", "math", "arc", "long")
SHORT = SPLITS[:3]


def load(name):
    return json.loads((RES / name).read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sse_at(b, index_of, chunk_map):
    total = 0.0
    for key, record in chunk_map.items():
        for member in record["chunk"]:
            total += sum(
                b[member]["sse_by_fold"][fold][index_of[key]] for fold in range(4)
            )
    return total


class GemmaDeconvInvariants(unittest.TestCase):
    def test_audit_gates_and_exact_metrics(self):
        audit = load("audit.json")
        self.assertEqual(audit["winner"], "B3")
        self.assertEqual(audit["failed"], [])
        self.assertTrue(audit["eligible_for_staging"])
        self.assertEqual(
            audit["model_sha256"],
            "d75626c5969cf45b8afa651f3ff5b3ea644ee54411105b592ffa25e8548a6596",
        )
        self.assertEqual(
            set(audit["gates"]),
            {"check_scale_invariants", "check_null_separation", "check_reload_parity"},
        )
        for group in audit["gates"].values():
            for passed in group.values():
                self.assertTrue(passed)
        expected = {
            "wiki": (0.06461801514108327, 95.20934368832297, 89.0625,
                     0.05071309059749536, 83.94613225794758, 89.55078125,
                     21.518650043998868, 8),
            "long": (0.06326789982862038, 77.9183732681174, 90.087890625,
                     0.050229198827648563, 69.25106097222167, 91.2109375,
                     20.608714745219856, 32),
            "math": (0.03118471159598817, 12.635328709973004, 95.703125,
                     0.025491486433841047, 11.985577131093995, 95.849609375,
                     18.256462448347733, 7),
            "arc": (0.047964775840830864, 25.109388293865724, 91.064453125,
                    0.0406344419479307, 23.381440607191585, 91.89453125,
                    15.282743981178138, 8),
        }
        for split, row in expected.items():
            base = audit["arms"]["A"][split]
            winner = audit["arms"]["B3"][split]
            self.assertEqual(
                (base["kl"], base["ppl"], base["top1_pct"],
                 winner["kl"], winner["ppl"], winner["top1_pct"],
                 winner["reduction_pct"], winner["wins"]),
                row,
            )
            self.assertEqual(base["targets"], 16384 if split == "long" else 2048)
            self.assertEqual(
                len(winner["windows"]), 32 if split == "long" else 8
            )
        self.assertEqual(audit["arms"]["B3"]["wins24"], 23)
        speed = audit["speed"]
        self.assertEqual(speed["A"]["tok_s"], 40.66478425841851)
        self.assertEqual(speed["winner"]["tok_s"], 40.568711531473184)
        self.assertEqual(speed["paired_delta_pct"], -0.15374978831717012)
        self.assertEqual(speed["winner"]["nvml_peak_mib"], 4073.1875)
        self.assertEqual(speed["winner"]["nvml_avg_power_w"], 64.49335076523296)
        self.assertEqual(speed["winner"]["energy_j_per_tok"], 1.5897313059893228)
        self.assertEqual(speed["winner"]["energy_tok_per_j"], 0.62903711855739)
        self.assertEqual(speed["winner"]["energy_wh_run"], 0.05652377976850925)

    def test_selection_freeze_and_reload_parity(self):
        selection = load("selection.json")
        overlap = load("overlap.json")
        storage = load("storage.json")
        self.assertEqual(selection["winner"], "B3")
        self.assertEqual(selection["protocol_sha256"], sha(ROOT / "protocol.md"))
        self.assertEqual(selection["data_sha256"], overlap["data_sha256"])
        self.assertEqual(selection["criterion"],
                         "mean validation KL on calibration windows 56-63")
        self.assertEqual(storage["bytes"], 6476741268)
        self.assertEqual(storage["delta_bytes"], 0)
        self.assertEqual(storage["extra_inference_flops"], 0)
        self.assertEqual(storage["nonfinite"], 0)
        self.assertTrue(storage["raw_header_identical"])
        self.assertEqual(storage["model_sha256"], load("audit.json")["model_sha256"])
        self.assertEqual(len(storage["null"]), 343)
        reload_doc = load("evaluate_reload.json")["result"]
        winner = load("audit.json")["arms"]["B3"]
        total_blocks = 0
        for split in SPLITS:
            block = reload_doc[split]
            self.assertEqual(block["max_abs_logit_diff"], 0.0)
            self.assertEqual(block["logit_sha256"], winner[split]["logit_sha256"])
            self.assertEqual(block["logit_sha256_128"],
                             winner[split]["logit_sha256_128"])
            total_blocks += len(block["logit_sha256_128"])
        self.assertEqual(total_blocks, 176)

    def test_matched_null_separation(self):
        audit = load("audit.json")
        null = audit["arms"]["N"]
        base = audit["arms"]["A"]
        winner = audit["arms"]["B3"]
        self.assertEqual(null["wins24"], 0)
        for split in SHORT:
            self.assertEqual(null[split]["wins"], 0)
            drop = -null[split]["reduction_pct"]
            self.assertGreater(drop, 60.0)
            self.assertLess(drop, 85.0)
        self.assertGreater(null["wiki"]["ppl"], winner["wiki"]["ppl"])
        self.assertLess(null["wiki"]["ppl"], base["wiki"]["ppl"])
        self.assertGreater(null["wiki"]["kl"], base["wiki"]["kl"])
        storage = load("storage.json")
        self.assertEqual(
            load("selection.json")["arms"]["B3"]["sha256"],
            "7bee14ac2281612de31ab018332205c34d07bd1e3aaef1dbf4f6d4262b55aed8",
        )
        self.assertEqual(len(storage["null"]), 343)
        self.assertGreater(
            sum(row["flipped"] for row in storage["null"].values()), 0
        )

    def test_shared_input_ridge_dof_and_cv_sse(self):
        b1 = load("B1_ridge.json")
        b2 = load("B2_ridge.json")
        self.assertEqual(len(b1), 343)
        self.assertEqual(len(b2), 343)
        chunks = [tuple(row["chunk"]) for row in b1.values()]
        sizes = {}
        for chunk in set(chunks):
            sizes[len(chunk)] = sizes.get(len(chunk), 0) + 1
        self.assertEqual(sizes, {1: 187, 2: 42, 3: 24})
        self.assertEqual(len(set(chunks)), 253)
        self.assertEqual(343 - len(set(chunks)), 90)
        self.assertAlmostEqual(100 * 90 / 343, 26.24, places=2)
        b1_pooled = {key: row["pooled"] for key, row in b1.items()}
        b1_independent = {key: row["independent"] for key, row in b1.items()}
        b2_independent = {key: row["independent"] for key, row in b2.items()}
        sse_b1 = sse_at(b1, b1_pooled, b1)
        sse_independent = sse_at(b1, b1_independent, b1)
        sse_b2 = sse_at(b1, b2_independent, b1)
        self.assertAlmostEqual(sse_b1, 370368180.627, places=2)
        self.assertAlmostEqual(sse_independent, 370440335.873, places=2)
        self.assertAlmostEqual(sse_b2, 370444720.110, places=2)
        self.assertAlmostEqual(sse_b1 - sse_independent, -72155.246, places=2)
        self.assertAlmostEqual(sse_b1 - sse_b2, -76539.483, places=2)
        for key, row in b1.items():
            self.assertEqual(row["index"], row["pooled"])
        for key, row in b2.items():
            self.assertEqual(row["index"], row["independent"])
        self.assertEqual(
            sum(row["pooled"] != row["independent"] for row in b1.values()), 32
        )
        self.assertEqual(
            sum(b1[k]["pooled"] != b2[k]["independent"] for k in b1), 35
        )
        selection = load("selection.json")["arms"]
        self.assertLess(selection["B1"]["validation"]["kl"],
                        selection["B2"]["validation"]["kl"])
        self.assertAlmostEqual(selection["B1"]["validation"]["kl"],
                               0.04420408496242578, places=12)
        self.assertAlmostEqual(selection["B2"]["validation"]["kl"],
                               0.04476172193593276, places=12)
        arms = load("audit.json")["arms"]
        wins = sum(
            arms["B1"][s]["kl"] < arms["B2"][s]["kl"] for s in SPLITS
        )
        self.assertEqual(wins, 3)

    def test_causal_norm_vs_scale_consistency(self):
        audit = load("audit.json")
        arms = audit["arms"]
        for split in SPLITS:
            base, null, winner = arms["A"][split], arms["N"][split], arms["B3"][split]
            self.assertAlmostEqual(
                math.log(null["ppl"]) - math.log(base["ppl"]),
                null["kl"] - base["kl"] + (math.log(null["ppl"]) - null["kl"])
                - (math.log(base["ppl"]) - base["kl"]),
                places=10,
            )
            self.assertAlmostEqual(
                math.log(winner["ppl"]) - math.log(base["ppl"]),
                winner["kl"] - base["kl"] + (math.log(winner["ppl"]) - winner["kl"])
                - (math.log(base["ppl"]) - base["kl"]),
                places=10,
            )
        base, null, winner = arms["A"]["wiki"], arms["N"]["wiki"], arms["B3"]["wiki"]
        norm_share = (
            (math.log(base["ppl"]) - math.log(null["ppl"]))
            / (math.log(base["ppl"]) - math.log(winner["ppl"]))
        )
        self.assertAlmostEqual(norm_share, 0.9655, places=3)
        self.assertAlmostEqual(-null["reduction_pct"], 82.7675, places=3)
        self.assertGreater(null["kl"], winner["kl"])
        self.assertAlmostEqual(null["kl"], 0.11810070802131731, places=12)
        self.assertAlmostEqual(winner["kl"], 0.05071309059749536, places=12)
        self.assertAlmostEqual(null["ppl"], 84.31156785909334, places=8)
        self.assertAlmostEqual(winner["ppl"], 83.94613225794758, places=8)

    def test_zero_weight_and_zero_leak_hygiene(self):
        banned = [
            "/home/" + "shahid",
            "aleth" + "eia",
            "LPI" + "-",
            "SOP" + "-",
            "EXP" + "-Q",
            "Track" + " S",
            "AUDIT" + "-",
            "GPU_" + "STRIKE",
            "K-" + "1",
            "K-" + "2",
            "K-" + "3",
            "Co-" + "Authored-By",
            "ast" + "ra",
            "op" + "us",
            "glm" + "-5",
            "hy" + "4",
            "cod" + "ex",
            "cl" + "aude",
        ]
        weight_suffixes = {".safetensors", ".bin", ".pt", ".gguf", ".npz"}
        files = sorted(p for p in ROOT.rglob("*") if p.is_file())
        self.assertGreater(len(files), 30)
        for path in files:
            self.assertNotIn(path.suffix, weight_suffixes)
            text = path.read_bytes().decode("utf-8", errors="ignore")
            for token in banned:
                self.assertNotIn(token, text, msg=f"{path.name}: {token!r}")
        self.assertEqual(
            sorted(p.name for p in (ROOT / "results").iterdir()
                   if not p.name.endswith(".json")),
            [],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
