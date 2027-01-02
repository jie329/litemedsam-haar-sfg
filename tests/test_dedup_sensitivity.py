"""Offline checks for the repeated-frame audit and the five post-hoc policies."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from paper import dedup_sensitivity as audit


def sample(subset, name, rgb, mask, split="test"):
    return dict(split=split, subset=subset, image=name, mask=name + ".mask",
                image_raw=name, mask_raw=name + ".mask", rgb=rgb, binary=mask,
                rgb_binary=(rgb, mask))


def frame_fixture():
    return [sample("A", "a1", "X", "m1"), sample("A", "a2", "X", "m1"),
            sample("A", "a3", "X", "m2"), sample("B", "b1", "X", "m1"),
            sample("B", "b2", "Y", "m3")]


class FrameAudit(unittest.TestCase):
    def test_original_resolution_rgb_and_binary_masks(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp)
            frame = Image.new("RGB", (2, 2), (40, 60, 80))
            frame.save(data / "a.png", compress_level=0)
            frame.save(data / "b.png", compress_level=9)
            for name, values in (("a", [0, 1, 0, 1]), ("b", [0, 128, 127, 255])):
                Image.frombytes("L", (2, 2), bytes(values)).save(data / f"{name}_mask.png")
            a, b = [audit.image_record(data, "test", s, f"{s}.png", f"{s}_mask.png") for s in "ab"]
            self.assertNotEqual(a["image_raw"], b["image_raw"])
            self.assertNotEqual(a["mask_raw"], b["mask_raw"])
            self.assertEqual(a["rgb_binary"], b["rgb_binary"])
            self.assertEqual(a["binary"], audit.digest(b"(2, 2)\x00\x01\x00\x01"))
            audit.verify_matches(data, [a, b])
            Image.new("RGB", (2, 2), "red").save(data / "b.png")
            with self.assertRaisesRegex(ValueError, "Inconsistent bytes"):
                audit.verify_matches(data, [a, b])
            Image.new("RGB", (1, 4), (40, 60, 80)).save(data / "b.png")
            with self.assertRaisesRegex(ValueError, "dimensions"):
                audit.image_record(data, "test", "B", "b.png", "b_mask.png")

    def test_scope_counts_and_development_overlap(self):
        records = frame_fixture() + [sample("D", "t", "Y", "m4", "train"),
                                     sample("D", "v", "Y", "m4", "val")]
        counts, members = audit.duplicates(records, ("A", "B"))
        sizes = {(r["scope"], r["key"]): (r["groups"], r["members"], r["excess_within_scope"])
                 for r in counts}
        self.assertEqual(sizes["across_test", "rgb"], (1, 4, 3))
        self.assertEqual(sizes["A vs B", "rgb_binary"], (1, 3, 2))
        self.assertEqual(sizes["test_vs_dev", "rgb"], (1, 3, 2))
        self.assertEqual(sizes["test_vs_dev", "rgb_binary"], (0, 0, 0))
        self.assertEqual(sizes["train_vs_val", "binary"], (1, 2, 1))
        self.assertEqual([r["image"] for r in members if r["scope"] == "test_vs_train"
                          and r["key"] == "rgb"], ["b2", "t"])

    def test_all_five_rules_and_mask_weighting(self):
        test = frame_fixture()
        reps = audit.representatives(test)
        self.assertEqual([r["duplicate_rgb_different_masks"] for r in reps], [1, 1, 1, 1, 0])
        self.assertEqual(reps[3]["pair_representative"], "a1")
        pools = audit.selections(test, reps, {"B": ("B",), "all": ("A", "B")})
        self.assertEqual(pools["original"]["all"], [[0], [1], [2], [3], [4]])
        self.assertEqual(pools["rgb_global"]["B"], [[4]])
        self.assertEqual(pools["pair_global"]["all"], [[0], [2], [4]])
        self.assertEqual(pools["pair_global"]["B"], [[4]])
        self.assertEqual(pools["rgb_pool"]["B"], [[3], [4]])
        self.assertEqual(pools["pair_pool"]["B"], [[3], [4]])
        self.assertEqual(pools["rgb_maskmean_pool"]["all"], [[0, 2], [4]])
        means = {"M": np.array([[0.25], [0.25], [0.75], [0.25], [1.]])}
        result = audit.pool_means(means, pools["rgb_maskmean_pool"])
        np.testing.assert_array_equal(result["all"]["M"], [[0.5], [1.]])

    def test_seed_join_and_conflicting_replicates(self):
        test = frame_fixture()
        reps = audit.representatives(test)
        plan = {"models": ["M"], "seeds": [1, 2, 3]}
        scores = {("M", s): {(r["subset"], r["image"]): [s / 4] for r in reversed(test)}
                  for s in plan["seeds"]}
        np.testing.assert_array_equal(audit.seed_means(plan, test, reps, scores)["M"], [[0.5]] * 5)
        scores["M", 1]["B", "b1"] = [0.1]
        with self.assertRaisesRegex(ValueError, "Conflicting scores"):
            audit.seed_means(plan, test, reps, scores)
        del scores["M", 1]["A", "a2"]
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            audit.seed_means(plan, test, reps, scores)

    def test_protected_paths_and_exclusive_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            for rel in ("outputs/p7/dedup_sensitivity", "outputs/p6/test", "runs/a", "runs_colab",
                        "work/../outputs/p7/new", "data/splits"):
                with self.assertRaisesRegex(ValueError, "Protected"):
                    audit.output_directory(root / rel, root)
            out = audit.output_directory(root / "work/new", root)
            audit.write_tables(out, {"table": [{"p": 1.0}]})
            with self.assertRaises(FileExistsError):
                audit.output_directory(out, root)
            with self.assertRaises(FileExistsError):
                audit.write_tables(out, {"table": [{"p": 0.0}]})
            self.assertEqual(audit.read_rows(out / "table.csv"), [{"p": "1.0"}])

    def test_public_split_files_match_the_input_lock(self):
        pins = json.loads((audit.ROOT / "configs/p7_lock.json").read_bytes())["splits"]
        self.assertEqual(set(pins), {"train.csv", "val.csv", "md5_report.json"})
        folder = audit.ROOT / "splits"
        for name, value in pins.items():
            self.assertEqual(audit.sha256(folder / name), value)
        train, val = (audit.read_rows(folder / name) for name in ("train.csv", "val.csv"))
        self.assertEqual((len(train), len(val)), (1305, 145))
        self.assertEqual(len({r["image"] for r in train + val}), 1450)
        self.assertEqual(json.loads((folder / "md5_report.json").read_bytes())["status"], "checked")


class SensitivityStatistics(unittest.TestCase):
    def test_full_family_holm_and_signed_direction(self):
        d = np.arange(1, 9) / 16
        x = np.column_stack([d, d, 1 - d, d])
        y = np.column_stack([0 * d, 0 * d, np.ones_like(d), d])
        specs = dict(n=2, contrasts={"A1": ("x", "y")})
        rows = audit.family_tests({"pool": dict(x=x, y=y)}, specs, ("dice", "hd95"))
        self.assertEqual([r["median"] for r in rows], [4.5 / 16, -4.5 / 16])
        self.assertEqual([r["p"] for r in rows], [2 / 256] * 2)
        self.assertEqual([r["p_holm"] for r in rows], [4 / 256] * 2)
        with self.assertRaisesRegex(ValueError, "family size"):
            audit.family_tests({"pool": dict(x=x, y=y)}, specs, ("dice",))

    def test_stable_signed_ranks_ties_and_zeros(self):
        test = [sample("A", str(i), i, i) for i in range(6)]
        values = np.array([0.5, 1e-14, 0, -0.25, 0, 0.25])[:, None]
        means = {"x": values, "y": np.zeros_like(values)}
        centers, window = audit.median_windows(test, means, {"A": ("A",)}, "x", "y")
        self.assertEqual([w["image"] for w in window], ["3", "1", "2", "4", "5", "0"])
        self.assertEqual([w["rank"] for w in window if w["at_median"]], [3, 4])
        self.assertEqual((centers[0]["tie_first"], centers[0]["tie_last"]), (2, 4))
        self.assertTrue(centers[0]["covers_both"])

    def test_formal_replay_and_changed_decisions(self):
        row = dict(contrast="B1", left="x", right="y", scope="all", metric="dice",
                   n=12, nonzero=10, median=0.1, w=1., p=0.001, p_holm=0.01)
        official = [{k: str(v) for k, v in row.items()}]
        amended = dict(row, p=0.025, p_holm=0.05)
        with self.assertRaisesRegex(ValueError, "Formal replay"):
            list(audit.compare("B", "original", [amended], official))
        rows = list(audit.compare("B", "rgb_global", [amended], official))
        self.assertEqual((rows[0]["raw_change"], rows[0]["holm_change"]), ("same", "loss"))
        overall, contrast = audit.counts("rgb_global", "B", ["B1"], rows)
        self.assertEqual(overall["holm_loss"], 1)
        self.assertEqual(contrast["holm_lt_05"], 0)

    def test_six_policies_and_two_independent_families(self):
        test = frame_fixture()
        selected = audit.selections(test, audit.representatives(test), {"all": ("A", "B")})
        means = {name: np.zeros((len(test), 4)) for name in ("x", "y")}
        plan = dict(endpoints=["dice", "hd95"], families={
            "P7-A": dict(n=2, contrasts={"A1": ("x", "y")}),
            "P7-B": dict(n=2, contrasts={"B1": ("y", "x")})})
        official = {f: audit.family_tests({"all": means}, spec, plan["endpoints"])
                    for f, spec in plan["families"].items()}
        results = audit.sensitivity(plan, means, selected, official)
        self.assertEqual(len(results["all_analyses"]), 24)
        self.assertEqual(results["decision_changes"], [])
        self.assertEqual(results["P7-A"][0]["n"], 2)
        self.assertEqual(results["P7-B_pair"][0]["n"], 3)
        self.assertTrue(all(r["p_holm"] == 1 for r in results["all_analyses"]))
