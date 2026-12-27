"""Unit and integration checks for P6 table and figure exports."""
from hashlib import sha256
from pathlib import Path
import re
from statistics import mean, stdev
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from scripts.export_paper_tables import METRIC_COLS, manifest, write_tables
from scripts.p6_examples import fixed_cases, quantiles
from scripts.p6_records import (
    B1, B2, B3, BENCH, C, COLON, CONTROLS, CONTRASTS, D, ETIS, EVOLUTION, GROUPS, LABEL,
    LL, LL_CH, LL_NG, LL_SP, METRICS, NAMES, NG, PROFILE, ROOT, SCOPES, SEEDS, SFG,
    SUBSETS, TRIO, check_inputs, checked, load,
    read_csv, single,
)
from scripts.summarize_p5 import paired_tests


class PublicationRules(unittest.TestCase):
    def test_nearest_rank_ties_path_and_invalid_pools(self):
        values = {"d": 4, "c": 2, "b": 2, "a": 0}
        # Exactly half-way between b and c, round upward in the ordered list.
        self.assertEqual(quantiles(values, [0, 50, 100]), [("a", 1, 0), ("c", 3, 50), ("d", 4, 100)])
        self.assertEqual(quantiles(dict(reversed(values.items())), [50]), [("c", 3, 50)])
        for pool, qs in ((values, [0, 1]), (values, [-1]), ({"a": np.nan}, [10]), ({}, [10])):
            with self.assertRaises(ValueError):
                quantiles(pool, qs)

    def test_changed_source_rejected_without_repair(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "fixture"
            path.write_bytes(b"old")
            expected = sha256(path.read_bytes()).hexdigest()
            checked(path, expected)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                checked(path, expected)
            self.assertEqual(path.read_bytes(), b"changed")


def direct_scores(run):
    """Recalculate directly from source files without calling the publication aggregators."""
    path = run["path"]
    best = max(read_csv(path / "metrics.csv"), key=lambda row: float(row["val_dice"]))
    rows = read_csv(path / "test_per_image.csv")
    result = {"Val": [float(best["val_" + key]) for key in METRICS]}
    for s, n in SUBSETS.items():
        subset = [r for r in rows if r["subset"] == s]
        if len(subset) != n:
            raise ValueError(s)
        result[LABEL[s]] = [mean(float(r[k]) for r in subset) for k in METRICS]
    keys = [LABEL[s] for s in SUBSETS]
    for label, members in (("In-domain", keys[:2]), ("External", keys[2:]), ("Macro", keys)):
        result[label] = [mean(result[s][i] for s in members) for i in range(4)]
    return result


# A private audit checkout has the P5 benchmark and the formal runs. Code-only
# training archives intentionally contain neither. Partial local archives fail.
@unittest.skipUnless(PROFILE.exists() or (ROOT / "runs_colab/mobilesam_lora_s42").exists(),
                     "P6 integration requires the private P0-P5 results")
class PublicationAssets(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = load()
        cls.addClassCleanup(check_inputs, cls.db["pins"])
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        with patch("torch.load", side_effect=AssertionError("No checkpoint loading in table export")):
            cls.stats = write_tables(cls.db, cls.out)
            cls.manifest = manifest(cls.db)
        cls.raw = {key: direct_scores(r) for key, r in cls.db["runs"].items()
                   if "test_per_image.csv" in r["hashes"]}

    def close(self, actual, expected):
        self.assertLess(abs(float(actual) - expected), 1e-12)

    def test_seed42_accuracy_csv_and_legacy_missingness(self):
        self.assertEqual(len(self.db["runs"]), 30)
        self.assertEqual(len(self.raw), 27)
        for name, models in (("table1", EVOLUTION), ("table4", BENCH)):
            rows = read_csv(self.out / f"{name}.csv")
            self.assertEqual(len(rows), len(SCOPES) * (len(models) + (name == "table1")))
            for row in rows:
                if row["Model"] == "B0":
                    self.assertTrue(all(not row[col] for col in METRIC_COLS))
                    continue
                m = next(m for m in models if NAMES[m] == row["Model"])
                if m in (B1, B3, NG):
                    self.assertIsNone(single(self.db, m)["images"])
                    if row["Scope"] in [LABEL[s] for s in SUBSETS]:
                        lines = (single(self.db, m)["path"] / "test_metrics.md").read_text("utf-8").splitlines()
                        cells = [[c.strip() for c in line.strip("|").split("|")] for line in lines[2:]]
                        raw = next(r for r in cells if LABEL[r[0]] == row["Scope"])
                        for col, val in zip(METRIC_COLS, raw[2:6], strict=True):
                            self.close(row[col], float(val))
                    continue
                platform = "local" if m in EVOLUTION else "cloud"
                values = self.raw[platform, m, 42][row["Scope"]]
                for col, val in zip(METRIC_COLS, values, strict=True):
                    self.close(row[col], val)

    def test_three_seed_csv_sample_sd_and_shared_seed(self):
        for name, modes in (("table2", TRIO), ("table2_mixed", TRIO), ("table3", (C, D))):
            rows = read_csv(self.out / f"{name}.csv")
            self.assertEqual(len(rows), len(SCOPES)*len(modes))
            for row in rows:
                mode = next(m for m in modes if NAMES[m] == row["Model"])
                values = []
                for seed in SEEDS:
                    cloud = name == "table3" or (name == "table2_mixed" and seed != 42)
                    values.append(self.raw["cloud" if cloud else "local", mode, seed][row["Scope"]])
                for i, col in enumerate(METRIC_COLS):
                    x = [v[i] for v in values]
                    self.close(row[col+"_mean"], mean(x))
                    self.close(row[col+"_sd"], stdev(x))

    def test_paired_holm_families_and_original_p5_tests(self):
        self.assertEqual({k: len(v) for k, v in self.stats.items()},
                         {"local": 42, "mixed": 42, "mobile": 14, "sota": 42})
        for group in self.stats.values():
            last = 0
            for i, r in enumerate(sorted(group.values(), key=lambda v: v["p"])):
                last = min(1., max(last, r["p"]*(len(group)-i)))
                self.close(r["p_holm"], last)
                self.assertIn(r["n"], (*SUBSETS.values(), 636, 798))
        mobile = {(m, s): self.db["runs"]["cloud", m, s] for m in (C, D) for s in SEEDS}
        for t in paired_tests(mobile):
            v = self.stats["mobile"][D, C, t["scope"], t["metric"]]
            for k in ("n", "nonzero", "w", "p", "p_holm", "median"):
                self.close(v[k], t[k])

    def test_strata_gates_and_error_directions(self):
        gates = read_csv(self.out / "table5_gates.csv")
        self.assertEqual([int(r["N"]) for r in gates], [145, 54, 44, 20])
        archived = read_csv(single(self.db, SFG)["path"] / "val_failure_features.csv")
        for r in gates:
            names = self.db["groups"][r["Group"]]
            for col, field in (("Lesion", "g_lesion"), ("Edge", "g_edge"), ("Far", "g_far")):
                self.close(r[col], mean(float(x[field]) for x in archived if x["image"] in names))
        rows = read_csv(self.out / "table5.csv")
        self.assertEqual([(r["Group"], r["Model"]) for r in rows],
                         [(g, NAMES[m]) for g in GROUPS for m in EVOLUTION[1:]])
        for r in rows:
            self.assertEqual(sum(int(r[k]) for k in ("FP", "FN", "Tie")), int(r["N"]))
            mode = next(m for m in EVOLUTION if NAMES[m] == r["Model"])
            ids = self.db["groups"][r["Group"]]
            self.assertEqual(int(r["N"]), len(ids))
            for k, col in zip(METRICS, METRIC_COLS, strict=True):
                self.close(r[col], mean(self.db["records"][mode][i][k] for i in ids))

    def test_factorial_cells_and_single_gate_controls(self):
        self.assertEqual(EVOLUTION, (B1, B2, B3, NG, LL_NG, SFG, LL_SP, LL_CH, LL))
        self.assertEqual(CONTRASTS, ((NG, B2), (LL_NG, NG), (SFG, NG),
                                     (LL_SP, LL_NG), (LL_CH, LL_NG), (LL, LL_NG)))
        rows = read_csv(self.out / "table1_structure.csv")
        self.assertEqual([r["Model"] for r in rows], ["B0", *map(NAMES.get, EVOLUTION)])
        for mode, n in zip(CONTROLS, (4132004, 4140549, 4148452), strict=True):
            run = single(self.db, mode)
            row = next(r for r in rows if r["Model"] == NAMES[mode])
            self.assertEqual(int(row["Trainable"]), n)
            self.assertEqual({k for k in self.db["runs"] if k[1] == mode}, {("local", mode, 42)})
            self.assertTrue({"selection.sha256", "audit.json", "val_failure_analysis.md",
                             "val_failure_features.csv", "test_per_image.csv"} <= run["hashes"].keys())
            self.assertEqual(len(run["images"]), 798)
            self.assertEqual(len(self.db["records"][mode]), 145)

    def test_all_booktabs_fragments_have_balanced_rows(self):
        driver = (self.out / "all_tables.tex").read_text("utf-8")
        members = re.findall(r"\\input\{([\w]+)\.tex\}", driver)
        self.assertEqual(len(set(members)), 15)
        self.assertEqual({p.stem for p in self.out.glob("*.csv")}, set(members))
        for key in members:
            body = (self.out / f"{key}.tex").read_text("utf-8")
            self.assertTrue((self.out / f"{key}.md").is_file())
            self.assertEqual(body.count("{"), body.count("}"))
            self.assertEqual(body.count("$") % 2, 0)
            for token in (r"\begin{longtable}", r"\end{longtable}", r"\toprule", r"\midrule",
                          r"\bottomrule", r"\endhead", r"\endlastfoot"):
                self.assertIn(token, body)
            rule = re.search(r"\\begin\{longtable\}\{@\{\}([lr]+)@\{\}\}", body)[1]
            rows = [line for line in body.splitlines() if line.endswith(r"\\")]
            self.assertEqual(len(rows), 2+len(read_csv(self.out / f"{key}.csv")))
            for line in rows:
                self.assertEqual(line.count(" & ")+1, len(rule))
            self.assertNotRegex(body, r"(?<!\\)[%_#]")

    def test_selection_reproducible_without_candidate_predictions(self):
        expected = fixed_cases(self.db)
        # Supply only B2, with reverse insertion order. No candidate can influence selection.
        b2 = single(self.db, B2)
        reverse = dict(reversed(b2["images"].items()))
        minimal = dict(pins=self.db["pins"], groups=self.db["groups"],
                       runs={("local", B2, 42): {"images": reverse}})
        self.assertEqual(expected, fixed_cases(minimal))
        self.assertEqual(len(expected), 16)
        self.assertEqual([r["rank"] for r in expected[:6]], [1, 10, 20, 52, 83, 114])
        validation = read_csv(b2["path"] / "val_failure_features.csv")
        order = sorted(validation, key=lambda r: (float(r["dice"]), r["image"]))
        for row in expected[:6]:
            self.assertEqual(row["image"], order[row["rank"]-1]["image"])
        scores = read_csv(b2["path"] / "test_per_image.csv")
        for subset, cases in ((ETIS, expected[8:12]), (COLON, expected[12:])):
            ranked = sorted((float(r["dice"]), r["image"]) for r in scores if r["subset"] == subset)
            for q, case in zip((.15, .35, .55, .75), cases, strict=True):
                self.assertEqual(case["image"], ranked[int(q*(len(ranked)-1)+.5)][1])
        small = []
        for row in scores:
            if row["subset"] == ETIS:
                mask = ROOT / "data" / row["image"].replace("/images/", "/masks/")
                with Image.open(mask) as im:
                    a = np.asarray(im.convert("L").resize((256, 256), Image.Resampling.NEAREST))
                area = np.count_nonzero(a > (127 if a.max() > 1 else 0)) / a.size
                if area < .07:
                    small.append((area, row["image"]))
        for q, row in zip((.25, .75), expected[6:8], strict=True):
            self.assertEqual(row["image"], sorted(small)[int(q*(len(small)-1)+.5)][1])
            self.assertEqual(row["n"], len(small))
        check_inputs(self.db["pins"])

    def test_manifest_is_bound_to_registered_sources(self):
        for run in self.db["runs"].values():
            self.assertIn(run["run_id"], self.manifest)
            for name in ("best_model.pth", "test_per_image.csv", "config.yaml"):
                if name in run["hashes"]:
                    self.assertIn(run["hashes"][name], self.manifest)
        for mode in CONTROLS:
            run = single(self.db, mode)
            self.assertIn(run["hashes"]["audit.json"], self.manifest)


if __name__ == "__main__":
    unittest.main()
