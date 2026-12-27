"""P6 publication exports. No training, checkpoint deserialization or inference."""
import csv
from pathlib import Path
from statistics import fmean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.p6_records import (
    B1, B3, BENCH, C, D, EVOLUTION, EXT, LABEL, LL, MACRO, METRICS, NAMES, NG,
    OUT, PAPER, ROOT, SCOPES, SFG, SPLITS, TRIO, UPSTREAM, check_inputs, families,
    load, series, single, summary,
)
from src.p5 import PRANET_SHA256

METRIC_COLS = ["mDice", "mIoU", "HD95 (px)", "NSD@2"]
PROTOCOL = ("All images use a 256 x 256 grid, threshold 0.5 and a 2 px NSD tolerance. "
            "In-domain averages Kvasir and ClinicDB. External averages CVC-300, ColonDB and ETIS. "
            "Macro averages the five datasets equally. Lower HD95 is better.")
BANDS = ("HF uses three detail bands. Four adds LL and widens the projection. "
         "Only denotes no gates. Spatial and channel denote individual gates. "
         "Four + gates is the locked p3_with_ll model with both gates.")


def tex(text):
    mapping = {"&": r"\&", "_": r"\_", "%": r"\%", "#": r"\#", "$": r"\$",
               "±": r"$\pm$", "Δ": r"$\Delta$", "<": r"$<$", ">": r"$>$", "−": r"$-$"}
    return "".join(mapping.get(c, c) for c in text)


def number(x, header):
    if x is None:
        return "--"
    if isinstance(x, tuple):
        return " ± ".join(number(v, header) for v in x)
    if isinstance(x, int):
        return f"{x:,}" if header in ("Total", "Trainable", "Active") else str(x)
    if isinstance(x, str):
        return x
    if header in ("Raw p", "Holm p"):
        return f"{x:.6g}"
    if header == "Median Δ":
        return f"{x:+.6f}"
    if header == "W":
        return f"{x:.1f}"
    return f"{x:.3f}" if header in ("HD95 (px)", "GFLOPs") else f"{x:.5f}"


def emit(out, key, title, header, rows, note, left=2):
    """One source matrix for every format. CSV is round-trip float precision."""
    if not rows or any(len(r) != len(header) for r in rows):
        raise ValueError(f"Invalid columns for {key}")
    labels, table = [], []
    for j, name in enumerate(header):
        if isinstance(rows[0][j], tuple):
            labels.extend([name + "_mean", name + "_sd"])
        else:
            labels.append(name)
    with (out / f"{key}.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(labels)
        for row in rows:
            writer.writerow(v for cell in row for v in (cell if isinstance(cell, tuple) else (cell,)))
            table.append([number(x, h) for x, h in zip(row, header, strict=True)])
    md = [f"## {title}", "", "| " + " | ".join(header) + " |",
          "|" + "---|" * left + "---:|" * (len(header)-left)]
    md.extend("| " + " | ".join(row) + " |" for row in table)
    md.extend(["", note, "", f"[Full-precision values]({key}.csv)", ""])
    (out / f"{key}.md").write_text("\n".join(md), encoding="utf-8")
    rule = "l"*left + "r"*(len(header)-left)

    def line(row):
        return " & ".join(map(tex, row)) + r" \\"

    font = r"\scriptsize" if len(rows) > 50 else r"\footnotesize"
    body = [r"\begingroup", r"\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.13}",
            r"\small\noindent\textbf{" + tex(title) + r"}\par\smallskip",
            r"\noindent\footnotesize " + tex(note) + r"\par", font,
            r"\begin{longtable}{@{}" + rule + r"@{}}", r"\toprule", line(header),
            r"\midrule", r"\endfirsthead", r"\toprule", line(header), r"\midrule", r"\endhead",
            r"\midrule", r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    for i, row in enumerate(table):
        if i and row[0] != table[i-1][0] and len(table) > 10:
            body.append(r"\addlinespace[2pt]")
        body.append(line(row))
    body += [r"\end{longtable}", r"\endgroup", ""]
    (out / f"{key}.tex").write_text("\n".join(body), encoding="utf-8")


def accuracy(db, modes):
    return [[LABEL[s], NAMES[m], *(single(db, m)["scores"][s][k] for k in METRICS)]
            for s in SCOPES for m in modes]


def seed_rows(db, modes, mixed=False):
    return [[LABEL[s], NAMES[m], *(summary(series(db, m, mixed=mixed), s, k) for k in METRICS)]
            for s in SCOPES for m in modes]


def tests(out, key, title, results, kind):
    names = {**NAMES, SFG: "HF", LL: "Four", C: "C", D: "D"}
    rows = [[names[a]+" − "+names[b], LABEL[s], k.upper() if k == "hd95" else "Dice",
             *(r[v] for v in ("n", "nonzero", "median", "w", "p", "p_holm"))]
            for (a, b, s, k), r in results.items()]
    note = (f"{kind} Two-sided paired Wilcoxon, Holm across all {len(rows)} rows. "
            "Δ is the left model minus the right model. Positive Dice or negative HD95 favors the left. "
            "External pools 636 images and All five pools 798. Zero differences enter the median only. "
            "HF and Four refer to the gated variants.")
    emit(out, key, title, ["Comparison", "Pool", "Metric", "N", "Nonzero", "Median Δ", "W",
                          "Raw p", "Holm p"], rows, note, 3)


def diagnostics(db, out):
    records = db["records"]
    rows, error_rows, gates = [], [], []
    for group, ids in db["groups"].items():
        for mode, index in records.items():
            cohort = [index[n] for n in ids]
            counts = [sum(r["dominant"] == key for r in cohort) for key in ("FP", "FN", "FP=FN")]
            rows.append([group, NAMES[mode], len(ids), *(fmean(r[k] for r in cohort) for k in METRICS),
                         *counts])
        vals = [records[SFG][n] for n in ids]
        gates.append([group, len(ids), *(fmean(r[k] for r in vals) for k in
                      ("g_lesion", "g_edge", "g_far", "g_background")),
                      fmean(r["g_edge"]-r["g_far"] for r in vals),
                      sum(r["g_edge"] > r["g_far"] for r in vals)])
    for mode, index in records.items():
        ordered = sorted(index, key=lambda n: (index[n]["dice"], n))
        for label, ids in (("Worst 20", ordered[:20]), ("Other 125", ordered[20:])):
            cohort = [index[n] for n in ids]
            error_rows.append([NAMES[mode], label, *(sum(r["dominant"] == key for r in cohort)
                               for key in ("FP", "FN", "FP=FN")),
                               *(fn(r[k] for r in cohort) for k in ("area", "contrast") for fn in (fmean, median))])
    emit(out, "table5", "Table 5. Validation strata with fixed membership",
         ["Group", "Model", "N", *METRIC_COLS, "FP", "FN", "Tie"], rows,
         "Groups overlap. Small means GT area < 0.07. Low contrast means the absolute inner/outer "
         "5 px grayscale difference is < 5.5. Worst 20 is fixed by B2 validation Dice, then path. "
         "FP and FN count images by the larger pixel error type. " + BANDS)
    emit(out, "table5_errors", "Table S5a. Model-specific failure profiles",
         ["Model", "Group", "FP", "FN", "Tie", "Area mean", "Median", "Contrast mean", "Median C"],
         error_rows, "Each model supplies its own lowest validation Dice ranks. These groups are unpaired. "
         "Area is a fraction and contrast is measured on the 8-bit grayscale grid. Associations are descriptive.")
    emit(out, "table5_gates", "Table S5b. Archived spatial gate by validation region",
         ["Group", "N", "Lesion", "Edge", "Far", "All BG", "Edge − far", "Edge > far"], gates,
         "HF + gates (p3_sfg) only. Bilinear sigmoid map, per-image region mean, then equal image weight. "
         "Lesion includes the inner band. Edge spans 5 px on either side. Far is > 5 px outside GT. "
         "The final column counts images. The separate four-band summary uses the same groups.", 1)


def write_tables(db, out):
    out.mkdir(parents=True, exist_ok=True)
    stats = families(db)
    cols = ["Scope", "Model", *METRIC_COLS]
    rows = []
    for row in accuracy(db, EVOLUTION):
        if row[1] == NAMES[B1]:
            rows.append([row[0], "B0", None, None, None, None])
        rows.append(row)
    emit(out, "table1", "Table 1. Development and ablations at seed 42", cols, rows,
         "B0 used a placeholder box for profiling and has no automatic scores. B1, B3 and HF only "
         "retain subset-level precision from the original tables. All other test rows use per-image files. "
         + BANDS + " " + PROTOCOL, 2)
    params = [["B0", db["b0"], None, None, None, "Profile only"]]
    for m in EVOLUTION:
        r = single(db, m)["meta"]
        params.append([NAMES[m], r["total_params"], r["trainable_params"], r["best_epoch"],
                       r["epochs_completed"], "Image CSV" if m not in (B1, B3, NG) else "Subset table"])
    emit(out, "table1_structure", "Table 1b. Parameter and evaluation provenance",
         ["Model", "Total", "Trainable", "Best", "Run", "Test source"], params,
         "B1 trains the decoder. B2 adds LoRA. B3 adds an RGB Haar residual to B2. " + BANDS, 1)
    repeated = "Per image, average the three seeds before pairing."
    for mixed, suffix, tag, desc in (
        (False, "table2", "Table 2", "RTX 4060 for all seeds."),
        (True, "table2_mixed", "Table S2", "RTX 4060 seed 42 reused with L4 seeds 123 and 2026. "
         "This series shares one run per model with Table 2.")):
        subset = stats["mixed" if mixed else "local"]
        emit(out, suffix, tag + ". Three-seed robustness", cols, seed_rows(db, TRIO, mixed),
             desc + " Mean ± sample SD over seeds 42, 123, 2026. " + PROTOCOL +
             f" Smallest adjusted p in the companion 42 tests is {min(v['p_holm'] for v in subset.values()):.6g}.")
        tests(out, suffix+"_paired", tag+" supplement. Paired changes", subset, desc+" "+repeated)
    emit(out, "table3", "Table 3. MobileSAM transfer controls", cols, seed_rows(db, (C, D)),
         "Mobile C uses LoRA, Mobile D adds Four + gates. L4, three seeds, mean ± sample SD. "
         f"{sum(r['p_holm'] < .05 for r in stats['mobile'].values())} of 14 paired tests passed "
         "Holm adjustment at 0.05. " + PROTOCOL)
    mobile = []
    for m in (C, D):
        for r in series(db, m):
            meta = r["meta"]
            mobile.append([NAMES[m], meta["seed"], meta["best_epoch"], meta["epochs_completed"],
                           *(r["scores"][s]["dice"] for s in ("Val", EXT, MACRO)),
                           r["scores"][EXT]["hd95"], r["scores"][MACRO]["hd95"]])
    emit(out, "table3_runs", "Table S3a. MobileSAM stopping and evaluation",
         ["Model", "Seed", "Best", "Run", "Val Dice", "Ext Dice", "Macro Dice", "Ext HD95", "Macro HD95"],
         mobile, "Every seed is retained. Best is the first maximum validation Dice epoch. HD95 in pixels.", 1)
    tests(out, "table3_paired", "Table S3b. MobileSAM D versus C", stats["mobile"], repeated)
    emit(out, "table4", "Table 4. Matched automatic baselines at seed 42", cols, accuracy(db, BENCH),
         "Single-output BCE + Dice, no deep supervision, multi-scale training or test-time augmentation. "
         "All three comparators are full fine-tunes. PraNet uses ResNet-50. Results are protocol adaptations. "
         + PROTOCOL)
    profile = db["profile"]
    emit(out, "table4_efficiency", "Table 4b. Matched local architecture benchmark",
         ["Model", "Total", "Trainable", "GFLOPs", "FPS", "Peak GiB"],
         [[NAMES[m], *(profile["models"][m][k] for k in
           ("total_params", "trainable_params", "gflops", "fps", "peak_allocated_gib"))] for m in (*BENCH, C, D)],
         f"{profile['gpu']}, pretrained initialization, synthetic 256 x 256, batch 1, FP16 AMP. "
         "20 warm-ups then median FPS of three 50-forward runs, per-image synchronization. Peak allocated GiB. "
         "Supported operators only, two FLOPs per MAC. Counts include dormant MobileSAM classifiers.", 1)
    tests(out, "table4_paired", "Table S4. Main model versus matched baselines", stats["sota"], "Seed 42 only.")
    diagnostics(db, out)
    keys = ["table1", "table1_structure", "table2", "table2_paired", "table2_mixed",
            "table2_mixed_paired", "table3", "table3_runs", "table3_paired", "table4",
            "table4_efficiency", "table4_paired", "table5", "table5_errors", "table5_gates"]
    main = [r"\documentclass[10pt]{article}", r"\usepackage[a4paper,margin=17mm]{geometry}",
            r"\usepackage{booktabs,longtable}", r"\setlength{\parindent}{0pt}", r"\begin{document}"]
    main += [r"\input{" + key + r".tex}\clearpage" for key in keys]
    (out / "all_tables.tex").write_text("\n".join([*main, r"\end{document}", ""]), encoding="utf-8")
    (out / "index.md").write_text("# P6 tables\n\n" + "\n".join(
        f"- [{(out/(k+'.md')).read_text(encoding='utf-8').splitlines()[0][3:]}]({k}.md) "
        f"[TeX]({k}.tex) [CSV]({k}.csv)" for k in keys) + "\n", encoding="utf-8")
    return stats


def manifest(db):
    import scipy
    pins = db["pins"]
    rows = ["# Reproducibility manifest", "",
            "The register covers 27 archived runs and three additional seed-42 controls. "
            "Run the commands from the repository root. "
            "They require read access to both private run trees, the original images and masks, the locked "
            "splits, the P5 benchmark JSON and the packaged data inventory. No training is invoked.", "",
            "```powershell", "$py = '.\\.venv\\Scripts\\python.exe'",
            "& $py scripts/export_paper_tables.py && & $py scripts/generate_paper_figures.py --reuse-examples",
            "& $py -m unittest discover -s tests -v", "```", "",
            "The combined command uses PowerShell 7. For PowerShell 5.1 run the two scripts separately "
            "and stop on the first error. To typeset the tables, run `tectonic all_tables.tex` inside "
            "`outputs/p6/tables`. The reuse option checks the archived example figures and avoids inference. "
            "Rendering from scratch requires CUDA. Its image provenance check "
            "reads `colab/PACKAGE.json` from `colab_upload_pack/code_repo.zip`. The locked inventory "
            "digest below is independent of the project revision in the ZIP.", "",
            "The frozen [input ledger](P6_INPUTS.json) covers the full file digests used here. "
            "It adds P6 fingerprints for local metadata and logs without historical checksums. "
            "Every official best weight, configuration and available per-image CSV is also checked against "
            "EXPERIMENTS.md. Colab training locks and DONE receipts are verified. Missing legacy image "
            "scores stay missing. Reproduction never creates them from a new forward pass.", "",
            "## Version history", "",
            "Pre-release development revisions recorded in the archived run metadata prior to the consolidated public release:",
            "", *["- `"+s.split()[0]+"` "+s.split(" ",1)[1] for s in pins["history"]],
            "", f"Upstream MedSAM `{UPSTREAM}`. The training base in meta.json can precede the commit that "
            "registered a run. The source fingerprints below identify the actual training code.", "",
            "## Input locks", "", f"- EXPERIMENTS.md (UTF-8, LF) `{pins['register_lf']}`",
            f"- outputs/p5/rtx4060.json `{pins['profile']}`",
            f"- Audited data_pranet.zip `{PRANET_SHA256}`",
            f"- Audited PraNet member map (sorted JSON) `{pins['inventory']}`",
            *[f"- data/splits/{k} `{v}`" for k, v in SPLITS.items()], "",
            "The holdout seed is 42. Only 1,305 training images receive geometric augmentation. "
            "The first maximum Dice over 145 validation images selects the checkpoint, with patience 10. "
            "All reports use 256 x 256, a sigmoid threshold of 0.5 and NSD tolerance 2 px. "
            f"SciPy {scipy.__version__} applies two-sided signed ranks to paired differences rounded to 12 "
            "decimal places solely to resolve numerical ties. Holm families are separate for the two "
            "P4-B schedules (42 each), MobileSAM (14) and the three matched baselines (42). "
            "Scores are dataset macro-averages. Tests pool paired images. The CSVs preserve pre-display precision.",
            "", "### Precision audit", ""]
    c, d = (single(db, mode)["scores"][EXT]["dice"] for mode in (C, D))
    displayed_diff = round(d, 5) - round(c, 5)
    rows.extend([
        f"For MobileSAM seed 42, external D minus C is {d:.12f} − {c:.12f} = {d-c:+.12f} "
        "from the per-image records (shown to 12 decimals here). Subtracting the displayed "
        f"five-decimal means {d:.5f} and {c:.5f} gives {displayed_diff:+.5f}, "
        "matching the legacy narrative. All P6 differences use full-precision inputs where available. "
        "B1, B3 and the ungated three-band ablation retain only subset-level test summaries. "
        "The added controls are descriptive and do not enter any paired family.",
        "", "## Pretrained inputs", ""])
    weights = {r["cfg"]["checkpoint"]:r["meta"]["weights_sha256"] for r in db["runs"].values()}
    rows.extend(f"- `{p}`  `{v}`" for p, v in weights.items())
    rows += ["", "## Formal runs", "", "B0 is a structural profile of the official LiteMedSAM checkpoint. "
             "It has no fine-tuned model or per-image CSV."]
    for r in db["runs"].values():
        meta, h = r["meta"], r["hashes"]
        rows += ["", "### "+r["run_id"], "", f"- Directory `{r['path'].relative_to(ROOT).as_posix()}`",
                 f"- {meta['gpu']}, seed {meta['seed']}, best {meta['best_epoch']} of {meta['epochs_completed']}",
                 f"- Python {meta['python']}, PyTorch {meta['pytorch']}, CUDA {meta['cuda']}",
                 f"- Training base `{meta['git_commit']}`", f"- Source SHA-256 `{meta['source_sha256']}`",
                 *[f"- `{name}`  `{h.get(name, 'unavailable - archived subset summary only')}`"
                   for name in ("best_model.pth", "config.yaml", "test_per_image.csv", "test_metrics.md",
                                "meta.json", "metrics.csv")]]
        for name in ("val_failure_features.csv", "val_failure_analysis.md", "selection.sha256", "audit.json"):
            if name in h:
                rows.append(f"- `{name}`  `{h[name]}`")
    return "\n".join(rows) + "\n"


def main():
    db = load()
    write_tables(db, OUT / "tables")
    (PAPER / "REPRODUCIBILITY_MANIFEST.md").write_text(manifest(db), encoding="utf-8", newline="\r\n")
    check_inputs(db["pins"])
    print("Verified 30 runs, 27 per-image CSVs and 15 cloud receipts. Exported to", OUT / "tables")


if __name__ == "__main__":
    main()
