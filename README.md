# Semantic gating of grid-aligned shallow features for prompt-free polyp segmentation: Haar subbands and spatial rearrangement

**Jie Kai** · Single-author research software and reproducibility materials

[Reproducibility manifest](paper/REPRODUCIBILITY_MANIFEST.md) · [Experiment register](EXPERIMENTS.md) · [Input hashes](paper/P6_INPUTS.json) · [Citation](CITATION.cff)

This project studies how the encoder output of a prompt-free LiteMedSAM model can regulate shallow features before mask decoding. The main model, [Four + gates](configs/p3_with_ll.yaml), uses a Haar transform to align shallow features with the deep grid. A [spatial rearrangement control](configs/p3_pu_with_ll_s42.yaml) retains the same samples, projection width and gates. Both models take a colonoscopy image and predict a binary mask on a 256 × 256 grid.

## Experiment design

The **41 training runs** consist of the 30 runs recorded in P6 and 11 additional local runs in P7. The 24 cells of the local comparison include 13 runs from P6. Reused checkpoints count once.

| Series | Runs | Design |
|---|---:|---|
| Local LiteMedSAM comparison | 24 | Eight models at seeds 42, 123 and 2026 on one RTX 4060 Laptop GPU |
| Earlier local controls | 2 | Decoder tuning alone and a residual on the predicted logits at seed 42 |
| L4 replication | 6 | LoRA and the two gated Haar models at seeds 123 and 2026 |
| MobileSAM | 6 | Two natural-image controls at three seeds |
| Matched networks | 3 | PraNet-R50, Polyp-PVT-B2 and U-Net-R34 at seed 42 |

The mixed schedule shares the local seed-42 checkpoints. The prompted B0 profile and the supplementary evaluation of the HF only checkpoint add no training runs. Early benchmark summaries informed architecture development. Four + gates was fixed before MobileSAM, the matched comparisons and P7. Validation Dice selected each checkpoint.

## Reproducibility guide

| Goal | Entry point | Required inputs |
|---|---|---|
| Inspect the 30-run P6 archive | [run-by-run manifest](paper/REPRODUCIBILITY_MANIFEST.md), [original register in Chinese](EXPERIMENTS.md) | This checkout |
| Inspect the fixed training and validation split | [Split manifests and overlap report](splits/) | This checkout |
| Audit repeated frames and replay the five sensitivity analyses | [Audit script](paper/dedup_sensitivity.py), [offline tests](tests/test_dedup_sensitivity.py) | Original images and masks for the audit, plus archived scores for the full analysis |
| Inspect P7 contrasts, run order and input digests | [Analysis plan](configs/p7_plan.json), [input lock](configs/p7_lock.json), [basis checks](tests/test_p7_basis.py), [pipeline tests](tests/test_p7_pipeline.py) | This checkout |
| Check seed isolation, metric export and paired statistics | [Fixture-based tests](tests/test_multiseed.py) | Python dependencies and the pinned upstream code |
| Replicate training and evaluate a new checkpoint | [Training](train_baseline.py), [evaluation](eval_test.py), [configurations](configs/) | CUDA GPU, licensed data and pretrained weights |
| Recompute metrics and inspect paired comparisons | [Input ledger](paper/P6_INPUTS.json), [verified run records](scripts/p6_records.py), [table export](scripts/export_paper_tables.py), [figure export](scripts/generate_paper_figures.py) | Original private runs, benchmark and input files |

The repository contains source code, configuration files, tests and provenance records. Obtain images, masks and weights directly from their providers. The original run directories, generated figures, compiled PDFs and private archives are excluded from Git. A fresh training run produces its own evidence. The recorded hashes identify the original files.

## Model and evidence

1. A frozen LiteMedSAM TinyViT processes the image. Rank-4 LoRA updates with scale parameter `alpha=8` adapt 20 attention `qkv` and `proj` layers. The frozen prompt encoder supplies empty prompts.
2. The [feature adapter](src/models/sfg.py) compresses the first encoder stage from 128 to 32 channels. An [orthonormal Haar transform](src/models/dwt.py) retains LL, LH, HL and HH. The 128 × 128 shallow grid becomes a 64 × 64 grid aligned with the encoder neck. The [wrapper](src/models/prompt_free_litemedsam.py) measures these shapes at runtime.
3. A projection mixes the bands into 64 channels. The neck supplies spatial and channel sigmoid gates. A zero-initialized 1 × 1 convolution adds the gated residual to the image embedding before the fully trainable mask decoder. At initialization the residual is zero. The adapter adds 54,113 parameters to the LoRA baseline.

The primary model has **9,889,957 total parameters** and **4,156,997 trainable parameters**. The dense feature grid remains computationally expensive. See the [matched efficiency benchmark](scripts/benchmark_p5.py) for the timing and operation-count protocol.

### Three training seeds on one fixed split

The table reports five-dataset macro means ± sample standard deviations across local RTX 4060 runs. Each dataset has equal weight within a seed. The seeds are 42, 123 and 2026.

| Variant | mDice ↑ | mIoU ↑ | HD95 (px) ↓ | NSD @ 2 px ↑ |
|---|---:|---:|---:|---:|
| [LoRA baseline (B2)](configs/baseline2_lora.yaml) | 0.78406 ± 0.00148 | 0.71537 ± 0.00105 | 31.665 ± 0.719 | 0.62356 ± 0.00289 |
| [HF only](configs/p3_no_gate.yaml) | 0.78620 ± 0.00068 | 0.71660 ± 0.00275 | 31.913 ± 0.303 | 0.62092 ± 0.00259 |
| [HF + gates](configs/p3_sfg.yaml) | 0.78633 ± 0.00987 | 0.71705 ± 0.01005 | 31.294 ± 1.991 | 0.62446 ± 0.01268 |
| [Four only](configs/p3_ll_no_gate.yaml) | 0.78746 ± 0.00259 | 0.71598 ± 0.00533 | 32.822 ± 2.525 | 0.61116 ± 0.01295 |
| [Four + spatial](configs/p3_ll_spatial.yaml) | 0.78762 ± 0.00885 | 0.71808 ± 0.01265 | 31.835 ± 2.511 | 0.61830 ± 0.01873 |
| [Four + channel](configs/p3_ll_channel.yaml) | 0.79456 ± 0.00571 | 0.72506 ± 0.00539 | 30.797 ± 0.955 | 0.62489 ± 0.00168 |
| [Four + gates](configs/p3_with_ll.yaml) | 0.79437 ± 0.00212 | 0.72598 ± 0.00163 | 30.616 ± 0.536 | 0.63165 ± 0.00103 |
| [PixelUnshuffle + gates](configs/p3_pu_with_ll_s42.yaml) | 0.79206 ± 0.00157 | 0.72290 ± 0.00376 | 30.542 ± 0.283 | 0.62698 ± 0.00474 |

The main model exceeded the LoRA baseline in external and macro Dice at all three seeds. None of the original 42 local paired tests passed Holm correction. The full four-band linear projection and the PixelUnshuffle projection span the same functions. The spatial control used native initialization. None of the 14 P7-A tests detected a significant basis advantage after correction. This leaves statistical equivalence unresolved.

### Repeated frames and sensitivity

The PraNet distribution contains 798 test records representing 701 distinct RGB frames. All 58 distinct CVC-300 frames also appear in ColonDB. Exact file, decoded RGB and binary mask comparisons found no duplicates within the development pool or between development and testing. This audit cannot rule out related frames or shared patients.

The exploratory P7-B family yielded 13 adjusted findings in 84 tests on the distributed records. Five findings for Four + gates versus Four only persisted under all five post-hoc deduplication rules. These were Dice on ETIS, pooled external Dice and HD95, and pooled all-five Dice and HD95. The three corresponding Dice gains for channel gating alone persisted as well. The pooled HD95 findings for channel gating alone and for adding LL without gates were sensitive to duplication. The ColonDB Dice finding on gated details survived only the pool-specific rules.

The rules retain one RGB frame or one frame-mask pair globally or within each test pool, using the first subset and relative path in lexicographic order. A fifth rule averages scores across distinct masks per frame in each pool. Each rule repeats Holm adjustment over the full 14 and 84 tests separately. These checks reuse saved scores and leave the formal tables intact.

## Set up a clean checkout

The commands use **PowerShell 7 on Windows** and Python 3.11 or later. Run them from the repository root after cloning. Stop on any failed command. The local environment used Python 3.12.13, PyTorch 2.13.0+cu126, torchvision 0.28.0+cu126 and timm 0.9.16. See [PyTorch's installation matrix](https://pytorch.org/get-started/previous-versions/) for other supported wheel pairs.

```powershell
git clone https://github.com/jie329/litemedsam-haar-sfg.git
Set-Location litemedsam-haar-sfg
py -3.12 -m venv .venv
$py = './.venv/Scripts/python.exe'
& $py -m pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt
git clone --branch LiteMedSAM https://github.com/bowang-lab/MedSAM.git external/MedSAM
git -C external/MedSAM checkout --detach b0fab476e54e631dd412b25e0db9fdf2a2b0f54c
git -C external/MedSAM rev-parse HEAD
```

Check that the last command prints the [pinned upstream revision](https://github.com/bowang-lab/MedSAM/tree/b0fab476e54e631dd412b25e0db9fdf2a2b0f54c). The wrapper imports this checkout directly. Keep it separate from the research code.

**First check without benchmark data or weights.** These tests run on temporary fixtures and exercise the split, per-image export and statistical code on CPU.

```powershell
& $py -B -m unittest discover -s tests -p test_multiseed.py -v
& $py -B -m unittest discover -s tests -p test_dedup_sensitivity.py -v
```

## Obtain and verify inputs

For the primary model, place the three files below at the indicated paths. Follow the [PraNet distribution instructions](https://github.com/DengPingFan/PraNet#usage) and each provider's terms. The hashes refer to the downloaded bytes, before extraction.

| Source and destination | SHA-256 |
|---|---|
| [`checkpoints/lite_medsam.pth`](https://drive.google.com/file/d/18Zed-TUTsmr2zc5CHUWd5Tu13nb6vq6z/view) | `79d8c9dca6db4d69d3f905579e5250af05e859fff9c1f543e89a513c3028ce76` |
| [`work/TrainDataset.zip`](https://drive.google.com/file/d/1YiGHLw4iTvKdvbT6MgwO9zcCv8zJ_Bnb/view) | `30c99744df6770a4f514f8ccfa7404291ba968079ea3b6e3231ae74ad2b247cc` |
| [`work/TestDataset.zip`](https://drive.google.com/file/d/1Y2z7FD5p5y31vkZwQQomXFRB0HutHyao/view) | `b3be6da5b25679bed228dca52ae3d668dd89f329b2505c7b8961aa20dca4a90a` |

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath checkpoints/lite_medsam.pth,work/TrainDataset.zip,work/TestDataset.zip |
    Format-List Path,Hash
```

Compare **all three** digests before continuing. The importer records archive hashes and checks CRCs, pair counts, file stems, image dimensions and foreground masks. It maps the original `TrainDataset/image` folder to `images`.

### Prepare the holdout once

The tracked [train.csv](splits/train.csv) and [val.csv](splits/val.csv) list each image and mask by relative path with file and pixel fingerprints. [md5_report.json](splits/md5_report.json) records the seed-42 overlap checks. Git preserves the original CRLF bytes for all three files. The manifests contain no images or masks.

Use the next block only in a fresh workspace. The importer creates `data/splits/pranet_inventory.json`. Copy the three reference files into that directory without re-encoding them. With an existing audited split, skip directly to read-only verification.

```powershell
if (Test-Path -LiteralPath data/splits) {
    throw 'Existing split directory. Verify it without rebuilding.'
} else {
    & $py -B scripts/verify_pranet.py --archives work
    if ($LASTEXITCODE -ne 0) { throw 'Archive verification failed.' }
    Copy-Item -LiteralPath splits/train.csv,splits/val.csv,splits/md5_report.json -Destination data/splits/ -ErrorAction Stop
}
```

To generate the split independently, run `& $py -B scripts/prepare_splits.py --seed 42` **in place of the copy step** in a separate clean checkout after importing the archives. Keep the split fixed across training seeds. Compare the files with the digests below.

```text
data/
  TrainDataset/{images,masks}/                    1,450 pairs
  TestDataset/
    Kvasir/{images,masks}/                          100 pairs
    CVC-ClinicDB/{images,masks}/                     62 pairs
    CVC-300/{images,masks}/                          60 pairs
    CVC-ColonDB/{images,masks}/                     380 pairs
    ETIS-LaribPolypDB/{images,masks}/               196 pairs
  splits/
    train.csv
    val.csv
    md5_report.json
    pranet_inventory.json
```

The training pool contains 900 Kvasir-SEG and 550 CVC-ClinicDB pairs. The [split script](scripts/prepare_splits.py) shuffles the sorted pool with seed 42 and reserves 145 images for validation. An exact file or decoded RGB overlap between training and validation, or between the pool and a test subset, blocks the split. This image-level check cannot establish patient independence or exclude adjacent video frames.

**Read-only verification** checks all three locked hashes, CSV row counts and relative paths against [the original constants](colab/run_queue_colab.py). The audit must have status `checked`.

```powershell
& $py -B -c "from pathlib import Path; from colab.run_queue_colab import check_splits; check_splits(Path.cwd())"
```

| File under `data/splits/` | Expected contents | SHA-256 |
|---|---|---|
| `train.csv` | 1,305 pairs | `47f0a7f3d4fb48149122bbfab8e1b374dfd5f51465e0645245ab27255f547a8d` |
| `val.csv` | 145 pairs | `cb3d8d7e4dfafd7ea91688da788d017e14578b0b0dd6150bf92b913ce871517b` |
| `md5_report.json` | Seed 42, checked | `fb4a286079cbf31941664ced840a4481ef6a0e76650dcc93d334cd1a51956fde` |

The reference audit JSON uses Windows CRLF line endings. Transfer the verified files byte-for-byte for Linux or Colab. A JSON file regenerated with LF can contain the same values and still fail the hash check. Investigate any mismatch before running a formal experiment.

## Train and evaluate the primary model

Run the CUDA and FP16 check first. The training command uses the primary seed-42 configuration and writes a new timestamped directory under `runs/`.

```powershell
& $py scripts/check_env.py
```

To start a new experiment after verification, run

```powershell
& $py train_baseline.py --config configs/p3_with_ll.yaml
```

| Setting | Fixed protocol |
|---|---|
| Input | Bilinear RGB resize to 256 × 256, per-image min–max normalization, nearest-neighbor mask resize |
| Augmentation | Training only. Synchronized horizontal flip, vertical flip and random quarter-turn, each triggered independently with probability 0.5 |
| Optimization | FP16 AMP, batch 8, two gradient accumulation steps, AdamW, learning rate 0.0001, weight decay 0.01, cosine annealing |
| Objective | Equal weights on binary cross-entropy with logits and soft Dice loss |
| Selection | First maximum validation mDice, at most 50 epochs, stop after 10 epochs without strict improvement |
| Evaluation | One mask per image, sigmoid probability ≥ 0.5, batch 1, no test-time augmentation |

The run directory contains the effective `config.yaml`, `meta.json`, `metrics.csv`, `curves.png` and `best_model.pth`. Failure cases come from the internal validation set. The fixed test subsets never determine early stopping, hyperparameters, threshold or checkpoint choice.

### One independent evaluation per locked run

For a **new LiteMedSAM run**, use the directory printed by training. Record the hashes of the checkpoint and configuration before opening any test images. The following example refuses to overwrite a previous evaluation. Use the original records for completed runs.

```powershell
$run = Read-Host 'Path to the new run directory'
if ((Test-Path "$run/test_metrics.md") -or (Test-Path "$run/test_per_image.csv")) {
    throw 'Evaluation output already exists. Inspect the archived files.'
}
$locked = Get-FileHash -Algorithm SHA256 -LiteralPath "$run/best_model.pth","$run/config.yaml" -ErrorAction Stop
$locked | Format-Table -AutoSize
$locked | ForEach-Object { "$($_.Hash)  $(Split-Path $_.Path -Leaf)" } |
    Out-File "$run/selection.sha256" -Encoding utf8 -NoClobber -ErrorAction Stop
$table = & $py eval_test.py --checkpoint "$run/best_model.pth" --config "$run/config.yaml" --save_per_image_csv "$run/test_per_image.csv"
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed. Inspect the run before continuing.' }
$table | Out-File "$run/test_metrics.md" -Encoding utf8 -NoClobber
```

[Evaluation](eval_test.py) strictly reloads the saved configuration and model. It writes 798 per-image rows keyed by `subset,image`. The [metrics](src/utils/metrics.py) use the 256 × 256 grid, with HD95 defined as the larger of the two directed 95th-percentile distances and NSD measured at 2 pixels. Two empty masks score 1 for Dice, IoU and NSD and 0 for HD95. A single empty mask scores 0 for the three similarities and the image diagonal for HD95.

Kvasir and CVC-ClinicDB form the in-domain pair. CVC-300, CVC-ColonDB and ETIS-LaribPolypDB form the external group. These labels refer to the fine-tuning pool. Exact frame overlap with upstream pretraining remains unresolved.

### Ablations and controls

- **Development.** [B0](scripts/inspect_litemedsam.py) profiles the native prompted interface only. [B1](configs/baseline1_frozen_enc.yaml) tunes the mask decoder. [B2](configs/baseline2_lora.yaml) adds LoRA. [B3](configs/baseline3_dwt.yaml) adds an RGB Haar branch after decoding. The [ungated](configs/p3_no_gate.yaml) and [gated](configs/p3_sfg.yaml) detail-band variants isolate the gate effect. Comparing the gated variants with and without LL also changes the projection width.
- **Factorial controls (P4-A).** [Four only](configs/p3_ll_no_gate.yaml) completes the detail versus four-band comparison with and without both gates. [Four + spatial](configs/p3_ll_spatial.yaml) and [Four + channel](configs/p3_ll_channel.yaml) retain one branch each. These three runs use the same settings as [Four + gates](configs/p3_with_ll.yaml), including seed 42.
- **Seed study (P4-B).** For each of `baseline2_lora`, `p3_sfg` and `p3_with_ll`, run the base YAML for seed 42 and the `_s123.yaml` and `_s2026.yaml` variants for the other seeds. The base configurations inherit `split_seed` from `seed`. The other six explicitly set `split_seed: 42`. Retain all nine runs.
- **Transfer (P5).** [MobileSAM C](configs/mobilesam_lora_s42.yaml) uses LoRA. [MobileSAM D](configs/mobilesam_with_ll_s42.yaml) adds the four-band gate. Both use [`mobile_sam.pt`](https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt) without MedSAM weights at seeds 42, 123 and 2026. There is no frame-level overlap audit of SA-1B against PraNet.
- **Matched baselines (P5).** [PraNet-R50](configs/pranet_r50_s42.yaml), [Polyp-PVT-B2](configs/polyp_pvt_b2_s42.yaml) and [U-Net-R34](configs/unet_r34_s42.yaml) are fully fine-tuned at seed 42. [Initialization registry](src/p5.py) lists the exact filenames, source URLs and SHA-256 values for all P5 weights in `checkpoints/`.

The [Linux queue](colab/run_queue_colab.py) has stages `p4b`, `p5_mobilesam` and `p5_sota`. Formal P5 testing requires the queue's `TRAIN_LOCK.json` and `--eval_state_dir`. It verifies each completed run against `DONE.json`. See the [P4-B Colab guide](colab/COLAB_QUICKSTART.md) for private staging and the [P5 queue](colab/p5_pipeline.py) for additional weight checks. The default stage is P4-B. Keep newly built packages separate from archived packages.

### Replicate the three additional controls

With the verified split, original LiteMedSAM initialization, licensed images and CUDA available, run the following in a clean checkout.

```powershell
& $py -B scripts/run_p4a_controls.py
```

The [runner](scripts/run_p4a_controls.py) trains the three controls in the order shown above. For each, it checks the selected epoch and 315 frozen tensors, generates validation diagnostics, records the selected checkpoint and configuration in `selection.sha256`, then evaluates the test images once. It verifies those two hashes again and checks the 798 per-image rows against the subset summaries. A completed directory with a verified `audit.json` is reused. Multiple matching directories, incomplete training or a previous test lock without a verified receipt stop the run for inspection.

## Reproduce the P7 extension

The [plan](configs/p7_plan.json) fixes the two families, the 11 additional configurations and the order of the experiments. The first three runs evaluate spatial rearrangement. The other eight complete the remaining four ablations at seeds 123 and 2026. The split seed is always 42. The [basis tests](tests/test_p7_basis.py) check the projection identities and initialization. The [pipeline tests](tests/test_p7_pipeline.py) exercise the statistics and queue on fixtures.

```powershell
& $py -B -m unittest discover -s tests -p "test_p7*.py" -v
```

### Replay with the original records

The [queue](scripts/run_p7.py) validates the pinned source, private run inputs, original splits, upstream code, GPU, weights and [input lock](configs/p7_lock.json). The [HF only export](scripts/export_p7_hf.py) supplies the separate seed-42 scores and metadata under `outputs/p7/hf_only_s42/`. Preserve those exact files. Their hashes include the original evaluation metadata. A clean checkout lacks the archived inputs.

Run the preflight first. Use the second command only in a separate working copy prepared with those inputs. It trains or resumes the extension, checks each selection and evaluation, and writes the summaries. Verified completed runs are reused.

```powershell
& $py -B scripts/run_p7.py
& $py -B scripts/run_p7.py --run
```

For an analysis copy with all 24 completed local runs, the following command rebuilds the formal CSV files and manifest under `outputs/p7/tables/`. Keep this output separate from the original archive.

```powershell
& $py -B scripts/summarize_p7.py
```

The [summary script](scripts/summarize_p7.py) reads the 13 original local entries and verifies 11 additional receipts. It writes `summary.csv`, `interactions.csv`, `P7-A.csv`, `P7-B.csv` and `manifest.json`. The post-hoc sensitivity analysis is separate. For independent training without the archived records, use the individual YAML files with the training and evaluation commands above. Keep the resulting checkpoints and scores under their own identifiers.

## Recompute statistics from existing records

### Repeated-frame audit and post-hoc sensitivity analysis

The [audit script](paper/dedup_sensitivity.py) reads the tracked split files and the original PraNet distribution under `data/`. It checks the full image and mask inventory against the P6 digest. It compares file bytes, native-resolution RGB pixels, binary masks and frame–mask pairs. Dimensions are part of each decoded fingerprint. The binary threshold is zero for 0/1 masks and 127 otherwise. The script checks matching bytes directly.

For the frame audit alone, run the following without weights, predictions or a GPU.

```powershell
& $py -B paper/dedup_sensitivity.py --inventory-only --out work/frame_audit
```

The six CSVs list the inventory, duplicate counts and members, distinct mask variants, representatives and pool sizes. The full replay additionally requires the original local run configurations and per-image scores identified by the P6 ledger, the separate HF only scores, and the P7 receipts, score files and formal comparison tables with their manifest. These private inputs are excluded from the release.

```powershell
& $py -B paper/dedup_sensitivity.py --out work/verify_dedup
```

Use a new or empty output directory. The script checks all 24 sets of scores, reproduces the 98 formal tests before comparison and repeats both families under the five rules described in [Repeated frames and sensitivity](#repeated-frames-and-sensitivity). `all_analyses.csv` contains all 588 tests. `P7-A.csv` and `P7-B.csv` in this directory use global RGB representatives. The `_pair` files use global frame–mask representatives. `significance_counts.csv` and `decision_changes.csv` compare each policy with the original tests. The B5 files report median ties and signed Dice ranks for the contrast called C5 in the article. `input_digests.csv` identifies the score files. The script never reads the archived post-hoc tables or writes into P6 or P7.

### Earlier comparisons

These commands use saved scores without model inference. The local P4-B script requires the locked splits, LiteMedSAM initialization, and nine completed runs directly under `runs/`. This example obtains their identifiers from the original ledger. For a new replication, supply your own nine directories to `--runs`.

```powershell
$ledger = Get-Content -Raw -LiteralPath paper/P6_INPUTS.json | ConvertFrom-Json
$dirs = @($ledger.runs.PSObject.Properties.Name | Where-Object { $_ -match '^runs/(baseline2_lora|p3_sfg|p3_with_ll)_' })
if ($dirs.Count -ne 9) { throw 'Expected nine local runs.' }
& $py scripts/summarize_p4b.py --runs $dirs --out work/review/p4b
```

The P5 audit requires the registered seed-42 reference in `runs/`, nine verified P5 runs in `runs_colab/`, the locked splits and the matching RTX 4060 benchmark. To reconstruct the original P6 tables in a separate location, the second command requires all 30 registered runs listed in [P6_INPUTS.json](paper/P6_INPUTS.json). Neither command overwrites the frozen paper tables.

```powershell
& $py scripts/summarize_p5.py --runs runs_colab --benchmark outputs/p5/rtx4060.json --out work/review/p5
& $py -B -c "from pathlib import Path; from scripts.p6_records import load; from scripts.export_paper_tables import write_tables; write_tables(load(), Path('work/review/tables'))"
```

Pair by image within each subset. For multi-seed comparisons, average each image's scores across seeds before the two-sided Wilcoxon signed-rank test. Holm correction applies separately to the local and mixed P4-B families (42 each), the MobileSAM family (14) and the matched baselines (42). Pooled tests weight the distributed records equally. The image-level design cannot account for within-patient or within-video dependence.

## Verify a local reproduction

The complete suite requires CUDA, the pinned upstream checkout, the pretrained weights, benchmark files and run records. The [protocol tests](tests/test_protocol.py) cover gate combinations, initial logits, gradient paths and checkpoint restoration. The [export tests](tests/test_p6_assets.py) reconcile the scores and validation groups with the recorded files.

```powershell
& $py -B -m unittest discover -s tests -v
```

The export commands below write tables, the manifest and figures to their standard locations. Use a separate analysis copy to preserve an audited archive. The second command checks the archived example panels and case lists against `outputs/p6/SHA256SUMS` and reuses them without running inference. Both commands require the original analysis inputs.

```powershell
& $py -B scripts/export_paper_tables.py
& $py -B scripts/generate_paper_figures.py --reuse-examples
```

Source digests in the manifest identify the files used during each training run. The original run metadata also records the development revision at launch. The public release is a consolidated snapshot. Its root commit does not replace the development identifiers in the historical records.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) for the software citation and include the revision returned by `git rev-parse HEAD`.

Jie Kai licenses the original software under [Apache-2.0](LICENSE). The upstream [bowang-lab/MedSAM code](https://github.com/bowang-lab/MedSAM/blob/b0fab476e54e631dd412b25e0db9fdf2a2b0f54c/LICENSE) also uses Apache-2.0. Other dependencies and pretrained weights retain their own terms.

As detailed in the [project notice](NOTICE), Kvasir-SEG, CVC-ClinicDB, CVC-300, CVC-ColonDB and ETIS-LaribPolypDB remain subject to their providers' academic licenses and access conditions. This repository does not redistribute the datasets.
