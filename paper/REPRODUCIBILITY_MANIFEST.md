# Reproducibility manifest

The register covers 27 archived runs and three additional seed-42 controls. Run the commands from the repository root. They require read access to both private run trees, the original images and masks, the locked splits, the P5 benchmark JSON and the packaged data inventory. No training is invoked.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/export_paper_tables.py && & $py scripts/generate_paper_figures.py --reuse-examples
& $py -m unittest discover -s tests -v
```

The combined command uses PowerShell 7. For PowerShell 5.1 run the two scripts separately and stop on the first error. To typeset the tables, run `tectonic all_tables.tex` inside `outputs/p6/tables`. The reuse option checks the archived example figures and avoids inference. Rendering from scratch requires CUDA. Its image provenance check reads `colab/PACKAGE.json` from `colab_upload_pack/code_repo.zip`. The locked inventory digest below is independent of the project revision in the ZIP.

The frozen [input ledger](P6_INPUTS.json) covers the full file digests used here. It adds P6 fingerprints for local metadata and logs without historical checksums. Every official best weight, configuration and available per-image CSV is also checked against EXPERIMENTS.md. Colab training locks and DONE receipts are verified. Missing legacy image scores stay missing. Reproduction never creates them from a new forward pass.

## Version history

Pre-release development revisions recorded in the archived run metadata prior to the consolidated public release:

- `e54f0b3a76b197a729bc09078ac0ce60357fe656` Set up LiteMedSAM polyp P0 verification and B0-B2 PyTorch baselines
- `86013bd836277c0ca9b94d5e68fdfc8833b65d68` Add paired train augmentation, verify PraNet, and record B1/B2 evaluation and validation failure analysis
- `8be51c02bb2a5c472093755869d91febf5c317eb` Implement and evaluate B3 Haar DWT fusion on the locked PraNet split
- `08e6d4cee3d54483c15992c2ab40f11ddc9de3e7` Implement P3 semantic gating of Haar details and record the locked PraNet comparison
- `5299921918ebe96c2401bdc9d517a05a9d573d0e` Ablate semantic gating and the Haar LL band on the locked P3 protocol
- `43ba68a6be148e9f10345cb4a4b5648329096d81` Separate split and training seeds and report paired P4-B multiseed results
- `bf144465ae76f3266f03edda49413f30f905719b` Package verified P4-B inputs and resume Colab training and locked evaluation
- `ecbee2d2d05f3ed046668538f4dc4ac952949b53` Record audited Colab L4 P4-B verification and lock primary model
- `70ae7588fb849ff7b3514c74d58c0cd91efc0702` Add P5 MobileSAM controls, matched polyp baselines and audited Colab stages
- `28cef157b31eb083604967bd30fa87ffcb8ad7a0` Record audited Colab L4 P5 MobileSAM control and SOTA benchmark results

Upstream MedSAM `b0fab476e54e631dd412b25e0db9fdf2a2b0f54c`. The training base in meta.json can precede the commit that registered a run. The source fingerprints below identify the actual training code.

## Input locks

- EXPERIMENTS.md (UTF-8, LF) `61beee405cd2f265481193509a195e4aba1b4abd8e4638cd5ef7f5a98abfdd1b`
- outputs/p5/rtx4060.json `a9e08e581d1cf9946acaf35bc8743098cf629d7d1a59582d87cd42f81c0dea66`
- Audited data_pranet.zip `b658ef02d9ce6509742dda364de8392cba89b18ebf726af575c3ad60a6807984`
- Audited PraNet member map (sorted JSON) `5be159b593d59136aa710279204c0b9307d5ed82a7f2b19f765149ea87605c13`
- data/splits/train.csv `47f0a7f3d4fb48149122bbfab8e1b374dfd5f51465e0645245ab27255f547a8d`
- data/splits/val.csv `cb3d8d7e4dfafd7ea91688da788d017e14578b0b0dd6150bf92b913ce871517b`
- data/splits/md5_report.json `fb4a286079cbf31941664ced840a4481ef6a0e76650dcc93d334cd1a51956fde`

The holdout seed is 42. Only 1,305 training images receive geometric augmentation. The first maximum Dice over 145 validation images selects the checkpoint, with patience 10. All reports use 256 x 256, a sigmoid threshold of 0.5 and NSD tolerance 2 px. SciPy 1.18.0 applies two-sided signed ranks to paired differences rounded to 12 decimal places solely to resolve numerical ties. Holm families are separate for the two P4-B schedules (42 each), MobileSAM (14) and the three matched baselines (42). Scores are dataset macro-averages. Tests pool paired images. The CSVs preserve pre-display precision.

### Precision audit

For MobileSAM seed 42, external D minus C is 0.719978952239 − 0.710284696576 = +0.009694255663 from the per-image records (shown to 12 decimals here). Subtracting the displayed five-decimal means 0.71998 and 0.71028 gives +0.00970, matching the legacy narrative. All P6 differences use full-precision inputs where available. B1, B3 and the ungated three-band ablation retain only subset-level test summaries. The added controls are descriptive and do not enter any paired family.

## Pretrained inputs

- `checkpoints/lite_medsam.pth`  `79d8c9dca6db4d69d3f905579e5250af05e859fff9c1f543e89a513c3028ce76`
- `checkpoints/mobile_sam.pt`  `6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f`
- `checkpoints/pvt_v2_b2.pth`  `1614415163a59a25b403cf0833d37f332208c90ba645685e138401db1f58d217`
- `checkpoints/resnet50-11ad3fa6.pth`  `11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca`
- `checkpoints/resnet34-b627a593.pth`  `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f`

## Formal runs

B0 is a structural profile of the official LiteMedSAM checkpoint. It has no fine-tuned model or per-image CSV.

### baseline1_frozen_enc_20261219_001629_409844

- Directory `runs/baseline1_frozen_enc_20261219_001629_409844`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 17 of 27
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `e54f0b3a76b197a729bc09078ac0ce60357fe656`
- Source SHA-256 `f61f8d81ac09e096bbadc6fd3123132dde44d05c8314db15321e26e0d0b4e4b5`
- `best_model.pth`  `ec6444d86e2f189e848810ba1d6a95ebae54c7e08c91245e49ffea9b683bea79`
- `config.yaml`  `449cc0a56f6cc57ad5770568a54fa19163348ef240d1b6415ec705c08a9ba2b5`
- `test_per_image.csv`  `unavailable - archived subset summary only`
- `test_metrics.md`  `fb45a7a6a0d6a0bca9dd55fe0c170f69e1aa3b037e4250d03553e5327e0be7a2`
- `meta.json`  `98b32145ac48dcfe1381d039411f10addffb8f4ed80fd1b124cdc7cf797839e4`
- `metrics.csv`  `31bc94909e6dcc0b24da9ea7e24a3adfb77d9c8edf999c31403c9427ead9bd2c`

### baseline2_lora_20261219_003718_602232

- Directory `runs/baseline2_lora_20261219_003718_602232`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 33 of 43
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `e54f0b3a76b197a729bc09078ac0ce60357fe656`
- Source SHA-256 `f61f8d81ac09e096bbadc6fd3123132dde44d05c8314db15321e26e0d0b4e4b5`
- `best_model.pth`  `bf9783c3b3e26316cc361ccba6f073f953184eea6eab06b2b8fd6f525339953e`
- `config.yaml`  `d1b51318f6a8d86dfb37bdca2ff5bc7c7fd063a329ae2516d7b5a53fcfeaf791`
- `test_per_image.csv`  `20ce29c31ee401c333b2b517670a06d083f2430f444edb1ca0bb19bf8afb3716`
- `test_metrics.md`  `ff4534bda09578e2538b65d587a3b47c19b2395f3b0875b8cbd6fd2045b7563a`
- `meta.json`  `6fe956ca767c29e79facd55670dc61f802db910dc209e41f6e5bab5326b0115c`
- `metrics.csv`  `db75306cf534843026d4e68a9ab6926a452dc2457a41928a9c72f14a1a530204`
- `val_failure_features.csv`  `09ffcb541d67b7cf824455535c3f61c7bbf6042adce3e5b348ffa5b9ec511013`

### baseline2_lora_s123_20261220_002439_738299

- Directory `runs/baseline2_lora_s123_20261220_002439_738299`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 123, best 33 of 43
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `5299921918ebe96c2401bdc9d517a05a9d573d0e`
- Source SHA-256 `00ca9b09a6f7968bd380e8ca0f770d98c39e6913e4863ce9c0046d6c0ef02493`
- `best_model.pth`  `54e5b0e1ec5f61a404106368bf9e6676f33227c9273ba7b9a809af5d700380c1`
- `config.yaml`  `68bf4a61ef3a9559db17c6094cb8a74a80c4d0e1b5e175a574d02b25bb427920`
- `test_per_image.csv`  `a4a6e362eddefbd5522f61c95ce4dd3ba9ee083ed1079114ec0ffa71fc0f4c3b`
- `test_metrics.md`  `5b7acba7d9bb7e1ef254b0d65898fe4fd3e894f55d4e1de59d7c133c49ddeaf6`
- `meta.json`  `86938563677773ec7806bbdf57793543eb30a4dc080aec9dbc8ba8491aae3db4`
- `metrics.csv`  `7fc096f9bad9989c1bb95ab8757fc5560edf63a606e30ec21fe6f8507abd1980`

### baseline2_lora_s2026_20261220_013447_564536

- Directory `runs/baseline2_lora_s2026_20261220_013447_564536`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 2026, best 37 of 47
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `5299921918ebe96c2401bdc9d517a05a9d573d0e`
- Source SHA-256 `00ca9b09a6f7968bd380e8ca0f770d98c39e6913e4863ce9c0046d6c0ef02493`
- `best_model.pth`  `0c22cf9dc0fac8cc63504c394d1555b95fc110b1ccc566eaa6766e7f28e93996`
- `config.yaml`  `64d8fa57dc2aafe3d3f89992219949de00490f24428d7e1071985099a526a96b`
- `test_per_image.csv`  `7c94d02035cc62803bc6a2b3ca7ff96575d01b77d5dc3b4ecf402bee7ceb50d2`
- `test_metrics.md`  `e2220722cf44c36e7573fd4d1df44b5fc4578f8bca6a3c2553780deb889f7d58`
- `meta.json`  `ce0c359c8d8ee47777e798fa647079559307a028d39d77748d85a3498ade28e1`
- `metrics.csv`  `928aaa97afceb2ff45c334effa87201f0901d33536d460c06f2236c84b77533a`

### baseline3_dwt_20261219_125441_057731

- Directory `runs/baseline3_dwt_20261219_125441_057731`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 38 of 48
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `86013bd836277c0ca9b94d5e68fdfc8833b65d68`
- Source SHA-256 `96e4a993043afdeb5e5d2c489f0dbde4f0b552a03cc0cbde30c5aac447e03aef`
- `best_model.pth`  `5c0b0b7a5bf76dea68aed4ef79a833977c13c1211114b673bef577c58fa913ef`
- `config.yaml`  `393da283f8bf8292ae48222b9b4059b1a092de885863bb5c483aee8c69817a31`
- `test_per_image.csv`  `unavailable - archived subset summary only`
- `test_metrics.md`  `eeb5ea1687cbef5dbb01c924f11755bf6c877dfee9888d53102e416aafdddf95`
- `meta.json`  `b01bf066e49fa27f7126cb68f691df9ae722915b7a7558f5ec114864c6945d81`
- `metrics.csv`  `7324e20d44bda80c8353b8878546fd760a513dcd3897dc082ca11a8bfeb6a76f`
- `val_failure_features.csv`  `0b74387c2074236893a90314b4abe6ffedb78e286c7eff4845a61c4ee2e52178`

### p3_no_gate_20261219_174909_576886

- Directory `runs/p3_no_gate_20261219_174909_576886`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 29 of 39
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `08e6d4cee3d54483c15992c2ab40f11ddc9de3e7`
- Source SHA-256 `a075139e82f6d49c10b924845c14d6b3a17a31a7b98e941624ba8b4661dab550`
- `best_model.pth`  `153712023ffdc1c3c68c577f6a12e4a03c8850f10db173684bb5cb4fa03dbb39`
- `config.yaml`  `25b101cd1dd6fb88262777010c0fcefacbde852b3cefcb5461a386da49b5b354`
- `test_per_image.csv`  `unavailable - archived subset summary only`
- `test_metrics.md`  `5d6d68cbb20386f075e0f9ae4025e4301fdff1ddf1ecddfcbce1c10edf507900`
- `meta.json`  `3b670381b9e1c5032c9af88c451b886cd4c0097139b4dc28d9fa4bf217eebe50`
- `metrics.csv`  `04e627a4b078517b2ce9b25a61a8f6bae35dabf2cca95e5236ce4b56cb9e9dbe`
- `val_failure_features.csv`  `a783e4e78097c40def5338df6fccddd1012a3cfcd2c7aa9654a1c61d354dd9dd`

### p3_sfg_20261219_161516_787345

- Directory `runs/p3_sfg_20261219_161516_787345`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 26 of 36
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `8be51c02bb2a5c472093755869d91febf5c317eb`
- Source SHA-256 `09b76a7207d9a66a2c02e1c5cd7d35f0b7d2657ae19ddf440aa912d43ae800a3`
- `best_model.pth`  `75366f6bdd7a623ef45b7894856ec1fc5b1cd65498b6304cea10da7f3899c9f9`
- `config.yaml`  `5f3788a68e12f63defb128a72ae099d9807a7fc435d1c235027fa20d62f957c5`
- `test_per_image.csv`  `3dc6c87b42837b80e35adbaa91c59cb5c8cd49f4fd90a9a987b3d027835d597a`
- `test_metrics.md`  `85264bc3444ce5fd027868dd3a657057e9243aa3e6695dd7cbb1e74cc293d0a8`
- `meta.json`  `004a93eafb72f0abc286a25e2765af3f66f5ead0a26d8aa85c365d1aad151abf`
- `metrics.csv`  `f6ae681a2f00fc1d275dd8cbb48bcc83b57283a36e374a22cc492a4b345e7970`
- `val_failure_features.csv`  `5d641120bd4036c0a1b8eac47f439a7c1d04a1f9f018a06c26a47a7bb49a3255`

### p3_sfg_s123_20261220_025237_310025

- Directory `runs/p3_sfg_s123_20261220_025237_310025`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 123, best 13 of 23
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `5299921918ebe96c2401bdc9d517a05a9d573d0e`
- Source SHA-256 `00ca9b09a6f7968bd380e8ca0f770d98c39e6913e4863ce9c0046d6c0ef02493`
- `best_model.pth`  `d34bcbc51e26ef969faf3653e2d17c5df9c534a2422799420f2d94a418d02d7e`
- `config.yaml`  `53f549b88a862f6893aa7159f0d2272c0ac9c559321d768218b7804db8dec6aa`
- `test_per_image.csv`  `43d9224614cba1c4c284ea5a7cf9fc48f41fd3fdde211ae3896871e368cf23af`
- `test_metrics.md`  `7cb3d4596c65dcb6683f745a25eae01357c9dd2fef48d6a35ac935001c01fea1`
- `meta.json`  `57aa03e095e077b2819f68d591632105f5b50ca59b020dcf0a92d11f10f5122e`
- `metrics.csv`  `43516ab36d4703a613a706860ac04cfdabc1540d8c0eece9ccafc243a77689ff`

### p3_sfg_s2026_20261220_033128_898134

- Directory `runs/p3_sfg_s2026_20261220_033128_898134`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 2026, best 37 of 47
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `5299921918ebe96c2401bdc9d517a05a9d573d0e`
- Source SHA-256 `00ca9b09a6f7968bd380e8ca0f770d98c39e6913e4863ce9c0046d6c0ef02493`
- `best_model.pth`  `38ad2ceb75e7c2de22dde72bac907ce19c15b72841d181e08d65388f0b9825c0`
- `config.yaml`  `69f5a75e316b8c000c2779c1619fb4bbd05021d5b073217aa5fd93c42aec0e49`
- `test_per_image.csv`  `efbbf26991adc92bfe14dabfbba32589502a7b6dd233285a3a60b91cb61c5fb2`
- `test_metrics.md`  `196d39d42c55755a5a580328f0a875498c5222463d116e47a409e03a5021a76b`
- `meta.json`  `227917e0862d83186b820669830820e67e2c1fd06578d54ca08c57d11d2ba721`
- `metrics.csv`  `78ad57945219a1900863ff075db38d92e040861f7691a760ef951a6bf3cbc23a`

### p3_with_ll_20261219_185532_470926

- Directory `runs/p3_with_ll_20261219_185532_470926`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 34 of 44
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `08e6d4cee3d54483c15992c2ab40f11ddc9de3e7`
- Source SHA-256 `a075139e82f6d49c10b924845c14d6b3a17a31a7b98e941624ba8b4661dab550`
- `best_model.pth`  `876a6c2588c5c6f7b22c3b0a132e2fca7e089080baf973fc050e0d22f91d8c1a`
- `config.yaml`  `176fc7969a242c119641790650239beadf0165eb96cc8c9d4b8caa04e3bd3d4e`
- `test_per_image.csv`  `faa5172b20ce4bf57f5d0fc70c98ce34d0f847bad5283e27671b04e7d69171ab`
- `test_metrics.md`  `1a9cddef01e317a22bf1baca76aabb452e40a89bc79a48889c0ccefe95b29330`
- `meta.json`  `57d517a41cff34060cbbed6ce713f90d050de788aa7b915f8426c322adf22361`
- `metrics.csv`  `355af35354925f5cf8f2e65c2259020809c92c3cc5867e3cd8cea92e8ea9dd45`
- `val_failure_features.csv`  `d8b87b4aef5460a6ac727ef4dc06a345dfb09fbe99bab72949cca38c341d4c56`

### p3_with_ll_s123_20261220_045015_778229

- Directory `runs/p3_with_ll_s123_20261220_045015_778229`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 123, best 29 of 39
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `5299921918ebe96c2401bdc9d517a05a9d573d0e`
- Source SHA-256 `00ca9b09a6f7968bd380e8ca0f770d98c39e6913e4863ce9c0046d6c0ef02493`
- `best_model.pth`  `9a81a87fb54e41076218c686226d4cd245c1621c01f92e853d9810c3df3924f2`
- `config.yaml`  `f3c73240a2a3983827de77d88d3542c6e6557b97854af5424ecfc037aff6f163`
- `test_per_image.csv`  `3e21bc026336e1b9cea63fbe6a82d3a82d0ce9482fb1e1bbfc52ea561537edbf`
- `test_metrics.md`  `a6e86ac33393187dcadf70bb375d943f2ea5088523ec8ac997893ab8dbdf36db`
- `meta.json`  `703984e345912011dc226cdb822b48c0b56260d17110b2efa3ce0acd619520c3`
- `metrics.csv`  `a9d3851525d546ea86878bf08a9c946ee884a63ae19475b4bb0a2b9375727d2b`

### p3_with_ll_s2026_20261220_055540_185658

- Directory `runs/p3_with_ll_s2026_20261220_055540_185658`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 2026, best 42 of 50
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `5299921918ebe96c2401bdc9d517a05a9d573d0e`
- Source SHA-256 `00ca9b09a6f7968bd380e8ca0f770d98c39e6913e4863ce9c0046d6c0ef02493`
- `best_model.pth`  `bfb52bd7bbeadc95a22be065a06a845a341deaacf3d23a3330558f1f0ba7ca52`
- `config.yaml`  `df6f154bcb945b8b3a0b3db107b4096b64cfafeddda3ec05e24d1b9c4cf6bbff`
- `test_per_image.csv`  `cc6fe647fd2c61e9308a4c1f5bf7530b3f8ad1731cf0a4e215b3bd4601c93d20`
- `test_metrics.md`  `2d9d957872a52c89c043eaa15ae38ca02e12dc5508bd74ba32c6c23f270753de`
- `meta.json`  `a8f7e254c9471216cf09bac6a152be4e209c13e4e5908efb3b0888d0e999b7f6`
- `metrics.csv`  `132133d3a4e4fc7f035c6d51dff75dd5583950b097b297abe9a6e5e1ae8a51aa`

### baseline2_lora_s123_20261220_093552_846475

- Directory `runs_colab/baseline2_lora_s123`
- NVIDIA L4, seed 123, best 38 of 48
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `bf144465ae76f3266f03edda49413f30f905719b`
- Source SHA-256 `9d2342d449b712490d09806455df05646f560934d58644e172306704561caea1`
- `best_model.pth`  `4c7064238193babab3b3144e1da3163eeebd00476e52cb865d4370d0bfd3de11`
- `config.yaml`  `0ab6dee34ccaeee765b0af089c3032a577dc0d469784d06f6d28b0cba2ecda19`
- `test_per_image.csv`  `39c5aa7610068caf178edd390ad90a4b8e47a08e7373e5c5c34e2f0a8d5ff29e`
- `test_metrics.md`  `42d492c8664414a7dfe4ce4bec1b10a67ca6ac7073f0dfcf9bfbfdae0da789d0`
- `meta.json`  `684e088a002aa3d618f23343b5ba6322864fe9b033d525f644cffe32c53b2334`
- `metrics.csv`  `7b922de0741e02482c726c5ebf6543e378a0904a444f43ed52f21eb84179a537`

### baseline2_lora_s2026_20261220_104706_595606

- Directory `runs_colab/baseline2_lora_s2026`
- NVIDIA L4, seed 2026, best 28 of 38
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `bf144465ae76f3266f03edda49413f30f905719b`
- Source SHA-256 `9d2342d449b712490d09806455df05646f560934d58644e172306704561caea1`
- `best_model.pth`  `de125407ddba60c45c2e8d275241923b60b0b5dc720ed8b39b4421d881f83cc0`
- `config.yaml`  `9803a961e01cfbded9e50c0267d2f227b7eb971fe13c5f05391d2d70d958cd8f`
- `test_per_image.csv`  `c15217eb81ed16f0d502c4c818ce77218f636fc628149c13fdd4951fced8b14f`
- `test_metrics.md`  `37b9fe1631b33e959e428d069340fd7b51372bcfee5da0b6398287faa87e78da`
- `meta.json`  `195219116f12cd25a2ede90ed5bac4a5a74282895e0b75ad5b2943c4b374adf6`
- `metrics.csv`  `7cf950b80efcd255daf1b2a8abed4e2f09ff7237fc01fef5ae06a403eef13942`

### mobilesam_lora_s123_20261221_023716_602776

- Directory `runs_colab/mobilesam_lora_s123`
- NVIDIA L4, seed 123, best 44 of 50
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `a62d5e1358358d0124539f4425eaf4134374e8ced6cd041f0fd82ba438e66024`
- `config.yaml`  `47127170e7ee384da0691caf66fa7a76e43e93d30ed32c2ffe81cdfbfd3ebd9c`
- `test_per_image.csv`  `6329ed67240b3db3541334d5adf7133aed220117b5edade8cf7e46bfe25e3404`
- `test_metrics.md`  `d57286db0595c9c0b691a23bd82cbad587c07fdd16a1f67a88f3bece5d7ba6dc`
- `meta.json`  `a1bd812fe3e2c90f0dcb6bc3c35ad6b7bc07efc8bb923916dca46c6bd5c74f7f`
- `metrics.csv`  `c4c48b40840cedf94752056b109ab7916bf4393aca5a50d7048b7c1ffd025b5a`

### mobilesam_lora_s2026_20261221_025649_961635

- Directory `runs_colab/mobilesam_lora_s2026`
- NVIDIA L4, seed 2026, best 30 of 40
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `865600e19e1596ea2410b1ce2b5485e4c54be94e4bb8dab4da2fafc72e8e6d8a`
- `config.yaml`  `1a31d340e1b79550bd697481b454532a9da998d0f35962c49cae1f5d1dfe7110`
- `test_per_image.csv`  `45f1db139b5b6920b34eb5634182c45c6aaebdf64c209aaefa9668b8155eaf32`
- `test_metrics.md`  `41f70b67f723b327c75537247371e24f72cc95037d672cc10f55fc026bc4d1bd`
- `meta.json`  `6a6091cb694fde25ab02f2cbdb90030de089f1dcd09028b9f173516d0ef889d0`
- `metrics.csv`  `0748a71fd93bb01f888a8334495638de77a31452605491cbd54fb0952ff007f7`

### mobilesam_lora_s42_20261221_022115_878875

- Directory `runs_colab/mobilesam_lora_s42`
- NVIDIA L4, seed 42, best 30 of 40
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `8250e0081a5046dccde4b624491f5496934d7ca56163d54f86ebc1b1484e40ad`
- `config.yaml`  `f43f81da145dd0f687ffe350c8654e8b1b766d10c4235422c07ae9896e947a3e`
- `test_per_image.csv`  `cf8d037d2396951a9cbf1ef862f23c3c5314d99418003a6bf87504b834aec924`
- `test_metrics.md`  `26ae9362996a8530b7e0d6966bbd1d339582fe2574cf3a26a8327342422b59d4`
- `meta.json`  `5f67b55ef3d0d6e7583ca7139cbca7854ce77c4ee999647131e6b43752d6ff6b`
- `metrics.csv`  `7f1cefb3fcd42af5ccd28bd678494e56742778daecfd2f85a16d9509a7c1ffe4`

### mobilesam_with_ll_s123_20261221_033301_445580

- Directory `runs_colab/mobilesam_with_ll_s123`
- NVIDIA L4, seed 123, best 30 of 40
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `c64591d8688d21b3e89dd13f644092f727de322fdb17995bbb6bc8aa0ce59a15`
- `config.yaml`  `8e2539f9e2229ab01adb5b5d5735b8cb3b919ef6d90441fcbd6d485a91a60a70`
- `test_per_image.csv`  `73e6f857cec0d8630eff66a1db0cbc262cf20b7655909ce42bb2397cc0704703`
- `test_metrics.md`  `4c611f7e0c8f9400cddbc2da4b8bfcfbcec3bf21569d9e60973b63e2403dfc5d`
- `meta.json`  `cd9509fb2a4f8608317f957607d797331a8271cfc44872c9754c3af852c8dd5a`
- `metrics.csv`  `2e256a1e1313a3645738ebf91c20a4b086710aaa216c3f0c5243ac4e971a5315`

### mobilesam_with_ll_s2026_20261221_034929_826805

- Directory `runs_colab/mobilesam_with_ll_s2026`
- NVIDIA L4, seed 2026, best 18 of 28
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `58026ddf732e3f178a46052d6501fed52380fb412b81091a2366a1ce5577df54`
- `config.yaml`  `c869a2d8f6da85e0e471ce56862133f3d2d6f27189e8569c2670b70d5ebe14d5`
- `test_per_image.csv`  `1d3242fe289965f2c621af9fb309dcbdd7cc875801854871378ed749bb05c7cd`
- `test_metrics.md`  `ff47356dfa41f2045829a466aa2bd1ac4a6188673e70fc9a2400ea9eada39e3b`
- `meta.json`  `6926ab5f3ec9e27c9f1a830c9ebd50a247945c2462eaf481747a1d7f8788f949`
- `metrics.csv`  `807cb4a61e15a1a99a64b83fa0c6e6346ed8549a1b38c6a31b9c95638bbd63f7`

### mobilesam_with_ll_s42_20261221_031244_267629

- Directory `runs_colab/mobilesam_with_ll_s42`
- NVIDIA L4, seed 42, best 43 of 50
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `e6ff1d33ac31ce451885f1f5e017a0fe7539cec76a6a327d2b22403bb8d85d8a`
- `config.yaml`  `dddcbd303f67de1a082dd83b057c057523254603eccb58c81089b311ae6083f6`
- `test_per_image.csv`  `1c4061f45d6dc91cbaacb1bf6473234d96c6d284f7d1107719ff3a0b8a35ed71`
- `test_metrics.md`  `ddad7ff0ebdfaf7f38f03bde12ec9080f870a4b22956758680ad5ccbbe6408e0`
- `meta.json`  `08dd6a286ffea314e9ce594ce9b3faafbb2640c5945ab02cc7f5f5a2852dca7c`
- `metrics.csv`  `998c0ac9f18eb83e628284bfd7e7fd3e893ca8f21cbb046ae8fa764952b8cb8e`

### p3_sfg_s123_20261220_130146_996474

- Directory `runs_colab/p3_sfg_s123`
- NVIDIA L4, seed 123, best 13 of 23
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `bf144465ae76f3266f03edda49413f30f905719b`
- Source SHA-256 `9d2342d449b712490d09806455df05646f560934d58644e172306704561caea1`
- `best_model.pth`  `b467cf3982788bd47c8c47117d5e98f1209237521566eca1d2a3d89f565679ad`
- `config.yaml`  `e7490c0955f295199ed6b5f5ed2fc453f83fce9d6e17d9dd7d51910acd16e6ec`
- `test_per_image.csv`  `a4b8d963c9aa2d38a5dd513356fde28ccb0ed6f80b784f5688b6a0f821139dc8`
- `test_metrics.md`  `a093d5a7a1810e95b0adb425c86999100c1591f76bd62aa07daa335d03b7db13`
- `meta.json`  `a80d1f85d6b6d08473b2809f7a6dbb8d676d6c7728989d6862c2c16e7b160ba0`
- `metrics.csv`  `dbd51a364c8971c78e83117f98d206b14e826016a6cc6e2c9d8470bea2065515`

### p3_sfg_s2026_20261220_140145_258299

- Directory `runs_colab/p3_sfg_s2026`
- NVIDIA L4, seed 2026, best 26 of 36
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `bf144465ae76f3266f03edda49413f30f905719b`
- Source SHA-256 `9d2342d449b712490d09806455df05646f560934d58644e172306704561caea1`
- `best_model.pth`  `ca72e0fc90d81d0d58cfa60765d7546d9284f7dd9d326ef5c8499bc7c26599d6`
- `config.yaml`  `6cd52b5d736647e13badc9374009d4c6a1aa9713d90c6b44703128d7956e2910`
- `test_per_image.csv`  `9fed597d419ce01322a0f55b5bef23fa2549d8a05f74600b6d21979ec2a36ed1`
- `test_metrics.md`  `7a8451d23e26732cdad955585ce0948f0cc0c83aa07ade4c19e374356181fd39`
- `meta.json`  `f44bf216fbaeeb2e800cfde1e92d6849055d09b03bda0c31251e9c1af7b53c74`
- `metrics.csv`  `f378d47a8ca6c00134cb2c885a4228e6e62d3d2baf36ad275d38fbeebd0c1082`

### p3_with_ll_s123_20261220_145441_978458

- Directory `runs_colab/p3_with_ll_s123`
- NVIDIA L4, seed 123, best 41 of 50
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `bf144465ae76f3266f03edda49413f30f905719b`
- Source SHA-256 `9d2342d449b712490d09806455df05646f560934d58644e172306704561caea1`
- `best_model.pth`  `5ccf246c0cd92260007e0441d7f6d1a6a8912a7b7ca471e17796413b07817ffc`
- `config.yaml`  `bd05c505f494b87f7895cdc19346475fbe537d7e1bf88a45d8b63ca1f77dfff8`
- `test_per_image.csv`  `26a2db07fe57ce5c90fdeb0ed008b850939e4367ba6b67fcbea4e201fc7eb475`
- `test_metrics.md`  `4a5b37b4dc9ca11cae2d91b4e0b16180b6763bc9aebfb7a2917c25fe8bb14d28`
- `meta.json`  `9e08353f5a77d8bcfb90b62b6c28cf999b5f19f9a2aa9000b031ea149809aae3`
- `metrics.csv`  `3656f4ade4b68a4f5add7fb243fd6323826a2420bdb0720a13014ab5d24b0900`

### p3_with_ll_s2026_20261220_160736_622918

- Directory `runs_colab/p3_with_ll_s2026`
- NVIDIA L4, seed 2026, best 11 of 21
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `bf144465ae76f3266f03edda49413f30f905719b`
- Source SHA-256 `9d2342d449b712490d09806455df05646f560934d58644e172306704561caea1`
- `best_model.pth`  `134c3e82e0bac90271b496f69ecff9bec56e2548d6b2f810905b49aa803aa974`
- `config.yaml`  `836ae341eba7727f2db7d8fcd7e3f7a85f8e225ec4fc3dde67802d57d8494e5b`
- `test_per_image.csv`  `fb69bbb537ad80accd897825baa872b21d8695bb31f05b207eaa0fba1f4389bf`
- `test_metrics.md`  `faf9555f8e3b022e10418e0e28988c4c0aaef031d37955df0808ae1964e63125`
- `meta.json`  `9190171528b1bb609cfd3cca1e3c433ac7f33b31099f55f00c7f9113591e1837`
- `metrics.csv`  `88247097659d0c06b1cec894c91f2273ba46187e3445fdeb17e92070d1072f95`

### polyp_pvt_b2_s42_20261221_041036_706531

- Directory `runs_colab/polyp_pvt_b2_s42`
- NVIDIA L4, seed 42, best 29 of 39
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `7b109b43fe3620246cea5ccaca499df338e1dfe4d09aaed26f7f2d788dc90970`
- `config.yaml`  `95a432d697dc14a18fb206f7643bee433a7ccbed54ac48cdb7bd35a96212dc3c`
- `test_per_image.csv`  `0e324b05bac3388ed42a6c19cedfe46d62e66c9d1552c86f2a2cf48e5259fc7d`
- `test_metrics.md`  `c09d1cf40698ced631b14c2e3e6c06aba863aadc036f5312c79ae9f580a96991`
- `meta.json`  `f1c827becf950abd75273a96e984ac7bda0f825052cdc6a94044a125ed1b7dd5`
- `metrics.csv`  `46bcf9b15ccaffdfd503457e09de1cd0bdca4e14b6ab5275c4e85eec1937396e`

### pranet_r50_s42_20261221_040125_753367

- Directory `runs_colab/pranet_r50_s42`
- NVIDIA L4, seed 42, best 16 of 26
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `f19584a41c15b09f813c054efaa7c96f80acd811d806e0b63d04188cfc1a8bc8`
- `config.yaml`  `5deba5a876a5817fec48551f74b974bd7e1e8588407150f4e1bd9580ca31c5f1`
- `test_per_image.csv`  `346bdcb7e998e811949ce29d383a14938f9cd6227e48634a06ae3e6e16df5299`
- `test_metrics.md`  `72f9b41f46ed7bf5241e8e04cbff2cb060b5320a862d008a1ba904e43df357fe`
- `meta.json`  `a3e39618375dbafcceae4b5d1d0f9fae1f6a20971587d9e0ee5223610140f9d1`
- `metrics.csv`  `ec07681df9ee3f77a3d227f095b9beb9f7979b3ab31118a604f4e4a307c13049`

### unet_r34_s42_20261221_042437_289768

- Directory `runs_colab/unet_r34_s42`
- NVIDIA L4, seed 42, best 48 of 50
- Python 3.13.18, PyTorch 2.14.1+cu130, CUDA 13.0
- Training base `70ae7588fb849ff7b3514c74d58c0cd91efc0702`
- Source SHA-256 `a027c42fd3f3b86631af079c21ad22f394e0998adad53a55223e0581e411b132`
- `best_model.pth`  `6e617477232d7a411843bc6e83200c4d40c6192074150c5f2134ee490bcf99ae`
- `config.yaml`  `25f37a251c7fc3635790df05270322131aae0d25ad4c35c91055c6f2f5edae4a`
- `test_per_image.csv`  `b0939347f70dbe23114ef7cbfaf6ece2ce0bb335c4e22778bb4ec3c5d432de05`
- `test_metrics.md`  `6fe1970a1e756c611d802058972811a74ae4b2f3359d785ec6a060c12685756d`
- `meta.json`  `534404a8156b1ae51f808ab128a131d0919d94d56f7dedfcbb2af3e8790cfa35`
- `metrics.csv`  `3b97e35b30b825bb5af572e057ae83ca20feac5ac99c5246ae62b3ba13e98a3c`

### p3_ll_no_gate_20261225_132116_163981

- Directory `runs/p3_ll_no_gate_20261225_132116_163981`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 16 of 26
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `ed8ec616c70a3044d910cce80236c8fdb6cf7c30`
- Source SHA-256 `29402674f15ecb1c32143008a7570ecd417cdc41169abb9e2e8f4942be71ce37`
- `best_model.pth`  `9af1638f859eb154b131d051bbdfaf08ce500fdb7d997dd2afca7ec2f18190c6`
- `config.yaml`  `f20eb893d0c1e85814de3a9883d056fdd7797eeed89ad3b8b653aed9689fdc2d`
- `test_per_image.csv`  `8711cc2ecaf5567b1cf63cda86d8277961543ed56ba3bfd353ab501a11ac0526`
- `test_metrics.md`  `81b8aef1b888b20fe22400cb4b22e0ae0c0e83757fb44a7c750ece7962361bed`
- `meta.json`  `8660609a8437687d627c36e9dec42dec4a75a366a1ecc0d2206394eee02f3c2a`
- `metrics.csv`  `12cce040640720afbe1c8c26f3dcd5ca749ac16189787580f9624700f71901bf`
- `val_failure_features.csv`  `8da722a65dacd42e9fe6b4d4dce72b98d1ae5af12ae5ce04400f6465903ca1b5`
- `val_failure_analysis.md`  `55c56e46266d2f24213da0ae5fc80d9c1dfe3565edb76e475e77e8659deb30ea`
- `selection.sha256`  `96911a8fe127caca73e022d87132fca12900ecb4984fd1a16cd42ccf83778be8`
- `audit.json`  `289e234269bf412a78e6dbb33d3b3229a4ed7a368d4bbc248c1f052fd0622eba`

### p3_ll_spatial_20261225_140656_315909

- Directory `runs/p3_ll_spatial_20261225_140656_315909`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 15 of 25
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `ed8ec616c70a3044d910cce80236c8fdb6cf7c30`
- Source SHA-256 `29402674f15ecb1c32143008a7570ecd417cdc41169abb9e2e8f4942be71ce37`
- `best_model.pth`  `4397bf297957d3a111da3d01b6f4055d4f1c2a74e7cb1969558d984980564d37`
- `config.yaml`  `625c8d2ececb8ad7b8d26c30b7bcf0b6dd5e4167bbce32e810978cc6d7a719ea`
- `test_per_image.csv`  `9ddd2f4ba5097ae93c8f036fda40928e29f33e4c2f74e3c1dfeb51568f443b25`
- `test_metrics.md`  `ebaacd56d22ca975288522381958996405df16c1b6a8936f25e11fa5733e72b0`
- `meta.json`  `f2aabbea620b67d54cee62c0828162b11b3caa2d6bde3effe82b20aac740fc64`
- `metrics.csv`  `237d8d34c499056b5d012e485dfdd2e0c59f9ad886b4f527ffb3299c8910c288`
- `val_failure_features.csv`  `f9f72ffe65c530c0baa583db8f2b2cc8a30744adf6c1a5b986224aa6d74cba85`
- `val_failure_analysis.md`  `689c4578e5031bb1c4a457ca8506a3899291fdb633217864828884d4ddee4491`
- `selection.sha256`  `978d297d7bab659a6f6ff0e1a540c2ae1e9e4660d216a433ebfd1bf384115491`
- `audit.json`  `42f9a4a2298ddd39c085732f4cb331bd952d853957538876c1ccb2c4466adc82`

### p3_ll_channel_20261225_144850_302653

- Directory `runs/p3_ll_channel_20261225_144850_302653`
- NVIDIA GeForce RTX 4060 Laptop GPU, seed 42, best 47 of 50
- Python 3.12.13, PyTorch 2.13.0+cu126, CUDA 12.6
- Training base `ed8ec616c70a3044d910cce80236c8fdb6cf7c30`
- Source SHA-256 `29402674f15ecb1c32143008a7570ecd417cdc41169abb9e2e8f4942be71ce37`
- `best_model.pth`  `456d70fd62c99a5386b51d220347e243b3718f82d7517a134f61a9cc5d0fb98d`
- `config.yaml`  `c6be6b045d29599845062d328f67097504f3e173f81db95ed1235dcafe5fb922`
- `test_per_image.csv`  `f8f94450def18ca393793a598dda1b59a445b43afd0d54b0ee22078a8d5577da`
- `test_metrics.md`  `084156e94f82b85ef39bfd446183d29bb812fe46b82f0f558c302c8a5b964d64`
- `meta.json`  `b9337d3b462e8c8ad9d103ea802fc6e0cb70fd180127f4348dda425a1385a862`
- `metrics.csv`  `4aef0a2159bd99cd359639a08fc89c554a98072e1138fd656ce1142db612998f`
- `val_failure_features.csv`  `0b1d8a9a99d6dec21b69902ec0bec422b1869a20d26e8ad291765dc8a27abe26`
- `val_failure_analysis.md`  `41ad150407c653a033b004bb8d439b202cbc7d5936c9900fbdfa360c1c25bc63`
- `selection.sha256`  `cf44b3871213bc4c39e80bf9e13d0df04969e27b24444f0a637dede884047e2f`
- `audit.json`  `7d999fa9b825f21ac02cd1676ffdba57798b7dbb7dfcef85fc62fa03fbda61fd`
