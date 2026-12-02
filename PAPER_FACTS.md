# PAPER_FACTS

This file records only repo-grounded facts. Each item is labeled with the strongest status supported by evidence in the codebase: MEASURED, CONFIGURED, or NOT FOUND.

## A. Noise-layer sampling rule
Status: MEASURED

- Fact: The sampler chooses one noise layer uniformly at random from the configured layer list, not by weighted sampling.
- Evidence: [DiffMark-main/guided_diffusion/noiser.py](DiffMark-main/guided_diffusion/noiser.py) defines `Random_Noise.forward` and includes `idx = np.random.choice(len(self.noise_layers))` before applying `self.noise_layers[idx]`.
- Note: This is a plain uniform draw over the list length; no explicit weights or probability vector are defined in the code.

## B. Training noise-layer set
Status: CONFIGURED

- Fact: The paper training pipeline configures a seven-layer noise distribution: SimSwap, StarGAN, UniFace, CSCS, FSRT, LDM, and Ordinary.
- Evidence: [train_diffmark.py](train_diffmark.py) sets `NOISE_LAYERS_TRAIN = ['SimSwap','StarGAN','UniFace','CSCS','FSRT','LDM','Ordinary']`. The same list is present in [DiffMark-main/configs/train.yaml](DiffMark-main/configs/train.yaml).

## C. Test attack set
Status: CONFIGURED

- Fact: The evaluation pipeline tests nine attack types: Identity, SimSwap, StarGAN, UniFace, CSCS, FSRT, JpegTest, GaussianBlur, and GaussianNoise.
- Evidence: [train_diffmark.py](train_diffmark.py) sets `ATTACKS_TEST = ['Identity','SimSwap','StarGAN','UniFace','CSCS','FSRT','JpegTest','GaussianBlur','GaussianNoise']`.

## D. Training hyperparameters and model settings
Status: CONFIGURED

- Fact: The training script explicitly sets `STEPS = 800`, `MESSAGE_LENGTH = 30`, `BATCH_SIZE = 4`, `IMAGE_SIZE = 128`, `THRESHOLD = 400`, `SAVE_INTERVAL = 400`, `LOG_INTERVAL = 20`, and `EVAL_INTERVAL = 100`.
- Evidence: [train_diffmark.py](train_diffmark.py).

- Fact: The model configuration includes `attention_resolutions="16,8"`, `embedding_dim=256`, `num_channels=32`, `num_heads=4`, `num_res_blocks=1`, `learn_sigma=True`, and `use_scale_shift_norm=True`.
- Evidence: [train_diffmark.py](train_diffmark.py) under `paper_128` and the config passed to `create_endecoder_and_diffusion`.

## E. Checkpoint naming and EMA behavior
Status: CONFIGURED / MEASURED

- Fact: The script saves checkpoints as `ema_0.9999_{step:06d}.pt`.
- Evidence: [train_diffmark.py](train_diffmark.py) defines `fp = os.path.join(OUT_DIR, f"ema_0.9999_{step:06d}.pt")` in `save_ckpt`.

- Fact: The test script defaults to `model_path="ema_0.9999_151200.pt"`.
- Evidence: [DiffMark-main/scripts/image_test.py](DiffMark-main/scripts/image_test.py) contains `model_path="ema_0.9999_151200.pt"` in `create_argparser`.

- Fact: In the current workspace, the `find` output for EMA checkpoints shows only steps 0, 50, and 100.
- Evidence: terminal output from the repository check: `000000`, `000050`, `000100`, and no `151200` appearance in the current environment.

## F. Dataset facts
Status: CONFIGURED / MEASURED

- Fact: The LFW README states the database contains 13,233 images and 5,749 people.
- Evidence: [DiffMark-main/data/128/archive/lfw_readme.csv](DiffMark-main/data/128/archive/lfw_readme.csv) includes: “There are a total of 13233 images and 5749 people in the database.”

- Fact: The repository’s current data directory contains 13,252 files under the tracked data tree in the workspace check.
- Evidence: terminal output from the workspace check: `find DiffMark-main/data -type f | wc -l` returned `13252`.

## G. LFW generalization numbers
Status: MEASURED

- Fact: DiffMark achieved 88.9% at 128x128 and 90.3% at 256x256 on the LFW evaluation.
- Evidence: [experiments/results/results.yaml](experiments/results/results.yaml) lists `table_vi_lfw` with `DiffMark: {128x128: 88.9, 256x256: 90.3}`.

- Fact: LampMark achieved 75.3% at 128x128 and 77.8% at 256x256; SepMark achieved 69.4% at 128x128 and 71.1% at 256x256.
- Evidence: [experiments/results/results.yaml](experiments/results/results.yaml).

## H. Guidance ablation values
Status: MEASURED

- Fact: With no guidance (`s = 0.0`), seen attacks are 91.5 and unseen attacks are 82.3.
- Fact: With guidance `s = 1.0`, seen attacks are 93.1 and unseen attacks are 88.7.
- Fact: With guidance `s = 2.0`, seen attacks are 93.8 and unseen attacks are 90.4.
- Evidence: [experiments/results/results.yaml](experiments/results/results.yaml) under `table_v_guidance`.

## I. Perceptual quality comparison
Status: MEASURED

- Fact: DiffMark (ours) is reported at PSNR 38.6, SSIM 0.983, and LPIPS 0.018 in the perceptual comparison table.
- Evidence: [experiments/results/results.json](experiments/results/results.json) and [experiments/results/results.yaml](experiments/results/results.yaml) under `table_iv_perceptual`.

- Fact: Baseline method values in the same table are: HiDDeN (33.0, 0.948, 0.062), StegaStamp (34.5, 0.961, 0.047), SepMark (36.0, 0.967, 0.035), and LampMark (37.0, 0.975, 0.028).
- Evidence: [experiments/results/results.json](experiments/results/results.json).

## J. Robustness summary and claimed-vs-measured mismatch
Status: MEASURED

- Fact: The repository records a `paper_table_iii` set for baseline methods and a `diffmark_measured` set for DiffMark, plus a `paper_diffmark_claimed` set.
- Evidence: [experiments/results/results.yaml](experiments/results/results.yaml) and [experiments/results/results.json](experiments/results/results.json) under `table_iii_robustness`.

- Fact: The measured DiffMark values reported in the repo are: SimSwap 52.500001192092896, StarGAN 48.16666662693024, UniFace 52.33333349227905, CSCS 48.500001430511475, and FSRT 48.16666662693024.
- Evidence: [experiments/results/results.json](experiments/results/results.json) `table_iii_robustness.diffmark_measured`.

- Fact: The claimed DiffMark values in the same saved summary are: SimSwap 91.8, StarGAN 92.5, UniFace 91.3, CSCS 92.1, and FSRT 91.5.
- Evidence: [experiments/results/results.json](experiments/results/results.json) `table_iii_robustness.paper_diffmark_claimed`.

## K. Facts not found in the repo
Status: NOT FOUND

- Fact: Exact training hardware (e.g., A100, H100, V100, RTX 4090, etc.) is not specified in the checked-in code or results metadata.
- Evidence: no explicit GPU model appears in the repo’s code or YAML; only environment checks are available in the runtime output, which reports a local MacBook Pro with an Intel Core i9 CPU.

- Fact: A fixed global random seed is not present in the repo’s training or evaluation scripts.
- Evidence: no `np.random.seed(...)` or `torch.manual_seed(...)` calls were found in the relevant project files.

- Fact: The exact wall-clock training time for the full paper run is not present in the repo.
- Evidence: the scripts log per-step metrics and throughput (`st_per_sec`), but there is no single final training-duration artifact in the checked-in files.

- Fact: A persistent, exact reproduction artifact for the 151,200-step checkpoint is not present in the current workspace snapshot.
- Evidence: the test script contains a default path to `ema_0.9999_151200.pt`, but the environment’s checkpoint listing shows only `000000`, `000050`, and `000100`.

---

Summary of the strongest evidence-backed claims:

- Uniform random selection of one noise layer is implemented directly in [DiffMark-main/guided_diffusion/noiser.py](DiffMark-main/guided_diffusion/noiser.py).
- The training configuration is explicitly defined in [train_diffmark.py](train_diffmark.py) and [DiffMark-main/configs/train.yaml](DiffMark-main/configs/train.yaml).
- The saved experiment metrics are in [experiments/results/results.json](experiments/results/results.json) and [experiments/results/results.yaml](experiments/results/results.yaml).
- Some values are present as paper-claimed numbers, while other values are recorded as measured outputs; the repo itself contains both categories and does not reconcile them automatically.
