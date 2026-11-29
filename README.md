## PhysiCalWorld: In-Context Physics Calibration for World Models

<p align="center">
  <a href="https://devinluo27.github.io/">Yunhao Luo</a><sup>*</sup>,
  <a href="https://wthe2004.github.io/">Wentao He</a><sup>*</sup>,
  <a href="https://yinpeidai.github.io/">Yinpei Dai</a>,
  <a href="https://hyelinnam.github.io/">Hyelin Nam</a>,
  <a href="https://scholar.google.com/citations?user=lT9MVHsAAAAJ">Hongze Fu</a>,
  <br>
  <a href="https://web.eecs.umich.edu/~chaijy/">Joyce Chai</a>,
  <a href="https://www.mmintlab.com/people/nima-fazeli/">Nima Fazeli</a><sup>†</sup>,
  <a href="https://jjparkcv.github.io/">Jeong Joon Park</a><sup>†</sup>
  <br>
  University of Michigan
  <br>
  <sup>*</sup>Equal contribution, <sup>†</sup>Equal advising
</p>

<p align="center">
   <b>[ <a href="https://arxiv.org/abs/2610.30125">Paper</a> | <a href="https://huggingface.co/physical-world">Checkpoints &amp; Data</a> | <a href="https://physical-world.github.io/">Website</a> ]</b>
</p>

<br>

<div align="center">
  <img src="assets/method.png" width="100%">
</div>

<div align="justify">

PhysiCalWorld calibrates action-conditioned world models to the actual dynamics of a test scene via prompting with in-context interaction. In (a), current visual observation alone cannot identify the physical dynamics of the test scene $`\mathcal{T}`$, forcing the world model to guess among multiple potential future states. In (b), starting from the top left, exploratory actions $`a_{1:T_c}^c`$ are first executed in the test scene $`\mathcal{T}`$, yielding observations $`o_{1:T_c}^c`$. The context encoder $`g_\phi`$ then extracts physics information from this obs-action sequence and compresses it into a physics descriptor token $`\mathbf{z}_{\text{phy}}`$. Conditioned on $`\mathbf{z}_{\text{phy}}`$, the world model is able to generate future prediction $`\hat{o}_{t+1}`$ consistent with the test scene’s dynamics.

</div>

## Using the code

**Installation:**
```bash
pixi install --locked
pixi run check-imports
```

Frozen DINOv2 weights are downloaded automatically on first use. For headless GPU rendering:
```bash
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
```

**Checkpoints:**
Download pretrained checkpoints from [Hugging Face](https://huggingface.co/physical-world):
```bash
pixi run hf download physical-world/physical-world-checkpoints-release --local-dir checkpoints
```

## Data

Download pre-collected datasets from [Hugging Face](https://huggingface.co/physical-world) and extract:
```bash
pixi run hf download physical-world/physical-world-dataset-release --repo-type dataset --local-dir data
bash data/untar_from_hf.sh
```

To collect datasets from scratch:
```bash
pixi run python -m tools.collect.pusht
```
Replace `pusht` with `reacher`, `beerpong`, or `fetch_slide` (add `--config-name <environment>/smoke` for a fast test run).

## Training

Training configurations are managed via Hydra under `configs/`. Checkpoints and resolved configurations are saved under `logs/train/`.

For visualization, you can train the image decoder of a DINO-WM model from scratch with `training.decoder_checkpoint=null` or copy an existing one, by default the released Vanilla decoder (`training.decoder_checkpoint=checkpoints/<environment>/vanilla/model.pth`).
Note that TSWM and LeWM can not share decoder with other models.

### DINO-WM Family

#### PhysiCalWorld: In-Context Physics World Models (Ours)

PhysiCalWorld models are trained end-to-end using only the latent prediction loss, without ground-truth physics labels:

```bash
# Push-T (default)
pixi run python train.py pusht/physical_world
```

To train on other environments, change the config to `reacher/physical_world`, `fetch_slide/physical_world`, or `beerpong/physical_world`.

#### Estimated Physics (Two-Stage Baseline)

Unlike PhysiCalWorld, which infers physics implicitly via in-context prompt tokens, **Estimated Physics** decouples system identification into an explicit two-stage pipeline:
1. **Stage 1 (Privileged Physics World Model)**: An action-conditioned world model trained with ground-truth physical parameters (e.g., mass, friction, damping).
2. **Stage 2 (Physical Parameter Estimator)**: A standalone regression model supervised by ground-truth physics labels that predicts physical parameters from context clips.
3. **Inference Pipeline**: During test-time evaluation, the trained Estimator infers physical parameters on the fly, feeding them directly into the Privileged Physics world model (`<environment>/estimated_physics`).

```bash
# Step 1: Train privileged physics world model (Push-T)
pixi run python train.py pusht/privileged_physics

# Step 2: Train physical parameter estimator (Push-T)
pixi run python train.py pusht/estimator
```

To train on other environments:
- **Step 1 (World Model)**: replace `pusht/privileged_physics` with `reacher/privileged_physics`, `fetch_slide/privileged_physics`, or `beerpong/privileged_physics`.
- **Step 2 (Estimator)**: replace `pusht/estimator` with `reacher/estimator`, `fetch_slide/estimator`, or `beerpong/estimator`.

#### Other Baselines

```bash
# Trajectory-Straightened World Model (TSWM)
pixi run python train.py pusht/tswm

# DINO-WM (no physics conditioning)
pixi run python train.py pusht/vanilla

# Long History Baseline (concatenates extended observation frames)
pixi run python train.py pusht/long_history

# Prefix Context Baseline (prepends context frames into sequence input)
pixi run python train.py pusht/prefix_context
```

To train baselines on other environments, replace `pusht` with the target environment name (e.g., `reacher/tswm`, `reacher/vanilla`).

### LeWM Family

```bash
# LeWM baseline (Push-T)
pixi run python train.py pusht/lewm

# LeWM + In-Context conditioning (Push-T)
pixi run python train.py pusht/lewm_physical_world

# Auxiliary: Train the LeWM Image Decoder (with frozen JEPA weights)
pixi run python train.py pusht/lewm_decoder
```

To train on other environments, change `pusht/lewm` to `reacher/lewm`, `fetch_slide/lewm`, or `beerpong/tc_lewm`.

*Note: The decoder configuration loads the released LeWM model and architecture config from `checkpoints/<environment>/lewm/`. To use your own trained model, override `training.frozen_model.model` and `training.frozen_model.config`.*

## Prediction and Planning

`workflow=nonplanning` evaluates next-frame prediction and open-loop rollout (PSNR, SSIM, LPIPS, IoU); `workflow=planning` reports the success rate over 75 planning tasks, each defined by a start image and a goal image.

```bash
pixi run python test.py pusht/physical_world workflow=nonplanning
pixi run python test.py pusht/physical_world workflow=planning
```

**Options:**
- `<environment>`: `pusht`, `reacher`, `fetch_slide`, `beerpong`
- `<method>`: `physical_world` (Ours), `vanilla`, `privileged_physics`, `estimated_physics`, `prefix_context`, `long_history`, `tswm` (TS-WM), `lewm`, `lewm_physical_world` (`tc_lewm` and `tc_lewm_physical_world` on BeerPong)
- `inspection=true`: Fast 1-episode smoke test with reduced search budget
- `sampling.num_targets=<n>`: Number of evaluation episodes (default: 75, seed: 42)
- `target_manifest=<path>` / `context_manifest=<path>`: Replay exact episode selections from a JSON manifest (the paper's are in [`reproduce/`](reproduce))

Results, metrics (`*.json`), and rollout videos are saved under `logs/test/<environment>/<method>/<timestamp>/`.

### Reproducing Paper Results
Evaluation samples its targets and context clips from a seed by default. To evaluate on the paper's targets and contexts, pass the manifests in [`reproduce/`](reproduce); see [`reproduce/README.md`](reproduce/README.md).

### Your Own Checkpoints
Evaluation reads checkpoints through `configs/entry/test/<environment>/<method>.yaml`. To evaluate your own model, pass `checkpoint.model=<run>/model_<epoch>.pth checkpoint.config=<run>/model_config.yaml`, where `<run>` is its directory under `logs/train/`.

## Analysis

Scripts and notebooks to reproduce paper figures. The plotting notebooks for physics extrapolation, descriptor similarity and planning success thresholds read the paper's summary data in [`tools/analysis/paper_data/`](tools/analysis/paper_data) by default; to plot your own results, point them to the outputs of the commands below.

- **Physics Extrapolation**:
  ```bash
  pixi run python -m tools.analysis.reacher_extrapolation --config configs/analysis/reacher_extrapolation.json --output logs/extrapolation
  pixi run python -m tools.analysis.reacher_extrapolation --summarize --results logs/extrapolation --output logs/extrapolation_summary
  ```
  Plot via [`tools/analysis/reacher_extrapolation.ipynb`](tools/analysis/reacher_extrapolation.ipynb).

- **Descriptor Similarity**:
  ```bash
  pixi run python -m tools.analysis.context_similarity --output logs/similarity
  ```
  Uses the collection in `data/analysis/pusht_context`; to collect a new one, run `pixi run python -m tools.collect.pusht_context` and pass `--collection logs/collection/pusht_context`. Plot via [`tools/analysis/context_similarity.ipynb`](tools/analysis/context_similarity.ipynb).

- **Planning Success Thresholds**: You need to collect the `planning/0_result_planning.json` of each planning run into one directory, with one folder per environment and method (method names as in `configs/analysis/success_thresholds.json`; all nine methods for Reacher and FetchSlide):
  ```
  <results>/reacher/context/0_result_planning.json
  <results>/fetch_slide/vanilla/0_result_planning.json
  ...
  ```
  The script then computes each method's planning success rate across error tolerances (0–30° for Reacher, 0–10 cm for FetchSlide) and writes the curves to `curves.json`:
  ```bash
  pixi run python -m tools.analysis.success_thresholds --results <results> --output logs/thresholds
  ```
  Plot via [`tools/analysis/success_thresholds.ipynb`](tools/analysis/success_thresholds.ipynb).

- **Inference & Planning Efficiency**:
  ```bash
  pixi run python -m tools.analysis.inference_efficiency --output logs/inference
  pixi run python -m tools.analysis.inference_efficiency --planning --config configs/analysis/planning_efficiency.json --output logs/planning
  ```
  Plot via [`tools/analysis/inference_efficiency.ipynb`](tools/analysis/inference_efficiency.ipynb).

Dataset browser: open [`tools/analysis/dataset_preview.ipynb`](tools/analysis/dataset_preview.ipynb).



## Citation

```bibtex
@article{luo2026physicalworld,
  title={PhysiCalWorld: In-Context Physics Calibration for World Models},
  author={Luo, Yunhao and He, Wentao and Dai, Yinpei and Nam, Hyelin and Fu, Hongze and Chai, Joyce and Fazeli, Nima and Park, Jeong Joon},
  journal={arXiv preprint arXiv:2610.30125},
  year={2026}
}
```

