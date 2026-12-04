# Batched exact phase-averaged pooling

Companion code and recorded results for *Batched exact phase-averaged pooling for random-convolution features of sparse image contours* by **Xizheng Fu**. Manuscript prepared for submission to **Journal of Electronic Imaging**.

This repository contains the implementation, experiment scripts and saved results for the manuscript. Download provider datasets using [DATA_SOURCES.md](DATA_SOURCES.md).

The implementation evaluates phase-averaged pooling on periodic piecewise-linear responses. Multiple fitted thresholds share response endpoints through direct evaluation, cached endpoints and an event sweep.

## Installation

Use `requirements-windows-hashed.txt` for the reference Windows installation.

The original core reference environment uses 64-bit Windows and Python 3.12.14. The recorded verification environment uses Python 3.12.16 with the same pinned package versions. Native-silhouette experiments use Python 3.14.3 and `native_silhouette/Source/requirements-phase3.txt`.

For the core Windows environment, use `requirements-windows-hashed.txt` with the installation command below; it pins the versions and verifies the recorded wheel hashes. `requirements-lock.txt` lists the same complete package versions without wheel hashes and can be installed with `python -m pip install -r requirements-lock.txt`. Choose one of these two installation routes. `requirements.txt` lists the core direct dependencies; use the complete lock for the reference environment.

Run these commands from the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --require-hashes -r requirements-windows-hashed.txt
.\.venv\Scripts\python.exe -I -B reproduce.py verify
.\.venv\Scripts\python.exe -I -B verify_saved_results.py
.\.venv\Scripts\python.exe -I -B reproduce.py numerical
.\.venv\Scripts\python.exe -I -B reproduce.py adapter
.\.venv\Scripts\python.exe -I -B plot_manuscript.py
```

`verify` checks source and result-file hashes. `verify_saved_results.py` recalculates metrics from stored outputs. `numerical` compares pooling implementations with direct and high-precision references. `adapter` compares the MultiRocket compatibility adapter with its pinned upstream source.

## Data and pipeline reproduction

Dataset links and preprocessing are documented in [DATA_SOURCES.md](DATA_SOURCES.md). To import a downloaded archive and refit a pipeline:

```powershell
.\.venv\Scripts\python.exe -I -B raw_data.py fetch --dataset Fish --archive "C:\Downloads\Fish.zip"
.\.venv\Scripts\python.exe -I -B raw_data.py rebuild --dataset Fish
.\.venv\Scripts\python.exe -I -B reproduce.py core --case fish_32 --seed 23 --budget 9996
```

The core pipeline fits thresholds, scaling and ridge selection within each training fold. Reconstructed inputs are checked against recorded array shapes, dtypes and value hashes. Output files are written to `reproduced/`. Stored references are in `outputs/` and `native_silhouette/Results/`.

## Experiments

| Command after `reproduce.py` | Experiment |
| --- | --- |
| `core` | With `--case`, run one configuration using the selected seed, budget and backend. Without `--case`, run all 40 configurations; `--jobs 2` controls concurrent workers. |
| `chain --case fish_32 --method circular` | Hard PPV with the common training-only selection procedure |
| `modern --case fish_32 --recipe multi_standard` | Author-recipe MultiRocket, requested 50,000 features |
| `modern --case fish_32 --recipe self_standard` | Author-recipe SelF-Rocket |
| `modern --case fish_32 --recipe circular --split 101` | Four pooling methods on a grouped training/test resplit |
| `costs --case fish_32 --budget 9996` | Feature extraction and full inference timing |
| `statistics` | Recompute the primary paired statistics from the stored predictions |
| `synthetic` | Response-length and threshold-density timing study |
| `eth80` | Object-disjoint real multiview experiment |

Cases are `mpeg7_32`, `mpeg7_64`, `hand_32`, `hand_64`, `fish_32`, `fish_64`,
`osuleaf_32` and `osuleaf_64`. Model seeds are 23, 37 and 71; feature budgets are
756, 9,996 and 49,728. Resplit seeds are 101, 211, 307, 401 and 503.
The default `modern` seed is 23 and the default split is the original split (0).

Timing runs use two Numba threads and one BLAS thread on an otherwise idle computer. Report the hardware, software and thread settings with each measurement. Initial Numba compilation can take several minutes.

## Native-silhouette experiments

Shape Context uses two-dimensional boundary points. Zernike moments use filled masks. The primary Zernike descriptor has 25 features; the 23-feature variant is a post-hoc numerical diagnostic. The fixed MPEG-7 split contains 700 training and 700 test objects. The primary evaluation excludes duplicate source object 1279 and therefore uses 699 test objects. Predictions for all 700 objects are included.

The MPEG-7 archive and reconstructed inputs are local data caches excluded from Git. The commands below obtain the archive and build the inputs before setting the native-study paths. See [DATA_SOURCES.md](DATA_SOURCES.md#download-and-preprocess) for importing a provider archive downloaded manually.

```powershell
.\.venv\Scripts\python.exe -I -B raw_data.py fetch --dataset mpeg7_shape_b
.\.venv\Scripts\python.exe -I -B raw_data.py rebuild --dataset mpeg7
py -3.14 -m venv .shape-venv
.\.shape-venv\Scripts\python.exe -m pip install -r native_silhouette/Source/requirements-phase3.txt
$env:JEI_CORE_RELEASE = (Get-Location).Path
$env:JEI_MPEG7_ARCHIVE = (Resolve-Path 'work/eippv_extension/project/rocket_pilot_data/mpeg7_shape_b.zip').Path
$env:JEI_MPEG7_INPUTS = (Resolve-Path 'work/eippv_extension/project/contour_submission/experiments').Path
$env:JEI_SHAPE_OUTPUT = Join-Path (Get-Location).Path 'reproduced/native/Baseline_Experiments'
.\.shape-venv\Scripts\python.exe -B native_silhouette/Source/run_baselines.py prepare
.\.shape-venv\Scripts\python.exe -B native_silhouette/Source/run_baselines.py zernike
.\.shape-venv\Scripts\python.exe -B native_silhouette/Source/zernike_guard_sensitivity.py
# Optional complete SC rerun: 490000 directed pair matches, 12 CPU workers.
.\.shape-venv\Scripts\python.exe -B native_silhouette/Source/run_baselines.py shape
```

`JEI_SHAPE_OUTPUT` selects a new output directory, for example `reproduced/native/Baseline_Experiments`. `Results/` contains the frozen reference outputs. Shape Context resume files must correspond to the same prepared inputs. The full calculation contains 490,000 directed test-to-train comparisons and uses 12 CPU workers.

## Figures

`plot_manuscript.py` generates the five manuscript figures from stored CSV results. Their PNG/EPS sources are in `paper_figures/final/`. `plot_results.py` and `redraw_all_figures.py` generate the archived figure layouts. See [FIGURE_PROVENANCE.md](FIGURE_PROVENANCE.md) for the figure-to-data mapping.

## Repository layout

| Location | Contents |
| --- | --- |
| `work/batched_pooling.py` | Shared endpoint queries, compensated sweep, hybrid dispatch |
| `work/batched_study.py` | Fold-local selection and matched extraction benchmark |
| `work/modern_extension.py` | Controlled and author-recipe baselines; grouped resplits |
| `work/eippv_extension/project/` | Periodic responses, interpolation and source preprocessing |
| `work/modern_baselines/` | Pinned third-party source and ridge compatibility adapter |
| `outputs/evidence_chain_strict/` | Main paired comparisons and feature-budget checks |
| `outputs/modern_baselines_stability/` | Modern baselines, resplits and high-K diagnostics |
| `outputs/shared_threshold_study/` | Numerical checks, classification replays and timing measurements |
| `outputs/eth80_multiview/` | ETH-80 predictions, splits and aggregate results |

`native_silhouette/` contains the native-shape protocol, implementation and results. [MANUSCRIPT_EVIDENCE_MAP.md](MANUSCRIPT_EVIDENCE_MAP.md) maps the manuscript tables, figures and algorithm to their source files. [VERIFICATION.md](VERIFICATION.md) describes the reproduction checks.

## Citation

Use [CITATION.cff](CITATION.cff) for the software citation and identify the release tag or commit used. Cite the manuscript separately using its bibliographic record when available.

## AI assistance

ChatGPT and Codex assisted with implementation, debugging, experimental scripts, numerical checks and documentation. The author reviewed the implementation and results and is responsible for the research.

## License

The combined code is distributed under GNU GPL version 3. See [LICENSE](LICENSE), [THIRD_PARTY.md](THIRD_PARTY.md) and `LICENSES/` for terms and attribution. Dataset rights remain with their providers.
