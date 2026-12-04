# Reproduction checks

Run the checks from the repository root after installing the reference environment described in README.md.

| Command | Check |
| --- | --- |
| `reproduce.py verify` | File hashes and computational source fingerprints |
| `verify_saved_results.py` | Metrics recomputed from saved results |
| `reproduce.py numerical` | Direct and high-precision pooling references, flat edges, ties and short-edge conditioning |
| `reproduce.py adapter` | MultiRocket source changes, fitted parameters, features and ridge predictions |
| `reproduce.py core --case fish_32 --seed 23 --budget 9996` | Threshold fitting, scaling, classifier selection and prediction reproduction |
| `reproduce.py statistics` | Bootstrap, sign-flip and Holm calculations from saved predictions |
| `redraw_all_figures.py --check` | Archived figure pixel comparisons |
| `plot_manuscript.py` | Five high-resolution manuscript figures |

Commands after `reproduce.py` use the Python invocation shown in README.md. Full model refits are performed by the experiment entry points; the saved-result checker reads stored predictions.

The numerical records contain 791 response cases with 181,591 queries and a separate 420-case short-edge test with 190,890 queries. The stated absolute tolerance is `2e-7`. Native-shape records include Zernike feature and prediction comparisons, 700 nearest-neighbor predictions from the stored Shape Context distance matrix, and 24 independently recomputed pair distances.

The original core reference environment used Python 3.12.14 on 64-bit Windows. Verification used Python 3.12.16 with the same pinned package versions. Native-shape verification used Python 3.14.3. Package versions, comparison scope and numerical errors are recorded in `verification/Prepublication_Verification_20261202.json` and the other files under `verification/`.

See [DATA_SOURCES.md](DATA_SOURCES.md) for the local-archive import route and input-array checks.
