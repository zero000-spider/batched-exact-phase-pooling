# Third-party source and licensing

The following upstream source is included with its original authorship comments
and GNU GPL version 3 license text. Exact file checksums are recorded in
`third_party_sources.json`. Full licenses remain in each source directory; a
convenience copy is in `LICENSES/GPL-3.0.txt`.

| Component | Authors | Upstream and pinned revision | Included location |
| --- | --- | --- | --- |
| MiniRocket | Angus Dempster, Daniel F. Schmidt, Geoffrey I. Webb | [angus924/minirocket](https://github.com/angus924/minirocket), `0b1c245d9c9dbc50886f28bc7b32d5d45b5663d6` | `work/eippv_extension/project/minirocket_reference/` |
| MultiRocket | Chang Wei Tan, Angus Dempster, Christoph Bergmeir, Geoffrey I. Webb | [ChangWeiTan/MultiRocket](https://github.com/ChangWeiTan/MultiRocket), `3ccaa4f8ed11769b904af885e17018c39c89a2ac` | `work/modern_baselines/MultiRocket/` |
| SelF-Rocket | Mouhamadou Mansour Lo, Gildas Morvan, Mathieu Rossi, Fabrice Morganti, David Mercier | [ANR-MYEL/SelF-Rocket](https://github.com/ANR-MYEL/SelF-Rocket), `0c7d18c791181a9b8817d420711b148eaf395cf7` | `work/modern_baselines/SelF-Rocket/` |

## Compatibility adapter

`work/modern_baselines/multirocket_ridge_compat.py` adapts the pinned MultiRocket source for the ridge-classifier environment. It removes the unused logistic-regression import and the obsolete `normalize=False` argument. The feature-generating functions are unchanged, and an explicit `StandardScaler` precedes the ridge classifier. The original source and the adapter's dated change notice are included.

`reproduce.py adapter` compares fitted parameters, features and ridge predictions with the pinned implementation. The report is `verification/adapter_equivalence.json`.

The combined code is distributed under GPLv3. Copyright, attribution and upstream license texts are retained in their source directories. Dataset rights remain with their providers. Separately installed Python dependencies retain their respective licenses.

## Upstream publications

- Dempster, Schmidt and Webb. *MiniRocket: A Very Fast (Almost) Deterministic
  Transform for Time Series Classification*. [Paper](https://arxiv.org/abs/2012.08791).
- Tan, Dempster, Bergmeir and Webb. *MultiRocket: Multiple pooling operators and
  transformations for fast and effective time series classification*.
  [Paper](https://arxiv.org/abs/2102.00457).
- Lo, Morvan, Rossi, Morganti and Mercier. *Time series classification with random
  convolution kernels: pooling operators and input representations matter*.
  [Paper](https://arxiv.org/abs/2409.01115).
