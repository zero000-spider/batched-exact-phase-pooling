# Native-silhouette experiments

This directory contains the MPEG-7 Shape Context and Zernike experiments. Installation and commands are in the repository root [README](../README.md).

| Directory | Contents |
| --- | --- |
| `Source/` | Preprocessing, feature extraction, classification and numerical diagnostics |
| `Protocol/` | Fixed experiment settings |
| `Results/` | Features, distance matrix, predictions and metrics |

The inputs are two-dimensional boundaries for Shape Context and filled masks for Zernike. Each test object has one view. The scalar-sequence experiments use their own phase protocol.

The fixed split contains 700 training and 700 test objects. Primary metrics use 699 test objects after excluding duplicate source object 1279; full-test predictions are available. The 25-feature Zernike descriptor is the primary specification, and the 23-feature version is a post-hoc numerical diagnostic. Shape Context stores a 700 by 700 test-to-train distance matrix.

Set `JEI_CORE_RELEASE`, `JEI_MPEG7_ARCHIVE`, `JEI_MPEG7_INPUTS` and `JEI_SHAPE_OUTPUT` as shown in the root README. Write new results to a separate output directory. Resume files must use the corresponding prepared dataset.
