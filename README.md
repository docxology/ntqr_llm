# ntqr_llm_personas — algebraic evaluation of LLM-persona ensembles

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20498699.svg)](https://doi.org/10.5281/zenodo.20498699)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Algebraic evaluation** uses exact polynomials to link a group's observed
votes to the unknown accuracy of its judges. Under an error-independence
model and a justified choice of label orientation, the NTQR solve can
estimate that accuracy from votes alone.

This study tests the method on recorded votes from local large language
models. A label-free screen checks vote variation and completeness. A
separate audit checks whether the solve admits valid probability parameters.
For publication metadata, the manuscript cites the public
[NTQR 0.9 release](https://pypi.org/project/ntqr/0.9/) as the package
authority. See [the migration notes](docs/ntqr09.md) for source provenance and local fixes.

![ntqr_llm_personas Architecture Overview](docs/assets/architecture-overview.svg)

## Documentation

Use Python 3.12 or later. To start without a model runtime, follow the
[recorded-vote verification guide](docs/verification.md). It checks the
published analysis inputs and reruns the physical-solution audit on retained
votes.

- [Documentation index](docs/README.md) for setup, configuration, recorded evidence, and verification.
- [Study overview](docs/study.md) for the algebra, findings, and limits.
- [Manuscript and supplement](docs/manuscript/README.md) for the full study.
- [Reproduce the recorded study and render the paper](docs/rendering_pipeline.md).

## Cite

For development work, cite the commit used and the planned version `2026.12.29`.
The [published metadata](docs/releases/v1.0.0/CITATION.cff) and the example
below describe v1.0.0. The **concept DOI** resolves to the latest published
version at [`10.5281/zenodo.20498699`](https://doi.org/10.5281/zenodo.20498699).
The v1.0.0 record is [`10.5281/zenodo.20498700`](https://doi.org/10.5281/zenodo.20498700).
Machine-readable metadata lives in [`CITATION.cff`](CITATION.cff),
[`.zenodo.json`](.zenodo.json), and [`codemeta.json`](codemeta.json).

```bibtex
@software{friedman_ntqr_llm_personas_2026,
  author    = {Friedman, Daniel Ari},
  title     = {Recovering LLM-Persona Accuracies from Unlabeled Votes},
  year      = {2026},
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.20498699},
  url       = {https://doi.org/10.5281/zenodo.20498699}
}
```
