# tsi
Trustworthy Scientific Inference

## Installation

Clone the repository, including its submodules:

```bash
git clone --recurse-submodules https://github.com/lee-group-cmu/tsi.git
cd tsi
```

Install the local `lf2i` dependency first:

```bash
python -m pip install ./lf2i
```

Then install `tsi`. Install the `all` extra to reproduce the included examples, or choose one of the extras listed in `pyproject.toml`:

```bash
python -m pip install ".[all]"
```

For an editable install, add `-e`:

```bash
python -m pip install -e ".[all]"
```

Some `lf2i` diagnostics require `R` and the `mgcv` package. The project requires Python 3.11.

## Usage

`tsi` contains the experiments and utilities used for trustworthy scientific inference with generative models. The complete examples are organized by application in `src/tsi` and the project documentation in `docs`.

For example, the Gaussian-mixture power study can be run from the repository root with:

```bash
mkdir -p results/sbibm_example
python -m tsi.toy_example.power_study run
```

The results are written to `results/sbibm_example`.

For a smaller starting point, the core workflow uses an `lf2i` test statistic and simulator-generated calibration data:

```python
from lf2i.inference import LF2I
from lf2i.test_statistics.posterior import Posterior

inference = LF2I(test_statistic=Posterior(poi_dim=2, estimator=posterior))
confidence_sets = inference.inference(
    x=observations,
    evaluation_grid=evaluation_grid,
    confidence_level=0.95,
    calibration_method="critical-values",
    T_prime=(calibration_parameters, calibration_data),
)
```

Here, `posterior` is a trained `sbi` posterior, `observations` contains the observed samples (one per row), `evaluation_grid` contains the parameter values to consider for inclusion in the confidence sets, and `calibration_parameters` and `calibration_data` are paired parameter draws and the data simulated from them.

See `src/tsi/toy_example/power_study.py` for a complete training, calibration, and inference example.

## Citation

If you use this code, please cite [Trustworthy scientific inference with generative models](https://doi.org/10.1088/2632-2153/ae67cd):

```bibtex
@article{Carzon_2026,
  doi = {10.1088/2632-2153/ae67cd},
  url = {https://doi.org/10.1088/2632-2153/ae67cd},
  year = {2026},
  month = {may},
  publisher = {IOP Publishing},
  volume = {7},
  number = {3},
  pages = {035032},
  author = {Carzon, James and Masserano, Luca and Ingram, Joshua D and Shen, Alex and Ribeiro Junior, Antonio Carlos Herling and Dorigo, Tommaso and Doro, Michele and Speagle, Joshua S and Izbicki, Rafael and Lee, Ann B},
  title = {Trustworthy scientific inference with generative models},
  journal = {Machine Learning: Science and Technology}
}
```

## License

This project is released under the MIT License.