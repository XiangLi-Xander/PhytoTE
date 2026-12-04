# PhytoTE

PhytoTE is a toolkit for predicting plant translation efficiency (TE), including the PhytoTE deep-learning model, the PhytoTE_ML baseline pipeline, pretrained weights, example data and demo scripts.

## Download

The full release package (code + pretrained weights + example data), `PhytoTE_release_v1.0.zip`, is available from the [Releases](https://github.com/XiangLi-Xander/PhytoTE/releases) page.

## Contents of the release package

- `PhytoTE/` – core model, pretrained weights, configs, docs and tools
- `PhytoTE_ML/` – feature-based baseline, training/evaluation code and results
- `weights/` – final model weights (`best.pt`, `best.joblib`)
- `examples/` – demo input/output tables
- `run_demo.sh` – end-to-end demo script

## Quick start

```bash
unzip PhytoTE_release_v1.0.zip
cd PhytoTE_release
bash run_demo.sh
```
