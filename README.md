# DTriSR

Full model for disease-informed drug-miRNA association prediction.

## Setup
Use Python 3.11. Install a suitable PyTorch build, then `python -m pip install -r requirements.txt`.

## Inputs
Place author-provided MDR_data/ and MDS_data/ under data/. Generate the paper pair-disjoint partitions with `python prepare_splits.py --data-root data --output-root splits`. Split arrays contain miRNA index, drug index, label. See DATA_SOURCES.md for original data and attribution.

## Train
```bash
python train.py --task MDR --mode pair --data-root data --split-root splits --device cuda
python train.py --task MDS --mode pair --data-root data --split-root splits --device cuda
```
For a short CPU run add `--epochs 2 --folds 1 --device cpu`. Default training uses 500 epochs with validation-AP early stopping, patience 50, hidden dimension 48, seed 17, and a 1:5 training ratio. Validation F1 selects the test threshold.

Outputs are generated locally under outputs/ and excluded from Git. Original datasets are obtained separately from the upstream provider.
