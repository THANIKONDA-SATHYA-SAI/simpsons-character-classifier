# Simpsons Character Classifier — From Scratch (PyTorch)

This repo trains a small CNN **from scratch** (no pretrained weights) on a folder-structured Simpsons dataset.
It tracks **macro-F1** (primary), accuracy, precision, recall, and loss for **train/val/test**, performs early
stopping on validation macro-F1, and exports the best model. A simple CLI runs batch inference and writes a CSV.

## Dataset layout
Point `--data_dir` to a folder structured like:
```text
simpsons-dataset/
  bart_simpson/
    img1.jpg
    img2.jpg
    ...
  homer_simpson/
    ...
  ...
```

If you only have a single folder, use the splitter to create train/val/test splits.

## Quickstart

```bash
# 1) Create env (suggested) and install deps
pip install -r requirements.txt

# 2) (Optional) Split into train/val/test (80/10/10 by default)
python -m src.split_data --data_dir /path/to/simpsons-dataset --out_dir /path/to/splits --val_ratio 0.1 --test_ratio 0.1

# 3) Train from scratch
python -m src.train --data_dir /path/to/splits --image_size 224 --batch_size 32 --epochs 50 --lr 3e-4

# 4) Evaluate best checkpoint on test set
python -m src.evaluate --data_dir /path/to/splits --checkpoint exports/best_model.pt

# 5) Predict on a folder of images and save CSV
python -m src.predict --checkpoint exports/best_model.pt --input_dir /path/to/images --output_csv predictions.csv
```

## Notes
- Primary metric: **macro-F1**
- Early stopping patience: 7 epochs (configurable)
- Mixed precision automatically enabled if CUDA is available (`--amp` to force)
- Exports:
  - `exports/best_model.pt` (state_dict)
  - `exports/label_map.json` (class index → name)
  - `exports/confusion_matrix.png` and `exports/classification_report.txt` during evaluation
