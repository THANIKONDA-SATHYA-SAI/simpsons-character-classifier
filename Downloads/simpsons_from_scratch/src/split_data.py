import os, argparse, shutil, random, math
from pathlib import Path

def copy_split(data_dir, out_dir, val_ratio=0.1, test_ratio=0.1, seed=42):
    random.seed(seed)
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    (out_dir / "train").mkdir(parents=True, exist_ok=True)
    (out_dir / "val").mkdir(parents=True, exist_ok=True)
    (out_dir / "test").mkdir(parents=True, exist_ok=True)

    classes = [d.name for d in data_dir.iterdir() if d.is_dir()]
    for cls in classes:
        imgs = [p for p in (data_dir / cls).glob("*") if p.is_file()]
        random.shuffle(imgs)
        n = len(imgs)
        n_val = math.floor(n * val_ratio)
        n_test = math.floor(n * test_ratio)
        n_train = n - n_val - n_test
        splits = {
            "train": imgs[:n_train],
            "val": imgs[n_train:n_train+n_val],
            "test": imgs[n_train+n_val:]
        }
        for split, paths in splits.items():
            target = out_dir / split / cls
            target.mkdir(parents=True, exist_ok=True)
            for p in paths:
                shutil.copy2(p, target / p.name)
        print(f"{cls}: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    copy_split(**vars(args))
