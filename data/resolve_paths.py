"""Reconstruction des chemins Low/High à partir de (dataset, image).
Les chemins absolus stockés dans les CSV (anciennes sessions) sont ignorés."""
import os
from pathlib import Path

def _find_pairs(root, tags):
    """Cherche les couples (dossier low, dossier high) sous root.
    Les dossiers cachés (.cache de Hugging Face, .git...) sont ignorés.
    tags : {clé_dataset: nom de dossier de partition en minuscules}."""
    low_names, high_names = {"input", "low"}, {"gt", "high", "normal"}
    found = {}
    for d, subdirs, _ in os.walk(root):
        subdirs[:] = [s for s in subdirs if not s.startswith(".")]
        lows  = [s for s in subdirs if s.lower() in low_names]
        highs = [s for s in subdirs if s.lower() in high_names]
        if not (lows and highs):
            continue
        parts = [p.lower() for p in Path(d).relative_to(root).parts] + [Path(root).name.lower()]
        if any("synthetic" in p for p in parts):
            continue
        for key, tag in tags.items():
            if tag in parts:
                found.setdefault(key, []).append((Path(d) / lows[0], Path(d) / highs[0]))
    return found

def build_dataset_dirs(lol1_root, lol2_root):
    f1 = _find_pairs(lol1_root, {"LOL-v1 Train": "our485", "LOL-v1 Test": "eval15"})
    f2 = _find_pairs(lol2_root, {"LOL-v2 Train": "train", "LOL-v2 Test": "test"})
    out = {}
    for found in (f1, f2):
        for key, lst in found.items():
            if len(lst) != 1:
                raise RuntimeError(f"{key} : {len(lst)} candidats -> {lst}")
            out[key] = lst[0]
    missing = {"LOL-v1 Train", "LOL-v1 Test", "LOL-v2 Train", "LOL-v2 Test"} - set(out)
    if missing:
        raise RuntimeError(f"Dossiers introuvables : {sorted(missing)}")
    return out

def resolve_paths(df, dirs):
    df = df.copy()
    lows, highs = [], []
    for ds, img in zip(df["dataset"], df["image"]):
        low_dir, high_dir = dirs[ds]
        lp, hp = Path(low_dir) / img, Path(high_dir) / img
        if not lp.is_file(): raise FileNotFoundError(lp)
        if not hp.is_file(): raise FileNotFoundError(hp)
        lows.append(str(lp)); highs.append(str(hp))
    df["low_path"], df["high_path"] = lows, highs
    return df
