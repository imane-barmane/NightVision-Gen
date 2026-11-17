from pathlib import Path

import kagglehub
import pandas as pd
from huggingface_hub import snapshot_download

PROJECT_DIR = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_DIR / "data" / "splits"


def download_datasets():

    # Télécharger LOL-v1
    lol_v1_path = kagglehub.dataset_download(
        "soumikrakshit/lol-dataset"
    )

    # Télécharger LOL-v2 réel
    lol_v2_path = snapshot_download(
        repo_id="okhater/lolv2-real",
        repo_type="dataset"
    )

    lol_v1 = Path(lol_v1_path) / "lol_dataset"
    lol_v2 = Path(lol_v2_path)

    datasets = {
        "LOL-v1 Train": (
            lol_v1 / "our485/low",
            lol_v1 / "our485/high"
        ),
        "LOL-v1 Test": (
            lol_v1 / "eval15/low",
            lol_v1 / "eval15/high"
        ),
        "LOL-v2 Train": (
            lol_v2 / "Train/Input",
            lol_v2 / "Train/GT"
        ),
        "LOL-v2 Test": (
            lol_v2 / "Test/Input",
            lol_v2 / "Test/GT"
        )
    }

    return datasets


def prepare_pairs(df, datasets):

    df = df.copy()

    low_paths = []
    high_paths = []

    for _, row in df.iterrows():

        low_dir, high_dir = datasets[row["dataset"]]

        low_path = low_dir / row["image"]
        high_path = high_dir / row["image"]

        if not low_path.is_file():
            raise FileNotFoundError(low_path)

        if not high_path.is_file():
            raise FileNotFoundError(high_path)

        low_paths.append(str(low_path))
        high_paths.append(str(high_path))

    df["low_path"] = low_paths
    df["high_path"] = high_paths

    return df


def load_splits():

    datasets = download_datasets()

    train_df = pd.read_csv(
        SPLIT_DIR / "train_portable.csv"
    )

    val_df = pd.read_csv(
        SPLIT_DIR / "val_portable.csv"
    )

    test_df = pd.read_csv(
        SPLIT_DIR / "test_portable.csv"
    )

    train_df = prepare_pairs(train_df, datasets)
    val_df = prepare_pairs(val_df, datasets)
    test_df = prepare_pairs(test_df, datasets)

    return train_df, val_df, test_df


if __name__ == "__main__":

    train_df, val_df, test_df = load_splits()

    print("Train :", len(train_df))
    print("Validation :", len(val_df))
    print("Test :", len(test_df))
