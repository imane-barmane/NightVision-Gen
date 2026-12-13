import random

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF


class LowLightDataset(Dataset):

    def __init__(self, df, patch_size=128, train=True):

        self.df = df.reset_index(drop=True)
        self.patch_size = patch_size
        self.train = train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        low = Image.open(row["low_path"]).convert("RGB")
        high = Image.open(row["high_path"]).convert("RGB")

        if low.size != high.size:
            raise ValueError("Dimensions incompatibles")

        if self.train:

            w, h = low.size
            p = self.patch_size

            if w < p or h < p:
                raise ValueError("Image trop petite")

            # Crop synchronisé
            i = random.randint(0, h - p)
            j = random.randint(0, w - p)

            low = TF.crop(low, i, j, p, p)
            high = TF.crop(high, i, j, p, p)

            # Retournement horizontal synchronisé
            if random.random() < 0.5:
                low = TF.hflip(low)
                high = TF.hflip(high)

        # Conversion et normalisation
        low = TF.to_tensor(low) * 2 - 1
        high = TF.to_tensor(high) * 2 - 1

        return low, high



class FixedPatchValidationDataset(Dataset):
    """Validation reproductible avec patches centraux fixes."""

    def __init__(self, df, patch_size=128):
        self.df = df.reset_index(drop=True)
        self.patch_size = patch_size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]

        low = Image.open(row["low_path"]).convert("RGB")
        high = Image.open(row["high_path"]).convert("RGB")

        if low.size != high.size:
            raise ValueError(
                f"Dimensions incompatibles pour l'image {index}"
            )

        w, h = low.size
        p = self.patch_size

        if w < p or h < p:
            raise ValueError(
                f"Image trop petite : {w}x{h}, patch demandé : {p}"
            )

        # Coordonnées du recadrage central
        top = (h - p) // 2
        left = (w - p) // 2

        # Même recadrage pour Low et High
        low = TF.crop(low, top, left, p, p)
        high = TF.crop(high, top, left, p, p)

        # Normalisation [-1, 1]
        low = TF.to_tensor(low) * 2 - 1
        high = TF.to_tensor(high) * 2 - 1

        return low, high


def get_dataloaders(
    train_df,
    val_df,
    test_df,
    batch_size=8,
    patch_size=128,
    seed=42,
    num_workers=2
):

    train_dataset = LowLightDataset(
        train_df, patch_size, train=True
    )

    val_dataset = LowLightDataset(
        val_df, patch_size, train=False
    )

    test_dataset = LowLightDataset(
        test_df, patch_size, train=False
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, test_loader
