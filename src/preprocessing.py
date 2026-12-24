import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torch.utils.data import ConcatDataset, Subset

from torchvision import transforms
from torchvision.transforms import functional as TF


# Image normalization from [0, 1] to [-1, 1]
IMAGE_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
])


def load_image_pairs(subset_path, split):
    low_folder = Path(subset_path) / split / "Low"
    normal_folder = Path(subset_path) / split / "Normal"

    low_files = sorted(low_folder.glob("*.png"))
    normal_files = sorted(normal_folder.glob("*.png"))

    # Match images using their identifiers
    if Path(subset_path).name == "Real_captured":
        low_map = {file.stem[3:]: file for file in low_files}
        normal_map = {file.stem[6:]: file for file in normal_files}
    else:
        low_map = {file.stem: file for file in low_files}
        normal_map = {file.stem: file for file in normal_files}

    common_ids = sorted(set(low_map) & set(normal_map))

    image_pairs = [
        (low_map[image_id], normal_map[image_id])
        for image_id in common_ids
    ]

    return image_pairs


def transform_image_pair(low_image, normal_image):
    low_tensor = IMAGE_TRANSFORM(low_image)
    normal_tensor = IMAGE_TRANSFORM(normal_image)

    return low_tensor, normal_tensor


def extract_patches(low_image, normal_image, patch_size=64):
    width, height = low_image.size

    if normal_image.size != low_image.size:
        raise ValueError("Low-light and normal-light image dimensions must match.")

    if width < patch_size or height < patch_size:
        raise ValueError("Image dimensions must be at least the patch size.")

    # Generate random crop coordinates
    top = random.randint(0, height - patch_size)
    left = random.randint(0, width - patch_size)

    # Extract patches using identical coordinates
    low_patch = TF.crop(low_image, top, left, patch_size, patch_size)
    normal_patch = TF.crop(normal_image, top, left, patch_size, patch_size)

    return low_patch, normal_patch


def augment_image_pair(low_patch, normal_patch):
    # Random horizontal flip
    if random.random() < 0.5:
        low_patch = TF.hflip(low_patch)
        normal_patch = TF.hflip(normal_patch)

    # Random vertical flip
    if random.random() < 0.5:
        low_patch = TF.vflip(low_patch)
        normal_patch = TF.vflip(normal_patch)

    return low_patch, normal_patch


class LOLDataset(Dataset):
    def __init__(self, subset_path, split, augment=False, patch_size=64):
        self.image_pairs = load_image_pairs(subset_path, split)
        self.split = split
        self.augment = augment
        self.patch_size = patch_size

    def __len__(self):
        return len(self.image_pairs)

    def __getitem__(self, index):
        low_path, normal_path = self.image_pairs[index]

        # Load paired images
        with Image.open(low_path) as low_image, Image.open(normal_path) as normal_image:
            low_image = low_image.convert("RGB")
            normal_image = normal_image.convert("RGB")

            # Extract corresponding patches for training
            if self.split == "Train":
                low_image, normal_image = extract_patches(
                    low_image, normal_image, self.patch_size
                )

            # Apply paired data augmentation
            if self.augment:
                low_image, normal_image = augment_image_pair(low_image, normal_image)

            # Convert images into normalized tensors
            low_tensor, normal_tensor = transform_image_pair(low_image, normal_image)

        return low_tensor, normal_tensor


def create_train_val_dataloaders(
    subsets, batch_size=4, num_workers=0, patch_size=64, val_ratio=0.1, seed=42
):
    train_datasets = []
    val_datasets = []

    generator = torch.Generator().manual_seed(seed)

    # Create training and validation datasets for each subset
    for subset_path in subsets.values():
        train_dataset = LOLDataset(subset_path, "Train", augment=True, patch_size=patch_size)
        val_dataset = LOLDataset(subset_path, "Train", augment=False, patch_size=patch_size)

        # Generate reproducible split indices
        indices = torch.randperm(len(train_dataset), generator=generator).tolist()
        val_size = round(len(train_dataset) * val_ratio)

        train_indices = indices[val_size:]
        val_indices = indices[:val_size]

        train_datasets.append(Subset(train_dataset, train_indices))
        val_datasets.append(Subset(val_dataset, val_indices))

    # Combine all subsets
    train_dataset = ConcatDataset(train_datasets)
    val_dataset = ConcatDataset(val_datasets)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader 
