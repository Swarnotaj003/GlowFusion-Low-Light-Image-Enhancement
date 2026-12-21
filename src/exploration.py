from collections import Counter
from pathlib import Path
from PIL import Image
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def get_image_folders(dataset_path):
    """Return the image folders for both LOL-v2 subsets and splits."""
    dataset_path = Path(dataset_path)

    return {
        "Real Train Low": dataset_path / "Real_captured/Train/Low",
        "Real Train Normal": dataset_path / "Real_captured/Train/Normal",
        "Real Test Low": dataset_path / "Real_captured/Test/Low",
        "Real Test Normal": dataset_path / "Real_captured/Test/Normal",
        "Synthetic Train Low": dataset_path / "Synthetic/Train/Low",
        "Synthetic Train Normal": dataset_path / "Synthetic/Train/Normal",
        "Synthetic Test Low": dataset_path / "Synthetic/Test/Low",
        "Synthetic Test Normal": dataset_path / "Synthetic/Test/Normal"
    }


def count_images(dataset_path):
    """Count image files in every LOL-v2 subset, split, and category."""
    counts = {}

    for name, folder in get_image_folders(dataset_path).items():
        counts[name] = sum(
            1 for file in folder.iterdir()
            if file.is_file()
        )

    return counts


def get_image_properties(dataset_path):
    """Collect image counts, dimensions, formats, and colour modes."""
    dataset_path = Path(dataset_path)
    properties = []

    subsets = {
        "Real Captured": dataset_path / "Real_captured",
        "Synthetic": dataset_path / "Synthetic"
    }

    for subset_name, subset_path in subsets.items():
        for split in ["Train", "Test"]:
            for image_type in ["Low", "Normal"]:
                image_folder = subset_path / split / image_type
                dimensions = Counter()
                formats = Counter()
                modes = Counter()

                for image_path in sorted(image_folder.iterdir()):
                    if image_path.is_file():
                        with Image.open(image_path) as image:
                            dimensions[image.size] += 1
                            formats[image.format] += 1
                            modes[image.mode] += 1

                properties.append({
                    "Subset": subset_name,
                    "Split": split,
                    "Image Type": image_type,
                    "Count": sum(dimensions.values()),
                    "Dimensions": dict(dimensions),
                    "Formats": dict(formats),
                    "Colour Modes": dict(modes)
                })

    return pd.DataFrame(properties)


def find_corrupted_images(dataset_path):
    """Return details of unreadable PNG files in each dataset folder."""
    dataset_path = Path(dataset_path)
    corrupted = []

    subsets = {
        "Real Captured": dataset_path / "Real_captured",
        "Synthetic": dataset_path / "Synthetic"
    }

    for subset_name, subset_path in subsets.items():
        for split in ["Train", "Test"]:
            for image_type in ["Low", "Normal"]:
                image_folder = subset_path / split / image_type

                image_files = sorted(
                    file for file in image_folder.iterdir()
                    if file.is_file() and file.suffix.lower() == ".png"
                )

                for image_path in image_files:
                    try:
                        with Image.open(image_path) as image:
                            image.verify()
                    except Exception as error:
                        corrupted.append({
                            "Subset": subset_name,
                            "Split": split,
                            "Image Type": image_type,
                            "File": image_path.name,
                            "Error": str(error)
                        })

    return pd.DataFrame(corrupted)


def compare_subsets(dataset_path):
    """Summarize image counts, resolutions, and colour modes by subset."""
    dataset_path = Path(dataset_path)
    summary = []

    subsets = {
        "Real Captured": dataset_path / "Real_captured",
        "Synthetic": dataset_path / "Synthetic"
    }

    for subset_name, subset_path in subsets.items():
        for split in ["Train", "Test"]:
            for image_type in ["Low", "Normal"]:
                image_folder = subset_path / split / image_type
                image_files = sorted(image_folder.glob("*.png"))

                image_sizes = set()
                image_modes = set()

                for image_path in image_files:
                    with Image.open(image_path) as image:
                        image_sizes.add(image.size)
                        image_modes.add(image.mode)

                summary.append({
                    "Subset": subset_name,
                    "Split": split,
                    "Image Type": image_type,
                    "Count": len(image_files),
                    "Resolution": sorted(image_sizes),
                    "Colour Mode": sorted(image_modes)
                })

    return pd.DataFrame(summary)


def visualize_pairs(dataset_path, subset, num_images=5):
    """Display randomly selected paired training images from a subset."""

    dataset_path = Path(dataset_path)
    low_path = dataset_path / subset / "Train" / "Low"
    normal_path = dataset_path / subset / "Train" / "Normal"

    low_files = sorted(file.name for file in low_path.iterdir() if file.is_file())
    normal_files = sorted(file.name for file in normal_path.iterdir() if file.is_file())

    # Match images using their identifiers
    if subset == "Real_captured":
        low_map = {file[3:]: file for file in low_files}
        normal_map = {file[6:]: file for file in normal_files}
    else:
        low_map = {file: file for file in low_files}
        normal_map = {file: file for file in normal_files}

    common_ids = sorted(set(low_map) & set(normal_map))

    if not common_ids:
        print(f"No matching image pairs found in {subset}.")
        return

    samples = random.sample(common_ids, min(num_images, len(common_ids)))
    fig, axes = plt.subplots(2, len(samples), figsize=(4 * len(samples), 10))
    axes = np.atleast_2d(axes)

    for i, image_id in enumerate(samples):
        with Image.open(low_path / low_map[image_id]) as image:
            low_image = image.convert("RGB")
        with Image.open(normal_path / normal_map[image_id]) as image:
            normal_image = image.convert("RGB")

        axes[0, i].imshow(low_image)
        axes[0, i].set_title("Low-light", fontsize=16)
        axes[1, i].imshow(normal_image)
        axes[1, i].set_title("Normal-light", fontsize=16)

        axes[0, i].axis("off")
        axes[1, i].axis("off")

    plt.suptitle(f"LOL-v2 {subset} Dataset", fontsize=20)
    plt.tight_layout()
    plt.show()
