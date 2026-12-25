import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch

from src.preprocessing import create_train_val_dataloaders
from src.diffusion_model import DiffusionSchedule, ConditionalUNet, noise_prediction_loss, count_parameters


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "LOL-v2"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"


def set_seed(seed=42):
    """Set random seeds for reproducible initialization and data splitting."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, diffusion, train_loader, optimizer, device):
    """Run one training epoch and return the average noise-prediction loss."""
    model.train()
    total_loss = 0.0

    for condition, x_0 in train_loader:
        condition = condition.to(device)
        x_0 = x_0.to(device)

        # Sample random timesteps and noise
        t = torch.randint(0, diffusion.timesteps, (x_0.shape[0],), device=device)

        # Apply forward diffusion and predict noise
        x_t, noise = diffusion.forward_diffusion(x_0, t)
        predicted_noise = model(x_t, t, condition)
        loss = noise_prediction_loss(predicted_noise, noise)

        # Update model parameters
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(train_loader)


def validate_one_epoch(model, diffusion, val_loader, device):
    """Run one validation epoch and return the average noise-prediction loss."""
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for condition, x_0 in val_loader:
            condition = condition.to(device)
            x_0 = x_0.to(device)

            # Sample random timesteps and noise
            t = torch.randint(0, diffusion.timesteps, (x_0.shape[0],), device=device)

            # Apply forward diffusion and predict noise
            x_t, noise = diffusion.forward_diffusion(x_0, t)
            predicted_noise = model(x_t, t, condition)
            loss = noise_prediction_loss(predicted_noise, noise)

            total_loss += loss.item()

    return total_loss / len(val_loader)


def train_model(
    epochs=25,
    batch_size=4,
    image_size=64,
    learning_rate=1e-4,
    weight_decay=1e-5,
    val_ratio=0.1,
    seed=42,
    num_workers=0,
    timesteps=1000,
    beta_start=1e-4,
    beta_end=0.02,
    base_channels=32,
    time_dim=128,
    data_dir=DATA_DIR,
    checkpoint_dir=CHECKPOINT_DIR,
    device=None,
):
    """
    Create the data loaders and model, train the model, and save checkpoints.

    Returns:
        model, diffusion, history, train_loader, val_loader
    """
    set_seed(seed)

    data_dir = Path(data_dir)
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    subsets = {
        "real_captured": data_dir / "Real_captured",
        "synthetic": data_dir / "Synthetic",
    }

    print("Training configuration")
    print("----------------------")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {image_size} x {image_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Weight decay: {weight_decay}")
    print(f"Device: {device}")
    print(f"Checkpoint directory: {checkpoint_dir.resolve()}")

    # Create training and validation data loaders
    train_loader, val_loader = create_train_val_dataloaders(
        subsets,
        batch_size=batch_size,
        num_workers=num_workers,
        patch_size=image_size,
        val_ratio=val_ratio,
        seed=seed,
    )

    print("\nTraining samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # Initialize diffusion schedule and conditional U-Net
    diffusion = DiffusionSchedule(
        timesteps=timesteps,
        beta_start=beta_start,
        beta_end=beta_end,
    ).to(device)

    model = ConditionalUNet(
        input_channels=6,
        output_channels=3,
        base_channels=base_channels,
        time_dim=time_dim,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    total_parameters, trainable_parameters = count_parameters(model)
    print("\nTotal parameters:", f"{total_parameters:,}")
    print("Trainable parameters:", f"{trainable_parameters:,}")

    best_val_loss = float("inf")
    history = []

    # Training and validation loop
    for epoch in range(epochs):
        start_time = time.time()

        train_loss = train_one_epoch(
            model, diffusion, train_loader, optimizer, device
        )
        val_loss = validate_one_epoch(
            model, diffusion, val_loader, device
        )

        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_time = int(time.time() - start_time)
        minutes, seconds = divmod(epoch_time, 60)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "epoch_time": epoch_time,
        })

        checkpoint = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "history": history.copy(),
        }

        # Save the latest checkpoint after every epoch
        torch.save(checkpoint, checkpoint_dir / "latest_checkpoint.pth")

        # Save the best model based on validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, checkpoint_dir / "best_model.pth")

        print(
            f"Epoch [{epoch + 1:2d}/{epochs:2d}] | "
            f"Train Loss: {train_loss:.6f} | "
            f"Val Loss: {val_loss:.6f} | "
            f"Best Val Loss: {best_val_loss:.6f} | "
            f"Time: {minutes}m {seconds}s"
        )

    return model, diffusion, history, train_loader, val_loader


def plot_training_history(history, save_path=None):
    """Plot training and validation loss and mark the best validation epoch."""
    if not history:
        raise ValueError("Training history is empty.")

    epochs = [item["epoch"] for item in history]
    train_losses = [item["train_loss"] for item in history]
    val_losses = [item["val_loss"] for item in history]

    best_index = val_losses.index(min(val_losses))
    best_epoch = epochs[best_index]

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, label="Training Loss", marker="o")
    plt.plot(epochs, val_losses, label="Validation Loss", marker="o")
    plt.axvline(
        best_epoch,
        linestyle="--",
        label=f"Best Epoch: {best_epoch}",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Noise Prediction Loss")
    plt.title("Training and Validation Loss")
    plt.xticks(epochs)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()


def get_training_stats(history):
    """Return a DataFrame containing training and validation statistics."""
    if not history:
        raise ValueError("Training history is empty.")

    train_losses = [item["train_loss"] for item in history]
    val_losses = [item["val_loss"] for item in history]

    best_train_epoch = train_losses.index(min(train_losses)) + 1
    best_val_epoch = val_losses.index(min(val_losses)) + 1

    training_stats = pd.DataFrame({
        "Initial": [train_losses[0], val_losses[0]],
        "Final": [train_losses[-1], val_losses[-1]],
        "Best": [min(train_losses), min(val_losses)],
        "Best Epoch": [best_train_epoch, best_val_epoch],
        "Reduction (%)": [
            (train_losses[0] - train_losses[-1]) / train_losses[0] * 100,
            (val_losses[0] - val_losses[-1]) / val_losses[0] * 100,
        ],
    }, index=["Training Loss", "Validation Loss"])
    
    return training_stats.round(6) 


def analyze_training(history):
    """Display training statistics and provide a basic convergence summary."""
    training_stats = get_training_stats(history)
    
    print("\nTraining Statistics")
    print("-------------------")
    print(training_stats.to_string(index=False))

    train_losses = [item["train_loss"] for item in history]
    val_losses = [item["val_loss"] for item in history]
    best_val_loss = min(val_losses)

    if val_losses[-1] > best_val_loss:
        print("Validation loss increased after its best value.")
    else:
        print("Best validation loss was achieved in the final epoch.")

    if train_losses[-1] < train_losses[0] and val_losses[-1] < val_losses[0]:
        print("Both losses decreased, indicating successful model convergence.")

    print(
        "Note: Increasing validation loss can indicate overfitting, "
        "but stochastic validation sampling can also cause fluctuations."
    )


def verify_checkpoints(checkpoint_dir=CHECKPOINT_DIR, device="cpu"):
    """Check whether best/latest checkpoints exist and report their metadata."""
    checkpoint_dir = Path(checkpoint_dir)
    best_path = checkpoint_dir / "best_model.pth"
    latest_path = checkpoint_dir / "latest_checkpoint.pth"

    print("Checkpoint verification")
    print("-----------------------")
    print(f"Best model saved: {best_path.exists()}")
    print(f"Latest checkpoint saved: {latest_path.exists()}")

    if best_path.exists():
        checkpoint = torch.load(
            best_path,
            map_location=device,
            weights_only=False,
        )
        print(f"Best model epoch: {checkpoint['epoch']}")
        print(f"Best model validation loss: {checkpoint['val_loss']:.6f}")

    if latest_path.exists():
        checkpoint = torch.load(
            latest_path,
            map_location=device,
            weights_only=False,
        )
        print(f"Latest checkpoint epoch: {checkpoint['epoch']}")
        print(f"Latest checkpoint validation loss: {checkpoint['val_loss']:.6f}")


if __name__ == "__main__":
    model, diffusion, history, train_loader, val_loader = train_model(
        epochs=25,
        batch_size=4,
        image_size=64,
        learning_rate=1e-4,
        weight_decay=1e-5,
    )

    plot_training_history(
        history,
        save_path=PROJECT_ROOT / "results" / "training_loss.png",
    )
    analyze_training(history)
    verify_checkpoints()
