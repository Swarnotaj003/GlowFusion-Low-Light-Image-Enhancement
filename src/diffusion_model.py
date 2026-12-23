import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiffusionSchedule(nn.Module):
    """Linear DDPM noise schedule and forward diffusion process."""

    def __init__(self, timesteps=1000, beta_start=1e-4, beta_end=0.02):
        super().__init__()

        self.timesteps = timesteps

        betas = torch.linspace(beta_start, beta_end, timesteps)
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat([torch.ones(1), alpha_cumprod[:-1]])

        # Forward diffusion coefficients
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("sqrt_alpha_cumprod", torch.sqrt(alpha_cumprod))
        self.register_buffer("sqrt_one_minus_alpha_cumprod", torch.sqrt(1.0 - alpha_cumprod))

        # Reverse diffusion coefficients
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("posterior_variance", betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod))

    def forward_diffusion(self, x_0, t, noise=None):
        """Sample x_t from x_0 at per-image timesteps t.

        Args:
            x_0: Clean target images, shape [B, C, H, W].
            t: Integer timesteps, shape [B], in [0, timesteps - 1].
            noise: Optional Gaussian noise with the same shape as x_0.

        Returns:
            x_t: Noisy images.
            noise: Gaussian noise used to construct x_t.
        """
        if t.ndim != 1 or t.shape[0] != x_0.shape[0]:
            raise ValueError("t must have shape [batch_size].")
        if t.dtype != torch.long:
            raise TypeError("t must have dtype torch.long.")
        if x_0.device != self.betas.device or t.device != self.betas.device:
            raise ValueError("x_0, t, and diffusion schedule must be on the same device.")

        if noise is None:
            noise = torch.randn_like(x_0)

        if noise.shape != x_0.shape:
            raise ValueError("noise must have the same shape as x_0.")

        sqrt_alpha_bar_t = self.sqrt_alpha_cumprod[t].reshape(-1, 1, 1, 1)
        sqrt_one_minus_alpha_bar_t = (self.sqrt_one_minus_alpha_cumprod[t].reshape(-1, 1, 1, 1))

        x_t = sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise
        return x_t, noise


class SinusoidalEmbedding(nn.Module):
    """Convert integer diffusion timesteps into sinusoidal embeddings."""

    def __init__(self, embedding_dim):
        super().__init__()
        if embedding_dim % 2 != 0:
            raise ValueError("embedding_dim must be even.")
        self.embedding_dim = embedding_dim

    def forward(self, t):
        half_dim = self.embedding_dim // 2

        frequencies = torch.exp(
            -math.log(10000) *
            torch.arange(half_dim, device=t.device, dtype=torch.float32) /
            half_dim
        )
        angles = t.float().unsqueeze(1) * frequencies.unsqueeze(0)

        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResidualBlock(nn.Module):
    """Convolutional residual block with timestep conditioning."""

    def __init__(self, in_channels, out_channels, time_dim):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)

        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)

        self.time_mlp = nn.Linear(time_dim, out_channels)

        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, time_embedding):
        h = self.conv1(x)
        h = self.norm1(h)

        # Inject timestep information
        h = h + self.time_mlp(time_embedding).unsqueeze(-1).unsqueeze(-1)
        h = F.silu(h)

        h = self.conv2(h)
        h = self.norm2(h)

        return F.silu(h + self.shortcut(x))


class ConditionalUNet(nn.Module):
    """Conditional U-Net that predicts noise from x_t, condition, and t."""

    def __init__(
        self,
        input_channels=6,
        output_channels=3,
        base_channels=32,
        time_dim=128
    ):
        super().__init__()

        self.time_embedding = SinusoidalEmbedding(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, time_dim * 4),
            nn.SiLU(),
            nn.Linear(time_dim * 4, time_dim)
        )

        self.initial_conv = nn.Conv2d(input_channels, base_channels, 3, padding=1)

        # Encoder
        self.down1 = ResidualBlock(base_channels, base_channels, time_dim)
        self.downsample1 = nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1)

        self.down2 = ResidualBlock(base_channels * 2, base_channels * 2, time_dim)
        self.downsample2 = nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1)

        self.down3 = ResidualBlock(base_channels * 4, base_channels * 4, time_dim)
        self.downsample3 = nn.Conv2d(base_channels * 4, base_channels * 8, 4, 2, 1)

        # Bottleneck
        self.mid1 = ResidualBlock(base_channels * 8, base_channels * 8, time_dim)
        self.mid2 = ResidualBlock(base_channels * 8, base_channels * 8, time_dim)

        # Decoder
        self.upsample3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, 4, 2, 1)
        self.up3 = ResidualBlock(base_channels * 8, base_channels * 4, time_dim)

        self.upsample2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1)
        self.up2 = ResidualBlock(base_channels * 4, base_channels * 2, time_dim)

        self.upsample1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1)
        self.up1 = ResidualBlock(base_channels * 2, base_channels, time_dim)

        # Predict Gaussian noise
        self.output_conv = nn.Conv2d(base_channels, output_channels, 3, padding=1)

    def forward(self, x, t, condition):
        """Predict noise; x and condition are [B, 3, H, W], t is [B]."""
        if x.shape != condition.shape:
            raise ValueError("x and condition must have identical shapes.")
        if x.ndim != 4:
            raise ValueError("x and condition must be 4D image batches.")
        if t.ndim != 1 or t.shape[0] != x.shape[0]:
            raise ValueError("t must have shape [batch_size].")

        time_embedding = self.time_mlp(self.time_embedding(t))

        # Concatenate noisy target and low-light condition
        x = torch.cat([x, condition], dim=1)
        x = self.initial_conv(x)

        # Encoder
        skip1 = self.down1(x, time_embedding)
        x = self.downsample1(skip1)

        skip2 = self.down2(x, time_embedding)
        x = self.downsample2(skip2)

        skip3 = self.down3(x, time_embedding)
        x = self.downsample3(skip3)

        # Bottleneck
        x = self.mid1(x, time_embedding)
        x = self.mid2(x, time_embedding)

        # Decoder with skip connections
        x = self.upsample3(x)
        x = self.up3(torch.cat([x, skip3], dim=1), time_embedding)

        x = self.upsample2(x)
        x = self.up2(torch.cat([x, skip2], dim=1), time_embedding)

        x = self.upsample1(x)
        x = self.up1(torch.cat([x, skip1], dim=1), time_embedding)

        return self.output_conv(x)


def noise_prediction_loss(predicted_noise, noise):
    """Calculate the DDPM simple noise-prediction MSE objective."""
    return F.mse_loss(predicted_noise, noise)


def count_parameters(model):
    """Return total and trainable parameter counts."""
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total, trainable
