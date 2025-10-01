"""
Diffusion Model Components for Brain Age Augmentation

This module contains the implementation of diffusion models specifically designed
for brain age data augmentation. It includes:
- SinusoidalPositionEmbeddings: Time embedding for diffusion process
- DiffusionResidualBlock3D: 3D residual blocks with time and age conditioning
- BrainAgeDiffusionModel: Main U-Net based diffusion model
- BrainDiffusionTrainer: Training pipeline for the diffusion model

The diffusion model generates synthetic brain scans conditioned on target ages,
providing novel data augmentation for improved model robustness.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """Time embedding for diffusion model."""
    
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DiffusionResidualBlock3D(nn.Module):
    """3D Residual block for diffusion model."""
    
    def __init__(self, in_channels, out_channels, time_emb_dim, age_emb_dim):
        super().__init__()
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)
        self.age_mlp = nn.Linear(age_emb_dim, out_channels)
        
        self.block1 = nn.Conv3d(in_channels, out_channels, 3, padding=1)
        self.block2 = nn.Conv3d(out_channels, out_channels, 3, padding=1)
        
        # Adaptive GroupNorm - handle cases where out_channels < 8
        norm1_groups = min(8, out_channels) if out_channels >= 8 else out_channels
        norm2_groups = min(8, out_channels) if out_channels >= 8 else out_channels
        
        self.norm1 = nn.GroupNorm(norm1_groups, out_channels)
        self.norm2 = nn.GroupNorm(norm2_groups, out_channels)
        
        self.residual = nn.Conv3d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, time_emb, age_emb):
        h = self.norm1(self.block1(x))
        time_emb = self.time_mlp(time_emb)[:, :, None, None, None]
        age_emb = self.age_mlp(age_emb)[:, :, None, None, None]
        h = h + time_emb + age_emb
        h = F.relu(h)
        h = self.norm2(self.block2(h))
        return F.relu(h + self.residual(x))


class BrainAgeDiffusionModel(nn.Module):
    """
    Diffusion model for generating age-conditioned brain scans.
    Novel approach: Generate synthetic brains at different ages for data augmentation.
    
    This model uses a U-Net architecture with time and age embeddings to generate
    realistic brain scans conditioned on target ages. The model is trained to
    denoise brain scans at different timesteps while being conditioned on age.
    
    Args:
        input_dim (tuple): Input dimensions for the brain volume (default: (96, 96, 96))
        channels (list): Number of channels for each resolution level
        time_dim (int): Dimension of time embeddings
        age_range (tuple): Valid age range for conditioning
    """
    
    def __init__(
        self, 
        input_dim=(96, 96, 96), 
        channels=[16, 32, 64],  # Further reduced for stability
        time_dim=64,  # Reduced time dimension
        age_range=(60, 96)
    ):
        super().__init__()
        self.age_range = age_range
        self.time_dim = time_dim
        
        # Time and age embeddings
        self.time_pos_emb = SinusoidalPositionEmbeddings(time_dim)
        self.age_embedding = nn.Embedding(age_range[1] - age_range[0] + 1, time_dim)
        
        # Encoder
        self.enc1 = DiffusionResidualBlock3D(1, channels[0], time_dim, time_dim)
        self.pool1 = nn.MaxPool3d(2)
        
        self.enc2 = DiffusionResidualBlock3D(channels[0], channels[1], time_dim, time_dim)
        self.pool2 = nn.MaxPool3d(2)
        
        self.enc3 = DiffusionResidualBlock3D(channels[1], channels[2], time_dim, time_dim)
        self.pool3 = nn.MaxPool3d(2)
        
        # Bottleneck
        self.bottleneck = DiffusionResidualBlock3D(channels[2], channels[2], time_dim, time_dim)
        
        # Decoder
        self.up3 = nn.ConvTranspose3d(channels[2], channels[1], 2, stride=2)  # 64 to 32
        self.dec3 = DiffusionResidualBlock3D(channels[2] + channels[1], channels[1], time_dim, time_dim)  # 64+32=96 to 32
        
        self.up2 = nn.ConvTranspose3d(channels[1], channels[0], 2, stride=2)  # 32 to 16
        self.dec2 = DiffusionResidualBlock3D(channels[1] + channels[0], channels[0], time_dim, time_dim)  # 32+16=48 to 16
        
        self.up1 = nn.ConvTranspose3d(channels[0], channels[0], 2, stride=2)  # 16 to 16
        self.dec1 = DiffusionResidualBlock3D(channels[0] + channels[0], channels[0], time_dim, time_dim)  # 16+16=32 to 16
        
        self.final_conv = nn.Conv3d(channels[0], 1, 1)
        
    def forward(self, x, timestep, target_age):
        # Ensure inputs are on the same device as the model
        device = x.device
        
        # Clamp age to valid range and convert to embedding index
        age_clamped = torch.clamp(target_age.float(), float(self.age_range[0]), float(self.age_range[1]))
        age_idx = (age_clamped - self.age_range[0]).long()
        
        # Embeddings
        time_emb = self.time_pos_emb(timestep.long())
        age_emb = self.age_embedding(age_idx)
        
        # Encoder path
        enc1_out = self.enc1(x, time_emb, age_emb)  # [B, 16, 96, 96, 96]
        enc1_pool = self.pool1(enc1_out)  # [B, 16, 48, 48, 48]
        
        enc2_out = self.enc2(enc1_pool, time_emb, age_emb)  # [B, 32, 48, 48, 48]
        enc2_pool = self.pool2(enc2_out)  # [B, 32, 24, 24, 24]
        
        enc3_out = self.enc3(enc2_pool, time_emb, age_emb)  # [B, 64, 24, 24, 24]
        enc3_pool = self.pool3(enc3_out)  # [B, 64, 12, 12, 12]
        
        # Bottleneck
        bottleneck_out = self.bottleneck(enc3_pool, time_emb, age_emb)  # [B, 64, 12, 12, 12]
        
        # Decoder path with skip connections
        up3_out = self.up3(bottleneck_out)  # [B, 32, 24, 24, 24]
        # Ensure size compatibility before concatenation
        if up3_out.shape[2:] != enc3_out.shape[2:]:
            up3_out = F.interpolate(up3_out, size=enc3_out.shape[2:], mode='trilinear', align_corners=False)
        dec3_in = torch.cat([up3_out, enc3_out], dim=1)  # [B, 96, 24, 24, 24] (32+64)
        dec3_out = self.dec3(dec3_in, time_emb, age_emb)  # [B, 32, 24, 24, 24]
        
        up2_out = self.up2(dec3_out)  # [B, 16, 48, 48, 48]
        if up2_out.shape[2:] != enc2_out.shape[2:]:
            up2_out = F.interpolate(up2_out, size=enc2_out.shape[2:], mode='trilinear', align_corners=False)
        dec2_in = torch.cat([up2_out, enc2_out], dim=1)  # [B, 48, 48, 48, 48] (16+32)
        dec2_out = self.dec2(dec2_in, time_emb, age_emb)  # [B, 16, 48, 48, 48]
        
        up1_out = self.up1(dec2_out)  # [B, 16, 96, 96, 96]
        if up1_out.shape[2:] != enc1_out.shape[2:]:
            up1_out = F.interpolate(up1_out, size=enc1_out.shape[2:], mode='trilinear', align_corners=False)
        dec1_in = torch.cat([up1_out, enc1_out], dim=1)  # [B, 32, 96, 96, 96] (16+16)
        dec1_out = self.dec1(dec1_in, time_emb, age_emb)  # [B, 16, 96, 96, 96]
        
        return self.final_conv(dec1_out)  # [B, 1, 96, 96, 96]


class BrainDiffusionTrainer:
    """
    Training pipeline for brain age diffusion model.
    
    This class handles the training process for the diffusion model, including
    noise scheduling, forward diffusion process, and sampling. It implements
    the DDPM (Denoising Diffusion Probabilistic Models) framework adapted for
    3D brain imaging with age conditioning.
    
    Args:
        model: The diffusion model to train
        noise_steps (int): Number of diffusion steps
        beta_start (float): Starting value for noise schedule
        beta_end (float): Ending value for noise schedule
    """
    
    def __init__(self, model, noise_steps=200, beta_start=1e-4, beta_end=0.02):
        self.model = model
        self.noise_steps = noise_steps
        
        # Define beta schedule
        self.beta = torch.linspace(beta_start, beta_end, noise_steps)
        self.alpha = 1. - self.beta
        self.alpha_hat = torch.cumprod(self.alpha, dim=0)
        
    def noise_brain(self, x, t):
        """
        Add noise to brain scans according to the forward diffusion process.
        
        Args:
            x: Input brain scans [B, C, D, H, W]
            t: Timesteps [B]
            
        Returns:
            noisy_x: Noised brain scans
            epsilon: The noise that was added
        """
        # Ensure tensors are on the same device as input
        device = x.device
        self.alpha_hat = self.alpha_hat.to(device)
        
        sqrt_alpha_hat = torch.sqrt(self.alpha_hat[t])[:, None, None, None, None]
        sqrt_one_minus_alpha_hat = torch.sqrt(1 - self.alpha_hat[t])[:, None, None, None, None]
        epsilon = torch.randn_like(x)
        return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * epsilon, epsilon
    
    def sample_aged_brain(self, shape, target_age, device="cpu", num_steps=50):
        """
        Generate brain scan conditioned on target age using reverse diffusion.
        
        Args:
            shape: Shape of the brain volume to generate [B, C, D, H, W]
            target_age: Target age for conditioning
            device: Device to run sampling on
            num_steps: Number of denoising steps (fewer steps = faster sampling)
            
        Returns:
            Generated brain scan
        """
        with torch.no_grad():
            x = torch.randn(shape, device=device)
            
            # Ensure target_age is on the correct device
            if not isinstance(target_age, torch.Tensor):
                target_age = torch.tensor(target_age, device=device)
            else:
                target_age = target_age.to(device)
            
            # Move model tensors to device
            self.beta = self.beta.to(device)
            self.alpha = self.alpha.to(device)
            self.alpha_hat = self.alpha_hat.to(device)
            
            # Use fewer steps for faster sampling
            step_size = max(1, self.noise_steps // num_steps)
            
            for i in reversed(range(step_size, self.noise_steps, step_size)):
                # Ensure we don't exceed noise_steps bounds
                if i >= self.noise_steps:
                    i = self.noise_steps - 1
                    
                t = torch.full((shape[0],), i, device=device, dtype=torch.long)
                
                try:
                    predicted_noise = self.model(x, t, target_age)
                except Exception as e:
                    print(f"Error in diffusion model forward pass at step {i}: {e}")
                    break
                
                # Ensure predicted noise has correct shape
                if predicted_noise.shape != x.shape:
                    print(f"Shape mismatch in sampling: predicted {predicted_noise.shape}, x {x.shape}")
                    break
                
                alpha = self.alpha[t][:, None, None, None, None]
                alpha_hat = self.alpha_hat[t][:, None, None, None, None]
                beta = self.beta[t][:, None, None, None, None]
                
                if i > step_size:
                    noise = torch.randn_like(x)
                else:
                    noise = torch.zeros_like(x)
                    
                x = 1 / torch.sqrt(alpha) * (x - ((1 - alpha) / (torch.sqrt(1 - alpha_hat))) * predicted_noise) + torch.sqrt(beta) * noise
            
            return torch.clamp(x, 0, 1)