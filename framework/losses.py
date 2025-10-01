"""
Loss Functions for 3D Brain Age Prediction

This module contains the loss function implementations:
- ContrastiveBrainAgeLoss: Combined regression and contrastive loss
  with age-aware weighting and robust error handling

The loss function supports dynamic weighting, ablation studies,
and numerical stability features for reliable training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
import numpy as np


class ContrastiveBrainAgeLoss(nn.Module):
    """
    Defines the ContrastiveBrainAgeLoss class for combined regression and contrastive loss in neural networks.

    This class implements a composite loss function that includes primary regression losses
    (L1 and/or L2) and an optional contrastive loss used for age-aware tasks. The contrastive
    loss applies Gaussian weighting to embeddings based on pairwise differences in age and
    is designed for use in neural networks where both predictive accuracy and embedding richness
    are important.

    Attributes:
        temperature (float): Temperature parameter for contrastive learning.
        alpha_start (float): Initial weight for the contrastive loss.
        alpha_end (float): Final weight for the contrastive loss after warmup.
        age_sigma (float): Scale parameter for Gaussian kernel in age-based weighting.
        ablation_config (Optional): Configuration object to enable or disable specific loss components.
        l1_loss (Optional[nn.L1Loss]): Instance of L1 loss function (enabled based on ablation_config).
        l2_loss (Optional[nn.MSELoss]): Instance of L2 loss function (enabled based on ablation_config).
        current_alpha (float): Current contrastive loss weight (dynamically updated).
        use_contrastive (bool): Indicates if contrastive loss is enabled.
    """

    def __init__(self, temperature=0.1, alpha_start=0.2, alpha_end=0.05, age_sigma=5.0, ablation_config=None):
        super().__init__()
        self.ablation_config = ablation_config

        # Primary losses
        use_l1 = ablation_config is None or ablation_config.use_l1_loss
        use_l2 = ablation_config is None or ablation_config.use_l2_loss

        self.l1_loss = nn.L1Loss() if use_l1 else None
        self.l2_loss = nn.MSELoss() if use_l2 else None

        # Contrastive learning parameters
        self.temperature = temperature
        self.alpha_start = alpha_start
        self.alpha_end = alpha_end
        self.age_sigma = age_sigma
        self.current_alpha = alpha_start

        # Check if contrastive loss is enabled
        self.use_contrastive = ablation_config is None or ablation_config.use_contrastive_loss

    def compute_contrastive_loss(self, embeddings, ages):
        """Compute contrastive loss with age-aware weighting and NaN protection"""
        batch_size = embeddings.size(0)

        if batch_size < 2:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        try:
            # Check for NaN in inputs
            if torch.isnan(embeddings).any() or torch.isnan(ages).any():
                return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

            # Normalize embeddings for cosine similarity with stability
            embedding_norm = torch.norm(embeddings, p=2, dim=1, keepdim=True)
            embedding_norm = torch.clamp(embedding_norm, min=1e-8)  # Prevent division by zero
            z = embeddings / embedding_norm

            # Compute pairwise cosine similarity
            similarity_matrix = torch.matmul(z, z.T) / self.temperature

            # Check for NaN in similarity matrix
            if torch.isnan(similarity_matrix).any():
                return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

            # Compute age-based weights using Gaussian kernel
            age_diff = (ages.unsqueeze(1) - ages.unsqueeze(0)).abs()
            age_weights = torch.exp(-(age_diff ** 2) / (2 * self.age_sigma ** 2))

            # Apply age weights to similarity matrix
            weighted_similarity = similarity_matrix * age_weights

            # Add small diagonal term for numerical stability
            eye = torch.eye(batch_size, device=embeddings.device)
            weighted_similarity = weighted_similarity + eye * 1e-6

            # Create labels for InfoNCE
            labels = torch.arange(batch_size, device=embeddings.device)

            # Compute InfoNCE loss with error handling
            contrastive_loss = F.cross_entropy(weighted_similarity, labels)

            # Final NaN check
            if torch.isnan(contrastive_loss):
                return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

            return contrastive_loss

        except Exception as e:
            # Fallback to zero loss if anything goes wrong
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

    def forward(self, predictions, targets, embeddings=None):
        """
        Compute combined regression and contrastive loss

        Args:
            predictions: Model outputs dictionary with 'age_pred'
            targets: Ground truth ages (normalized)
            embeddings: Feature embeddings from the model
        """
        age_pred = predictions['age_pred'].squeeze()

        if age_pred.device != targets.device:
            targets = targets.to(age_pred.device)

        # Primary regression losses
        regression_loss = 0
        loss_info = {}

        if self.l1_loss is not None:
            l1 = self.l1_loss(age_pred, targets)
            regression_loss += l1
            loss_info['l1_loss'] = l1.item()
        else:
            loss_info['l1_loss'] = 0.0

        if self.l2_loss is not None:
            l2 = self.l2_loss(age_pred, targets)
            regression_loss += 0.1 * l2
            loss_info['l2_loss'] = l2.item()
        else:
            loss_info['l2_loss'] = 0.0

        # Fallback to L1 if both are disabled
        if self.l1_loss is None and self.l2_loss is None:
            l1 = F.l1_loss(age_pred, targets)
            regression_loss = l1
            loss_info['l1_loss'] = l1.item()

        # Contrastive loss (if enabled and embeddings provided)
        contrastive_loss = torch.tensor(0.0, device=age_pred.device)
        if self.use_contrastive and embeddings is not None and embeddings.size(0) > 1:
            contrastive_loss = self.compute_contrastive_loss(embeddings, targets)

        loss_info['contrastive_loss'] = contrastive_loss.item()
        loss_info['regression_loss'] = regression_loss.item()

        # Combined loss with dynamic alpha
        if self.use_contrastive:
            total_loss = regression_loss + self.current_alpha * contrastive_loss
        else:
            total_loss = regression_loss

        loss_info['total_loss'] = total_loss.item()

        return total_loss, loss_info

    def update_alpha(self, epoch, warmup_epochs):
        """Update contrastive loss weight dynamically"""
        if epoch < warmup_epochs:
            # Linear annealing from alpha_start to alpha_end
            progress = epoch / warmup_epochs
            self.current_alpha = self.alpha_start * (1 - progress) + self.alpha_end * progress
        else:
            self.current_alpha = self.alpha_end 