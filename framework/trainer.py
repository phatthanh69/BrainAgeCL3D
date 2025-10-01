"""
Brain Age Trainer Module

This module contains the comprehensive training logic for brain age prediction models,
including support for contrastive learning, diffusion-based augmentation, mixup,
gradient monitoring, and stochastic weight averaging (SWA).
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader
import numpy as np
import time
from collections import defaultdict
from tqdm import tqdm

from .config import DataConfig, ModelConfig, TrainingConfig
from .models import BrainAge3DNet
from .diffusion import BrainAgeDiffusionModel, BrainDiffusionTrainer
from .losses import ContrastiveBrainAgeLoss
from .utils import create_data_loaders, worker_init_fn
from .data import BrainAgeDataset

# Global constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DISABLE_DIFFUSION_FOR_DEBUG = False


class BrainAgeTrainer:
    """
    Manages the training of a 3D neural network for brain age prediction.

    The BrainAgeTrainer class is designed to facilitate the training process of a BrainAge
    3D neural network model. It supports various features such as warm-up schedules,
    stochastic weight averaging (SWA), gradient monitoring, and the application of
    mixup augmentation, providing tools to enhance stability and performance during
    training.
    """

    def __init__(self, model_config, training_config, ablation_config=None):
        self.model_config = model_config
        self.training_config = training_config
        self.ablation_config = ablation_config

        # Initialize model with ablation config
        self.model = BrainAge3DNet(model_config, ablation_config).to(DEVICE)
        
        # Initialize diffusion model if enabled
        self.diffusion_model = None
        self.diffusion_trainer = None
        if ablation_config and ablation_config.use_diffusion_augmentation:
            data_config = DataConfig()
            self.diffusion_model = BrainAgeDiffusionModel(
                input_dim=data_config.TARGET_SIZE,
                age_range=data_config.DIFFUSION_AGE_RANGE
            ).to(DEVICE)
            self.diffusion_trainer = BrainDiffusionTrainer(self.diffusion_model)
            self.diffusion_trainer.beta = self.diffusion_trainer.beta.to(DEVICE)
            self.diffusion_trainer.alpha = self.diffusion_trainer.alpha.to(DEVICE)
            self.diffusion_trainer.alpha_hat = self.diffusion_trainer.alpha_hat.to(DEVICE)
            
            # Initialize diffusion optimizer
            self.diffusion_optimizer = optim.Adam(
                self.diffusion_model.parameters(),
                lr=training_config.LEARNING_RATE * 0.5,  # Lower LR for diffusion
                weight_decay=training_config.WEIGHT_DECAY
            )

        # Loss and optimizer
        self.criterion = ContrastiveBrainAgeLoss(
            temperature=training_config.CONTRASTIVE_TEMPERATURE,
            alpha_start=training_config.CONTRASTIVE_ALPHA_START,
            alpha_end=training_config.CONTRASTIVE_ALPHA_END,
            age_sigma=training_config.CONTRASTIVE_AGE_SIGMA,
            ablation_config=ablation_config
        )
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=training_config.LEARNING_RATE,
            weight_decay=training_config.WEIGHT_DECAY,
            eps=1e-8
        )

        # SWA setup - start at 60% of total epochs
        self.swa_model = AveragedModel(self.model)
        self.swa_start = int(training_config.MAX_EPOCHS * 0.6)
        self.use_swa = True
        print(f"SWA will start at epoch {self.swa_start + 1} (60% of {training_config.MAX_EPOCHS} epochs)")

        # Enhanced scheduler - use CosineAnnealingLR with warm-up
        self.warmup_epochs = training_config.WARMUP_EPOCHS
        if training_config.SCHEDULER_TYPE == 'cosine':
            # CosineAnnealingLR for smooth down
            self.warmup_scheduler = self._create_warmup_scheduler()
            self.main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=training_config.MAX_EPOCHS, eta_min=1e-7
            )
            # SWA scheduler
            self.swa_scheduler = SWALR(self.optimizer, swa_lr=1e-6, anneal_epochs=1)
            self.use_step_scheduler = False
        elif training_config.SCHEDULER_TYPE == 'onecycle':
            total_steps = training_config.MAX_EPOCHS * 100  # Estimate steps per epoch
            self.scheduler = optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=training_config.MAX_LR,
                total_steps=total_steps,
                pct_start=0.3,  # 30% ramp up
                div_factor=25,  # start_lr = max_lr / div_factor
                final_div_factor=1000  # min_lr = start_lr / final_div_factor
            )
            self.swa_scheduler = SWALR(self.optimizer, swa_lr=1e-6, anneal_epochs=1)
            self.use_step_scheduler = True
        else:
            # Fallback to cosine with warmup
            self.warmup_scheduler = self._create_warmup_scheduler()
            self.main_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=training_config.MAX_EPOCHS, eta_min=1e-7
            )
            self.swa_scheduler = SWALR(self.optimizer, swa_lr=1e-6, anneal_epochs=1)
            self.use_step_scheduler = False

        # Mixed precision
        self.use_amp = model_config.USE_MIXED_PRECISION
        if self.use_amp:
            self.scaler = torch.cuda.amp.GradScaler()
        else:
            self.scaler = None

        # Training state
        self.best_val_mae = float('inf')
        self.patience_counter = 0
        self.epoch = 0

        # Enhanced monitoring
        self.gradient_norms = []
        self.loss_history = []
        self.val_mae_history = []
        self.gradient_stats = defaultdict(list)

    def _create_warmup_scheduler(self):
        """Create warm-up scheduler"""
        def warmup_lambda(epoch):
            if epoch < self.warmup_epochs:
                return (epoch + 1) / self.warmup_epochs
            return 1.0
        return optim.lr_scheduler.LambdaLR(self.optimizer, warmup_lambda)

    def _monitor_gradient_stats(self):
        """Monitor detailed gradient statistics"""
        total_norm = 0
        param_count = 0
        layer_norms = {}

        for name, param in self.model.named_parameters():
            if param.grad is not None:
                param_norm = param.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
                param_count += 1

                # Group by layer type
                layer_type = name.split('.')[0] if '.' in name else name
                if layer_type not in layer_norms:
                    layer_norms[layer_type] = []
                layer_norms[layer_type].append(param_norm.item())

        total_norm = total_norm ** (1. / 2)

        # Store statistics
        self.gradient_stats['total_norm'].append(total_norm)
        for layer, norms in layer_norms.items():
            self.gradient_stats[f'{layer}_mean'].append(np.mean(norms))
            self.gradient_stats[f'{layer}_max'].append(np.max(norms))

        return total_norm

    def _monitor_training_stability(self, grad_norm, current_loss):
        """Monitor training stability with enhanced logging"""
        self.gradient_norms.append(grad_norm)
        self.loss_history.append(current_loss)

        # Detailed gradient analysis
        detailed_norm = self._monitor_gradient_stats()

        # Warning thresholds - check config for whether to show warnings
        warning_threshold = self.training_config.GRADIENT_WARNING_THRESHOLD
        if self.training_config.SHOW_GRADIENT_WARNINGS and grad_norm > warning_threshold:
            print(f"Warning: Large gradient norm: {grad_norm:.4f}")

        # Check for gradient explosion - check config for whether to show critical warnings
        critical_threshold = self.training_config.GRADIENT_CRITICAL_THRESHOLD
        if self.training_config.SHOW_GRADIENT_CRITICAL and grad_norm > critical_threshold:
            print(f"CRITICAL: Gradient explosion detected! Norm: {grad_norm:.4f}")

        # Monitor gradient variance
        if self.training_config.SHOW_GRADIENT_WARNINGS and len(self.gradient_norms) >= 10:
            recent_norms = self.gradient_norms[-10:]
            grad_std = np.std(recent_norms)
            if grad_std > 5.0:
                print(f"Warning: High gradient variance: {grad_std:.4f}")

        return detailed_norm

    def _get_total_grad_norm(self):
        """Calculate total gradient norm before clipping"""
        total_norm = 0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** (1. / 2)
        return total_norm

    def train_diffusion_model(self, volumes, ages, num_steps=5):
        """Train diffusion model for a few steps"""
        if self.diffusion_model is None or DISABLE_DIFFUSION_FOR_DEBUG:
            return 0.0
            
        try:
            total_loss = 0.0
            self.diffusion_model.train()
            
            for _ in range(num_steps):
                # Sample random timesteps
                t = torch.randint(0, self.diffusion_trainer.noise_steps, (volumes.size(0),), device=volumes.device)
                
                # Add noise to volumes
                noisy_volumes, noise = self.diffusion_trainer.noise_brain(volumes, t)
                
                # Predict noise
                self.diffusion_optimizer.zero_grad()
                predicted_noise = self.diffusion_model(noisy_volumes, t, ages)
                
                # Ensure shapes match
                if predicted_noise.shape != noise.shape:
                    print(f"Shape mismatch in diffusion: predicted {predicted_noise.shape}, target {noise.shape}")
                    return 0.0
                
                # Compute loss
                diffusion_loss = F.mse_loss(predicted_noise, noise)
                
                # Check for NaN loss
                if torch.isnan(diffusion_loss):
                    print("NaN detected in diffusion loss, skipping step")
                    return 0.0
                    
                diffusion_loss.backward()
                
                # Clip gradients for diffusion model
                torch.nn.utils.clip_grad_norm_(self.diffusion_model.parameters(), 1.0)
                
                self.diffusion_optimizer.step()
                total_loss += diffusion_loss.item()
                
            return total_loss / num_steps
            
        except Exception as e:
            print(f"Warning: Diffusion training failed: {e}")
            import traceback
            traceback.print_exc()
            return 0.0

    def generate_diffusion_augmentation(self, batch_size, target_ages):
        """Generate synthetic brain volumes using diffusion model"""
        if self.diffusion_model is None or not self.model.training or DISABLE_DIFFUSION_FOR_DEBUG:
            return None
            
        try:
            self.diffusion_model.eval()
            data_config = DataConfig()
            
            with torch.no_grad():
                synthetic_volumes = self.diffusion_trainer.sample_aged_brain(
                    shape=(batch_size, 1, *data_config.TARGET_SIZE),
                    target_age=target_ages,
                    device=target_ages.device,  # Use device from target_ages
                    num_steps=data_config.DIFFUSION_SAMPLE_STEPS
                )
            
            self.diffusion_model.train()
            return synthetic_volumes
            
        except Exception as e:
            print(f"Warning: Diffusion generation failed: {e}")
            self.diffusion_model.train()  # Ensure model is back in training mode
            return None

    def apply_mixup(self, volumes, ages):
        """Apply mixup augmentation in volume space with warm-up"""
        # Check ablation config
        if self.ablation_config and not self.ablation_config.use_mixup:
            return volumes, ages, None

        # Mixup warm-up: only start after 5 epochs
        if self.epoch < 5:
            return volumes, ages, None

        # Use reduced probability from DataConfig
        data_config = DataConfig()
        if torch.rand(1).item() > data_config.MIXUP_PROB:
            return volumes, ages, None

        batch_size = volumes.size(0)
        if batch_size < 2:
            return volumes, ages, None

        # Sample lambda from Beta distribution with reduced alpha
        lam = np.random.beta(data_config.MIXUP_ALPHA, data_config.MIXUP_ALPHA)

        # Random permutation for mixing
        indices = torch.randperm(batch_size).to(volumes.device)

        # Mix volumes and targets
        mixed_volumes = lam * volumes + (1 - lam) * volumes[indices]
        mixed_ages = lam * ages + (1 - lam) * ages[indices]

        return mixed_volumes, mixed_ages, (lam, indices, ages)

    def train_epoch(self, train_loader):
        """Train for one epoch with enhanced augmentations"""
        self.model.train()
        epoch_metrics = defaultdict(list)

        # Update contrastive loss weight
        self.criterion.update_alpha(self.epoch, self.training_config.CONTRASTIVE_WARMUP_EPOCHS)

        pbar = tqdm(train_loader, desc=f'Epoch {self.epoch+1:2d} - Training')

        for batch_idx, batch in enumerate(pbar):
            volumes = batch['volume'].to(DEVICE, non_blocking=True, dtype=torch.float32)
            ages = batch['age'].to(DEVICE, non_blocking=True)
            
            # Train diffusion model on real data (if enabled)
            diffusion_loss = 0.0
            if (self.ablation_config and self.ablation_config.use_diffusion_augmentation 
                and self.diffusion_model is not None):
                diffusion_loss = self.train_diffusion_model(volumes, ages, num_steps=3)
            
            # Apply diffusion augmentation (if enabled and probabilistically)
            if (self.ablation_config and self.ablation_config.use_diffusion_augmentation 
                and self.diffusion_model is not None and self.epoch > 2):  # Start after warmup
                data_config = DataConfig()
                if torch.rand(1).item() < data_config.DIFFUSION_AUG_PROB:
                    # Generate synthetic volumes at different ages
                    batch_size = volumes.size(0)
                    # Sample ages around the current batch ages
                    age_offset = torch.randint(-3, 4, (batch_size,), device=DEVICE)
                    synthetic_ages = torch.clamp(ages + age_offset, 
                                               data_config.DIFFUSION_AGE_RANGE[0], 
                                               data_config.DIFFUSION_AGE_RANGE[1])
                    
                    synthetic_volumes = self.generate_diffusion_augmentation(batch_size, synthetic_ages)
                    
                    if synthetic_volumes is not None:
                        # Combine real and synthetic data
                        volumes = torch.cat([volumes, synthetic_volumes], dim=0)
                        ages = torch.cat([ages, synthetic_ages], dim=0)

            # Apply mixup augmentation
            volumes, ages, mixup_info = self.apply_mixup(volumes, ages)

            # Forward pass
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    outputs = self.model(volumes)
                    # Early NaN check in outputs
                    if torch.isnan(outputs['age_pred']).any() or torch.isnan(outputs['features']).any():
                        print(f"NaN detected in forward at batch {batch_idx}, skipping step")
                        self.optimizer.zero_grad()
                        continue
                    normalized_ages = torch.tensor([
                        self.model_config.normalize_age(age.item()) for age in ages
                    ], device=DEVICE, dtype=torch.float32)
                    loss, loss_info = self.criterion(outputs, normalized_ages, outputs['features'])
            else:
                outputs = self.model(volumes)
                # Early NaN check in outputs
                if torch.isnan(outputs['age_pred']).any() or torch.isnan(outputs['features']).any():
                    print(f"NaN detected in forward at batch {batch_idx}, skipping step")
                    self.optimizer.zero_grad()
                    continue
                normalized_ages = torch.tensor([
                    self.model_config.normalize_age(age.item()) for age in ages
                ], device=DEVICE, dtype=torch.float32)
                loss, loss_info = self.criterion(outputs, normalized_ages, outputs['features'])

            # Check for NaN
            if torch.isnan(loss):
                continue

            # Backward pass
            loss = loss / self.training_config.ACCUMULATE_GRAD_BATCHES

            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # Gradient step with enhanced monitoring
            if (batch_idx + 1) % self.training_config.ACCUMULATE_GRAD_BATCHES == 0:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)

                    # Monitor pre-clip gradient norm
                    pre_clip_norm = self._get_total_grad_norm()

                    # Apply gradient clipping with GPU optimization
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.training_config.GRADIENT_CLIP_VALUE,
                        foreach=True  # GPU-side fusion for PyTorch 2.6
                    )

                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    # Monitor pre-clip gradient norm
                    pre_clip_norm = self._get_total_grad_norm()

                    # Apply gradient clipping with GPU optimization
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), 
                        self.training_config.GRADIENT_CLIP_VALUE,
                        foreach=True  # GPU-side fusion for PyTorch 2.6
                    )
                    self.optimizer.step()

                # Enhanced monitoring with pre-clip norm
                self._monitor_training_stability(pre_clip_norm, 
                                               loss.item() * self.training_config.ACCUMULATE_GRAD_BATCHES)
                self.optimizer.zero_grad()

                # Step scheduler if using OneCycleLR
                if hasattr(self, 'use_step_scheduler') and self.use_step_scheduler:
                    self.scheduler.step()

            # Calculate metrics
            with torch.no_grad():
                predictions = outputs['age_pred'].squeeze()
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        denorm_preds = torch.tensor([
                            self.model_config.denormalize_age(pred.item()) for pred in predictions
                        ], device=DEVICE, dtype=torch.float32)
                else:
                    denorm_preds = torch.tensor([
                        self.model_config.denormalize_age(pred.item()) for pred in predictions
                    ], device=DEVICE, dtype=torch.float32)

                ages_gpu = ages.to(DEVICE)
                mae = torch.mean(torch.abs(denorm_preds - ages_gpu)).item()
                mse = torch.mean((denorm_preds - ages_gpu) ** 2).item()

                epoch_metrics['loss'].append(loss.item() * self.training_config.ACCUMULATE_GRAD_BATCHES)
                epoch_metrics['mae'].append(mae)
                epoch_metrics['mse'].append(mse)

                for key, value in loss_info.items():
                    epoch_metrics[key].append(value)
                
                # Add diffusion loss if applicable
                if diffusion_loss > 0:
                    epoch_metrics['diffusion_loss'].append(diffusion_loss)

            # Update progress
            if batch_idx % self.training_config.LOG_FREQUENCY == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                postfix_dict = {
                    'Loss': f"{epoch_metrics['loss'][-1]:.4f}",
                    'MAE': f"{epoch_metrics['mae'][-1]:.2f}y",
                    'LR': f"{current_lr:.1e}"
                }

                # Add contrastive loss if available
                if 'contrastive_loss' in epoch_metrics and len(epoch_metrics['contrastive_loss']) > 0:
                    postfix_dict['ContrL'] = f"{epoch_metrics['contrastive_loss'][-1]:.3f}"
                    postfix_dict['α'] = f"{self.criterion.current_alpha:.3f}"
                
                # Add diffusion loss if available
                if 'diffusion_loss' in epoch_metrics and len(epoch_metrics['diffusion_loss']) > 0:
                    postfix_dict['DiffL'] = f"{epoch_metrics['diffusion_loss'][-1]:.3f}"

                pbar.set_postfix(postfix_dict)

        return {key: np.mean(values) for key, values in epoch_metrics.items()}

    def validate_epoch(self, val_loader):
        """Validate for one epoch with robust NaN handling"""
        self.model.eval()
        epoch_metrics = defaultdict(list)
        all_predictions = []
        all_targets = []

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Epoch {self.epoch+1:2d} - Validation')

            for batch_idx, batch in enumerate(pbar):
                try:
                    volumes = batch['volume'].to(DEVICE, non_blocking=True, dtype=torch.float32)
                    ages = batch['age'].to(DEVICE, non_blocking=True)

                    # Forward pass
                    if self.use_amp:
                        with torch.cuda.amp.autocast():
                            outputs = self.model(volumes)
                    else:
                        outputs = self.model(volumes)

                    # Skip if NaN detected
                    if torch.isnan(outputs['age_pred']).any() or torch.isnan(outputs['features']).any():
                        print(f"NaN detected in validation batch {batch_idx}, skipping")
                        continue

                    # Normalize ages and compute loss
                    normalized_ages = torch.tensor([
                        self.model_config.normalize_age(age.item()) for age in ages
                    ], device=DEVICE, dtype=torch.float32)
                    
                    loss, loss_info = self.criterion(outputs, normalized_ages, outputs['features'])

                    # Skip if loss is NaN
                    if torch.isnan(loss):
                        print(f"NaN loss in validation batch {batch_idx}, skipping")
                        continue

                    # Calculate metrics
                    predictions = outputs['age_pred'].squeeze()
                    denorm_preds = torch.tensor([
                        self.model_config.denormalize_age(pred.item()) for pred in predictions
                    ], device=DEVICE, dtype=torch.float32)

                    ages_gpu = ages.to(DEVICE)
                    mae = torch.mean(torch.abs(denorm_preds - ages_gpu)).item()
                    mse = torch.mean((denorm_preds - ages_gpu) ** 2).item()

                    epoch_metrics['loss'].append(loss.item())
                    epoch_metrics['mae'].append(mae)
                    epoch_metrics['mse'].append(mse)

                    for key, value in loss_info.items():
                        epoch_metrics[key].append(value)

                    # Store predictions for analysis
                    all_predictions.extend(denorm_preds.cpu().numpy())
                    all_targets.extend(ages.cpu().numpy())

                    # Update progress
                    pbar.set_postfix({
                        'Val Loss': f"{epoch_metrics['loss'][-1]:.4f}",
                        'Val MAE': f"{epoch_metrics['mae'][-1]:.2f}y"
                    })

                except Exception as e:
                    print(f"Error in validation batch {batch_idx}: {e}")
                    continue

        # Calculate overall metrics
        if epoch_metrics['mae']:
            avg_metrics = {key: np.mean(values) for key, values in epoch_metrics.items()}
            
            # Store validation MAE history
            self.val_mae_history.append(avg_metrics['mae'])
            
            return avg_metrics
        else:
            print("Warning: No valid validation batches processed")
            return {'mae': float('inf'), 'loss': float('inf')}

    def validate_epoch_swa(self, val_loader):
        """Validate using SWA model"""
        if not self.use_swa:
            return self.validate_epoch(val_loader)
            
        # Temporarily switch to SWA model
        original_model = self.model
        self.model = self.swa_model
        
        try:
            results = self.validate_epoch(val_loader)
            return results
        finally:
            # Restore original model
            self.model = original_model

    def train(self, train_loader, val_loader):
        """Main training loop with comprehensive monitoring"""
        print("Starting training...")
        print(f"Device: {DEVICE}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Mixed precision: {self.use_amp}")
        print(f"SWA enabled: {self.use_swa}")
        print()

        start_time = time.time()
        self.best_model_path = f'best_brain_age_model_{self.ablation_config.experiment_name if self.ablation_config else "main"}.pth'

        for epoch in range(self.training_config.MAX_EPOCHS):
            self.epoch = epoch
            epoch_start_time = time.time()

            # Training phase
            train_metrics = self.train_epoch(train_loader)

            # Learning rate scheduling
            if not hasattr(self, 'use_step_scheduler') or not self.use_step_scheduler:
                if epoch < self.warmup_epochs:
                    self.warmup_scheduler.step()
                else:
                    self.main_scheduler.step()

            # Validation phase
            if epoch % self.training_config.EVAL_FREQUENCY == 0:
                if self.use_swa and epoch >= self.swa_start:
                    # Update SWA model
                    self.swa_model.update_parameters(self.model)
                    # Validate with SWA model
                    val_metrics = self.validate_epoch_swa(val_loader)
                    
                    # Update SWA scheduler
                    self.swa_scheduler.step()
                else:
                    val_metrics = self.validate_epoch(val_loader)

                # Early stopping and best model saving
                current_val_mae = val_metrics['mae']
                if current_val_mae < self.best_val_mae:
                    self.best_val_mae = current_val_mae
                    self.patience_counter = 0
                    
                    # Save best model with metadata
                    save_dict = {
                        'model_state_dict': self.swa_model.state_dict() if (self.use_swa and epoch >= self.swa_start) else self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'epoch': epoch,
                        'best_val_mae': self.best_val_mae,
                        'model_config': self.model_config.__dict__,
                        'training_config': self.training_config.__dict__,
                    }
                    
                    if self.ablation_config:
                        save_dict['ablation_config'] = self.ablation_config.__dict__
                        save_dict['experiment_name'] = self.ablation_config.experiment_name
                    
                    torch.save(save_dict, self.best_model_path)
                    print(f"New best model saved: {self.best_model_path} (MAE: {current_val_mae:.2f})")
                else:
                    self.patience_counter += 1

                # Print epoch summary
                epoch_time = time.time() - epoch_start_time
                current_lr = self.optimizer.param_groups[0]['lr']
                
                print(f"Epoch {epoch+1:3d}/{self.training_config.MAX_EPOCHS} "
                      f"- Train Loss: {train_metrics['loss']:.4f}, Train MAE: {train_metrics['mae']:.2f}y "
                      f"- Val Loss: {val_metrics['loss']:.4f}, Val MAE: {val_metrics['mae']:.2f}y "
                      f"- LR: {current_lr:.1e} - Time: {epoch_time:.1f}s")

                # Early stopping check
                if self.patience_counter >= self.training_config.PATIENCE:
                    print(f"Early stopping triggered after {epoch+1} epochs")
                    break

        # Final SWA update if applicable
        if self.use_swa and self.epoch >= self.swa_start:
            print("Performing final SWA model update...")
            self.swa_model.update_parameters(self.model)
            
            # Save final SWA model
            final_swa_path = f'final_swa_model_{self.ablation_config.experiment_name if self.ablation_config else "main"}.pth'
            torch.save({
                'model_state_dict': self.swa_model.state_dict(),
                'epoch': self.epoch,
                'experiment_name': self.ablation_config.experiment_name if self.ablation_config else 'main'
            }, final_swa_path)
            print(f"Final SWA model saved: {final_swa_path}")

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time/60:.1f} minutes")
        print(f"Best validation MAE: {self.best_val_mae:.2f} years")

        # Print gradient statistics summary
        self.print_gradient_statistics()

    def print_gradient_statistics(self):
        """Print comprehensive gradient statistics"""
        if not self.gradient_norms:
            return
            
        print(f"\n{'='*50}")
        print("GRADIENT STATISTICS SUMMARY")
        print(f"{'='*50}")
        
        grad_norms = np.array(self.gradient_norms)
        print(f"Total gradient steps: {len(grad_norms)}")
        print(f"Mean gradient norm: {np.mean(grad_norms):.4f}")
        print(f"Std gradient norm: {np.std(grad_norms):.4f}")
        print(f"Max gradient norm: {np.max(grad_norms):.4f}")
        print(f"Min gradient norm: {np.min(grad_norms):.4f}")
        
        # Count warning episodes
        warning_threshold = self.training_config.GRADIENT_WARNING_THRESHOLD
        critical_threshold = self.training_config.GRADIENT_CRITICAL_THRESHOLD
        warning_count = np.sum(grad_norms > warning_threshold)
        critical_count = np.sum(grad_norms > critical_threshold)
        
        print(f"Gradient warnings (>{warning_threshold}): {warning_count} ({warning_count/len(grad_norms)*100:.1f}%)")
        print(f"Critical episodes (>{critical_threshold}): {critical_count} ({critical_count/len(grad_norms)*100:.1f}%)")

    def analyze_embedding_quality(self, data_loader, num_batches=5):
        """Analyze quality of learned embeddings"""
        print(f"\n{'='*50}")
        print("EMBEDDING QUALITY ANALYSIS")
        print(f"{'='*50}")
        
        self.model.eval()
        embeddings = []
        ages = []
        
        with torch.no_grad():
            for i, batch in enumerate(data_loader):
                if i >= num_batches:
                    break
                    
                volumes = batch['volume'].to(DEVICE, dtype=torch.float32)
                batch_ages = batch['age'].to(DEVICE)
                
                outputs = self.model(volumes)
                
                embeddings.append(outputs['features'].cpu().numpy())
                ages.append(batch_ages.cpu().numpy())
        
        if embeddings:
            embeddings = np.concatenate(embeddings, axis=0)
            ages = np.concatenate(ages, axis=0)
            
            # Basic statistics
            print(f"Embeddings shape: {embeddings.shape}")
            print(f"Age range: {ages.min():.1f} - {ages.max():.1f} years")
            print(f"Embedding mean: {embeddings.mean():.4f}")
            print(f"Embedding std: {embeddings.std():.4f}")
            
            # Embedding norm analysis
            norms = np.linalg.norm(embeddings, axis=1)
            print(f"Embedding norms - Mean: {norms.mean():.4f}, Std: {norms.std():.4f}") 