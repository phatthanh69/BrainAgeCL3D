
"""
3D ResNet Brain Age Prediction Framework

This package provides a comprehensive, modular framework for brain age prediction
using 3D ResNet architectures with contrastive learning and diffusion-based augmentation.

Key Components:
- config: Configuration classes for data, model, training, and ablation studies
- diffusion: DDPM-based diffusion model for synthetic brain generation
- models: 3D ResNet architecture with SE blocks and attention mechanisms
- data: Data processing, augmentation, and dataset management
- losses: Contrastive loss with age-aware weighting
- trainer: Complete training pipeline with SWA and monitoring
- evaluation: Model evaluation with robust loading and comprehensive metrics
- visualization: Extensive visualization capabilities
- utils: Utility functions for data handling
- main: Entry point and ablation study execution

Example Usage:
    from framework import run_brain_age_training, AblationConfig
    
    # Basic training
    ablation_config = AblationConfig.create_preset("full_model")
    trainer, model_path = run_brain_age_training(ablation_config)
    
    # Evaluation
    from framework import evaluate_model
    results = evaluate_model(model_path)
"""

__version__ = "1.0.0"
__author__ = "Brain Age Prediction Framework"

# Configuration classes
from .config import DataConfig, ModelConfig, TrainingConfig

# Core model components
from .models import BrainAge3DNet, ResNet3DBackbone, SEBlock
from .diffusion import BrainAgeDiffusionModel, BrainDiffusionTrainer
from .losses import ContrastiveBrainAgeLoss

# Data handling
from .data import BrainAgeDataset, FastPreprocessor, DataAugmentation3D

# Training and evaluation
from .trainer import BrainAgeTrainer
from .evaluation import evaluate_model, run_comprehensive_evaluation, load_model_with_fallback

# Visualization
from .visualization import (
    create_visualizations, 
    create_training_progress_visualization,
    create_component_impact_visualization,
    create_bootstrap_confidence_visualization,
    create_attention_heatmap_visualization
)

# Main functions and utilities
from .main import run_brain_age_training, run_ablation_study, AblationConfig, demo_visualizations
from .utils import create_data_loaders, load_demographics, create_data_splits

__all__ = [
    # Configuration
    'DataConfig', 'ModelConfig', 'TrainingConfig', 'AblationConfig',
    
    # Models
    'BrainAge3DNet', 'ResNet3DBackbone', 'SEBlock',
    'BrainAgeDiffusionModel', 'BrainDiffusionTrainer',
    
    # Loss functions
    'ContrastiveBrainAgeLoss',
    
    # Data handling
    'BrainAgeDataset', 'FastPreprocessor', 'DataAugmentation3D',
    
    # Training and evaluation
    'BrainAgeTrainer', 'evaluate_model', 'run_comprehensive_evaluation', 'load_model_with_fallback',
    
    # Visualization
    'create_visualizations', 'create_training_progress_visualization',
    'create_component_impact_visualization', 'create_bootstrap_confidence_visualization',
    'create_attention_heatmap_visualization',
    
    # Main functions
    'run_brain_age_training', 'run_ablation_study', 'demo_visualizations',
    
    # Utilities
    'create_data_loaders', 'load_demographics', 'create_data_splits'
]