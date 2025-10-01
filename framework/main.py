"""
Main Module

This module serves as the entry point for brain age prediction training and evaluation.
It includes the main training function, comprehensive ablation study execution,
and demonstration functions extracted from the original file.
"""

import torch
import pandas as pd
import time
import os
from pathlib import Path

from .config import DataConfig, ModelConfig, TrainingConfig
from .trainer import BrainAgeTrainer
from .evaluation import evaluate_model, run_comprehensive_evaluation
from .visualization import create_visualizations, create_training_progress_visualization, create_bootstrap_confidence_visualization
from .utils import load_demographics, load_nifti_metadata, create_data_splits, create_data_loaders
from .data import BrainAgeDataset

# Global constants
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
INPUT_PATHS = {
    'nifti_dirs': [
        '/kaggle/input/oasis2-brain-scans/OASIS-2/disc1',
        '/kaggle/input/oasis2-brain-scans/OASIS-2/disc2',
        '/kaggle/input/oasis2-brain-scans/OASIS-2/disc3'
    ],
    'demographics_csv': '/kaggle/input/oasis2-brain-scans/OASIS-2/oasis_longitudinal.csv'
}


class AblationConfig:
    """
    Handles configuration for ablation studies in machine learning experiments.

    This class is designed to manage and customize various configurations for
    ablation studies used during experiments. It supports enabling and disabling
    specific components such as SE blocks, contrastive loss, data augmentation,
    and architectural enhancements. Additionally, it provides predefined presets
    for commonly used configurations, allowing for progressive or component-specific
    experiments.
    """

    def __init__(self, experiment_name="baseline"):
        self.experiment_name = experiment_name

        # Component flags
        self.use_se_blocks = True
        self.use_contrastive_loss = True
        self.use_mixup = True
        self.use_data_augmentation = True
        self.use_layernorm = True
        self.use_enhanced_initialization = True

        # Advanced augmentation flags
        self.use_spatial_augmentation = True
        self.use_intensity_augmentation = True
        self.use_diffusion_augmentation = True

        # Loss function flags
        self.use_l1_loss = True
        self.use_l2_loss = True

        # Architecture flags
        self.use_dropout = True
        self.use_batch_norm = True

        # Gradient monitoring flags
        self.show_gradient_warnings = False
        self.show_gradient_critical = False

    @classmethod
    def create_preset(cls, preset_name):
        """Create predefined ablation configurations"""
        config = cls(preset_name)

        if preset_name == "baseline":
            # Minimal baseline - no enhancements
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_diffusion_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "seblock_only":
            # Only SE blocks
            config.use_se_blocks = True
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "contrastive_only":
            # Only contrastive loss
            config.use_se_blocks = False
            config.use_contrastive_loss = True
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "mixup_only":
            # Only mixup augmentation
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = True
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "augmentation_only":
            # Only data augmentation
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = True
            config.use_spatial_augmentation = True
            config.use_intensity_augmentation = True
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "diffusion_only":
            # Only diffusion augmentation
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = True
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "architecture_only":
            # Only architecture improvements (LayerNorm, init) - disable enhanced init for fair comparison
            config.use_se_blocks = False
            config.use_contrastive_loss = False
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = True
            config.use_enhanced_initialization = False  # Disabled for fair comparison
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "full_model":
            # All components enabled
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = True
            config.use_data_augmentation = True
            config.use_layernorm = True
            config.use_enhanced_initialization = True
            config.use_spatial_augmentation = True
            config.use_intensity_augmentation = True
            config.use_diffusion_augmentation = True
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "progressive_1":
            # SE + Contrastive
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = False
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "progressive_2":
            # SE + Contrastive + Mixup
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = True
            config.use_data_augmentation = False
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_spatial_augmentation = False
            config.use_intensity_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        elif preset_name == "progressive_3":
            # SE + Contrastive + Mixup + Augmentation
            config.use_se_blocks = True
            config.use_contrastive_loss = True
            config.use_mixup = True
            config.use_data_augmentation = True
            config.use_spatial_augmentation = True
            config.use_intensity_augmentation = True
            config.use_layernorm = False
            config.use_enhanced_initialization = False
            config.use_diffusion_augmentation = False
            config.use_dropout = True
            config.use_batch_norm = True

        return config

    def get_output_dir(self):
        """Get output directory name based on experiment"""
        return f"ablation_{self.experiment_name}"

    def print_config(self):
        """Print current configuration"""
        print(f"Ablation Study: {self.experiment_name}")
        print(f"SE Blocks: {self.use_se_blocks}")
        print(f"Contrastive Loss: {self.use_contrastive_loss}")
        print(f"Mixup: {self.use_mixup}")
        print(f"Data Augmentation: {self.use_data_augmentation}")
        print(f"Spatial Augmentation: {self.use_spatial_augmentation}")
        print(f"Intensity Augmentation: {self.use_intensity_augmentation}")
        print(f"Diffusion Augmentation: {self.use_diffusion_augmentation}")
        print(f"LayerNorm: {self.use_layernorm}")
        print(f"Enhanced Init: {self.use_enhanced_initialization}")
        print(f"Dropout: {self.use_dropout}")
        print(f"Batch Norm: {self.use_batch_norm}")
        print(f"Show Gradient Warnings: {self.show_gradient_warnings}")
        print(f"Show Gradient Critical: {self.show_gradient_critical}")
        
    def get_architecture_summary(self):
        """Get a summary of architectural configurations for debugging"""
        return {
            'se_blocks': self.use_se_blocks,
            'contrastive_loss': self.use_contrastive_loss,
            'mixup': self.use_mixup,
            'data_augmentation': self.use_data_augmentation,
            'diffusion_augmentation': self.use_diffusion_augmentation,
            'layernorm': self.use_layernorm,
            'enhanced_init': self.use_enhanced_initialization
        }


def run_brain_age_training(ablation_config=None):
    """
    Run brain age training process with optional ablation configuration.

    This function sets up training, validation, and testing datasets, loads medical imaging
    metadata, initializes configurations, initializes and trains the Brain Age model using
    loaded data. It also provides optional integration of ablation configurations and
    analyzes embedding quality post-training.

    Parameters:
        ablation_config (Optional[AblationConfig]): Configuration object for ablation
            settings, enabling gradient monitoring and other experimental settings.

    Returns:
        Tuple[BrainAgeTrainer, str]: A tuple containing the trained BrainAgeTrainer object and
            the path to the best performing model.
    """

    # Initialize configurations
    data_config = DataConfig()
    model_config = ModelConfig()
    training_config = TrainingConfig()

    # Display training configuration
    print("=== TRAINING CONFIGURATION ===")
    print(f"Learning Rate:     {training_config.LEARNING_RATE:.2e}")
    print(f"Scheduler:         {training_config.SCHEDULER_TYPE.upper()}")
    print(f"Warm-up Epochs:    {training_config.WARMUP_EPOCHS}")
    print(f"Batch Size:        {training_config.BATCH_SIZE}")
    print(f"Gradient Clip:     {training_config.GRADIENT_CLIP_VALUE}")
    print(f"Max Epochs:        {training_config.MAX_EPOCHS}")
    print(f"Patience:          {training_config.PATIENCE}")

    if ablation_config:
        # Apply ablation config gradient monitoring settings to training config
        training_config.SHOW_GRADIENT_WARNINGS = ablation_config.show_gradient_warnings
        training_config.SHOW_GRADIENT_CRITICAL = ablation_config.show_gradient_critical

        print("\n=== ABLATION CONFIGURATION ===")
        ablation_config.print_config()

    print("=" * 31 + "\n")

    # Load or create data splits
    df_all_sessions = None  # Initialize the variable

    try:
        train_df = pd.read_csv('train_split_3d.csv')
        val_df   = pd.read_csv('val_split_3d.csv')
        test_df  = pd.read_csv('test_split_3d.csv')
        df_all_sessions = pd.concat([train_df, val_df, test_df], ignore_index=True)

    except FileNotFoundError:
        df_all_sessions = load_nifti_metadata()
        if len(df_all_sessions) == 0:
            df_all_sessions = load_demographics()
            if 'session' not in df_all_sessions.columns:
                df_all_sessions['session'] = 'MR1'
            if 'Visit' not in df_all_sessions.columns:
                df_all_sessions['Visit'] = 1

        train_df, val_df, test_df = create_data_splits(df_all_sessions)
        train_df.to_csv('train_split_3d.csv', index=False)
        val_df.to_csv('val_split_3d.csv',   index=False)
        test_df.to_csv('test_split_3d.csv',  index=False)

    print("Data Summary")
    print(f"Total sessions available: {len(df_all_sessions)}")
    print(f"   Train:      {len(train_df)} samples")
    print(f"   Validation: {len(val_df)} samples")
    print(f"   Test:       {len(test_df)} samples\n")

    # Check if real NIFTI data is being used
    from torch.utils.data import DataLoader
    sample_ds = BrainAgeDataset(
        dataframe=train_df.head(5),
        nifti_dirs=INPUT_PATHS['nifti_dirs'],
        config=data_config,
        mode='train',
        simplified_mode=False
    )

    loader = DataLoader(
        sample_ds, 
        batch_size=1, 
        num_workers=0,  # Use single worker for quick test
        pin_memory=False
    )
    batch = next(iter(loader))

    real_data_count = batch['num_sessions'].sum().item()
    total_samples = len(batch['num_sessions'])

    print(f"Using real NIFTI data: {'YES' if real_data_count > 0 else 'NO'}")

    # Proceed with data loaders
    train_loader, val_loader = create_data_loaders(
        train_df, val_df, data_config, training_config
    )

    # Initialize trainer
    trainer = BrainAgeTrainer(model_config, training_config, ablation_config)

    # Count and display model parameters
    total_params = sum(p.numel() for p in trainer.model.parameters())
    trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Start training
    start_time = time.time()
    trainer.train(train_loader, val_loader)
    total_time = time.time() - start_time

    print(f"\nTotal training time: {total_time/60:.1f} minutes")

    # Analyze embedding quality after training
    trainer.analyze_embedding_quality(val_loader, num_batches=10)
    
    # Create comprehensive training visualizations
    create_training_progress_visualization(trainer, f'training_progress_{ablation_config.experiment_name if ablation_config else "main"}.png')

    return trainer, getattr(trainer, 'best_model_path', 'best_brain_age_model.pth')


def run_ablation_study():
    """
    Conducts and orchestrates a comprehensive ablation study across various experimental configurations.
    This function performs training and evaluation for each specified ablation experiment, storing the
    results and visualizing performances.

    Returns:
        list[dict]: A collection of dictionaries, each containing detailed results for each experiment, including
        best validation metrics, training time, training epochs, and analysis of enabled components.

    Raises:
        Exception: Captures any errors during the processing of an individual ablation experiment and
        integrates relevant error details into the results.
    """
    from .visualization import create_component_impact_visualization

    # Initialize results storage
    ablation_results = []

    # Define experiments to run
    experiments = [
        ("baseline", "Minimal baseline - no enhancements"),
        ("seblock_only", "Only SE blocks"),
        ("contrastive_only", "Only contrastive loss"),
        ("mixup_only", "Only mixup augmentation"), 
        ("augmentation_only", "Only data augmentation"),
        ("architecture_only", "Only LayerNorm + enhanced init"),
        ("progressive_1", "SE + Contrastive"),
        ("progressive_2", "SE + Contrastive + Mixup"),
        ("progressive_3", "SE + Contrastive + Mixup + Augmentation"),
        ("diffusion_only", "Only diffusion augmentation"),
        ("full_model", "All components enabled"),
    ]

    print("=" * 60)
    print("STARTING ABLATION STUDY")
    print("=" * 60)
    print(f"Total experiments: {len(experiments)}")
    print(f"Device: {DEVICE}")
    print()

    # Reduce epochs for faster ablation study
    original_max_epochs = TrainingConfig.MAX_EPOCHS
    original_patience = TrainingConfig.PATIENCE
    TrainingConfig.MAX_EPOCHS = 25
    TrainingConfig.PATIENCE = 12

    try:
        for i, (exp_name, description) in enumerate(experiments, 1):
            print(f"\n{'='*50}")
            print(f"EXPERIMENT {i}/{len(experiments)}: {exp_name.upper()}")
            print(f"Description: {description}")
            print(f"{'='*50}")

            # Create ablation config
            ablation_config = AblationConfig.create_preset(exp_name)
            ablation_config.print_config()
            print()

            try:
                # Clear GPU memory before each experiment
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Run training with ablation config
                start_time = time.time()
                trainer, model_path = run_brain_age_training(ablation_config)
                training_time = time.time() - start_time

                # --- Evaluate and visualize for this experiment ---
                results_csv = f'brain_age_predictions_{exp_name}.csv'
                results_png = f'brain_age_results_{exp_name}.png'
                bootstrap_png = f'bootstrap_confidence_{exp_name}.png'
                results_df = evaluate_model(model_path=model_path, output_csv=results_csv, ablation_config=ablation_config)
                create_visualizations(results_df, output_png=results_png)
                
                # Create bootstrap confidence visualization for each experiment
                create_bootstrap_confidence_visualization(results_df, output_png=bootstrap_png)

                # Record results
                result = {
                    'experiment': exp_name,
                    'description': description,
                    'best_val_mae': trainer.best_val_mae,
                    'training_time_min': training_time / 60,
                    'epochs_trained': trainer.epoch + 1,
                    'final_lr': trainer.optimizer.param_groups[0]['lr'],
                    'model_path': model_path,
                    'results_csv': results_csv,
                    'results_png': results_png,
                    'components': {
                        'se_blocks': ablation_config.use_se_blocks,
                        'contrastive_loss': ablation_config.use_contrastive_loss,
                        'mixup': ablation_config.use_mixup,
                        'data_augmentation': ablation_config.use_data_augmentation,
                        'diffusion_augmentation': ablation_config.use_diffusion_augmentation,
                        'layernorm': ablation_config.use_layernorm,
                        'enhanced_init': ablation_config.use_enhanced_initialization
                    }
                }

                ablation_results.append(result)

                print(f"\nEXPERIMENT {exp_name} COMPLETED")
                print(f"Best Val MAE: {trainer.best_val_mae:.2f} years")
                print(f"Training Time: {training_time/60:.1f} minutes")
                print(f"Epochs: {trainer.epoch + 1}")
                print(f"Model saved: {model_path}")
                print(f"Results CSV: {results_csv}")
                print(f"Results PNG: {results_png}")

                # Clean up
                del trainer
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                print(f"\nEXPERIMENT {exp_name} FAILED: {str(e)}")
                result = {
                    'experiment': exp_name,
                    'description': description,
                    'best_val_mae': float('inf'),
                    'training_time_min': 0,
                    'epochs_trained': 0,
                    'error': str(e),
                    'model_path': None,
                    'results_csv': None,
                    'results_png': None,
                    'components': {
                        'se_blocks': ablation_config.use_se_blocks,
                        'contrastive_loss': ablation_config.use_contrastive_loss,
                        'mixup': ablation_config.use_mixup,
                        'data_augmentation': ablation_config.use_data_augmentation,
                        'diffusion_augmentation': ablation_config.use_diffusion_augmentation,
                        'layernorm': ablation_config.use_layernorm,
                        'enhanced_init': ablation_config.use_enhanced_initialization
                    }
                }
                ablation_results.append(result)
                continue

    finally:
        # Restore original training config
        TrainingConfig.MAX_EPOCHS = original_max_epochs
        TrainingConfig.PATIENCE = original_patience

    print(f"\n{'='*60}")
    print("ABLATION STUDY COMPLETED")
    print(f"{'='*60}")

    # Analyze results
    analyze_ablation_results(ablation_results)
    
    # Create component impact analysis visualization
    create_component_impact_visualization(ablation_results, 'component_impact_analysis.png')

    return ablation_results


def analyze_ablation_results(results):
    """
    Analyze and summarize ablation study results.
    
    Args:
        results (list): List of ablation experiment results
    """
    # Filter successful experiments
    successful_results = [r for r in results if r['best_val_mae'] != float('inf')]
    failed_results = [r for r in results if r['best_val_mae'] == float('inf')]
    
    print(f"\n{'='*60}")
    print("ABLATION STUDY ANALYSIS")
    print(f"{'='*60}")
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {len(successful_results)}")
    print(f"Failed: {len(failed_results)}")
    
    if not successful_results:
        print("No successful experiments to analyze.")
        return
    
    # Sort by performance
    successful_results.sort(key=lambda x: x['best_val_mae'])
    
    print(f"\n{'='*40}")
    print("PERFORMANCE RANKING")
    print(f"{'='*40}")
    
    for i, result in enumerate(successful_results, 1):
        exp_name = result['experiment']
        mae = result['best_val_mae']
        time_min = result['training_time_min']
        epochs = result['epochs_trained']
        
        print(f"{i:2d}. {exp_name:20s} - MAE: {mae:5.2f}y ({epochs:2d} epochs, {time_min:4.1f}min)")
    
    # Component impact analysis
    print(f"\n{'='*40}")
    print("COMPONENT IMPACT ANALYSIS")
    print(f"{'='*40}")
    
    components = ['se_blocks', 'contrastive_loss', 'mixup', 'data_augmentation', 
                 'diffusion_augmentation', 'layernorm', 'enhanced_init']
    
    for comp in components:
        with_comp = [r['best_val_mae'] for r in successful_results if r['components'][comp]]
        without_comp = [r['best_val_mae'] for r in successful_results if not r['components'][comp]]
        
        if with_comp and without_comp:
            avg_with = sum(with_comp) / len(with_comp)
            avg_without = sum(without_comp) / len(without_comp)
            impact = avg_without - avg_with  # Positive = improvement
            
            print(f"{comp:20s}: {impact:+5.2f}y ({len(with_comp):2d} with, {len(without_comp):2d} without)")
        else:
            print(f"{comp:20s}: N/A (insufficient data)")
    
    # Save results to CSV for further analysis
    results_df = pd.DataFrame([
        {
            'Experiment': r['experiment'],
            'Description': r['description'],
            'MAE': r['best_val_mae'],
            'Training_Time_Min': r['training_time_min'],
            'Epochs': r['epochs_trained'],
            'SE_Blocks': r['components']['se_blocks'],
            'Contrastive_Loss': r['components']['contrastive_loss'],
            'Mixup': r['components']['mixup'],
            'Data_Augmentation': r['components']['data_augmentation'],
            'Diffusion_Augmentation': r['components']['diffusion_augmentation'],
            'LayerNorm': r['components']['layernorm'],
            'Enhanced_Init': r['components']['enhanced_init']
        }
        for r in results
    ])
    
    results_df.to_csv('ablation_study_results.csv', index=False)
    print(f"\nDetailed results saved to: ablation_study_results.csv")


def demo_visualizations():
    """
    Demonstrate visualization capabilities with sample data.
    """
    print("Running visualization demonstration...")
    
    # Create sample results for demonstration
    import numpy as np
    np.random.seed(42)
    n_samples = 200
    
    # Generate realistic brain age prediction data
    true_ages = np.random.normal(75, 8, n_samples)
    true_ages = np.clip(true_ages, 60, 95)
    
    # Add realistic prediction errors
    base_error = np.random.normal(0, 2.5, n_samples)
    age_dependent_error = (true_ages - 75) * 0.05  # Slight age bias
    predicted_ages = true_ages + base_error + age_dependent_error
    
    # Create sample results DataFrame
    results_df = pd.DataFrame({
        'Subject_ID': [f'S{i:03d}' for i in range(n_samples)],
        'True_Age': true_ages,
        'Predicted_Age': predicted_ages,
        'Error': predicted_ages - true_ages,
        'Absolute_Error': np.abs(predicted_ages - true_ages)
    })
    
    # Generate visualizations
    print("Creating evaluation visualizations...")
    create_visualizations(results_df, 'demo_brain_age_results.png')
    
    print("Creating bootstrap confidence intervals...")
    create_bootstrap_confidence_visualization(results_df, 'demo_bootstrap_confidence.png')
    
    # Create sample ablation results
    sample_ablation_results = [
        {
            'experiment': 'baseline',
            'best_val_mae': 3.2,
            'training_time_min': 45,
            'components': {'se_blocks': False, 'contrastive_loss': False, 'mixup': False, 
                          'data_augmentation': False, 'diffusion_augmentation': False, 
                          'layernorm': False, 'enhanced_init': False}
        },
        {
            'experiment': 'seblock_only',
            'best_val_mae': 2.8,
            'training_time_min': 52,
            'components': {'se_blocks': True, 'contrastive_loss': False, 'mixup': False, 
                          'data_augmentation': False, 'diffusion_augmentation': False, 
                          'layernorm': False, 'enhanced_init': False}
        },
        {
            'experiment': 'full_model',
            'best_val_mae': 2.1,
            'training_time_min': 78,
            'components': {'se_blocks': True, 'contrastive_loss': True, 'mixup': True, 
                          'data_augmentation': True, 'diffusion_augmentation': True, 
                          'layernorm': True, 'enhanced_init': True}
        }
    ]
    
    print("Creating component impact analysis...")
    from .visualization import create_component_impact_visualization
    create_component_impact_visualization(sample_ablation_results, 'demo_component_analysis.png')
    
    print("Visualization demonstration completed!")
    print("Generated files:")
    print("  - demo_brain_age_results.png")
    print("  - demo_bootstrap_confidence.png") 
    print("  - demo_component_analysis.png")


def main():
    """
    Main entry point for the brain age prediction framework.
    """
    import argparse
    import numpy as np
    
    parser = argparse.ArgumentParser(description='Brain Age Prediction Framework')
    parser.add_argument('--mode', type=str, default='train', 
                       choices=['train', 'evaluate', 'ablation', 'demo'],
                       help='Mode to run: train, evaluate, ablation, or demo')
    parser.add_argument('--model-path', type=str, default='best_brain_age_model.pth',
                       help='Path to saved model for evaluation')
    parser.add_argument('--ablation-config', type=str, default=None,
                       help='Ablation configuration preset name')
    parser.add_argument('--output-dir', type=str, default='results',
                       help='Output directory for results')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.mode == 'train':
        print("Starting training...")
        ablation_config = None
        if args.ablation_config:
            ablation_config = AblationConfig.create_preset(args.ablation_config)
        
        trainer, model_path = run_brain_age_training(ablation_config)
        print(f"Training completed. Model saved to: {model_path}")
        
    elif args.mode == 'evaluate':
        print(f"Evaluating model: {args.model_path}")
        ablation_config = None
        if args.ablation_config:
            ablation_config = AblationConfig.create_preset(args.ablation_config)
            
        results_df = evaluate_model(args.model_path, 
                                   output_csv=os.path.join(args.output_dir, 'predictions.csv'),
                                   ablation_config=ablation_config)
        
        # Create visualizations
        create_visualizations(results_df, 
                            output_png=os.path.join(args.output_dir, 'results.png'))
        
    elif args.mode == 'ablation':
        print("Starting ablation study...")
        results = run_ablation_study()
        print("Ablation study completed.")
        
    elif args.mode == 'demo':
        print("Running demonstration...")
        demo_visualizations()
        
    print("Framework execution completed!")


if __name__ == "__main__":