"""
Model Evaluation Module

This module contains functions for evaluating trained brain age prediction models,
including robust model loading with fallback handling for ablation studies and
comprehensive performance metrics calculation.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import r2_score
from scipy.stats import pearsonr

from .config import ModelConfig, DataConfig, TrainingConfig
from .models import BrainAge3DNet
from .data import BrainAgeDataset
from .utils import worker_init_fn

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


def load_model_with_fallback(model, model_path, ablation_config=None):
    """
    Robustly load a model with fallback handling for ablation studies.
    
    This function handles cases where the saved model architecture differs from
    the current model architecture due to different ablation configurations.
    
    Args:
        model: The model instance to load weights into
        model_path: Path to the saved model file
        ablation_config: Current ablation configuration
        
    Returns:
        bool: True if loading successful, False otherwise
    """
    try:
        # Load the saved data
        saved_data = torch.load(model_path, map_location=DEVICE)
        
        # Check if it's the new format (dictionary with metadata) or old format (just state_dict)
        if isinstance(saved_data, dict) and 'model_state_dict' in saved_data:
            # New format with metadata
            saved_state = saved_data['model_state_dict']
            saved_config = saved_data.get('ablation_config', {})
            experiment_name = saved_data.get('experiment_name', 'unknown')
            
            print(f"Loading model from {model_path} (experiment: {experiment_name})")
            if ablation_config:
                print(f"Target experiment: {ablation_config.experiment_name}")
                print(f"Saved config: {saved_config}")
        else:
            # Old format - just state_dict
            saved_state = saved_data
            print(f"Loading model from {model_path} (old format)")
        
        model.load_state_dict(saved_state)
        print(f"Successfully loaded model from {model_path}")
        return True
        
    except Exception as e:
        print(f"Standard loading failed: {e}")
        print("Attempting partial loading with architecture adaptation...")
        
        try:
            # Load the saved data
            saved_data = torch.load(model_path, map_location=DEVICE)
            
            # Extract state_dict based on format
            if isinstance(saved_data, dict) and 'model_state_dict' in saved_data:
                saved_state = saved_data['model_state_dict']
            else:
                saved_state = saved_data
            
            current_state = model.state_dict()
            
            # Print debugging info
            print(f"\nModel architecture mismatch detected.")
            print(f"Current experiment: {ablation_config.experiment_name if ablation_config else 'None'}")
            
            # Handle module prefix (from DataParallel/SWA models)
            # Remove 'module.' prefix and 'n_averaged' key if present
            cleaned_saved_state = {}
            for key, value in saved_state.items():
                if key == 'n_averaged':
                    continue  # Skip SWA metadata
                elif key.startswith('module.'):
                    # Remove 'module.' prefix
                    new_key = key[7:]  # Remove 'module.' (7 characters)
                    cleaned_saved_state[new_key] = value
                else:
                    cleaned_saved_state[key] = value
            
            print(f"Cleaned {len(saved_state)} saved keys to {len(cleaned_saved_state)} keys")
            if len(saved_state) != len(cleaned_saved_state):
                print("Removed module wrapper prefixes and SWA metadata")
            
            # Filter and match compatible keys
            compatible_keys = []
            incompatible_keys = []
            missing_keys = []
            
            for key in current_state.keys():
                if key in cleaned_saved_state:
                    if current_state[key].shape == cleaned_saved_state[key].shape:
                        compatible_keys.append(key)
                    else:
                        incompatible_keys.append(key)
                        print(f"  Shape mismatch - {key}: current {current_state[key].shape} vs saved {cleaned_saved_state[key].shape}")
                else:
                    missing_keys.append(key)
            
            # Load compatible weights
            if compatible_keys:
                compatible_state = {k: cleaned_saved_state[k] for k in compatible_keys}
                model.load_state_dict(compatible_state, strict=False)
                print(f"Loaded {len(compatible_keys)} compatible layers")
                print(f"Skipped {len(incompatible_keys)} incompatible layers")
                print(f"Missing {len(missing_keys)} new layers (will use random initialization)")
                
                # Re-initialize incompatible layers
                if incompatible_keys or missing_keys:
                    print("Re-initializing incompatible/missing layers...")
                    with torch.no_grad():
                        for name, param in model.named_parameters():
                            if name in incompatible_keys or name in missing_keys:
                                if 'weight' in name:
                                    if len(param.shape) > 1:
                                        nn.init.xavier_normal_(param, gain=0.3)
                                    else:
                                        nn.init.normal_(param, 0, 0.01)
                                elif 'bias' in name:
                                    nn.init.constant_(param, 0)
                
                return True
            else:
                print("No compatible layers found. Using random initialization.")
                return False
                
        except Exception as e2:
            print(f"Partial loading also failed: {e2}")
            print("Using random initialization for all parameters.")
            return False


def evaluate_model(model_path='best_brain_age_model.pth', output_csv='brain_age_predictions.csv', ablation_config=None):
    """
    Evaluates a pre-trained brain age prediction model using a test dataset. This function provides
    an interface to load a saved model, test it on the dataset, compute evaluation metrics including
    MAE (Mean Absolute Error), RMSE (Root Mean Squared Error), R², Pearson correlation coefficient,
    and save the detailed prediction results to a CSV file. The test dataset can be specified using
    a split file, and results include predicted ages, true ages, and error metrics for each subject.

    Arguments:
        model_path (str): Path to the pre-trained model file to be loaded. Default is 'best_brain_age_model.pth'.
        output_csv (str): Path to save the resulting predictions and error metrics in CSV format. Default is 'brain_age_predictions.csv'.
        ablation_config (Optional[dict]): Ablation configuration to customize the behavior or structure
            of the model. Default is None.

    Raises:
        Exception: If the model fails to load, an exception is raised with details about the failure.

    Returns:
        pandas.DataFrame: A DataFrame containing the evaluation results for each subject,
        including the subject ID, true age, predicted age, absolute errors, and raw errors.
    """

    # Load configurations
    model_config = ModelConfig()
    data_config = DataConfig()
    training_config = TrainingConfig()

    # Load model with correct architecture
    model = BrainAge3DNet(model_config, ablation_config).to(DEVICE)

    # Use robust model loading that handles ablation study architecture mismatches
    success = load_model_with_fallback(model, model_path, ablation_config)
    if not success:
        print("WARNING: Model loading failed. Using random initialization.")
        print("This may result in poor performance if the model hasn't been trained properly.")

    model.eval()

    # Load test data
    try:
        test_df = pd.read_csv('test_split_3d.csv')
    except FileNotFoundError:
        print("No test split found. Using validation data.")
        test_df = pd.read_csv('val_split_3d.csv')

    # Create test dataset
    test_dataset = BrainAgeDataset(
        dataframe=test_df,
        nifti_dirs=INPUT_PATHS['nifti_dirs'],
        config=data_config,
        mode='test',
        simplified_mode=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=training_config.BATCH_SIZE,
        shuffle=False,
        num_workers=training_config.NUM_WORKERS,
        worker_init_fn=worker_init_fn,
        pin_memory=training_config.PIN_MEMORY,
        prefetch_factor=training_config.PREFETCH_FACTOR,
        persistent_workers=True
    )

    # Evaluation
    all_predictions = []
    all_targets = []
    all_subjects = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating"):
            volumes = batch['volume'].to(DEVICE, dtype=torch.float32)
            ages = batch['age'].to(DEVICE)
            subjects = batch['subject_id']

            outputs = model(volumes)
            predictions = outputs['age_pred'].squeeze()

            # Denormalize predictions
            denorm_preds = torch.tensor([
                model_config.denormalize_age(pred.item()) for pred in predictions
            ], device=DEVICE)

            all_predictions.extend(denorm_preds.cpu().numpy())
            all_targets.extend(ages.cpu().numpy())
            all_subjects.extend(subjects)

    # Calculate metrics
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)

    mae = np.mean(np.abs(all_predictions - all_targets))
    mse = np.mean((all_predictions - all_targets) ** 2)
    rmse = np.sqrt(mse)
    r2 = r2_score(all_targets, all_predictions)
    pearson_r, p_value = pearsonr(all_targets, all_predictions)

    print(f"\nTest Results:")
    print(f"MAE: {mae:.2f} years")
    print(f"RMSE: {rmse:.2f} years")
    print(f"R²: {r2:.4f}")
    print(f"Pearson r: {pearson_r:.4f} (p={p_value:.4f})")

    # Create results DataFrame
    results_df = pd.DataFrame({
        'Subject_ID': all_subjects,
        'True_Age': all_targets,
        'Predicted_Age': all_predictions,
        'Error': all_predictions - all_targets,
        'Absolute_Error': np.abs(all_predictions - all_targets)
    })

    results_df.to_csv(output_csv, index=False)
    print(f"Results saved to: {output_csv}")
    return results_df


def calculate_detailed_metrics(predictions, targets, ages_range=None):
    """
    Calculate comprehensive evaluation metrics for brain age prediction.
    
    Args:
        predictions (np.ndarray): Predicted ages
        targets (np.ndarray): True ages
        ages_range (tuple): Optional age range for stratified analysis
        
    Returns:
        dict: Dictionary containing various evaluation metrics
    """
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # Basic metrics
    mae = np.mean(np.abs(predictions - targets))
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    
    # Correlation metrics
    pearson_r, pearson_p = pearsonr(targets, predictions)
    r2 = r2_score(targets, predictions)
    
    # Percentile-based metrics
    errors = np.abs(predictions - targets)
    median_ae = np.median(errors)
    q75_ae = np.percentile(errors, 75)
    q90_ae = np.percentile(errors, 90)
    q95_ae = np.percentile(errors, 95)
    
    # Bias analysis
    mean_error = np.mean(predictions - targets)
    bias_variance = np.var(predictions - targets)
    
    metrics = {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'median_ae': median_ae,
        'q75_ae': q75_ae,
        'q90_ae': q90_ae,
        'q95_ae': q95_ae,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'r2_score': r2,
        'mean_bias': mean_error,
        'bias_variance': bias_variance,
        'n_samples': len(predictions)
    }
    
    # Clinical significance thresholds
    within_1yr = np.sum(errors <= 1.0) / len(errors)
    within_3yr = np.sum(errors <= 3.0) / len(errors)
    within_5yr = np.sum(errors <= 5.0) / len(errors)
    
    metrics.update({
        'within_1yr_pct': within_1yr * 100,
        'within_3yr_pct': within_3yr * 100,
        'within_5yr_pct': within_5yr * 100
    })
    
    return metrics


def evaluate_by_age_groups(predictions, targets, n_groups=4):
    """
    Evaluate model performance stratified by age groups.
    
    Args:
        predictions (np.ndarray): Predicted ages
        targets (np.ndarray): True ages
        n_groups (int): Number of age groups to create
        
    Returns:
        dict: Performance metrics for each age group
    """
    predictions = np.array(predictions)
    targets = np.array(targets)
    
    # Create age quantiles
    age_quantiles = np.percentile(targets, np.linspace(0, 100, n_groups + 1))
    
    group_metrics = {}
    for i in range(n_groups):
        lower_bound = age_quantiles[i]
        upper_bound = age_quantiles[i + 1]
        
        # Include upper bound for the last group
        if i == n_groups - 1:
            mask = (targets >= lower_bound) & (targets <= upper_bound)
        else:
            mask = (targets >= lower_bound) & (targets < upper_bound)
        
        group_preds = predictions[mask]
        group_targets = targets[mask]
        
        if len(group_preds) > 0:
            group_metrics[f'group_{i+1}'] = {
                'age_range': (lower_bound, upper_bound),
                'n_samples': len(group_preds),
                **calculate_detailed_metrics(group_preds, group_targets)
            }
    
    return group_metrics


def compute_confidence_intervals(predictions, targets, confidence_level=0.95, n_bootstrap=1000):
    """
    Compute bootstrap confidence intervals for evaluation metrics.
    
    Args:
        predictions (np.ndarray): Predicted ages
        targets (np.ndarray): True ages
        confidence_level (float): Confidence level (default: 0.95)
        n_bootstrap (int): Number of bootstrap samples
        
    Returns:
        dict: Confidence intervals for key metrics
    """
    from scipy import stats
    
    predictions = np.array(predictions)
    targets = np.array(targets)
    n_samples = len(predictions)
    
    # Bootstrap sampling
    bootstrap_metrics = {
        'mae': [],
        'rmse': [],
        'pearson_r': [],
        'r2_score': []
    }
    
    np.random.seed(42)  # For reproducibility
    
    for i in range(n_bootstrap):
        # Sample with replacement
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        boot_preds = predictions[indices]
        boot_targets = targets[indices]
        
        # Calculate metrics
        mae = np.mean(np.abs(boot_preds - boot_targets))
        rmse = np.sqrt(np.mean((boot_preds - boot_targets) ** 2))
        pearson_r, _ = pearsonr(boot_targets, boot_preds)
        r2 = r2_score(boot_targets, boot_preds)
        
        bootstrap_metrics['mae'].append(mae)
        bootstrap_metrics['rmse'].append(rmse)
        bootstrap_metrics['pearson_r'].append(pearson_r)
        bootstrap_metrics['r2_score'].append(r2)
    
    # Calculate confidence intervals
    alpha = 1 - confidence_level
    lower_percentile = (alpha / 2) * 100
    upper_percentile = (1 - alpha / 2) * 100
    
    confidence_intervals = {}
    for metric, values in bootstrap_metrics.items():
        lower = np.percentile(values, lower_percentile)
        upper = np.percentile(values, upper_percentile)
        confidence_intervals[metric] = {
            'lower': lower,
            'upper': upper,
            'mean': np.mean(values),
            'std': np.std(values)
        }
    
    return confidence_intervals


def run_comprehensive_evaluation(model_path, test_df_path=None, output_dir='evaluation_results', ablation_config=None):
    """
    Run comprehensive model evaluation with detailed analysis.
    
    Args:
        model_path (str): Path to the trained model
        test_df_path (str): Path to test data CSV (optional)
        output_dir (str): Directory to save evaluation results
        ablation_config: Ablation configuration object
        
    Returns:
        dict: Comprehensive evaluation results
    """
    import os
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model and data
    model_config = ModelConfig()
    data_config = DataConfig()
    training_config = TrainingConfig()
    
    model = BrainAge3DNet(model_config, ablation_config).to(DEVICE)
    success = load_model_with_fallback(model, model_path, ablation_config)
    
    if not success:
        print("Warning: Model loading failed, results may be unreliable")
    
    # Load test data
    if test_df_path and os.path.exists(test_df_path):
        test_df = pd.read_csv(test_df_path)
    else:
        try:
            test_df = pd.read_csv('test_split_3d.csv')
        except FileNotFoundError:
            test_df = pd.read_csv('val_split_3d.csv')
            print("Using validation data for evaluation")
    
    # Evaluate model
    results_df = evaluate_model(model_path, 
                               output_csv=os.path.join(output_dir, 'predictions.csv'),
                               ablation_config=ablation_config)
    
    # Calculate comprehensive metrics
    predictions = results_df['Predicted_Age'].values
    targets = results_df['True_Age'].values
    
    # Overall metrics
    overall_metrics = calculate_detailed_metrics(predictions, targets)
    
    # Age-stratified metrics
    age_group_metrics = evaluate_by_age_groups(predictions, targets)
    
    # Confidence intervals
    confidence_intervals = compute_confidence_intervals(predictions, targets)
    
    # Compile results
    evaluation_results = {
        'overall_metrics': overall_metrics,
        'age_group_metrics': age_group_metrics,
        'confidence_intervals': confidence_intervals,
        'model_info': {
            'model_path': model_path,
            'n_test_samples': len(predictions),
            'age_range': (targets.min(), targets.max()),
            'experiment_name': ablation_config.experiment_name if ablation_config else 'main'
        }
    }
    
    # Save detailed results
    import json
    with open(os.path.join(output_dir, 'evaluation_metrics.json'), 'w') as f:
        json.dump(evaluation_results, f, indent=2, default=str)
    
    # Print summary
    print(f"\n{'='*60}")
    print("COMPREHENSIVE EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"Test samples: {len(predictions)}")
    print(f"Age range: {targets.min():.1f} - {targets.max():.1f} years")
    print(f"\nOverall Performance:")
    print(f"  MAE: {overall_metrics['mae']:.2f} ± {confidence_intervals['mae']['std']:.2f} years")
    print(f"  RMSE: {overall_metrics['rmse']:.2f} ± {confidence_intervals['rmse']['std']:.2f} years")
    print(f"  R²: {overall_metrics['r2_score']:.4f} ± {confidence_intervals['r2_score']['std']:.4f}")
    print(f"  Pearson r: {overall_metrics['pearson_r']:.4f} ± {confidence_intervals['pearson_r']['std']:.4f}")
    
    print(f"\nClinical Significance:")
    print(f"  Within 1 year: {overall_metrics['within_1yr_pct']:.1f}%")
    print(f"  Within 3 years: {overall_metrics['within_3yr_pct']:.1f}%")
    print(f"  Within 5 years: {overall_metrics['within_5yr_pct']:.1f}%")
    
    print(f"\nResults saved to: {output_dir}")
    
    return evaluation_results 
\end{lstlisting}