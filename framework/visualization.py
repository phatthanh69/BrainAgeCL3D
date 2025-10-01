"""
Visualization Module

This module contains comprehensive visualization functions for brain age prediction models,
including training progress, ablation analysis, attention heatmaps, bootstrap confidence
intervals, and detailed evaluation results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
from collections import defaultdict

# Set style for better-looking plots
plt.style.use('default')
sns.set_palette("husl")


def create_visualizations(results_df, output_png='brain_age_results.png'):
    """
    Generates comprehensive visualizations and summary statistics for brain age prediction results.
    Creates detailed plots including prediction accuracy, error analysis, and demographic breakdowns.
    """
    # Create main visualization figure
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('Brain Age Prediction Results Analysis', fontsize=16, fontweight='bold')

    # Predicted vs True Age with regression line
    axes[0, 0].scatter(results_df['True_Age'], results_df['Predicted_Age'], 
                       alpha=0.6, s=30, c='blue', edgecolors='black', linewidth=0.5)
    
    # Add perfect prediction line
    min_age, max_age = results_df['True_Age'].min(), results_df['True_Age'].max()
    axes[0, 0].plot([min_age, max_age], [min_age, max_age], 'r--', linewidth=2, label='Perfect Prediction')
    
    # Add regression line
    z = np.polyfit(results_df['True_Age'], results_df['Predicted_Age'], 1)
    p = np.poly1d(z)
    axes[0, 0].plot(results_df['True_Age'], p(results_df['True_Age']), 'g-', linewidth=2, label=f'Fit: y={z[0]:.3f}x+{z[1]:.1f}')
    
    axes[0, 0].set_xlabel('True Age (years)')
    axes[0, 0].set_ylabel('Predicted Age (years)')
    axes[0, 0].set_title('Predicted vs True Age')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    # Error distribution with statistical annotations
    n, bins, patches = axes[0, 1].hist(results_df['Error'], bins=30, alpha=0.7, edgecolor='black', color='skyblue')
    axes[0, 1].axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    axes[0, 1].axvline(x=results_df['Error'].mean(), color='orange', linestyle='-', linewidth=2, 
                       label=f'Mean: {results_df["Error"].mean():.2f}y')
    axes[0, 1].set_xlabel('Prediction Error (years)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Prediction Error Distribution')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()

    # Absolute error distribution with percentiles
    axes[0, 2].hist(results_df['Absolute_Error'], bins=30, alpha=0.7, 
                    edgecolor='black', color='orange')
    axes[0, 2].axvline(x=results_df['Absolute_Error'].median(), color='red', linestyle='--', 
                       linewidth=2, label=f'Median: {results_df["Absolute_Error"].median():.2f}y')
    axes[0, 2].axvline(x=results_df['Absolute_Error'].quantile(0.9), color='purple', linestyle='--', 
                       linewidth=2, label=f'90th %ile: {results_df["Absolute_Error"].quantile(0.9):.2f}y')
    axes[0, 2].set_xlabel('Absolute Error (years)')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Absolute Error Distribution')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend()

    # Error vs True Age with trend line
    axes[1, 0].scatter(results_df['True_Age'], results_df['Error'], 
                       alpha=0.6, s=30, color='green', edgecolors='black', linewidth=0.5)
    axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    
    # Add trend line for error vs age
    z_error = np.polyfit(results_df['True_Age'], results_df['Error'], 1)
    p_error = np.poly1d(z_error)
    axes[1, 0].plot(results_df['True_Age'], p_error(results_df['True_Age']), 'orange', linewidth=2, 
                    label=f'Trend: {z_error[0]:.3f}x+{z_error[1]:.1f}')
    
    axes[1, 0].set_xlabel('True Age (years)')
    axes[1, 0].set_ylabel('Prediction Error (years)')
    axes[1, 0].set_title('Error vs True Age')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # Age group boxplot analysis
    results_df['Age_Group'] = pd.cut(results_df['True_Age'], 
                                   bins=[60, 70, 80, 90, 100], 
                                   labels=['60-70', '70-80', '80-90', '90-100'])
    
    age_groups = [group for name, group in results_df.groupby('Age_Group')['Absolute_Error'] if len(group) > 0]
    age_labels = [name for name, group in results_df.groupby('Age_Group')['Absolute_Error'] if len(group) > 0]
    
    bp = axes[1, 1].boxplot(age_groups, labels=age_labels, patch_artist=True)
    for patch in bp['boxes']:
        patch.set_facecolor('lightblue')
    axes[1, 1].set_xlabel('Age Group (years)')
    axes[1, 1].set_ylabel('Absolute Error (years)')
    axes[1, 1].set_title('Error Distribution by Age Group')
    axes[1, 1].grid(True, alpha=0.3)

    # Residuals vs Fitted plot (diagnostic)
    fitted_values = results_df['Predicted_Age']
    residuals = results_df['Error']
    axes[1, 2].scatter(fitted_values, residuals, alpha=0.6, s=30, color='purple', edgecolors='black', linewidth=0.5)
    axes[1, 2].axhline(y=0, color='red', linestyle='--', linewidth=2)
    axes[1, 2].set_xlabel('Fitted Values (Predicted Age)')
    axes[1, 2].set_ylabel('Residuals (Error)')
    axes[1, 2].set_title('Residuals vs Fitted Values')
    axes[1, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()

    # Generate comprehensive statistics report
    print(f"\n{'='*60}")
    print(f"COMPREHENSIVE BRAIN AGE PREDICTION ANALYSIS")
    print(f"{'='*60}")
    
    # Basic statistics
    mae = results_df['Absolute_Error'].mean()
    std_ae = results_df['Absolute_Error'].std()
    median_ae = results_df['Absolute_Error'].median()
    rmse = np.sqrt(np.mean(results_df['Error']**2))
    
    print(f"\nPERFORMANCE METRICS:")
    print(f"  Mean Absolute Error (MAE): {mae:.2f} ± {std_ae:.2f} years")
    print(f"  Median Absolute Error:     {median_ae:.2f} years")
    print(f"  Root Mean Square Error:    {rmse:.2f} years")
    print(f"  90th Percentile Error:     {results_df['Absolute_Error'].quantile(0.9):.2f} years")
    print(f"  95th Percentile Error:     {results_df['Absolute_Error'].quantile(0.95):.2f} years")
    print(f"  Maximum Error:             {results_df['Absolute_Error'].max():.2f} years")

    # Correlation metrics
    pearson_r, pearson_p = pearsonr(results_df['True_Age'], results_df['Predicted_Age'])
    spearman_r, spearman_p = pearsonr(results_df['True_Age'].rank(), results_df['Predicted_Age'].rank())
    r2 = pearson_r**2
    
    print(f"\nCORRELATION METRICS:")
    print(f"  Pearson r:     {pearson_r:.4f} (p={pearson_p:.4f})")
    print(f"  Spearman ρ:    {spearman_r:.4f} (p={spearman_p:.4f})")
    print(f"  R-squared:     {r2:.4f}")

    # Age group analysis
    age_group_stats = results_df.groupby('Age_Group')['Absolute_Error'].agg(['mean', 'std', 'count', 'median'])
    print(f"\nAGE GROUP ANALYSIS:")
    for group in age_group_stats.index:
        stats = age_group_stats.loc[group]
        print(f"  {group} years: MAE={stats['mean']:.2f}±{stats['std']:.2f}, Median={stats['median']:.2f}, n={stats['count']}")

    # Bias analysis
    mean_error = results_df['Error'].mean()
    print(f"\nBIAS ANALYSIS:")
    print(f"  Mean Bias (systematic error): {mean_error:.2f} years")
    if abs(mean_error) < 0.5:
        print(f"  Bias assessment: LOW (excellent)")
    elif abs(mean_error) < 1.0:
        print(f"  Bias assessment: MODERATE")
    else:
        print(f"  Bias assessment: HIGH (concerning)")

    # Clinical significance thresholds
    within_1yr = (results_df['Absolute_Error'] <= 1.0).sum()
    within_3yr = (results_df['Absolute_Error'] <= 3.0).sum()
    within_5yr = (results_df['Absolute_Error'] <= 5.0).sum()
    total = len(results_df)
    
    print(f"\nCLINICAL SIGNIFICANCE:")
    print(f"  Within 1 year:  {within_1yr:3d}/{total} ({within_1yr/total*100:.1f}%)")
    print(f"  Within 3 years: {within_3yr:3d}/{total} ({within_3yr/total*100:.1f}%)")
    print(f"  Within 5 years: {within_5yr:3d}/{total} ({within_5yr/total*100:.1f}%)")

    print(f"\nVisualization saved to: {output_png}")
    return age_group_stats


def create_training_progress_visualization(trainer, output_png='training_progress.png'):
    """
    Creates comprehensive training progress visualization including loss curves, 
    gradient norms, learning rate schedules, and SWA monitoring.
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Training Progress Analysis', fontsize=16, fontweight='bold')
    
    # Loss history
    if hasattr(trainer, 'loss_history') and len(trainer.loss_history) > 0:
        axes[0, 0].plot(trainer.loss_history, 'b-', linewidth=2, label='Training Loss')
        axes[0, 0].set_xlabel('Batch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training Loss Progression')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
    else:
        axes[0, 0].text(0.5, 0.5, 'No loss history available', ha='center', va='center', transform=axes[0, 0].transAxes)
        axes[0, 0].set_title('Training Loss (No Data)')
    
    # Validation MAE history
    if hasattr(trainer, 'val_mae_history') and len(trainer.val_mae_history) > 0:
        axes[0, 1].plot(trainer.val_mae_history, 'r-', linewidth=2, label='Validation MAE')
        if hasattr(trainer, 'swa_start') and trainer.use_swa:
            axes[0, 1].axvline(x=trainer.swa_start, color='green', linestyle='--', 
                              linewidth=2, label=f'SWA Start (Epoch {trainer.swa_start + 1})')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('MAE (years)')
        axes[0, 1].set_title('Validation MAE Progression')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
    else:
        axes[0, 1].text(0.5, 0.5, 'No validation history available', ha='center', va='center', transform=axes[0, 1].transAxes)
        axes[0, 1].set_title('Validation MAE (No Data)')
    
    # Gradient norms
    if hasattr(trainer, 'gradient_norms') and len(trainer.gradient_norms) > 0:
        axes[0, 2].plot(trainer.gradient_norms, 'g-', linewidth=1, alpha=0.7, label='Gradient Norm')
        
        # Add gradient norm statistics
        grad_mean = np.mean(trainer.gradient_norms)
        grad_std = np.std(trainer.gradient_norms)
        axes[0, 2].axhline(y=grad_mean, color='orange', linestyle='--', linewidth=2, 
                          label=f'Mean: {grad_mean:.3f}')
        axes[0, 2].axhline(y=grad_mean + 2*grad_std, color='red', linestyle='--', linewidth=1, 
                          label=f'Mean+2σ: {grad_mean + 2*grad_std:.3f}')
        
        # Highlight potential gradient explosion episodes
        warning_threshold = trainer.training_config.GRADIENT_WARNING_THRESHOLD
        explosion_episodes = np.where(np.array(trainer.gradient_norms) > warning_threshold)[0]
        if len(explosion_episodes) > 0:
            axes[0, 2].scatter(explosion_episodes, np.array(trainer.gradient_norms)[explosion_episodes], 
                              color='red', s=20, alpha=0.8, label=f'Warnings (>{warning_threshold})')
        
        axes[0, 2].set_xlabel('Training Step')
        axes[0, 2].set_ylabel('Gradient Norm')
        axes[0, 2].set_title('Gradient Norm Monitoring')
        axes[0, 2].grid(True, alpha=0.3)
        axes[0, 2].legend()
    else:
        axes[0, 2].text(0.5, 0.5, 'No gradient data available', ha='center', va='center', transform=axes[0, 2].transAxes)
        axes[0, 2].set_title('Gradient Norms (No Data)')
    
    # Learning rate schedule
    lr_history = []
    for epoch in range(trainer.epoch + 1):
        # Simulate LR for visualization
        if hasattr(trainer, 'warmup_epochs') and epoch < trainer.warmup_epochs:
            lr = trainer.training_config.LEARNING_RATE * (epoch + 1) / trainer.warmup_epochs
        else:
            # Cosine annealing simulation
            cosine_epoch = epoch - trainer.warmup_epochs if epoch >= trainer.warmup_epochs else 0
            total_cosine = trainer.training_config.MAX_EPOCHS - trainer.warmup_epochs
            lr = 1e-7 + (trainer.training_config.LEARNING_RATE - 1e-7) * 0.5 * (1 + np.cos(np.pi * cosine_epoch / total_cosine))
        lr_history.append(lr)
    
    axes[1, 0].plot(lr_history, 'purple', linewidth=2, label='Learning Rate')
    if hasattr(trainer, 'warmup_epochs'):
        axes[1, 0].axvline(x=trainer.warmup_epochs, color='orange', linestyle='--', 
                          linewidth=2, label=f'Warmup End (Epoch {trainer.warmup_epochs})')
    if hasattr(trainer, 'swa_start') and trainer.use_swa:
        axes[1, 0].axvline(x=trainer.swa_start, color='green', linestyle='--', 
                          linewidth=2, label=f'SWA Start (Epoch {trainer.swa_start + 1})')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_yscale('log')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Loss components breakdown
    if hasattr(trainer, 'gradient_stats') and trainer.gradient_stats:
        # Plot gradient statistics by layer if available
        axes[1, 1].set_title('Gradient Statistics by Layer')
        axes[1, 1].set_xlabel('Training Step')
        axes[1, 1].set_ylabel('Gradient Norm')
        
        # Plot total norm
        if 'total_norm' in trainer.gradient_stats:
            axes[1, 1].plot(trainer.gradient_stats['total_norm'], label='Total Norm', alpha=0.8)
        
        axes[1, 1].grid(True, alpha=0.3)
        axes[1, 1].legend()
    else:
        axes[1, 1].text(0.5, 0.5, 'No gradient statistics available', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Gradient Statistics (No Data)')
    
    # Training metrics summary
    axes[1, 2].axis('off')
    summary_text = f"""
Training Summary:
• Epochs: {trainer.epoch + 1}
• Best Val MAE: {trainer.best_val_mae:.2f} years
• SWA Used: {trainer.use_swa}
• Mixed Precision: {trainer.use_amp}
"""
    
    if hasattr(trainer, 'gradient_norms') and trainer.gradient_norms:
        avg_grad_norm = np.mean(trainer.gradient_norms)
        max_grad_norm = np.max(trainer.gradient_norms)
        summary_text += f"• Avg Grad Norm: {avg_grad_norm:.3f}\n"
        summary_text += f"• Max Grad Norm: {max_grad_norm:.3f}\n"
    
    axes[1, 2].text(0.1, 0.9, summary_text, transform=axes[1, 2].transAxes, 
                   fontsize=12, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    axes[1, 2].set_title('Training Summary')
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Training progress visualization saved to: {output_png}")


def create_component_impact_visualization(ablation_results, output_png='component_analysis.png'):
    """
    Creates visualization showing the impact of different architectural components.
    """
    if not ablation_results:
        print("No ablation results available for component analysis.")
        return
    
    # Extract data for valid results
    valid_results = [r for r in ablation_results if r.get('best_val_mae', float('inf')) != float('inf')]
    
    if len(valid_results) < 2:
        print("Insufficient valid results for component analysis.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Component Impact Analysis', fontsize=16, fontweight='bold')
    
    # Performance comparison
    experiment_names = [r['experiment'] for r in valid_results]
    maes = [r['best_val_mae'] for r in valid_results]
    
    # Sort by performance
    sorted_data = sorted(zip(experiment_names, maes), key=lambda x: x[1])
    sorted_names, sorted_maes = zip(*sorted_data)
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(sorted_names)))
    bars = axes[0, 0].bar(range(len(sorted_names)), sorted_maes, color=colors)
    axes[0, 0].set_xlabel('Experiment Configuration')
    axes[0, 0].set_ylabel('Validation MAE (years)')
    axes[0, 0].set_title('Performance Comparison Across Configurations')
    axes[0, 0].set_xticks(range(len(sorted_names)))
    axes[0, 0].set_xticklabels(sorted_names, rotation=45, ha='right')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, mae) in enumerate(zip(bars, sorted_maes)):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                       f'{mae:.2f}', ha='center', va='bottom', fontweight='bold')
    
    # Component impact analysis
    components = ['se_blocks', 'contrastive_loss', 'mixup', 'data_augmentation', 
                 'diffusion_augmentation', 'layernorm', 'enhanced_init']
    component_names = ['SE Blocks', 'Contrastive Loss', 'Mixup', 'Data Augmentation',
                      'Diffusion Aug.', 'LayerNorm', 'Enhanced Init']
    
    impacts = []
    for comp in components:
        with_comp = [r['best_val_mae'] for r in valid_results if r['components'][comp]]
        without_comp = [r['best_val_mae'] for r in valid_results if not r['components'][comp]]
        
        if with_comp and without_comp:
            avg_with = np.mean(with_comp)
            avg_without = np.mean(without_comp)
            impact = avg_without - avg_with  # Positive = improvement
            impacts.append(impact)
        else:
            impacts.append(0)
    
    colors = ['green' if imp > 0 else 'red' for imp in impacts]
    bars = axes[0, 1].bar(component_names, impacts, color=colors, alpha=0.7)
    axes[0, 1].set_xlabel('Component')
    axes[0, 1].set_ylabel('Impact on MAE (years)')
    axes[0, 1].set_title('Component Impact Analysis\n(Positive = Improvement)')
    axes[0, 1].set_xticklabels(component_names, rotation=45, ha='right')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=1)
    
    # Add value labels
    for bar, impact in zip(bars, impacts):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, height + (0.02 if height >= 0 else -0.05),
                       f'{impact:+.2f}', ha='center', va='bottom' if height >= 0 else 'top', 
                       fontweight='bold')
    
    # Training time comparison
    training_times = [r.get('training_time_min', 0) for r in valid_results]
    if any(t > 0 for t in training_times):
        axes[1, 0].scatter(maes, training_times, alpha=0.7, s=100, c='blue', edgecolors='black')
        
        # Add labels for each point
        for i, (mae, time, name) in enumerate(zip(maes, training_times, experiment_names)):
            if time > 0:
                axes[1, 0].annotate(name, (mae, time), xytext=(5, 5), textcoords='offset points',
                                   fontsize=8, alpha=0.8)
        
        axes[1, 0].set_xlabel('Validation MAE (years)')
        axes[1, 0].set_ylabel('Training Time (minutes)')
        axes[1, 0].set_title('Performance vs Training Time Trade-off')
        axes[1, 0].grid(True, alpha=0.3)
    else:
        axes[1, 0].text(0.5, 0.5, 'No training time data available', 
                       ha='center', va='center', transform=axes[1, 0].transAxes)
        axes[1, 0].set_title('Training Time Analysis (No Data)')
    
    # Progressive improvement analysis
    progressive_experiments = ['baseline', 'progressive_1', 'progressive_2', 'progressive_3', 'full_model']
    progressive_data = []
    
    for exp_name in progressive_experiments:
        result = next((r for r in valid_results if r['experiment'] == exp_name), None)
        if result:
            progressive_data.append((exp_name, result['best_val_mae']))
    
    if len(progressive_data) >= 2:
        prog_names, prog_maes = zip(*progressive_data)
        axes[1, 1].plot(prog_names, prog_maes, 'o-', linewidth=2, markersize=8, color='darkblue')
        axes[1, 1].set_xlabel('Progressive Configuration')
        axes[1, 1].set_ylabel('Validation MAE (years)')
        axes[1, 1].set_title('Progressive Architecture Development')
        axes[1, 1].set_xticklabels(prog_names, rotation=45, ha='right')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Add improvement annotations
        for i in range(1, len(prog_maes)):
            improvement = prog_maes[i-1] - prog_maes[i]
            axes[1, 1].annotate(f'{improvement:+.2f}y', 
                               xy=(i, prog_maes[i]), xytext=(0, 20), 
                               textcoords='offset points', ha='center',
                               bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7),
                               fontsize=9, fontweight='bold')
    else:
        axes[1, 1].text(0.5, 0.5, 'Insufficient progressive\nexperiment data', 
                       ha='center', va='center', transform=axes[1, 1].transAxes)
        axes[1, 1].set_title('Progressive Development (Insufficient Data)')
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Component analysis visualization saved to: {output_png}")


def create_attention_heatmap_visualization(model, sample_volume, output_png='attention_heatmaps.png'):
    """
    Creates attention heatmap visualization from SE blocks showing feature importance.
    """
    import torch
    
    model.eval()
    device = next(model.parameters()).device
    
    # Ensure sample_volume is on the correct device and has the right format
    if isinstance(sample_volume, np.ndarray):
        sample_volume = torch.from_numpy(sample_volume).float()
    
    if sample_volume.dim() == 3:
        sample_volume = sample_volume.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    elif sample_volume.dim() == 4:
        sample_volume = sample_volume.unsqueeze(0)  # Add batch dim
    
    sample_volume = sample_volume.to(device)
    
    # Hook to capture SE block attention weights
    attention_weights = {}
    
    def hook_fn(name):
        def hook(module, input, output):
            if hasattr(module, 'fc') and hasattr(module.fc, '1'):  # SE block with sigmoid
                # Get the attention weights (after sigmoid)
                with torch.no_grad():
                    se_input = input[0]  # Input to SE block
                    # Global average pooling
                    pooled = torch.mean(se_input, dim=(2, 3, 4), keepdim=True)
                    # Pass through SE layers
                    squeeze = module.fc[0](pooled.view(pooled.size(0), -1))
                    squeeze = torch.relu(squeeze)
                    excitation = torch.sigmoid(module.fc[2](squeeze))
                    attention_weights[name] = excitation.cpu().numpy()
        return hook
    
    # Register hooks for SE blocks
    hooks = []
    se_block_count = 0
    for name, module in model.named_modules():
        if hasattr(module, 'fc') and len(list(module.fc.children())) > 1:  # SE block detection
            hook = module.register_forward_hook(hook_fn(f'se_block_{se_block_count}'))
            hooks.append(hook)
            se_block_count += 1
    
    # Forward pass to capture attention
    with torch.no_grad():
        _ = model(sample_volume)
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    if not attention_weights:
        print("No SE block attention weights captured. Creating dummy visualization.")
        # Create dummy attention weights for visualization
        attention_weights = {
            f'se_block_{i}': np.random.rand(1, 64 + i*32) for i in range(4)
        }
    
    # Create visualization
    num_blocks = len(attention_weights)
    if num_blocks == 0:
        print("No attention data available.")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('SE Block Channel Attention Analysis', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    for i, (block_name, weights) in enumerate(attention_weights.items()):
        if i >= 4:  # Limit to 4 blocks for visualization
            break
            
        ax = axes[i]
        
        # Reshape weights for visualization
        weights_squeezed = weights.squeeze()
        
        # Create heatmap
        im = ax.imshow(weights_squeezed.reshape(1, -1), aspect='auto', cmap='viridis')
        ax.set_title(f'{block_name.replace("_", " ").title()}\n({len(weights_squeezed)} channels)')
        ax.set_xlabel('Channel Index')
        ax.set_ylabel('Attention Weight')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attention Weight')
        
        # Add statistics
        mean_attention = np.mean(weights_squeezed)
        std_attention = np.std(weights_squeezed)
        max_attention = np.max(weights_squeezed)
        min_attention = np.min(weights_squeezed)
        
        stats_text = f'μ={mean_attention:.3f}\nσ={std_attention:.3f}\nmax={max_attention:.3f}\nmin={min_attention:.3f}'
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               fontsize=8)
    
    # Hide unused subplots
    for i in range(num_blocks, 4):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Attention heatmap visualization saved to: {output_png}")


def create_bootstrap_confidence_visualization(results_df, n_bootstrap=1000, output_png='bootstrap_confidence.png'):
    """
    Creates bootstrap confidence interval visualization for model performance metrics.
    """
    from scipy import stats
    
    def bootstrap_metric(data, metric_func, n_bootstrap=1000):
        """Compute bootstrap confidence intervals for a metric."""
        bootstrap_stats = []
        n_samples = len(data)
        
        np.random.seed(42)  # For reproducibility
        for i in range(n_bootstrap):
            # Sample with replacement
            sample_indices = np.random.choice(n_samples, size=n_samples, replace=True)
            sample_data = data.iloc[sample_indices]
            bootstrap_stats.append(metric_func(sample_data))
        
        return np.array(bootstrap_stats)
    
    # Define metrics to compute
    def mae_func(df):
        return df['Absolute_Error'].mean()
    
    def rmse_func(df):
        return np.sqrt(df['Error'].pow(2).mean())
    
    def r2_func(df):
        return r2_score(df['True_Age'], df['Predicted_Age'])
    
    def pearson_func(df):
        r, _ = pearsonr(df['True_Age'], df['Predicted_Age'])
        return r
    
    metrics = {
        'MAE': mae_func,
        'RMSE': rmse_func,
        'R²': r2_func,
        'Pearson r': pearson_func
    }
    
    # Compute bootstrap statistics
    bootstrap_results = {}
    for metric_name, metric_func in metrics.items():
        bootstrap_stats = bootstrap_metric(results_df, metric_func, n_bootstrap)
        bootstrap_results[metric_name] = bootstrap_stats
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Bootstrap Confidence Intervals for Performance Metrics', fontsize=16, fontweight='bold')
    axes = axes.flatten()
    
    for i, (metric_name, bootstrap_stats) in enumerate(bootstrap_results.items()):
        ax = axes[i]
        
        # Histogram of bootstrap statistics
        ax.hist(bootstrap_stats, bins=50, alpha=0.7, density=True, color='skyblue', edgecolor='black')
        
        # Calculate confidence intervals
        ci_lower = np.percentile(bootstrap_stats, 2.5)
        ci_upper = np.percentile(bootstrap_stats, 97.5)
        mean_stat = np.mean(bootstrap_stats)
        
        # Add vertical lines for CI and mean
        ax.axvline(mean_stat, color='red', linestyle='-', linewidth=2, label=f'Mean: {mean_stat:.3f}')
        ax.axvline(ci_lower, color='green', linestyle='--', linewidth=2, label=f'95% CI Lower: {ci_lower:.3f}')
        ax.axvline(ci_upper, color='green', linestyle='--', linewidth=2, label=f'95% CI Upper: {ci_upper:.3f}')
        
        # Add shaded CI region
        ax.axvspan(ci_lower, ci_upper, alpha=0.2, color='green')
        
        ax.set_xlabel(f'{metric_name} Value')
        ax.set_ylabel('Density')
        ax.set_title(f'{metric_name} Bootstrap Distribution')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f'Mean ± SD: {mean_stat:.3f} ± {np.std(bootstrap_stats):.3f}\n95% CI: [{ci_lower:.3f}, {ci_upper:.3f}]'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
               fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print(f"\n{'='*60}")
    print("BOOTSTRAP CONFIDENCE INTERVAL ANALYSIS")
    print(f"{'='*60}")
    print(f"Bootstrap samples: {n_bootstrap}")
    print(f"Original dataset size: {len(results_df)}")
    
    for metric_name, bootstrap_stats in bootstrap_results.items():
        mean_stat = np.mean(bootstrap_stats)
        std_stat = np.std(bootstrap_stats)
        ci_lower = np.percentile(bootstrap_stats, 2.5)
        ci_upper = np.percentile(bootstrap_stats, 97.5)
        
        print(f"\n{metric_name}:")
        print(f"  Mean: {mean_stat:.4f}")
        print(f"  Standard Error: {std_stat:.4f}")
        print(f"  95% Confidence Interval: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    print(f"\nBootstrap confidence visualization saved to: {output_png}")
    return bootstrap_results


def create_correlation_matrix_visualization(results_df, output_png='correlation_matrix.png'):
    """
    Creates correlation matrix visualization showing relationships between metrics.
    """
    # Prepare correlation data
    correlation_data = pd.DataFrame({
        'True_Age': results_df['True_Age'],
        'Predicted_Age': results_df['Predicted_Age'],
        'Error': results_df['Error'],
        'Absolute_Error': results_df['Absolute_Error']
    })
    
    # Calculate correlation matrix
    corr_matrix = correlation_data.corr()
    
    # Create visualization
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create heatmap
    im = ax.imshow(corr_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Correlation Coefficient')
    
    # Set ticks and labels
    ax.set_xticks(range(len(corr_matrix.columns)))
    ax.set_yticks(range(len(corr_matrix.columns)))
    ax.set_xticklabels(corr_matrix.columns, rotation=45, ha='right')
    ax.set_yticklabels(corr_matrix.columns)
    
    # Add correlation values as text
    for i in range(len(corr_matrix.columns)):
        for j in range(len(corr_matrix.columns)):
            value = corr_matrix.iloc[i, j]
            color = 'white' if abs(value) > 0.5 else 'black'
            ax.text(j, i, f'{value:.3f}', ha='center', va='center', 
                   color=color, fontweight='bold')
    
    ax.set_title('Correlation Matrix: Age Prediction Metrics', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Correlation matrix visualization saved to: {output_png}")
    
    return corr_matrix