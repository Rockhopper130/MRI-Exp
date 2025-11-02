"""
Enhanced Architecture Comparison Script with Dice Score Evaluation and Visualizations

Compares SGMRN with baseline 3D UNET:
1. Model parameters and architecture
2. Actual Dice scores on validation data
3. Per-class Dice scores
4. Visualizations of registration results
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import sys
import os
from pathlib import Path
import time
from tqdm import tqdm

# Add paths for imports
sys.path.append('/shared/home/v_nishchay_nilabh/code/seg-seg-reg/Segmentation-Map-Registration')

from novel_model import SGMRN, SpatialTransformer
from model import UNet, SpatialTransformer as BaselineSTN
from novel_losses import dice_loss


def load_models(baseline_path, sgmrn_path, device):
    """Load both baseline and SGMRN models."""
    print("Loading models...")
    
    # Baseline UNET
    baseline = UNet(in_channels=10, out_channels=3).to(device)
    baseline_stn = BaselineSTN(size=(128, 128, 128), device=device).to(device)
    
    try:
        baseline.load_state_dict(torch.load(baseline_path, map_location=device))
        print(f"✓ Loaded baseline from {baseline_path}")
    except Exception as e:
        print(f"⚠ Warning: Could not load baseline weights: {e}")
        print("  Using randomly initialized baseline for comparison")
    
    # SGMRN
    sgmrn = SGMRN(in_channels=5, seg_channels=5).to(device)
    sgmrn_stn = SpatialTransformer(size=(128, 128, 128), device=device).to(device)
    
    try:
        checkpoint = torch.load(sgmrn_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            sgmrn.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded SGMRN from {sgmrn_path}")
            if 'val_dice' in checkpoint:
                print(f"  Checkpoint validation Dice: {checkpoint['val_dice']:.4f}")
        else:
            sgmrn.load_state_dict(checkpoint)
            print(f"✓ Loaded SGMRN from {sgmrn_path}")
    except Exception as e:
        print(f"⚠ Warning: Could not load SGMRN weights: {e}")
        print("  Using randomly initialized SGMRN for comparison")
    
    baseline.eval()
    sgmrn.eval()
    
    return baseline, baseline_stn, sgmrn, sgmrn_stn


def load_validation_data(val_txt, template_path, num_samples=None):
    """Load validation samples."""
    if num_samples is None:
        print(f"\nLoading ALL validation data...")
    else:
        print(f"\nLoading validation data (first {num_samples} samples)...")
    
    # Load template
    template = np.load(template_path)
    template = torch.from_numpy(template).float().unsqueeze(0)
    template = F.interpolate(template, size=(128, 128, 128), mode='nearest')
    
    # Load validation samples
    samples = []
    with open(val_txt, 'r') as f:
        for i, line in enumerate(f):
            if num_samples is not None and i >= num_samples:
                break
            sample_path = line.strip()
            sample = np.load(sample_path)
            sample = torch.from_numpy(sample).float().unsqueeze(0)
            sample = F.interpolate(sample, size=(128, 128, 128), mode='nearest')
            samples.append((template, sample, sample_path))
    
    print(f"✓ Loaded {len(samples)} validation samples")
    return samples


def compute_per_class_dice(pred, target, num_classes=5):
    """Compute Dice score for each class."""
    per_class_dice = []
    for c in range(num_classes):
        pred_c = pred[:, c:c+1, :, :, :]
        target_c = target[:, c:c+1, :, :, :]
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        dice_c = (2. * intersection + 1e-5) / (union + 1e-5)
        per_class_dice.append(dice_c.item())
    
    return per_class_dice


def evaluate_model(model, stn, samples, device, model_name):
    """Evaluate model on validation samples."""
    print(f"\nEvaluating {model_name}...")
    
    all_dice_scores = []
    all_per_class_dice = []
    all_results = []
    
    model.eval()
    
    with torch.no_grad():
        for template, fixed, sample_path in tqdm(samples, desc=f'{model_name}'):
            template = template.to(device)
            fixed = fixed.to(device)
            
            # Forward pass
            if isinstance(model, SGMRN):
                final_flow, _, _ = model(template, fixed, template, fixed)
            else:
                input_concat = torch.cat([template, fixed], dim=1)
                final_flow = model(input_concat)
            
            # Warp
            warped = stn(template, final_flow)
            
            # Compute Dice
            overall_dice = 1 - dice_loss(warped, fixed).item()
            per_class_dice = compute_per_class_dice(warped, fixed)
            
            all_dice_scores.append(overall_dice)
            all_per_class_dice.append(per_class_dice)
            all_results.append({
                'template': template.cpu(),
                'fixed': fixed.cpu(),
                'warped': warped.cpu(),
                'flow': final_flow.cpu(),
                'dice': overall_dice,
                'per_class_dice': per_class_dice,
                'path': sample_path
            })
    
    return all_dice_scores, all_per_class_dice, all_results


def create_visualizations(baseline_results, sgmrn_results, output_dir):
    """Create comparison visualizations."""
    print(f"\nCreating visualizations in {output_dir}...")
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Dice Score Comparison Bar Chart
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Overall Dice comparison
    ax = axes[0, 0]
    baseline_dice = [r['dice'] for r in baseline_results]
    sgmrn_dice = [r['dice'] for r in sgmrn_results]
    
    x = np.arange(len(baseline_dice))
    width = 0.35
    
    ax.bar(x - width/2, baseline_dice, width, label='Baseline UNET', alpha=0.8)
    ax.bar(x + width/2, sgmrn_dice, width, label='SGMRN', alpha=0.8)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Dice Score')
    ax.set_title('Overall Dice Score Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    # Average Dice comparison
    ax = axes[0, 1]
    models = ['Baseline\nUNET', 'SGMRN']
    avg_dice = [np.mean(baseline_dice), np.mean(sgmrn_dice)]
    std_dice = [np.std(baseline_dice), np.std(sgmrn_dice)]
    
    bars = ax.bar(models, avg_dice, yerr=std_dice, capsize=10, alpha=0.8, 
                   color=['#1f77b4', '#ff7f0e'])
    ax.set_ylabel('Average Dice Score')
    ax.set_title('Average Dice Score ± Std')
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    # Add value labels on bars
    for bar, val, std in zip(bars, avg_dice, std_dice):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.3f}±{std:.3f}',
                ha='center', va='bottom', fontweight='bold')
    
    # Per-class Dice comparison
    ax = axes[1, 0]
    class_names = ['Background', 'CSF', 'Gray\nMatter', 'White\nMatter', 'Other']
    baseline_per_class = np.mean([r['per_class_dice'] for r in baseline_results], axis=0)
    sgmrn_per_class = np.mean([r['per_class_dice'] for r in sgmrn_results], axis=0)
    
    x = np.arange(len(class_names))
    width = 0.35
    
    ax.bar(x - width/2, baseline_per_class, width, label='Baseline UNET', alpha=0.8)
    ax.bar(x + width/2, sgmrn_per_class, width, label='SGMRN', alpha=0.8)
    ax.set_xlabel('Class')
    ax.set_ylabel('Average Dice Score')
    ax.set_title('Per-Class Dice Score Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=0, ha='center')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1])
    
    # Improvement percentage
    ax = axes[1, 1]
    improvement = ((np.array(sgmrn_dice) - np.array(baseline_dice)) / np.array(baseline_dice)) * 100
    colors = ['green' if x > 0 else 'red' for x in improvement]
    
    ax.bar(range(len(improvement)), improvement, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_xlabel('Sample Index')
    ax.set_ylabel('Improvement (%)')
    ax.set_title('SGMRN Improvement over Baseline (%)')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add average line
    avg_improvement = np.mean(improvement)
    ax.axhline(y=avg_improvement, color='blue', linestyle='--', linewidth=2,
               label=f'Avg: {avg_improvement:+.1f}%')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dice_comparison.png'), dpi=150, bbox_inches='tight')
    print(f"✓ Saved dice_comparison.png")
    plt.close()
    
    # 2. Sample Registration Visualizations with Ground Truth
    num_viz_samples = min(10, len(baseline_results))
    
    for idx in range(num_viz_samples):
        fig, axes = plt.subplots(4, 5, figsize=(20, 16))
        
        baseline_res = baseline_results[idx]
        sgmrn_res = sgmrn_results[idx]
        
        # Get middle slices
        template = baseline_res['template'][0].numpy()
        fixed = baseline_res['fixed'][0].numpy()
        baseline_warped = baseline_res['warped'][0].numpy()
        sgmrn_warped = sgmrn_res['warped'][0].numpy()
        
        slice_idx = template.shape[2] // 2  # Middle axial slice
        
        class_names = ['Background', 'CSF', 'Gray Matter', 'White Matter', 'Other']
        
        # Row 1: Template (Moving)
        for c in range(5):
            axes[0, c].imshow(template[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            axes[0, c].set_title(f'Template (Moving)\n{class_names[c]}', fontsize=10, fontweight='bold')
            axes[0, c].axis('off')
        
        # Row 2: Ground Truth (Fixed)
        for c in range(5):
            axes[1, c].imshow(fixed[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            axes[1, c].set_title(f'Ground Truth (Fixed)\n{class_names[c]}', fontsize=10, fontweight='bold')
            axes[1, c].axis('off')
        
        # Row 3: Baseline warped
        for c in range(5):
            axes[2, c].imshow(baseline_warped[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            dice_c = baseline_res['per_class_dice'][c]
            axes[2, c].set_title(f'Baseline Warped\n{class_names[c]}\nDice: {dice_c:.3f}', 
                                fontsize=9)
            axes[2, c].axis('off')
        
        # Row 4: SGMRN warped
        for c in range(5):
            axes[3, c].imshow(sgmrn_warped[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            dice_c = sgmrn_res['per_class_dice'][c]
            improvement_c = sgmrn_res['per_class_dice'][c] - baseline_res['per_class_dice'][c]
            color = 'green' if improvement_c > 0 else 'red'
            axes[3, c].set_title(f'SGMRN Warped\n{class_names[c]}\nDice: {dice_c:.3f} ({improvement_c:+.3f})', 
                                fontsize=9, color=color)
            axes[3, c].axis('off')
        
        # Add overall title
        improvement = sgmrn_res["dice"] - baseline_res["dice"]
        improvement_pct = (improvement / baseline_res["dice"]) * 100
        fig.suptitle(
            f'Sample {idx+1} Registration Comparison\n'
            f'Baseline Dice: {baseline_res["dice"]:.4f} | '
            f'SGMRN Dice: {sgmrn_res["dice"]:.4f} | '
            f'Improvement: {improvement:.4f} ({improvement_pct:+.1f}%)',
            fontsize=14, fontweight='bold'
        )
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'sample_{idx+1:02d}_registration.png'), 
                   dpi=150, bbox_inches='tight')
        print(f"✓ Saved sample_{idx+1:02d}_registration.png")
        plt.close()
    
    # 3. Deformation Field Visualization
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    for idx in range(min(2, len(baseline_results))):
        baseline_flow = baseline_results[idx]['flow'][0].numpy()
        sgmrn_flow = sgmrn_results[idx]['flow'][0].numpy()
        
        slice_idx = baseline_flow.shape[2] // 2
        
        # Baseline flow
        for i, (ax, component, title) in enumerate(zip(axes[idx, :], 
                                                        [baseline_flow[0], baseline_flow[1], baseline_flow[2]],
                                                        ['X', 'Y', 'Z'])):
            im = ax.imshow(component[:, :, slice_idx].T, cmap='RdBu_r', origin='lower',
                          vmin=-0.1, vmax=0.1)
            ax.set_title(f'{"Baseline" if idx == 0 else "SGMRN"} Sample {idx+1}\nFlow {title}', 
                        fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'deformation_fields.png'), dpi=150, bbox_inches='tight')
    print(f"✓ Saved deformation_fields.png")
    plt.close()
    
    # 4. Best SGMRN Improvements Visualization
    print("\nCreating best improvements visualization...")
    
    # Sort by improvement
    improvements = [(i, sgmrn_results[i]['dice'] - baseline_results[i]['dice']) 
                   for i in range(len(baseline_results))]
    improvements.sort(key=lambda x: x[1], reverse=True)
    
    # Take top 10 improvements
    top_improvements = improvements[:min(10, len(improvements))]
    
    fig, axes = plt.subplots(5, 2, figsize=(16, 32))
    axes = axes.flatten()
    
    for plot_idx, (sample_idx, improvement) in enumerate(top_improvements):
        baseline_res = baseline_results[sample_idx]
        sgmrn_res = sgmrn_results[sample_idx]
        
        # Create composite visualization (all classes overlaid)
        template = baseline_res['template'][0].numpy()
        fixed = baseline_res['fixed'][0].numpy()
        baseline_warped = baseline_res['warped'][0].numpy()
        sgmrn_warped = sgmrn_res['warped'][0].numpy()
        
        slice_idx = template.shape[2] // 2
        
        # Create RGB overlay (using classes 1, 2, 3 as R, G, B)
        def create_overlay(seg):
            overlay = np.zeros((seg.shape[1], seg.shape[2], 3))
            overlay[:, :, 0] = seg[1, :, :, slice_idx]  # CSF - Red
            overlay[:, :, 1] = seg[2, :, :, slice_idx]  # Gray Matter - Green
            overlay[:, :, 2] = seg[3, :, :, slice_idx]  # White Matter - Blue
            return overlay.T
        
        # Create 2x2 grid for this sample
        ax = axes[plot_idx]
        
        # Show side-by-side comparison
        comparison = np.hstack([
            create_overlay(fixed),
            create_overlay(baseline_warped),
            create_overlay(sgmrn_warped)
        ])
        
        ax.imshow(comparison, origin='lower')
        ax.set_title(
            f'Sample {sample_idx+1} (Rank #{plot_idx+1})\n'
            f'Ground Truth | Baseline ({baseline_res["dice"]:.3f}) | '
            f'SGMRN ({sgmrn_res["dice"]:.3f})\n'
            f'Improvement: {improvement:.4f} ({(improvement/baseline_res["dice"])*100:+.1f}%)',
            fontsize=10, fontweight='bold'
        )
        ax.axis('off')
    
    fig.suptitle(
        'Top 10 Samples Where SGMRN Outperforms Baseline\n'
        '(RGB: Red=CSF, Green=Gray Matter, Blue=White Matter)',
        fontsize=16, fontweight='bold'
    )
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'best_sgmrn_improvements.png'), 
               dpi=150, bbox_inches='tight')
    print(f"✓ Saved best_sgmrn_improvements.png")
    plt.close()
    
    # 5. Detailed comparison for top 3 improvements
    print("\nCreating detailed comparison for top 3 improvements...")
    
    for rank, (sample_idx, improvement) in enumerate(top_improvements[:3]):
        fig, axes = plt.subplots(4, 5, figsize=(20, 16))
        
        baseline_res = baseline_results[sample_idx]
        sgmrn_res = sgmrn_results[sample_idx]
        
        template = baseline_res['template'][0].numpy()
        fixed = baseline_res['fixed'][0].numpy()
        baseline_warped = baseline_res['warped'][0].numpy()
        sgmrn_warped = sgmrn_res['warped'][0].numpy()
        
        slice_idx = template.shape[2] // 2
        class_names = ['Background', 'CSF', 'Gray Matter', 'White Matter', 'Other']
        
        # Row 1: Template
        for c in range(5):
            axes[0, c].imshow(template[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            axes[0, c].set_title(f'Template\n{class_names[c]}', fontsize=10, fontweight='bold')
            axes[0, c].axis('off')
        
        # Row 2: Ground Truth
        for c in range(5):
            axes[1, c].imshow(fixed[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            axes[1, c].set_title(f'Ground Truth\n{class_names[c]}', fontsize=10, fontweight='bold')
            axes[1, c].axis('off')
        
        # Row 3: Baseline
        for c in range(5):
            axes[2, c].imshow(baseline_warped[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            dice_c = baseline_res['per_class_dice'][c]
            axes[2, c].set_title(f'Baseline\n{class_names[c]}\nDice: {dice_c:.3f}', fontsize=9)
            axes[2, c].axis('off')
        
        # Row 4: SGMRN
        for c in range(5):
            axes[3, c].imshow(sgmrn_warped[c, :, :, slice_idx].T, cmap='gray', origin='lower')
            dice_c = sgmrn_res['per_class_dice'][c]
            improvement_c = sgmrn_res['per_class_dice'][c] - baseline_res['per_class_dice'][c]
            axes[3, c].set_title(f'SGMRN\n{class_names[c]}\nDice: {dice_c:.3f} ({improvement_c:+.3f})', 
                                fontsize=9, color='green' if improvement_c > 0 else 'red')
            axes[3, c].axis('off')
        
        fig.suptitle(
            f'Best Improvement Rank #{rank+1} (Sample {sample_idx+1})\n'
            f'Baseline: {baseline_res["dice"]:.4f} → SGMRN: {sgmrn_res["dice"]:.4f} '
            f'(+{improvement:.4f}, +{(improvement/baseline_res["dice"])*100:.1f}%)',
            fontsize=14, fontweight='bold'
        )
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'best_improvement_rank_{rank+1}.png'), 
                   dpi=150, bbox_inches='tight')
        print(f"✓ Saved best_improvement_rank_{rank+1}.png")
        plt.close()
    
    print(f"\n✓ All visualizations saved to {output_dir}")


def print_summary_statistics(baseline_dice, baseline_per_class, sgmrn_dice, sgmrn_per_class):
    """Print summary statistics."""
    print("\n" + "="*80)
    print("DICE SCORE EVALUATION RESULTS")
    print("="*80)
    
    print("\nOverall Dice Scores:")
    print(f"  Baseline UNET: {np.mean(baseline_dice):.4f} ± {np.std(baseline_dice):.4f}")
    print(f"  SGMRN:         {np.mean(sgmrn_dice):.4f} ± {np.std(sgmrn_dice):.4f}")
    
    improvement = np.mean(sgmrn_dice) - np.mean(baseline_dice)
    improvement_pct = (improvement / np.mean(baseline_dice)) * 100
    
    print(f"\n  Improvement:   {improvement:+.4f} ({improvement_pct:+.1f}%)")
    
    print("\nPer-Class Dice Scores:")
    class_names = ['Background', 'CSF', 'Gray Matter', 'White Matter', 'Other']
    
    baseline_avg = np.mean(baseline_per_class, axis=0)
    sgmrn_avg = np.mean(sgmrn_per_class, axis=0)
    
    print(f"  {'Class':<15} {'Baseline':<12} {'SGMRN':<12} {'Improvement':<12}")
    print(f"  {'-'*15} {'-'*12} {'-'*12} {'-'*12}")
    
    for i, name in enumerate(class_names):
        imp = sgmrn_avg[i] - baseline_avg[i]
        imp_pct = (imp / baseline_avg[i]) * 100 if baseline_avg[i] > 0 else 0
        print(f"  {name:<15} {baseline_avg[i]:.4f}       {sgmrn_avg[i]:.4f}       "
              f"{imp:+.4f} ({imp_pct:+.1f}%)")
    
    print("\nStatistical Significance:")
    from scipy import stats
    t_stat, p_value = stats.ttest_rel(baseline_dice, sgmrn_dice)
    print(f"  Paired t-test: t={t_stat:.4f}, p={p_value:.6f}")
    
    if p_value < 0.001:
        print(f"  *** Highly significant improvement (p < 0.001)")
    elif p_value < 0.01:
        print(f"  ** Significant improvement (p < 0.01)")
    elif p_value < 0.05:
        print(f"  * Significant improvement (p < 0.05)")
    else:
        print(f"  Not statistically significant (p >= 0.05)")
    
    print("="*80)


def main():
    # Configuration
    baseline_weights = '/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/weights/best_model.pth'
    sgmrn_weights = '/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/weights/sgmrn/best_model_sgmrn.pth'
    val_txt = '/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/val.txt'
    template_path = '/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/scans/OASIS_OAS1_0406_MR1/seg4_onehot.npy'
    output_dir = os.path.expanduser('~/code/seg-seg-reg/viz')
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load models
    baseline, baseline_stn, sgmrn, sgmrn_stn = load_models(
        baseline_weights, sgmrn_weights, device
    )
    
    # Load ALL validation data
    samples = load_validation_data(val_txt, template_path, num_samples=None)
    
    # Evaluate baseline
    baseline_dice, baseline_per_class, baseline_results = evaluate_model(
        baseline, baseline_stn, samples, device, "Baseline UNET"
    )
    
    # Evaluate SGMRN
    sgmrn_dice, sgmrn_per_class, sgmrn_results = evaluate_model(
        sgmrn, sgmrn_stn, samples, device, "SGMRN"
    )
    
    # Print summary statistics
    print_summary_statistics(baseline_dice, baseline_per_class, 
                            sgmrn_dice, sgmrn_per_class)
    
    # Create visualizations
    create_visualizations(baseline_results, sgmrn_results, output_dir)
    
    print(f"\n✅ Comparison complete!")
    print(f"   Visualizations saved to: {output_dir}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

