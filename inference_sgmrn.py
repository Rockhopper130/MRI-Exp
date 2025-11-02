"""
Inference Script for Segmentation-Guided Multi-Scale Registration Network (SGMRN)

This script evaluates the trained SGMRN model on validation/test data and computes:
- Overall Dice Score
- Per-class Dice Scores
- Jacobian Determinant statistics (folding analysis)
- Deformation field statistics
- Inference time
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import argparse
import os
import logging
from datetime import datetime
from tqdm import tqdm
import sys

# Add parent directory to path for imports
sys.path.append('/shared/home/v_nishchay_nilabh/code/seg-seg-reg/Segmentation-Map-Registration')

from novel_model import SGMRN, SpatialTransformer
from novel_losses import dice_loss


class SegDataset(Dataset):
    """Dataset for loading segmentation maps."""
    def __init__(self, data_list_file: str, template_path: str, target_size=(128, 128, 128)):
        # Read subject paths from txt file
        with open(data_list_file, 'r') as file:
            self.subject_paths = file.read().splitlines()
        
        # Load moving template
        self.moving_template = np.load(template_path, mmap_mode='r', allow_pickle=True)
        self.moving_template = torch.from_numpy(np.array(self.moving_template)).float()
        
        # Interpolate template to target size
        self.moving_template = F.interpolate(
            self.moving_template.unsqueeze(0),
            size=target_size,
            mode='nearest'
        ).squeeze(0)
        
        self.target_size = target_size
    
    def __len__(self):
        return len(self.subject_paths)
    
    def __getitem__(self, idx):
        # Load fixed map
        fixed_map = np.load(self.subject_paths[idx], mmap_mode='r')
        fixed_map = torch.from_numpy(np.array(fixed_map)).float()
        
        # Resize fixed map
        fixed_map = F.interpolate(
            fixed_map.unsqueeze(0),
            size=self.target_size,
            mode='nearest'
        ).squeeze(0)
        
        return self.moving_template, fixed_map


def setup_logging(log_dir="logs"):
    """Sets up logging for the inference script."""
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(log_dir, f'sgmrn_inference_{timestamp}.txt')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    logger.info("="*60)
    logger.info("Starting SGMRN Inference...")
    logger.info("="*60)
    return logger, log_filename


def compute_per_class_dice(pred, target, num_classes=5):
    """
    Compute Dice score for each class separately.
    
    Args:
        pred: (B, C, D, H, W) - predicted segmentation
        target: (B, C, D, H, W) - target segmentation
        num_classes: number of classes
    
    Returns:
        per_class_dice: list of Dice scores per class
    """
    per_class_dice = []
    
    for c in range(num_classes):
        pred_c = pred[:, c:c+1, :, :, :]
        target_c = target[:, c:c+1, :, :, :]
        
        intersection = (pred_c * target_c).sum()
        union = pred_c.sum() + target_c.sum()
        
        dice_c = (2. * intersection + 1e-5) / (union + 1e-5)
        per_class_dice.append(dice_c.item())
    
    return per_class_dice


def compute_jacobian_determinant(flow):
    """
    Compute Jacobian determinant of deformation field.
    
    Args:
        flow: (B, 3, D, H, W) - deformation field
    
    Returns:
        det: (B, D-1, H-1, W-1) - Jacobian determinant at each voxel
    """
    B, C, D, H, W = flow.shape
    
    # Compute spatial gradients
    dx_dx = flow[:, 0, 1:, :, :] - flow[:, 0, :-1, :, :]
    dx_dy = flow[:, 0, :, 1:, :] - flow[:, 0, :, :-1, :]
    dx_dz = flow[:, 0, :, :, 1:] - flow[:, 0, :, :, :-1]
    
    dy_dx = flow[:, 1, 1:, :, :] - flow[:, 1, :-1, :, :]
    dy_dy = flow[:, 1, :, 1:, :] - flow[:, 1, :, :-1, :]
    dy_dz = flow[:, 1, :, :, 1:] - flow[:, 1, :, :, :-1]
    
    dz_dx = flow[:, 2, 1:, :, :] - flow[:, 2, :-1, :, :]
    dz_dy = flow[:, 2, :, 1:, :] - flow[:, 2, :, :-1, :]
    dz_dz = flow[:, 2, :, :, 1:] - flow[:, 2, :, :, :-1]
    
    # Match dimensions
    min_d = min(dx_dx.shape[1], dx_dy.shape[1], dx_dz.shape[1])
    min_h = min(dx_dx.shape[2], dx_dy.shape[2], dx_dz.shape[2])
    min_w = min(dx_dx.shape[3], dx_dy.shape[3], dx_dz.shape[3])
    
    dx_dx = dx_dx[:, :min_d, :min_h, :min_w]
    dx_dy = dx_dy[:, :min_d, :min_h, :min_w]
    dx_dz = dx_dz[:, :min_d, :min_h, :min_w]
    
    dy_dx = dy_dx[:, :min_d, :min_h, :min_w]
    dy_dy = dy_dy[:, :min_d, :min_h, :min_w]
    dy_dz = dy_dz[:, :min_d, :min_h, :min_w]
    
    dz_dx = dz_dx[:, :min_d, :min_h, :min_w]
    dz_dy = dz_dy[:, :min_d, :min_h, :min_w]
    dz_dz = dz_dz[:, :min_d, :min_h, :min_w]
    
    # Add identity
    dx_dx = dx_dx + 1.0
    dy_dy = dy_dy + 1.0
    dz_dz = dz_dz + 1.0
    
    # Compute determinant
    det = (dx_dx * (dy_dy * dz_dz - dy_dz * dz_dy) -
           dx_dy * (dy_dx * dz_dz - dy_dz * dz_dx) +
           dx_dz * (dy_dx * dz_dy - dy_dy * dz_dx))
    
    return det


def run_inference():
    """Main function to run the inference process."""
    parser = argparse.ArgumentParser(description='Run inference on SGMRN model')
    parser.add_argument('--val_txt', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/val.txt',
                       help='Path to validation file list')
    parser.add_argument('--template_path', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/scans/OASIS_OAS1_0406_MR1/seg4_onehot.npy',
                       help='Path to template segmentation map')
    parser.add_argument('--model_path', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/weights/sgmrn/best_model_sgmrn.pth',
                       help='Path to saved model checkpoint')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--device', type=str, default='cuda:2', help='Device to use')
    parser.add_argument('--log_dir', type=str,
                       default='/shared/home/v_nishchay_nilabh/code/seg-seg-reg/Cone-Method/logs',
                       help='Directory to save logs')
    args = parser.parse_args()
    
    logger, log_filename = setup_logging(args.log_dir)
    
    device = args.device
    logger.info(f"Using device: {device}")
    
    # Load dataset
    logger.info("Loading validation dataset...")
    try:
        val_dataset = SegDataset(args.val_txt, args.template_path)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, 
                               shuffle=False, num_workers=0)
        logger.info(f"Validation dataset loaded with {len(val_dataset)} samples.")
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return
    
    # Initialize model
    logger.info("Initializing SGMRN model...")
    model = SGMRN(in_channels=5, seg_channels=5).to(device)
    stn = SpatialTransformer(size=(128, 128, 128), device=device).to(device)
    
    # Load pre-trained weights
    try:
        checkpoint = torch.load(args.model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            logger.info(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
            logger.info(f"Model validation Dice: {checkpoint.get('val_dice', 'unknown')}")
        else:
            model.load_state_dict(checkpoint)
        logger.info(f"Successfully loaded model weights from '{args.model_path}'")
    except FileNotFoundError:
        logger.error(f"Model file not found at '{args.model_path}'")
        return
    except Exception as e:
        logger.error(f"Error loading model: {e}")
        return
    
    # Inference loop
    model.eval()
    
    # Metrics storage
    all_dice_scores = []
    all_per_class_dice = []
    all_jacobian_stats = []
    all_flow_magnitudes = []
    inference_times = []
    
    logger.info("="*60)
    logger.info("Starting inference...")
    logger.info("="*60)
    
    inference_pbar = tqdm(val_loader, desc='Evaluating on Validation Set')
    
    with torch.no_grad():
        for moving, fixed in inference_pbar:
            moving = moving.to(device)
            fixed = fixed.to(device)
            
            # Measure inference time
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start_time = torch.cuda.Event(enable_timing=True)
            end_time = torch.cuda.Event(enable_timing=True)
            
            start_time.record()
            
            # Forward pass
            final_flow, intermediate_flows, attention_maps = model(
                moving, fixed, moving, fixed
            )
            
            # Warp moving segmentation
            warped = stn(moving, final_flow)
            
            end_time.record()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                inference_time = start_time.elapsed_time(end_time)  # milliseconds
                inference_times.append(inference_time)
            
            # Compute overall Dice score
            loss = dice_loss(warped, fixed)
            dice_score = 1 - loss.item()
            all_dice_scores.append(dice_score)
            
            # Compute per-class Dice scores
            per_class_dice = compute_per_class_dice(warped, fixed, num_classes=5)
            all_per_class_dice.append(per_class_dice)
            
            # Compute Jacobian determinant statistics
            jac_det = compute_jacobian_determinant(final_flow)
            num_folding = (jac_det <= 0).sum().item()
            total_voxels = jac_det.numel()
            folding_percentage = (num_folding / total_voxels) * 100
            
            all_jacobian_stats.append({
                'mean': jac_det.mean().item(),
                'std': jac_det.std().item(),
                'min': jac_det.min().item(),
                'max': jac_det.max().item(),
                'folding_percentage': folding_percentage
            })
            
            # Compute flow magnitude statistics
            flow_magnitude = torch.sqrt((final_flow ** 2).sum(dim=1))
            all_flow_magnitudes.append({
                'mean': flow_magnitude.mean().item(),
                'std': flow_magnitude.std().item(),
                'max': flow_magnitude.max().item()
            })
            
            # Update progress bar
            inference_pbar.set_postfix({'Dice': f'{dice_score:.4f}'})
    
    # Compute aggregate statistics
    avg_dice = np.mean(all_dice_scores)
    std_dice = np.std(all_dice_scores)
    
    avg_per_class_dice = np.mean(all_per_class_dice, axis=0)
    std_per_class_dice = np.std(all_per_class_dice, axis=0)
    
    avg_jac_mean = np.mean([s['mean'] for s in all_jacobian_stats])
    avg_folding = np.mean([s['folding_percentage'] for s in all_jacobian_stats])
    
    avg_flow_magnitude = np.mean([s['mean'] for s in all_flow_magnitudes])
    
    avg_inference_time = np.mean(inference_times) if inference_times else 0
    
    # Report results
    logger.info("="*60)
    logger.info("INFERENCE RESULTS")
    logger.info("="*60)
    logger.info(f"Number of samples evaluated: {len(all_dice_scores)}")
    logger.info("")
    logger.info("Overall Dice Score:")
    logger.info(f"  Mean: {avg_dice:.4f} ± {std_dice:.4f}")
    logger.info(f"  Min:  {np.min(all_dice_scores):.4f}")
    logger.info(f"  Max:  {np.max(all_dice_scores):.4f}")
    logger.info("")
    logger.info("Per-Class Dice Scores:")
    class_names = ['Background', 'CSF', 'Gray Matter', 'White Matter', 'Other']
    for i, (name, mean_dice, std_dice_c) in enumerate(zip(class_names, avg_per_class_dice, std_per_class_dice)):
        logger.info(f"  Class {i} ({name:15s}): {mean_dice:.4f} ± {std_dice_c:.4f}")
    logger.info("")
    logger.info("Jacobian Determinant Statistics:")
    logger.info(f"  Mean Jacobian Det: {avg_jac_mean:.4f}")
    logger.info(f"  Avg Folding %:     {avg_folding:.4f}%")
    logger.info("")
    logger.info("Deformation Field Statistics:")
    logger.info(f"  Mean Flow Magnitude: {avg_flow_magnitude:.4f}")
    logger.info("")
    logger.info("Performance:")
    logger.info(f"  Avg Inference Time: {avg_inference_time:.2f} ms per sample")
    logger.info("="*60)
    logger.info(f"Inference log saved to: {log_filename}")
    logger.info("="*60)
    
    # Save detailed results to file
    results_file = os.path.join(args.log_dir, f'detailed_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt')
    with open(results_file, 'w') as f:
        f.write("Sample-wise Results\n")
        f.write("="*80 + "\n")
        for i, (dice, per_class, jac, flow) in enumerate(zip(
            all_dice_scores, all_per_class_dice, all_jacobian_stats, all_flow_magnitudes
        )):
            f.write(f"Sample {i+1}:\n")
            f.write(f"  Overall Dice: {dice:.4f}\n")
            f.write(f"  Per-class Dice: {', '.join([f'{d:.4f}' for d in per_class])}\n")
            f.write(f"  Jacobian Det (mean/min/max): {jac['mean']:.4f} / {jac['min']:.4f} / {jac['max']:.4f}\n")
            f.write(f"  Folding %: {jac['folding_percentage']:.4f}%\n")
            f.write(f"  Flow Magnitude (mean/max): {flow['mean']:.4f} / {flow['max']:.4f}\n")
            f.write("\n")
    
    logger.info(f"Detailed results saved to: {results_file}")


if __name__ == '__main__':
    run_inference()

