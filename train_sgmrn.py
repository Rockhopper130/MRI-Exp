"""
Training Script for Segmentation-Guided Multi-Scale Registration Network (SGMRN)

This script trains the novel SGMRN architecture with comprehensive loss function
and validation monitoring.
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import argparse
import os
import logging
from datetime import datetime
import time
from tqdm import tqdm
import sys

# Add parent directory to path for imports
sys.path.append('/shared/home/v_nishchay_nilabh/code/seg-seg-reg/Segmentation-Map-Registration')

from novel_model import SGMRN, SpatialTransformer
from novel_losses import ComprehensiveLoss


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


def setup_logging(log_dir):
    """Setup comprehensive logging to both file and console."""
    os.makedirs(log_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(log_dir, f'sgmrn_training_{timestamp}.txt')
    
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
    logger.info("Starting SGMRN Training Session")
    logger.info("="*60)
    logger.info(f"Log file: {log_filename}")
    
    return logger, log_filename


def train_epoch(model, stn, dataloader, loss_fn, optimizer, scheduler, 
                device, epoch, max_epochs, logger):
    """Training loop for one epoch."""
    model.train()
    total_loss = 0
    total_dice = 0
    num_batches = len(dataloader)
    
    # Track individual loss components
    loss_components_sum = {}
    
    train_pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{max_epochs} [Train]', leave=False)
    
    for batch_idx, (moving, fixed) in enumerate(train_pbar):
        moving = moving.to(device)
        fixed = fixed.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass (no mixed precision for stability)
        # Model forward pass
        final_flow, intermediate_flows, attention_maps = model(
            moving, fixed, moving, fixed
        )
        
        # Warp moving segmentation
        warped = stn(moving, final_flow)
        
        # Compute comprehensive loss
        loss, loss_dict = loss_fn(
            warped, fixed, moving, final_flow, 
            intermediate_flows, return_components=True
        )
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        
        # Compute Dice score
        dice_score = 1 - loss_dict['dice'].item()
        total_dice += dice_score
        
        # Accumulate loss components
        for key, value in loss_dict.items():
            if key not in loss_components_sum:
                loss_components_sum[key] = 0
            loss_components_sum[key] += value.item()
        
        # Update progress bar
        train_pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'dice': f'{dice_score:.4f}'
        })
    
    # Compute averages
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    avg_components = {k: v / num_batches for k, v in loss_components_sum.items()}
    
    return avg_loss, avg_dice, avg_components


def validate_epoch(model, stn, dataloader, loss_fn, device, epoch, max_epochs, logger):
    """Validation loop for one epoch."""
    model.eval()
    total_loss = 0
    total_dice = 0
    num_batches = len(dataloader)
    
    # Track individual loss components
    loss_components_sum = {}
    
    val_pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{max_epochs} [Val]', leave=False)
    
    with torch.no_grad():
        for batch_idx, (moving, fixed) in enumerate(val_pbar):
            moving = moving.to(device)
            fixed = fixed.to(device)
            
            # Forward pass
            final_flow, intermediate_flows, attention_maps = model(
                moving, fixed, moving, fixed
            )
            
            # Warp moving segmentation
            warped = stn(moving, final_flow)
            
            # Compute comprehensive loss
            loss, loss_dict = loss_fn(
                warped, fixed, moving, final_flow,
                intermediate_flows, return_components=True
            )
            
            # Track metrics
            total_loss += loss.item()
            
            # Compute Dice score
            dice_score = 1 - loss_dict['dice'].item()
            total_dice += dice_score
            
            # Accumulate loss components
            for key, value in loss_dict.items():
                if key not in loss_components_sum:
                    loss_components_sum[key] = 0
                loss_components_sum[key] += value.item()
            
            # Update progress bar
            val_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{dice_score:.4f}'
            })
    
    # Compute averages
    avg_loss = total_loss / num_batches
    avg_dice = total_dice / num_batches
    avg_components = {k: v / num_batches for k, v in loss_components_sum.items()}
    
    return avg_loss, avg_dice, avg_components


def main():
    parser = argparse.ArgumentParser(description='Train SGMRN for medical image registration')
    parser.add_argument('--train_txt', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/train.txt',
                       help='Path to training file listing subject paths')
    parser.add_argument('--val_txt', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/val.txt',
                       help='Path to validation file listing subject paths')
    parser.add_argument('--template_path', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/scans/OASIS_OAS1_0406_MR1/seg4_onehot.npy',
                       help='Path to template segmentation map')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--save_model_path', type=str,
                       default='/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/weights/sgmrn/',
                       help='Path to save trained model')
    parser.add_argument('--log_dir', type=str,
                       default='/shared/home/v_nishchay_nilabh/code/seg-seg-reg/Cone-Method/logs',
                       help='Directory to save training logs')
    parser.add_argument('--device', type=str, default='cuda:2', help='Device to use')
    args = parser.parse_args()
    
    device = args.device
    
    # Setup logging
    logger, log_filename = setup_logging(args.log_dir)
    
    # Log configuration
    logger.info("Training Configuration:")
    logger.info(f"  Device: {device}")
    logger.info(f"  Learning Rate: {args.lr}")
    logger.info(f"  Batch Size: {args.batch_size}")
    logger.info(f"  Epochs: {args.epochs}")
    logger.info(f"  Train Data: {args.train_txt}")
    logger.info(f"  Val Data: {args.val_txt}")
    logger.info(f"  Template: {args.template_path}")
    logger.info(f"  Model Save Path: {args.save_model_path}")
    
    # Load datasets
    logger.info("Loading datasets...")
    try:
        train_dataset = SegDataset(args.train_txt, args.template_path)
        val_dataset = SegDataset(args.val_txt, args.template_path)
        
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, 
                                 shuffle=True, num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size,
                               shuffle=False, num_workers=0, pin_memory=True)
        
        logger.info(f"Training dataset size: {len(train_dataset)}")
        logger.info(f"Validation dataset size: {len(val_dataset)}")
        logger.info(f"Training batches per epoch: {len(train_loader)}")
        logger.info(f"Validation batches per epoch: {len(val_loader)}")
        
    except Exception as e:
        logger.error(f"Error loading datasets: {e}")
        return
    
    # Initialize model
    logger.info("Initializing SGMRN model...")
    model = SGMRN(in_channels=5, seg_channels=5).to(device)
    stn = SpatialTransformer(size=(128, 128, 128), device=device).to(device)
    
    # Initialize loss function
    loss_fn = ComprehensiveLoss()
    
    # Initialize optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs * len(train_loader),
        eta_min=1e-6
    )
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model initialized successfully")
    logger.info(f"Total trainable parameters: {total_params:,}")
    logger.info(f"Optimizer: AdamW (lr={args.lr}, weight_decay=1e-5)")
    logger.info(f"Scheduler: CosineAnnealingLR (T_max={args.epochs * len(train_loader)}, eta_min=1e-6)")
    
    # Training loop
    best_val_dice = 0.0
    best_val_loss = float('inf')
    start_time = time.time()
    
    logger.info("="*60)
    logger.info("Starting training loop...")
    logger.info("="*60)
    
    for epoch in range(args.epochs):
        epoch_start_time = time.time()
        
        # Training phase
        train_loss, train_dice, train_components = train_epoch(
            model, stn, train_loader, loss_fn, optimizer, scheduler,
            device, epoch, args.epochs, logger
        )
        
        # Validation phase
        val_loss, val_dice, val_components = validate_epoch(
            model, stn, val_loader, loss_fn, device, epoch, args.epochs, logger
        )
        
        epoch_time = time.time() - epoch_start_time
        current_lr = scheduler.get_last_lr()[0]
        
        # Log epoch results
        logger.info("-" * 50)
        logger.info(f"Epoch {epoch + 1}/{args.epochs} Results:")
        logger.info(f"  Train Loss: {train_loss:.6f} | Train Dice: {train_dice:.4f}")
        logger.info(f"  Val Loss:   {val_loss:.6f} | Val Dice:   {val_dice:.4f}")
        logger.info(f"  Learning Rate: {current_lr:.2e}")
        logger.info(f"  Epoch Time: {epoch_time:.2f}s")
        
        # Log loss components (every 5 epochs)
        if (epoch + 1) % 5 == 0:
            logger.info("  Loss Components (Validation):")
            for key, value in val_components.items():
                logger.info(f"    {key:20s}: {value:.6f}")
        
        # Log GPU memory usage
        if torch.cuda.is_available() and 'cuda' in str(device):
            memory_allocated = torch.cuda.memory_allocated(device) / 1024**3
            memory_reserved = torch.cuda.memory_reserved(device) / 1024**3
            logger.info(f"  GPU Memory - Allocated: {memory_allocated:.2f} GB, Reserved: {memory_reserved:.2f} GB")
        
        # Save best model based on Dice score
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            best_val_loss = val_loss
            best_model_path = os.path.join(args.save_model_path, 'best_model_sgmrn.pth')
            os.makedirs(args.save_model_path, exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'val_dice': val_dice,
                'val_loss': val_loss,
            }, best_model_path)
            logger.info(f"  ✓ New best model saved! Val Dice: {best_val_dice:.4f}")
        
        # Save checkpoint every 20 epochs
        if (epoch + 1) % 20 == 0:
            checkpoint_path = os.path.join(args.save_model_path, f'checkpoint_epoch_{epoch + 1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': train_loss,
                'train_dice': train_dice,
                'val_loss': val_loss,
                'val_dice': val_dice,
                'best_val_dice': best_val_dice,
            }, checkpoint_path)
            logger.info(f"  Checkpoint saved: {checkpoint_path}")
    
    # Training completed
    total_time = time.time() - start_time
    logger.info("="*60)
    logger.info("Training completed successfully!")
    logger.info(f"Total training time: {total_time:.2f} seconds ({total_time/3600:.2f} hours)")
    logger.info(f"Best validation Dice score: {best_val_dice:.4f}")
    logger.info(f"Best validation loss: {best_val_loss:.6f}")
    logger.info(f"Final model saved to: {args.save_model_path}")
    logger.info(f"Training log saved to: {log_filename}")
    logger.info("="*60)


if __name__ == "__main__":
    main()

