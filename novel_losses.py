"""
Comprehensive Multi-Component Loss Function for SGMRN

This loss function combines multiple complementary objectives:
1. Segmentation Alignment Losses (Dice, Cross-Entropy, Focal)
2. Geometric Regularization (Smoothness, Bending Energy, Jacobian)
3. Boundary Alignment Loss (Edge-aware registration)
4. Multi-Scale Consistency Loss (Across pyramid levels)
5. Anatomical Structure Preservation Loss

Each component is carefully weighted to balance registration accuracy
with deformation smoothness and anatomical plausibility.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def dice_loss(y_pred, y_true, smooth=1e-5):
    """
    Dice Loss for segmentation overlap.
    
    Args:
        y_pred: (B, C, D, H, W) - predicted segmentation (one-hot)
        y_true: (B, C, D, H, W) - target segmentation (one-hot)
        smooth: smoothing factor to avoid division by zero
    
    Returns:
        loss: scalar Dice loss
    """
    # Flatten spatial dimensions
    ndims = len(y_pred.shape) - 2
    vol_axes = list(range(2, ndims + 2))
    
    # Compute intersection and union
    intersection = (y_pred * y_true).sum(dim=vol_axes)
    union = y_pred.sum(dim=vol_axes) + y_true.sum(dim=vol_axes)
    
    # Compute Dice score per class
    dice_score = (2. * intersection + smooth) / (union + smooth)
    
    # Average across batch and classes
    return 1 - dice_score.mean()


def focal_loss(y_pred, y_true, alpha=0.25, gamma=2.0):
    """
    Focal Loss to handle class imbalance and focus on hard examples.
    
    Args:
        y_pred: (B, C, D, H, W) - predicted probabilities
        y_true: (B, C, D, H, W) - target one-hot
        alpha: weighting factor
        gamma: focusing parameter
    
    Returns:
        loss: scalar focal loss
    """
    # Clip predictions to avoid log(0)
    y_pred = torch.clamp(y_pred, min=1e-7, max=1-1e-7)
    
    # Compute focal loss
    ce_loss = -y_true * torch.log(y_pred)
    focal_weight = (1 - y_pred) ** gamma
    focal_loss = alpha * focal_weight * ce_loss
    
    return focal_loss.mean()


def cross_entropy_loss(y_pred, y_true):
    """
    Cross-Entropy Loss for segmentation.
    
    Args:
        y_pred: (B, C, D, H, W) - predicted probabilities
        y_true: (B, C, D, H, W) - target one-hot
    
    Returns:
        loss: scalar cross-entropy loss
    """
    # Clip to avoid log(0)
    y_pred = torch.clamp(y_pred, min=1e-7, max=1-1e-7)
    ce = -y_true * torch.log(y_pred)
    return ce.mean()


def boundary_loss(y_pred, y_true):
    """
    Boundary Loss to emphasize alignment at anatomical boundaries.
    
    Computes gradients of segmentation maps and penalizes misalignment
    at high-gradient regions (boundaries).
    
    Args:
        y_pred: (B, C, D, H, W) - predicted segmentation
        y_true: (B, C, D, H, W) - target segmentation
    
    Returns:
        loss: scalar boundary loss
    """
    # Compute gradients using Sobel-like filters
    def compute_boundary(seg):
        # Compute gradients in each dimension
        grad_x = seg[:, :, :, :, 1:] - seg[:, :, :, :, :-1]
        grad_y = seg[:, :, :, 1:, :] - seg[:, :, :, :-1, :]
        grad_z = seg[:, :, 1:, :, :] - seg[:, :, :-1, :, :]
        
        # Pad to maintain size
        grad_x = F.pad(grad_x, (0, 1, 0, 0, 0, 0))
        grad_y = F.pad(grad_y, (0, 0, 0, 1, 0, 0))
        grad_z = F.pad(grad_z, (0, 0, 0, 0, 0, 1))
        
        # Compute magnitude
        boundary_map = torch.sqrt(grad_x**2 + grad_y**2 + grad_z**2 + 1e-8)
        return boundary_map
    
    # Compute boundaries
    pred_boundary = compute_boundary(y_pred)
    true_boundary = compute_boundary(y_true)
    
    # L2 loss on boundaries
    loss = F.mse_loss(pred_boundary, true_boundary)
    
    return loss


def smoothness_loss(flow):
    """
    First-order smoothness regularization on deformation field.
    
    Penalizes large spatial gradients in the deformation field.
    
    Args:
        flow: (B, 3, D, H, W) - deformation field
    
    Returns:
        loss: scalar smoothness loss
    """
    # Compute spatial gradients
    dx = flow[:, :, 1:, :, :] - flow[:, :, :-1, :, :]
    dy = flow[:, :, :, 1:, :] - flow[:, :, :, :-1, :]
    dz = flow[:, :, :, :, 1:] - flow[:, :, :, :, :-1]
    
    # L2 norm of gradients
    loss = torch.mean(dx**2) + torch.mean(dy**2) + torch.mean(dz**2)
    
    return loss


def bending_energy_loss(flow):
    """
    Second-order smoothness regularization (bending energy).
    
    Penalizes large curvatures in the deformation field, encouraging
    physically plausible deformations.
    
    Args:
        flow: (B, 3, D, H, W) - deformation field
    
    Returns:
        loss: scalar bending energy loss
    """
    # Second-order derivatives
    d2x = flow[:, :, 2:, :, :] - 2*flow[:, :, 1:-1, :, :] + flow[:, :, :-2, :, :]
    d2y = flow[:, :, :, 2:, :] - 2*flow[:, :, :, 1:-1, :] + flow[:, :, :, :-2, :]
    d2z = flow[:, :, :, :, 2:] - 2*flow[:, :, :, :, 1:-1] + flow[:, :, :, :, :-2]
    
    # L2 norm of second derivatives
    loss = torch.mean(d2x**2) + torch.mean(d2y**2) + torch.mean(d2z**2)
    
    return loss


def jacobian_determinant_loss(flow):
    """
    Jacobian Determinant Loss to prevent folding.
    
    Penalizes negative Jacobian determinants, which indicate
    non-diffeomorphic (folding) deformations.
    
    Args:
        flow: (B, 3, D, H, W) - deformation field
    
    Returns:
        loss: scalar Jacobian loss
    """
    B, C, D, H, W = flow.shape
    
    # Compute spatial gradients of each flow component
    # flow[:, 0] = displacement in x
    # flow[:, 1] = displacement in y  
    # flow[:, 2] = displacement in z
    
    # Gradients of x-displacement
    dx_dx = flow[:, 0, 1:, :, :] - flow[:, 0, :-1, :, :]
    dx_dy = flow[:, 0, :, 1:, :] - flow[:, 0, :, :-1, :]
    dx_dz = flow[:, 0, :, :, 1:] - flow[:, 0, :, :, :-1]
    
    # Gradients of y-displacement
    dy_dx = flow[:, 1, 1:, :, :] - flow[:, 1, :-1, :, :]
    dy_dy = flow[:, 1, :, 1:, :] - flow[:, 1, :, :-1, :]
    dy_dz = flow[:, 1, :, :, 1:] - flow[:, 1, :, :, :-1]
    
    # Gradients of z-displacement
    dz_dx = flow[:, 2, 1:, :, :] - flow[:, 2, :-1, :, :]
    dz_dy = flow[:, 2, :, 1:, :] - flow[:, 2, :, :-1, :]
    dz_dz = flow[:, 2, :, :, 1:] - flow[:, 2, :, :, :-1]
    
    # Pad to maintain size
    dx_dx = F.pad(dx_dx, (0, 0, 0, 0, 0, 1))
    dx_dy = F.pad(dx_dy, (0, 0, 0, 1, 0, 0))
    dx_dz = F.pad(dx_dz, (0, 1, 0, 0, 0, 0))
    
    dy_dx = F.pad(dy_dx, (0, 0, 0, 0, 0, 1))
    dy_dy = F.pad(dy_dy, (0, 0, 0, 1, 0, 0))
    dy_dz = F.pad(dy_dz, (0, 1, 0, 0, 0, 0))
    
    dz_dx = F.pad(dz_dx, (0, 0, 0, 0, 0, 1))
    dz_dy = F.pad(dz_dy, (0, 0, 0, 1, 0, 0))
    dz_dz = F.pad(dz_dz, (0, 1, 0, 0, 0, 0))
    
    # Add identity to get deformation gradient
    dx_dx = dx_dx + 1.0
    dy_dy = dy_dy + 1.0
    dz_dz = dz_dz + 1.0
    
    # Compute determinant of Jacobian matrix
    det = (dx_dx * (dy_dy * dz_dz - dy_dz * dz_dy) -
           dx_dy * (dy_dx * dz_dz - dy_dz * dz_dx) +
           dx_dz * (dy_dx * dz_dy - dy_dy * dz_dx))
    
    # Penalize negative determinants (folding)
    loss = F.relu(-det).mean()
    
    return loss


def multi_scale_consistency_loss(intermediate_flows):
    """
    Multi-Scale Consistency Loss.
    
    Ensures consistency between deformation fields at different scales
    by comparing upsampled coarse flows with finer flows.
    
    Args:
        intermediate_flows: List of flows at different scales
                           [flow4, flow3, flow2, flow1] from coarse to fine
    
    Returns:
        loss: scalar consistency loss
    """
    if len(intermediate_flows) < 2:
        return torch.tensor(0.0, device=intermediate_flows[0].device)
    
    total_loss = 0.0
    num_pairs = 0
    
    # Compare consecutive scales
    for i in range(len(intermediate_flows) - 1):
        coarse_flow = intermediate_flows[i]
        fine_flow = intermediate_flows[i + 1]
        
        # Upsample coarse flow to fine resolution
        upsampled_coarse = F.interpolate(
            coarse_flow, 
            size=fine_flow.shape[2:],
            mode='trilinear',
            align_corners=False
        )
        
        # Compute L2 difference
        diff = F.mse_loss(upsampled_coarse, fine_flow)
        total_loss += diff
        num_pairs += 1
    
    return total_loss / num_pairs if num_pairs > 0 else torch.tensor(0.0)


def anatomical_structure_preservation_loss(moving_seg, warped_seg, fixed_seg):
    """
    Anatomical Structure Preservation Loss.
    
    Ensures that the volume of anatomical structures is preserved
    during registration (prevents unrealistic shrinking/expansion).
    
    Args:
        moving_seg: (B, C, D, H, W) - original moving segmentation
        warped_seg: (B, C, D, H, W) - warped moving segmentation
        fixed_seg: (B, C, D, H, W) - fixed segmentation
    
    Returns:
        loss: scalar structure preservation loss
    """
    # Compute volume of each structure in moving and warped
    moving_volumes = moving_seg.sum(dim=[2, 3, 4])  # (B, C)
    warped_volumes = warped_seg.sum(dim=[2, 3, 4])  # (B, C)
    
    # Penalize large volume changes
    volume_change = torch.abs(warped_volumes - moving_volumes) / (moving_volumes + 1e-8)
    
    return volume_change.mean()


class ComprehensiveLoss(nn.Module):
    """
    Comprehensive Multi-Component Loss for SGMRN.
    
    Combines all loss components with carefully tuned weights.
    """
    def __init__(self, weights=None):
        super().__init__()
        
        # Default weights (can be tuned)
        # Start with simpler weights for stable training
        self.weights = weights if weights is not None else {
            'dice': 1.0,              # Primary segmentation alignment
            'focal': 0.0,             # Hard example mining (disabled initially)
            'cross_entropy': 0.0,     # Additional segmentation loss (disabled initially)
            'boundary': 0.0,          # Boundary alignment (disabled initially)
            'smoothness': 0.01,       # First-order smoothness (reduced)
            'bending': 0.0,           # Second-order smoothness (disabled initially)
            'jacobian': 0.0,          # Prevent folding (disabled initially)
            'multi_scale': 0.0,       # Multi-scale consistency (disabled initially)
            'structure_preservation': 0.0  # Volume preservation (disabled initially)
        }
    
    def forward(self, warped_seg, fixed_seg, moving_seg, final_flow, 
                intermediate_flows, return_components=False):
        """
        Compute comprehensive loss.
        
        Args:
            warped_seg: (B, C, D, H, W) - warped moving segmentation
            fixed_seg: (B, C, D, H, W) - fixed segmentation
            moving_seg: (B, C, D, H, W) - original moving segmentation
            final_flow: (B, 3, D, H, W) - final deformation field
            intermediate_flows: List of intermediate flows
            return_components: whether to return individual loss components
        
        Returns:
            total_loss: scalar total loss
            loss_dict (optional): dictionary of individual losses
        """
        loss_dict = {}
        
        # Segmentation alignment losses
        loss_dict['dice'] = dice_loss(warped_seg, fixed_seg)
        loss_dict['focal'] = focal_loss(warped_seg, fixed_seg)
        loss_dict['cross_entropy'] = cross_entropy_loss(warped_seg, fixed_seg)
        loss_dict['boundary'] = boundary_loss(warped_seg, fixed_seg)
        
        # Geometric regularization losses
        loss_dict['smoothness'] = smoothness_loss(final_flow)
        loss_dict['bending'] = bending_energy_loss(final_flow)
        loss_dict['jacobian'] = jacobian_determinant_loss(final_flow)
        
        # Multi-scale and structure preservation
        loss_dict['multi_scale'] = multi_scale_consistency_loss(intermediate_flows)
        loss_dict['structure_preservation'] = anatomical_structure_preservation_loss(
            moving_seg, warped_seg, fixed_seg
        )
        
        # Compute weighted total loss
        total_loss = sum(self.weights[k] * loss_dict[k] for k in loss_dict.keys())
        
        if return_components:
            return total_loss, loss_dict
        else:
            return total_loss


# Convenience function for backward compatibility
def comprehensive_loss(warped_seg, fixed_seg, moving_seg, final_flow, 
                      intermediate_flows, weights=None):
    """
    Functional API for comprehensive loss.
    """
    loss_fn = ComprehensiveLoss(weights=weights)
    return loss_fn(warped_seg, fixed_seg, moving_seg, final_flow, intermediate_flows)


# Test the loss functions
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create dummy data
    B, C, D, H, W = 2, 5, 64, 64, 64
    warped_seg = torch.randn(B, C, D, H, W).softmax(dim=1).to(device)
    fixed_seg = torch.randn(B, C, D, H, W).softmax(dim=1).to(device)
    moving_seg = torch.randn(B, C, D, H, W).softmax(dim=1).to(device)
    final_flow = torch.randn(B, 3, D, H, W).to(device) * 0.1
    
    # Create intermediate flows at different scales
    intermediate_flows = [
        torch.randn(B, 3, D//8, H//8, W//8).to(device) * 0.1,
        torch.randn(B, 3, D//4, H//4, W//4).to(device) * 0.1,
        torch.randn(B, 3, D//2, H//2, W//2).to(device) * 0.1,
        final_flow
    ]
    
    # Compute loss
    loss_fn = ComprehensiveLoss()
    total_loss, loss_dict = loss_fn(
        warped_seg, fixed_seg, moving_seg, final_flow, 
        intermediate_flows, return_components=True
    )
    
    print("Loss Components:")
    print("-" * 50)
    for name, value in loss_dict.items():
        print(f"{name:25s}: {value.item():.6f}")
    print("-" * 50)
    print(f"{'Total Loss':25s}: {total_loss.item():.6f}")

