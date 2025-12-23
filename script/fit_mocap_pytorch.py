#!/usr/bin/env python3
"""
PyTorch-based fitting of raw motion capture data to SMPL-X and MANO models.

This script performs optimization to fit SMPL-X (full body) and MANO (hands) parameters
from raw motion capture data such as marker positions, joint positions, or 3D keypoints.

Usage:
    python script/fit_mocap_pytorch.py --input <mocap_file> --output <output_dir> [options]
"""

import argparse
import pickle
import json
import numpy as np
import torch
import torch.optim as optim
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.oakink2_preview.layer.smplx import SMPLXLayer
from manotorch.manolayer import ManoLayer


def load_mocap_data(input_path: Path, data_type: str = 'auto') -> Dict:
    """
    Load motion capture data from various formats.
    
    Args:
        input_path: Path to mocap file
        data_type: Type of data ('markers', 'joints', 'keypoints', 'auto')
    
    Returns:
        Dictionary with frame_id -> data mapping
    """
    input_path = Path(input_path)
    
    if input_path.is_dir():
        # Directory of per-frame files
        return load_mocap_from_directory(input_path, data_type)
    elif input_path.suffix == '.pkl':
        with open(input_path, 'rb') as f:
            data = pickle.load(f)
        return data
    elif input_path.suffix == '.json':
        with open(input_path, 'r') as f:
            data = json.load(f)
        # Convert numpy arrays if needed
        return convert_dict_to_numpy(data)
    elif input_path.suffix == '.npy':
        data = np.load(input_path, allow_pickle=True).item()
        return data
    elif input_path.suffix == '.npz':
        data = dict(np.load(input_path, allow_pickle=True))
        return data
    else:
        raise ValueError(f"Unsupported file format: {input_path.suffix}")


def load_mocap_from_directory(directory: Path, data_type: str) -> Dict:
    """Load mocap data from directory of per-frame files."""
    frame_data = {}
    frame_files = sorted(directory.glob('*.pkl')) + sorted(directory.glob('*.json')) + sorted(directory.glob('*.npy'))
    
    for frame_file in frame_files:
        # Extract frame ID from filename
        try:
            frame_id = int(frame_file.stem.split('_')[-1])
        except:
            frame_id = len(frame_data)
        
        if frame_file.suffix == '.pkl':
            with open(frame_file, 'rb') as f:
                frame_data[frame_id] = pickle.load(f)
        elif frame_file.suffix == '.json':
            with open(frame_file, 'r') as f:
                frame_data[frame_id] = json.load(f)
        elif frame_file.suffix == '.npy':
            frame_data[frame_id] = np.load(frame_file, allow_pickle=True).item()
    
    return frame_data


def convert_dict_to_numpy(data):
    """Recursively convert lists to numpy arrays."""
    if isinstance(data, dict):
        return {k: convert_dict_to_numpy(v) for k, v in data.items()}
    elif isinstance(data, list):
        return np.array(data)
    else:
        return data


class SMPLXMANOFitter:
    """Fits SMPL-X and MANO parameters to motion capture data."""
    
    def __init__(
        self,
        smplx_model_path: str,
        mano_model_path: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        dtype=torch.float32,
    ):
        self.device = device
        self.dtype = dtype
        
        # Initialize SMPL-X model
        self.smplx_layer = SMPLXLayer(
            model_path=smplx_model_path,
            dtype=dtype,
            ext='npz',
            gender='neutral',
            rot_mode='rotvec',  # Use rotation vectors for optimization
            num_betas=10,  # Start with 10, can be expanded to 300 later
            expr_num_coeffs=10,
        ).to(device)
        
        # Initialize MANO models
        self.mano_layer_lh = ManoLayer(
            mano_assets_root=mano_model_path,
            rot_mode='quat',  # MANO uses quaternions
            side='left',
            center_idx=0,
            use_pca=False,
            flat_hand_mean=True,
        ).to(device)
        
        self.mano_layer_rh = ManoLayer(
            mano_assets_root=mano_model_path,
            rot_mode='quat',
            side='right',
            center_idx=0,
            use_pca=False,
            flat_hand_mean=True,
        ).to(device)
    
    def fit_frame(
        self,
        mocap_data: Dict,
        frame_id: int,
        num_iterations: int = 100,
        learning_rate: float = 0.01,
        marker_weights: Optional[Dict[str, float]] = None,
        verbose: bool = False,
    ) -> Dict:
        """
        Fit SMPL-X and MANO parameters for a single frame.
        
        Args:
            mocap_data: Dictionary with mocap data. Expected keys:
                - 'body_markers': [N, 3] marker positions on body
                - 'body_joints': [21, 3] joint positions (optional)
                - 'left_hand_markers': [M, 3] markers on left hand (optional)
                - 'right_hand_markers': [M, 3] markers on right hand (optional)
                - 'left_hand_joints': [21, 3] left hand joint positions (optional)
                - 'right_hand_joints': [21, 3] right hand joint positions (optional)
            frame_id: Frame ID
            num_iterations: Number of optimization iterations
            learning_rate: Learning rate for optimizer
            marker_weights: Optional weights for different marker types
            verbose: Print loss during optimization
        
        Returns:
            Dictionary with fitted parameters
        """
        # Extract target data
        body_target = self._extract_body_targets(mocap_data)
        lh_target = self._extract_hand_targets(mocap_data, 'left')
        rh_target = self._extract_hand_targets(mocap_data, 'right')
        
        # Initialize parameters
        params = self._initialize_parameters(body_target, lh_target, rh_target)
        
        # Setup optimizer
        param_list = []
        for key, value in params.items():
            if isinstance(value, torch.Tensor) and value.requires_grad:
                param_list.append(value)
        
        if not param_list:
            # Create parameter tensors
            params = self._create_parameter_tensors(params)
            param_list = [v for v in params.values() if v.requires_grad]
        
        optimizer = optim.Adam(param_list, lr=learning_rate)
        
        # Optimization loop
        for iteration in range(num_iterations):
            optimizer.zero_grad()
            
            # Forward pass: SMPL-X
            smplx_output = self._forward_smplx(params)
            body_loss = self._compute_body_loss(smplx_output, body_target, marker_weights)
            
            # Forward pass: MANO
            lh_output, rh_output = self._forward_mano(params)
            hand_loss = self._compute_hand_loss(lh_output, rh_output, lh_target, rh_target, marker_weights)
            
            # Total loss
            total_loss = body_loss + hand_loss
            
            # Add regularization
            reg_loss = self._compute_regularization(params)
            total_loss = total_loss + 0.001 * reg_loss
            
            # Backward pass
            total_loss.backward()
            optimizer.step()
            
            if verbose and (iteration % 10 == 0 or iteration == num_iterations - 1):
                print(f"Frame {frame_id}, Iter {iteration}: Loss = {total_loss.item():.6f} "
                      f"(body: {body_loss.item():.6f}, hand: {hand_loss.item():.6f})")
        
        # Extract final parameters in OakInk2 format
        result = self._extract_fitted_params(params, smplx_output, lh_output, rh_output)
        return result
    
    def _extract_body_targets(self, mocap_data: Dict) -> Dict:
        """Extract body target markers/joints from mocap data."""
        targets = {}
        
        if 'body_markers' in mocap_data:
            targets['markers'] = torch.from_numpy(np.array(mocap_data['body_markers'])).float().to(self.device)
        elif 'markers' in mocap_data:
            targets['markers'] = torch.from_numpy(np.array(mocap_data['markers'])).float().to(self.device)
        
        if 'body_joints' in mocap_data:
            targets['joints'] = torch.from_numpy(np.array(mocap_data['body_joints'])).float().to(self.device)
        elif 'joints' in mocap_data:
            targets['joints'] = torch.from_numpy(np.array(mocap_data['joints'])).float().to(self.device)
        
        if 'body_keypoints' in mocap_data:
            targets['keypoints'] = torch.from_numpy(np.array(mocap_data['body_keypoints'])).float().to(self.device)
        
        return targets
    
    def _extract_hand_targets(self, mocap_data: Dict, hand_side: str) -> Dict:
        """Extract hand target markers/joints from mocap data."""
        targets = {}
        prefix = 'left_hand' if hand_side == 'left' else 'right_hand'
        
        marker_key = f'{prefix}_markers'
        joint_key = f'{prefix}_joints'
        
        if marker_key in mocap_data:
            targets['markers'] = torch.from_numpy(np.array(mocap_data[marker_key])).float().to(self.device)
        elif f'{hand_side[0]}h_markers' in mocap_data:
            targets['markers'] = torch.from_numpy(np.array(mocap_data[f'{hand_side[0]}h_markers'])).float().to(self.device)
        
        if joint_key in mocap_data:
            targets['joints'] = torch.from_numpy(np.array(mocap_data[joint_key])).float().to(self.device)
        elif f'{hand_side[0]}h_joints' in mocap_data:
            targets['joints'] = torch.from_numpy(np.array(mocap_data[f'{hand_side[0]}h_joints'])).float().to(self.device)
        
        return targets
    
    def _initialize_parameters(self, body_target: Dict, lh_target: Dict, rh_target: Dict) -> Dict:
        """Initialize optimization parameters."""
        params = {}
        
        # SMPL-X parameters
        batch_size = 1
        
        # Body shape (betas) - initialize to zero
        params['body_shape'] = torch.zeros(batch_size, 10, dtype=self.dtype, device=self.device, requires_grad=True)
        
        # Global rotation - initialize to identity (no rotation)
        params['world_rot'] = torch.zeros(batch_size, 3, dtype=self.dtype, device=self.device, requires_grad=True)
        
        # Global translation - initialize from target if available
        if 'markers' in body_target and len(body_target['markers']) > 0:
            # Mean of markers: [N, 3] -> [3] -> [1, 3]
            params['world_tsl'] = body_target['markers'].mean(dim=0, keepdim=True)
        elif 'joints' in body_target and len(body_target['joints']) > 0:
            # Root joint: [21, 3] -> [1, 3]
            params['world_tsl'] = body_target['joints'][0:1]  # Root joint
        else:
            params['world_tsl'] = torch.zeros(batch_size, 3, dtype=self.dtype, device=self.device)
        params['world_tsl'] = params['world_tsl'].requires_grad_(True)
        
        # Body pose - initialize to zero (T-pose)
        params['body_pose'] = torch.zeros(batch_size, 21, 3, dtype=self.dtype, device=self.device, requires_grad=True)
        
        # Hand poses - initialize to zero
        params['left_hand_pose'] = torch.zeros(batch_size, 15, 3, dtype=self.dtype, device=self.device, requires_grad=True)
        params['right_hand_pose'] = torch.zeros(batch_size, 15, 3, dtype=self.dtype, device=self.device, requires_grad=True)
        
        # Expression - initialize to zero
        params['expr_shape'] = torch.zeros(batch_size, 10, dtype=self.dtype, device=self.device, requires_grad=True)
        
        # MANO parameters
        # Left hand
        params['lh_pose_coeffs'] = torch.zeros(batch_size, 16, 4, dtype=self.dtype, device=self.device, requires_grad=True)
        # Initialize root quaternion to identity [1, 0, 0, 0]
        with torch.no_grad():
            params['lh_pose_coeffs'][0, 0, 0] = 1.0
        if 'markers' in lh_target and len(lh_target['markers']) > 0:
            # Mean of markers: [N, 3] -> [3] -> [1, 3]
            params['lh_tsl'] = lh_target['markers'].mean(dim=0, keepdim=True)
        else:
            params['lh_tsl'] = torch.zeros(batch_size, 3, dtype=self.dtype, device=self.device)
        params['lh_tsl'] = params['lh_tsl'].requires_grad_(True)
        params['lh_betas'] = torch.zeros(batch_size, 10, dtype=self.dtype, device=self.device, requires_grad=True)
        
        # Right hand
        params['rh_pose_coeffs'] = torch.zeros(batch_size, 16, 4, dtype=self.dtype, device=self.device, requires_grad=True)
        with torch.no_grad():
            params['rh_pose_coeffs'][0, 0, 0] = 1.0
        if 'markers' in rh_target and len(rh_target['markers']) > 0:
            # Mean of markers: [N, 3] -> [3] -> [1, 3]
            params['rh_tsl'] = rh_target['markers'].mean(dim=0, keepdim=True)
        else:
            params['rh_tsl'] = torch.zeros(batch_size, 3, dtype=self.dtype, device=self.device)
        params['rh_tsl'] = params['rh_tsl'].requires_grad_(True)
        params['rh_betas'] = torch.zeros(batch_size, 10, dtype=self.dtype, device=self.device, requires_grad=True)
        
        return params
    
    def _create_parameter_tensors(self, params: Dict) -> Dict:
        """Ensure all parameters are proper tensors with requires_grad."""
        result = {}
        for key, value in params.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.clone().detach().requires_grad_(True)
            else:
                result[key] = torch.tensor(value, dtype=self.dtype, device=self.device, requires_grad=True)
        return result
    
    def _forward_smplx(self, params: Dict):
        """Forward pass through SMPL-X model."""
        return self.smplx_layer(
            world_rot=params['world_rot'],
            world_tsl=params['world_tsl'],
            body_shape=params['body_shape'],
            body_pose=params['body_pose'],
            left_hand_pose=params['left_hand_pose'],
            right_hand_pose=params['right_hand_pose'],
            expr_shape=params['expr_shape'],
        )
    
    def _forward_mano(self, params: Dict):
        """Forward pass through MANO models."""
        lh_output = self.mano_layer_lh(
            pose_coeffs=params['lh_pose_coeffs'],
            betas=params['lh_betas'],
        )
        rh_output = self.mano_layer_rh(
            pose_coeffs=params['rh_pose_coeffs'],
            betas=params['rh_betas'],
        )
        return lh_output, rh_output
    
    def _compute_body_loss(self, smplx_output, body_target: Dict, marker_weights: Optional[Dict] = None) -> torch.Tensor:
        """Compute loss between SMPL-X output and body targets."""
        if not body_target:
            return torch.tensor(0.0, device=self.device)
        
        total_loss = torch.tensor(0.0, device=self.device)
        
        # Joint loss
        if 'joints' in body_target:
            # Map target joints to SMPL-X joints (simplified - you may need to adjust)
            pred_joints = smplx_output.joints[:, :22, :]  # First 22 joints
            target_joints = body_target['joints']
            
            if len(target_joints) <= len(pred_joints[0]):
                # L2 loss on matching joints
                loss = torch.nn.functional.mse_loss(
                    pred_joints[:, :len(target_joints), :],
                    target_joints.unsqueeze(0),
                )
                total_loss = total_loss + loss
        
        # Marker loss (if you have vertex correspondences, use those)
        # Otherwise, use closest point distance
        if 'markers' in body_target:
            pred_vertices = smplx_output.vertices
            target_markers = body_target['markers']
            
            # Closest point loss (chamfer distance approximation)
            # For each marker, find closest vertex
            distances = torch.cdist(target_markers.unsqueeze(0), pred_vertices)
            min_distances = distances.min(dim=2)[0]  # [1, N_markers]
            loss = min_distances.mean()
            total_loss = total_loss + loss
        
        return total_loss
    
    def _compute_hand_loss(self, lh_output, rh_output, lh_target: Dict, rh_target: Dict, marker_weights: Optional[Dict] = None) -> torch.Tensor:
        """Compute loss between MANO output and hand targets."""
        total_loss = torch.tensor(0.0, device=self.device)
        
        # Left hand
        if lh_target:
            if 'joints' in lh_target:
                # MANO joints (21 joints)
                pred_joints = lh_output.joints
                target_joints = lh_target['joints']
                if len(target_joints) == len(pred_joints[0]):
                    loss = torch.nn.functional.mse_loss(pred_joints, target_joints.unsqueeze(0))
                    total_loss = total_loss + loss
            
            if 'markers' in lh_target:
                pred_vertices = lh_output.verts
                target_markers = lh_target['markers']
                distances = torch.cdist(target_markers.unsqueeze(0), pred_vertices)
                min_distances = distances.min(dim=2)[0]
                loss = min_distances.mean()
                total_loss = total_loss + loss
        
        # Right hand
        if rh_target:
            if 'joints' in rh_target:
                pred_joints = rh_output.joints
                target_joints = rh_target['joints']
                if len(target_joints) == len(pred_joints[0]):
                    loss = torch.nn.functional.mse_loss(pred_joints, target_joints.unsqueeze(0))
                    total_loss = total_loss + loss
            
            if 'markers' in rh_target:
                pred_vertices = rh_output.verts
                target_markers = rh_target['markers']
                distances = torch.cdist(target_markers.unsqueeze(0), pred_vertices)
                min_distances = distances.min(dim=2)[0]
                loss = min_distances.mean()
                total_loss = total_loss + loss
        
        return total_loss
    
    def _compute_regularization(self, params: Dict) -> torch.Tensor:
        """Compute regularization loss to keep parameters close to zero."""
        reg_loss = torch.tensor(0.0, device=self.device)
        
        # Regularize poses (encourage natural poses)
        if 'body_pose' in params:
            reg_loss = reg_loss + 0.01 * (params['body_pose'] ** 2).mean()
        
        if 'left_hand_pose' in params:
            reg_loss = reg_loss + 0.01 * (params['left_hand_pose'] ** 2).mean()
        
        if 'right_hand_pose' in params:
            reg_loss = reg_loss + 0.01 * (params['right_hand_pose'] ** 2).mean()
        
        # Regularize shape (encourage average shape)
        if 'body_shape' in params:
            reg_loss = reg_loss + 0.1 * (params['body_shape'] ** 2).mean()
        
        return reg_loss
    
    def _extract_fitted_params(self, params: Dict, smplx_output, lh_output, rh_output) -> Dict:
        """Extract fitted parameters in OakInk2 format."""
        from scipy.spatial.transform import Rotation
        
        def rotvec_to_quat(rotvec):
            """Convert rotation vector to quaternion [w,x,y,z]."""
            rotvec = rotvec.detach().cpu().numpy()
            if rotvec.ndim == 1:
                rotvec = rotvec.reshape(1, 3)
            rot = Rotation.from_rotvec(rotvec)
            quat = rot.as_quat()  # [x,y,z,w]
            quat_conv = np.zeros_like(quat)
            quat_conv[..., 0] = quat[..., -1]
            quat_conv[..., 1:] = quat[..., :-1]
            return torch.from_numpy(quat_conv).float()
        
        result = {}
        
        # SMPL-X parameters
        smplx_params = {}
        
        # Body shape - pad to 300
        body_shape = params['body_shape'].detach().cpu()
        if body_shape.shape[1] < 300:
            padding = torch.zeros(1, 300 - body_shape.shape[1])
            body_shape = torch.cat([body_shape, padding], dim=1)
        smplx_params['body_shape'] = body_shape
        
        # Expression
        smplx_params['expr_shape'] = params['expr_shape'].detach().cpu()
        
        # World rotation (convert to quaternion)
        world_rot = rotvec_to_quat(params['world_rot'].squeeze(0))
        smplx_params['world_rot'] = world_rot.unsqueeze(0)
        
        # World translation
        smplx_params['world_tsl'] = params['world_tsl'].detach().cpu()
        
        # Body pose (convert to quaternion)
        body_pose = params['body_pose'].detach().cpu()
        body_pose_quat = []
        for i in range(21):
            quat = rotvec_to_quat(body_pose[0, i])
            body_pose_quat.append(quat.unsqueeze(0))
        smplx_params['body_pose'] = torch.cat(body_pose_quat, dim=0).unsqueeze(0)
        
        # Hand poses (convert to quaternion)
        for hand_name in ['left_hand_pose', 'right_hand_pose']:
            hand_pose = params[hand_name].detach().cpu()
            hand_pose_quat = []
            for i in range(15):
                quat = rotvec_to_quat(hand_pose[0, i])
                hand_pose_quat.append(quat.unsqueeze(0))
            smplx_params[hand_name] = torch.cat(hand_pose_quat, dim=0).unsqueeze(0)
        
        # Eye and jaw poses (identity)
        smplx_params['jaw_pose'] = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float32).reshape(1, 1, 4)
        smplx_params['leye_pose'] = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float32).reshape(1, 1, 4)
        smplx_params['reye_pose'] = torch.tensor([[1., 0., 0., 0.]], dtype=torch.float32).reshape(1, 1, 4)
        
        result['smplx'] = smplx_params
        
        # MANO parameters
        mano_params = {}
        
        # Left hand
        lh_pose = params['lh_pose_coeffs'].detach().cpu()  # Already quaternions
        # Normalize quaternions
        lh_pose_norm = lh_pose / (lh_pose.norm(dim=-1, keepdim=True) + 1e-8)
        mano_params['lh_pose_coeffs'] = lh_pose_norm
        mano_params['lh_tsl'] = params['lh_tsl'].detach().cpu()
        mano_params['lh_betas'] = params['lh_betas'].detach().cpu()
        
        # Right hand
        rh_pose = params['rh_pose_coeffs'].detach().cpu()
        rh_pose_norm = rh_pose / (rh_pose.norm(dim=-1, keepdim=True) + 1e-8)
        mano_params['rh_pose_coeffs'] = rh_pose_norm
        mano_params['rh_tsl'] = params['rh_tsl'].detach().cpu()
        mano_params['rh_betas'] = params['rh_betas'].detach().cpu()
        
        result['mano'] = mano_params
        
        return result


def main():
    parser = argparse.ArgumentParser(description='Fit motion capture data to SMPL-X and MANO using PyTorch')
    parser.add_argument('--input', type=str, required=True,
                        help='Input mocap file or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for fitted parameters')
    parser.add_argument('--smplx_model', type=str, required=True,
                        help='Path to SMPL-X model directory')
    parser.add_argument('--mano_model', type=str, required=True,
                        help='Path to MANO model directory')
    parser.add_argument('--iterations', type=int, default=100,
                        help='Number of optimization iterations per frame')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to use (cuda/cpu). Auto-detect if not specified')
    parser.add_argument('--verbose', action='store_true',
                        help='Print optimization progress')
    
    args = parser.parse_args()
    
    # Device
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"Using device: {device}")
    
    # Initialize fitter
    fitter = SMPLXMANOFitter(
        smplx_model_path=args.smplx_model,
        mano_model_path=args.mano_model,
        device=device,
    )
    
    # Load mocap data
    print(f"Loading mocap data from: {args.input}")
    mocap_data = load_mocap_data(args.input)
    
    # Determine frame IDs
    if isinstance(mocap_data, dict) and all(isinstance(k, int) for k in mocap_data.keys()):
        frame_ids = sorted(mocap_data.keys())
    else:
        # Assume single frame or list
        frame_ids = [0]
    
    print(f"Processing {len(frame_ids)} frames...")
    
    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Fit each frame
    all_results = {}
    for i, frame_id in enumerate(frame_ids):
        print(f"\nFitting frame {frame_id} ({i+1}/{len(frame_ids)})...")
        
        if isinstance(mocap_data, dict) and frame_id in mocap_data:
            frame_data = mocap_data[frame_id]
        else:
            frame_data = mocap_data  # Single frame
        
        try:
            result = fitter.fit_frame(
                frame_data,
                frame_id,
                num_iterations=args.iterations,
                learning_rate=args.lr,
                verbose=args.verbose,
            )
            
            # Save per-frame result
            output_file = output_dir / f'frame_{frame_id:06d}.pkl'
            with open(output_file, 'wb') as f:
                pickle.dump(result, f)
            
            all_results[frame_id] = result
            print(f"Saved frame {frame_id} to {output_file}")
            
        except Exception as e:
            print(f"Error fitting frame {frame_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save summary
    summary_file = output_dir / 'fitting_summary.pkl'
    with open(summary_file, 'wb') as f:
        pickle.dump({
            'frame_ids': frame_ids,
            'num_frames': len(frame_ids),
            'results': all_results,
        }, f)
    
    print(f"\nFitting complete! Results saved to {output_dir}")
    print(f"Summary saved to {summary_file}")
    print(f"\nNext step: Run convert_mocap_to_oakink2.py to convert to OakInk2 format")


if __name__ == '__main__':
    main()
