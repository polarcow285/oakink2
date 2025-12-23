#!/usr/bin/env python3
"""
Convert motion capture data (after fitting to SMPL-X/MANO) to OakInk2 annotation PKL format.

This script helps you convert fitted SMPL-X and MANO parameters into the PKL format
expected by OakInk2. You need to fit your motion capture data to SMPL-X and MANO first
using tools like FrankMocap, ExPose, or other fitting methods.

Usage:
    python script/convert_mocap_to_oakink2.py --input_dir <path> --output_pkl <path> --seq_name <name> [options]
"""

import argparse
import pickle
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List, Optional


def ensure_tensor(x, shape, dtype=torch.float32):
    """Convert input to torch.Tensor with proper shape."""
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x).float()
    elif not isinstance(x, torch.Tensor):
        x = torch.tensor(x, dtype=dtype)
    else:
        x = x.float()
    
    # Ensure shape [1, ...]
    if x.dim() == 0:
        x = x.unsqueeze(0)
    if x.shape[0] != 1:
        x = x.unsqueeze(0)
    
    # Reshape if needed
    if len(x.shape) != len(shape):
        x = x.view(*shape)
    
    return x


def convert_smplx_params(
    frame_data: Dict,
    frame_id: int,
    dtype=torch.float32
) -> Dict[str, torch.Tensor]:
    """
    Convert SMPL-X parameters to OakInk2 format.
    
    Args:
        frame_data: Dictionary containing SMPL-X parameters. Expected keys:
            - 'body_shape' or 'betas': [300] or [10] for body shape
            - 'body_pose': [21, 4] quaternions [w,x,y,z] OR [21, 3] rotation vectors
            - 'left_hand_pose': [15, 4] quaternions OR [15, 3] rotation vectors
            - 'right_hand_pose': [15, 4] quaternions OR [15, 3] rotation vectors
            - 'world_rot' or 'global_orient': [4] quaternion OR [3] rotation vector
            - 'world_tsl' or 'transl': [3] translation
            - 'expr_shape' or 'expression': [10] (optional, defaults to zeros)
            - 'jaw_pose': [1, 4] quaternion OR [1, 3] rotation vector (optional, defaults to identity)
            - 'leye_pose': [1, 4] quaternion OR [1, 3] rotation vector (optional, defaults to identity)
            - 'reye_pose': [1, 4] quaternion OR [1, 3] rotation vector (optional, defaults to identity)
        frame_id: Frame ID for this frame
        dtype: Data type for tensors
    
    Returns:
        Dictionary with OakInk2 formatted SMPL-X parameters
    """
    from scipy.spatial.transform import Rotation
    
    def rotvec_to_quat(rotvec):
        """Convert rotation vector to quaternion [w,x,y,z]."""
        if isinstance(rotvec, torch.Tensor):
            rotvec = rotvec.cpu().numpy()
        if rotvec.shape[-1] == 4:  # Already quaternion
            # Check if it's [w,x,y,z] or [x,y,z,w]
            if rotvec.shape[-1] == 4:
                quat = rotvec.copy()
                # Assume [w,x,y,z] if first element is largest, else [x,y,z,w]
                mask = abs(quat[..., 0]) > abs(quat[..., -1])
                quat_conv = quat.copy()
                quat_conv[~mask, 0] = quat[~mask, -1]
                quat_conv[~mask, 1:] = quat[~mask, :-1]
                return torch.from_numpy(quat_conv).float()
        # Convert rotation vector [3] to quaternion
        if rotvec.ndim == 1:
            rotvec = rotvec.reshape(1, 3)
        rot = Rotation.from_rotvec(rotvec)
        quat = rot.as_quat()  # Returns [x,y,z,w]
        # Convert to [w,x,y,z]
        quat_conv = np.zeros_like(quat)
        quat_conv[..., 0] = quat[..., -1]
        quat_conv[..., 1:] = quat[..., :-1]
        return torch.from_numpy(quat_conv).float()
    
    result = {}
    
    # Body shape (betas) - extend to 300 if needed
    if 'body_shape' in frame_data:
        betas = frame_data['body_shape']
    elif 'betas' in frame_data:
        betas = frame_data['betas']
    else:
        raise KeyError("Must provide 'body_shape' or 'betas'")
    
    betas = ensure_tensor(betas, [1, -1], dtype)
    if betas.shape[1] < 300:
        # Pad with zeros to 300
        padding = torch.zeros(1, 300 - betas.shape[1], dtype=dtype)
        betas = torch.cat([betas, padding], dim=1)
    result['body_shape'] = betas
    
    # Expression shape
    if 'expr_shape' in frame_data:
        expr = frame_data['expr_shape']
    elif 'expression' in frame_data:
        expr = frame_data['expression']
    else:
        expr = torch.zeros(1, 10, dtype=dtype)
    expr = ensure_tensor(expr, [1, 10], dtype)
    result['expr_shape'] = expr
    
    # World rotation
    if 'world_rot' in frame_data:
        world_rot = frame_data['world_rot']
    elif 'global_orient' in frame_data:
        world_rot = frame_data['global_orient']
    else:
        raise KeyError("Must provide 'world_rot' or 'global_orient'")
    
    world_rot = ensure_tensor(world_rot, [1, -1], dtype)
    if world_rot.shape[1] == 3:  # Rotation vector
        world_rot = rotvec_to_quat(world_rot.squeeze()).unsqueeze(0)
    elif world_rot.shape[1] == 4:  # Quaternion
        world_rot = rotvec_to_quat(world_rot)  # Handles [w,x,y,z] or [x,y,z,w]
    result['world_rot'] = world_rot
    
    # World translation
    if 'world_tsl' in frame_data:
        world_tsl = frame_data['world_tsl']
    elif 'transl' in frame_data:
        world_tsl = frame_data['transl']
    else:
        world_tsl = torch.zeros(1, 3, dtype=dtype)
    result['world_tsl'] = ensure_tensor(world_tsl, [1, 3], dtype)
    
    # Body pose
    if 'body_pose' in frame_data:
        body_pose = frame_data['body_pose']
    else:
        raise KeyError("Must provide 'body_pose'")
    
    body_pose = ensure_tensor(body_pose, [1, 21, -1], dtype)
    if body_pose.shape[2] == 3:  # Rotation vectors
        body_pose_quat = []
        for i in range(21):
            body_pose_quat.append(rotvec_to_quat(body_pose[0, i]).unsqueeze(0))
        body_pose = torch.cat(body_pose_quat, dim=0).unsqueeze(0)
    elif body_pose.shape[2] == 4:  # Quaternions
        body_pose = rotvec_to_quat(body_pose.reshape(-1, 4)).reshape(1, 21, 4)
    result['body_pose'] = body_pose
    
    # Left hand pose
    if 'left_hand_pose' in frame_data:
        lh_pose = frame_data['left_hand_pose']
    else:
        lh_pose = torch.zeros(1, 15, 3, dtype=dtype)  # Default to zero rotation vectors
    
    lh_pose = ensure_tensor(lh_pose, [1, 15, -1], dtype)
    if lh_pose.shape[2] == 3:  # Rotation vectors
        lh_pose_quat = []
        for i in range(15):
            lh_pose_quat.append(rotvec_to_quat(lh_pose[0, i]).unsqueeze(0))
        lh_pose = torch.cat(lh_pose_quat, dim=0).unsqueeze(0)
    elif lh_pose.shape[2] == 4:  # Quaternions
        lh_pose = rotvec_to_quat(lh_pose.reshape(-1, 4)).reshape(1, 15, 4)
    result['left_hand_pose'] = lh_pose
    
    # Right hand pose
    if 'right_hand_pose' in frame_data:
        rh_pose = frame_data['right_hand_pose']
    else:
        rh_pose = torch.zeros(1, 15, 3, dtype=dtype)  # Default to zero rotation vectors
    
    rh_pose = ensure_tensor(rh_pose, [1, 15, -1], dtype)
    if rh_pose.shape[2] == 3:  # Rotation vectors
        rh_pose_quat = []
        for i in range(15):
            rh_pose_quat.append(rotvec_to_quat(rh_pose[0, i]).unsqueeze(0))
        rh_pose = torch.cat(rh_pose_quat, dim=0).unsqueeze(0)
    elif rh_pose.shape[2] == 4:  # Quaternions
        rh_pose = rotvec_to_quat(rh_pose.reshape(-1, 4)).reshape(1, 15, 4)
    result['right_hand_pose'] = rh_pose
    
    # Jaw pose (optional)
    if 'jaw_pose' in frame_data:
        jaw_pose = frame_data['jaw_pose']
        jaw_pose = ensure_tensor(jaw_pose, [1, 1, -1], dtype)
        if jaw_pose.shape[2] == 3:
            jaw_pose = rotvec_to_quat(jaw_pose.reshape(1, 3)).reshape(1, 1, 4)
        elif jaw_pose.shape[2] == 4:
            jaw_pose = rotvec_to_quat(jaw_pose.reshape(1, 4)).reshape(1, 1, 4)
    else:
        jaw_pose = torch.tensor([[1., 0., 0., 0.]], dtype=dtype).reshape(1, 1, 4)  # Identity quaternion
    result['jaw_pose'] = jaw_pose
    
    # Eye poses (optional)
    for eye_name in ['leye_pose', 'reye_pose']:
        if eye_name in frame_data:
            eye_pose = frame_data[eye_name]
            eye_pose = ensure_tensor(eye_pose, [1, 1, -1], dtype)
            if eye_pose.shape[2] == 3:
                eye_pose = rotvec_to_quat(eye_pose.reshape(1, 3)).reshape(1, 1, 4)
            elif eye_pose.shape[2] == 4:
                eye_pose = rotvec_to_quat(eye_pose.reshape(1, 4)).reshape(1, 1, 4)
            result[eye_name] = eye_pose
        else:
            result[eye_name] = torch.tensor([[1., 0., 0., 0.]], dtype=dtype).reshape(1, 1, 4)
    
    return result


def convert_mano_params(
    frame_data: Dict,
    frame_id: int,
    hand_side: str,  # 'lh' or 'rh'
    dtype=torch.float32
) -> Dict[str, torch.Tensor]:
    """
    Convert MANO parameters to OakInk2 format.
    
    Args:
        frame_data: Dictionary containing MANO parameters. Expected keys:
            - '{hand_side}_pose_coeffs' or 'pose': [16, 4] quaternions OR [16, 3] rotation vectors
            - '{hand_side}_tsl' or 'trans': [3] translation
            - '{hand_side}_betas' or 'betas': [10] shape parameters
        frame_id: Frame ID for this frame
        hand_side: 'lh' for left hand or 'rh' for right hand
        dtype: Data type for tensors
    
    Returns:
        Dictionary with OakInk2 formatted MANO parameters (with prefix 'lh__' or 'rh__')
    """
    from scipy.spatial.transform import Rotation
    
    def rotvec_to_quat(rotvec):
        """Convert rotation vector to quaternion [w,x,y,z]."""
        if isinstance(rotvec, torch.Tensor):
            rotvec = rotvec.cpu().numpy()
        if rotvec.shape[-1] == 4:  # Already quaternion
            quat = rotvec.copy()
            mask = abs(quat[..., 0]) > abs(quat[..., -1])
            quat_conv = quat.copy()
            quat_conv[~mask, 0] = quat[~mask, -1]
            quat_conv[~mask, 1:] = quat[~mask, :-1]
            return torch.from_numpy(quat_conv).float()
        if rotvec.ndim == 1:
            rotvec = rotvec.reshape(1, 3)
        rot = Rotation.from_rotvec(rotvec)
        quat = rot.as_quat()  # [x,y,z,w]
        quat_conv = np.zeros_like(quat)
        quat_conv[..., 0] = quat[..., -1]
        quat_conv[..., 1:] = quat[..., :-1]
        return torch.from_numpy(quat_conv).float()
    
    prefix = f"{hand_side}__"
    result = {}
    
    # Pose coefficients (16 joints: 1 root + 15 hand joints)
    pose_key = f'{hand_side}_pose_coeffs'
    if pose_key not in frame_data:
        if 'pose' in frame_data:
            pose = frame_data['pose']
        else:
            # Default to identity rotations
            pose = torch.zeros(1, 16, 3, dtype=dtype)
    else:
        pose = frame_data[pose_key]
    
    pose = ensure_tensor(pose, [1, 16, -1], dtype)
    if pose.shape[2] == 3:  # Rotation vectors
        pose_quat = []
        for i in range(16):
            pose_quat.append(rotvec_to_quat(pose[0, i]).unsqueeze(0))
        pose = torch.cat(pose_quat, dim=0).unsqueeze(0)
    elif pose.shape[2] == 4:  # Quaternions
        pose = rotvec_to_quat(pose.reshape(-1, 4)).reshape(1, 16, 4)
    result[f'{prefix}pose_coeffs'] = pose
    
    # Translation
    tsl_key = f'{hand_side}_tsl'
    if tsl_key not in frame_data:
        if 'trans' in frame_data:
            tsl = frame_data['trans']
        else:
            tsl = torch.zeros(1, 3, dtype=dtype)
    else:
        tsl = frame_data[tsl_key]
    result[f'{prefix}tsl'] = ensure_tensor(tsl, [1, 3], dtype)
    
    # Shape (betas)
    betas_key = f'{hand_side}_betas'
    if betas_key not in frame_data:
        if 'betas' in frame_data:
            betas = frame_data['betas']
        else:
            betas = torch.zeros(1, 10, dtype=dtype)
    else:
        betas = frame_data[betas_key]
    result[f'{prefix}betas'] = ensure_tensor(betas, [1, 10], dtype)
    
    return result


def create_oakink2_annotation(
    smplx_params_per_frame: Dict[int, Dict],
    mano_params_per_frame: Dict[int, Dict],
    mocap_frame_ids: List[int],
    # Optional metadata
    cam_def: Optional[Dict[str, str]] = None,
    cam_selection: Optional[List[str]] = None,
    frame_id_list: Optional[List[int]] = None,
    cam_intr: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    cam_extr: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
    obj_list: Optional[List[str]] = None,
    obj_transf: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
) -> Dict:
    """
    Create OakInk2 annotation PKL dictionary.
    
    Args:
        smplx_params_per_frame: Dict mapping frame_id -> SMPL-X parameters dict
        mano_params_per_frame: Dict mapping frame_id -> MANO parameters dict (for both hands)
        mocap_frame_ids: List of motion capture frame IDs
        cam_def: Camera serial to name mapping (optional)
        cam_selection: Selected camera names (optional)
        frame_id_list: Image frame ID list (optional)
        cam_intr: Camera intrinsics (optional)
        cam_extr: Camera extrinsics (optional)
        obj_list: Object part ID list (optional)
        obj_transf: Object transformation matrices (optional)
    
    Returns:
        Dictionary in OakInk2 annotation format
    """
    # Build raw_smplx dict
    raw_smplx = {}
    for frame_id in mocap_frame_ids:
        if frame_id not in smplx_params_per_frame:
            raise ValueError(f"Missing SMPL-X params for frame {frame_id}")
        raw_smplx[frame_id] = smplx_params_per_frame[frame_id]
    
    # Build raw_mano dict
    raw_mano = {}
    for frame_id in mocap_frame_ids:
        if frame_id not in mano_params_per_frame:
            raise ValueError(f"Missing MANO params for frame {frame_id}")
        raw_mano[frame_id] = mano_params_per_frame[frame_id]
    
    # Create annotation dictionary
    annotation = {
        'mocap_frame_id_list': mocap_frame_ids,
        'raw_smplx': raw_smplx,
        'raw_mano': raw_mano,
    }
    
    # Add optional fields with defaults
    if cam_def is not None:
        annotation['cam_def'] = cam_def
    else:
        annotation['cam_def'] = {}
    
    if cam_selection is not None:
        annotation['cam_selection'] = cam_selection
    else:
        annotation['cam_selection'] = []
    
    if frame_id_list is not None:
        annotation['frame_id_list'] = frame_id_list
    else:
        annotation['frame_id_list'] = mocap_frame_ids
    
    if cam_intr is not None:
        annotation['cam_intr'] = cam_intr
    else:
        annotation['cam_intr'] = {}
    
    if cam_extr is not None:
        annotation['cam_extr'] = cam_extr
    else:
        annotation['cam_extr'] = {}
    
    if obj_list is not None:
        annotation['obj_list'] = obj_list
    else:
        annotation['obj_list'] = []
    
    if obj_transf is not None:
        annotation['obj_transf'] = obj_transf
    else:
        annotation['obj_transf'] = {}
    
    return annotation


def load_frame_data_from_dict(input_data: Dict, frame_id: int) -> tuple:
    """
    Load SMPL-X and MANO parameters from a dictionary.
    
    This is a helper function - you should customize this based on your data format.
    """
    # Example: if input_data is organized by frame_id
    if frame_id in input_data:
        frame_data = input_data[frame_id]
        smplx_data = frame_data.get('smplx', {})
        mano_data = frame_data.get('mano', {})
    else:
        raise KeyError(f"Frame {frame_id} not found in input data")
    
    return smplx_data, mano_data


def main():
    parser = argparse.ArgumentParser(
        description='Convert fitted SMPL-X/MANO parameters to OakInk2 PKL format'
    )
    parser.add_argument('--input_dir', type=str, required=True,
                        help='Directory containing per-frame parameter files (e.g., JSON, NPY, PKL)')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='Output PKL file path')
    parser.add_argument('--seq_name', type=str, required=True,
                        help='Sequence name (e.g., scene_0x__y00z++00000000000000000000__YYYY-mm-dd-HH-MM-SS)')
    parser.add_argument('--frame_id_pattern', type=str, default='frame_{:06d}.pkl',
                        help='Pattern for frame files (use {frame_id} placeholder)')
    parser.add_argument('--start_frame', type=int, default=0,
                        help='Starting frame ID')
    parser.add_argument('--end_frame', type=int, default=None,
                        help='Ending frame ID (exclusive). If None, auto-detect from files.')
    
    args = parser.parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")
    
    # Determine frame range
    if args.end_frame is None:
        # Auto-detect: find all frame files
        frame_files = sorted(input_dir.glob(args.frame_id_pattern.replace('{:06d}', '*')))
        if not frame_files:
            raise ValueError(f"No frame files found matching pattern: {args.frame_id_pattern}")
        # Extract frame IDs from filenames
        frame_ids = []
        for f in frame_files:
            # Try to extract frame ID from filename
            # This is a simple implementation - adjust based on your naming
            try:
                frame_id = int(f.stem.split('_')[-1])
                frame_ids.append(frame_id)
            except:
                pass
        if not frame_ids:
            # Fallback: use sequential IDs
            frame_ids = list(range(len(frame_files)))
        mocap_frame_ids = sorted(frame_ids)
    else:
        mocap_frame_ids = list(range(args.start_frame, args.end_frame))
    
    print(f"Processing {len(mocap_frame_ids)} frames...")
    
    # Process each frame
    smplx_params_per_frame = {}
    mano_params_per_frame = {}
    
    for frame_id in mocap_frame_ids:
        # Load frame data - adjust based on your file format
        frame_file = input_dir / args.frame_id_pattern.format(frame_id)
        if not frame_file.exists():
            print(f"Warning: Frame file not found: {frame_file}, skipping...")
            continue
        
        # Load data (adjust based on your format: JSON, PKL, NPY, etc.)
        if frame_file.suffix == '.pkl':
            with open(frame_file, 'rb') as f:
                frame_data = pickle.load(f)
        elif frame_file.suffix == '.json':
            import json
            with open(frame_file, 'r') as f:
                frame_data = json.load(f)
        elif frame_file.suffix == '.npy':
            frame_data = np.load(frame_file, allow_pickle=True).item()
        else:
            raise ValueError(f"Unsupported file format: {frame_file.suffix}")
        
        # Extract SMPL-X and MANO data (adjust based on your data structure)
        # This is an example - customize for your data format
        if isinstance(frame_data, dict):
            smplx_data = frame_data.get('smplx', frame_data)
            mano_data = frame_data.get('mano', frame_data)
        else:
            smplx_data = frame_data
            mano_data = frame_data
        
        # Convert SMPL-X parameters
        smplx_params = convert_smplx_params(smplx_data, frame_id)
        smplx_params_per_frame[frame_id] = smplx_params
        
        # Convert MANO parameters
        mano_params = {}
        # Left hand
        if 'lh' in mano_data or 'left_hand' in mano_data or 'lh_pose_coeffs' in mano_data:
            lh_data = mano_data.get('lh', mano_data.get('left_hand', mano_data))
            lh_params = convert_mano_params(lh_data, frame_id, 'lh')
            mano_params.update(lh_params)
        # Right hand
        if 'rh' in mano_data or 'right_hand' in mano_data or 'rh_pose_coeffs' in mano_data:
            rh_data = mano_data.get('rh', mano_data.get('right_hand', mano_data))
            rh_params = convert_mano_params(rh_data, frame_id, 'rh')
            mano_params.update(rh_params)
        
        mano_params_per_frame[frame_id] = mano_params
    
    # Create annotation
    annotation = create_oakink2_annotation(
        smplx_params_per_frame,
        mano_params_per_frame,
        mocap_frame_ids,
    )
    
    # Save PKL
    output_path = Path(args.output_pkl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(annotation, f)
    
    print(f"Successfully created annotation file: {output_path}")
    print(f"  - {len(mocap_frame_ids)} frames")
    print(f"  - SMPL-X parameters: {list(annotation['raw_smplx'][mocap_frame_ids[0]].keys())}")
    print(f"  - MANO parameters: {list(annotation['raw_mano'][mocap_frame_ids[0]].keys())}")


if __name__ == '__main__':
    main()


