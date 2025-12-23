#!/usr/bin/env python3
"""
Example script showing how to use PyTorch-based fitting with sample data.

This demonstrates the expected input format and how to run the fitting.
"""

import numpy as np
import pickle
from pathlib import Path
import argparse


def create_sample_mocap_data(output_path: str, num_frames: int = 60):
    """
    Create more realistic, temporally coherent mocap data.
    """

    mocap_data = {}

    # --- Basic skeleton (very rough SMPL-like layout) ---
    body_joints_rest = np.array([
        [0.0, 0.0, 1.0],   # pelvis
        [0.0, 0.0, 1.1],   # spine
        [0.0, 0.0, 1.25],  # chest
        [0.0, 0.0, 1.45],  # neck
        [0.0, 0.0, 1.6],   # head

        [-0.15, 0.0, 1.35],  # left shoulder
        [-0.35, 0.0, 1.25],  # left elbow
        [-0.55, 0.0, 1.15],  # left wrist

        [0.15, 0.0, 1.35],   # right shoulder
        [0.35, 0.0, 1.25],   # right elbow
        [0.55, 0.0, 1.15],   # right wrist

        [-0.1, 0.0, 0.9],  # left hip
        [-0.1, 0.0, 0.5],  # left knee
        [-0.1, 0.0, 0.1],  # left ankle

        [0.1, 0.0, 0.9],   # right hip
        [0.1, 0.0, 0.5],   # right knee
        [0.1, 0.0, 0.1],   # right ankle
    ], dtype=np.float32)

    # Pad to 21 joints (SMPL-X body)
    if body_joints_rest.shape[0] < 21:
        pad = np.repeat(body_joints_rest[-1][None], 21 - body_joints_rest.shape[0], axis=0)
        body_joints_rest = np.vstack([body_joints_rest, pad])

    # Simple hand template (relative to wrist)
    hand_joints_template = np.array([
        [0.0, 0.0, 0.0],
        [0.02, 0.0, -0.02],
        [0.04, 0.0, -0.04],
        [0.06, 0.0, -0.06],
    ], dtype=np.float32)

    for frame_id in range(num_frames):
        t = frame_id / num_frames * 2 * np.pi

        # --- Body motion ---
        body_joints = body_joints_rest.copy()

        # Gentle sway
        body_joints[:, 0] += 0.03 * np.sin(t)
        body_joints[:, 1] += 0.02 * np.cos(t * 0.5)

        # Slight arm swing
        body_joints[6:8, 1] += 0.05 * np.sin(t)     # left arm
        body_joints[9:11, 1] -= 0.05 * np.sin(t)    # right arm

        # Add small noise (mocap jitter)
        body_joints += np.random.randn(*body_joints.shape) * 0.002

        # --- Hands ---
        left_wrist = body_joints[7]
        right_wrist = body_joints[10]

        left_hand_joints = generate_hand_joints(left_wrist, side="left", t=t)
        right_hand_joints = generate_hand_joints(right_wrist, side="right", t=t)

        left_hand_joints += np.random.randn(21, 3) * 0.001
        right_hand_joints += np.random.randn(21, 3) * 0.001

        # --- Markers (derived from joints) ---
        body_markers = body_joints + np.random.randn(*body_joints.shape) * 0.01
        left_hand_markers = left_hand_joints + np.random.randn(*left_hand_joints.shape) * 0.005
        right_hand_markers = right_hand_joints + np.random.randn(*right_hand_joints.shape) * 0.005

        mocap_data[frame_id] = {
            'body_markers': body_markers.astype(np.float32),
            'body_joints': body_joints.astype(np.float32),
            'left_hand_markers': left_hand_markers.astype(np.float32),
            'right_hand_markers': right_hand_markers.astype(np.float32),
            'left_hand_joints': left_hand_joints.astype(np.float32),
            'right_hand_joints': right_hand_joints.astype(np.float32),
        }

    # Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(mocap_data, f)

    print(f"Created realistic dummy mocap data ({num_frames} frames) at: {output_path}")
    return mocap_data

def generate_hand_joints(wrist_pos, side="left", t=0.0):
    """
    Generate a realistic 21-joint hand skeleton.
    side: 'left' or 'right'
    """

    # Finger base offsets from wrist (palm layout)
    finger_bases = np.array([
        [-0.04,  0.02,  0.0],   # thumb
        [-0.02,  0.04,  0.0],   # index
        [ 0.00,  0.045, 0.0],   # middle
        [ 0.02,  0.04,  0.0],   # ring
        [ 0.04,  0.03,  0.0],   # pinky
    ], dtype=np.float32)

    if side == "right":
        finger_bases[:, 0] *= -1  # mirror

    # Finger segment lengths (cm-ish)
    finger_lengths = [
        [0.035, 0.025, 0.02, 0.015],  # thumb
        [0.04,  0.025, 0.02, 0.015],  # index
        [0.045, 0.03,  0.02, 0.015],  # middle
        [0.04,  0.025, 0.02, 0.015],  # ring
        [0.035, 0.02,  0.015,0.01 ],  # pinky
    ]

    joints = [wrist_pos]

    # Simple finger curl animation
    curl = 0.6 + 0.3 * np.sin(t)

    for f in range(5):
        base = wrist_pos + finger_bases[f]
        direction = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        prev = base
        for i, seg_len in enumerate(finger_lengths[f]):
            angle = curl * (i + 1) * 0.5
            rot = np.array([
                np.cos(angle),
                0.0,
                np.sin(angle)
            ])
            joint = prev + seg_len * rot
            joints.append(joint)
            prev = joint

    return np.stack(joints[:21], axis=0)


def load_mocap_from_bvh(bvh_path: str):
    """Example: Load mocap data from BVH file (placeholder)."""
    # This is a placeholder - implement actual BVH loading
    # You can use libraries like:
    # - bvh_reader: https://pypi.org/project/bvh-reader/
    # - PyMO: https://github.com/dfki-ric/pyMO
    raise NotImplementedError("BVH loading not implemented. Use bvh_reader or similar library.")


def load_mocap_from_c3d(c3d_path: str):
    """Example: Load mocap data from C3D file (placeholder)."""
    # This is a placeholder - implement actual C3D loading
    # You can use the c3d library: https://pypi.org/project/c3d/
    # Example:
    # import c3d
    # with open(c3d_path, 'rb') as f:
    #     reader = c3d.Reader(f)
    #     # Extract marker positions
    #     ...
    raise NotImplementedError("C3D loading not implemented. Use c3d library.")


def load_mocap_from_keypoints(keypoints_file: str):
    """
    Example: Load mocap data from keypoint detections.
    
    If you have keypoint detections (e.g., from OpenPose, MediaPipe, etc.),
    you can convert them to the expected format.
    """
    # Example keypoint format (adjust based on your detector)
    # keypoints format: [N_frames, N_keypoints, 3] (x, y, z)
    
    # Load your keypoints
    keypoints = np.load(keypoints_file)  # or load from JSON, etc.
    
    mocap_data = {}
    for frame_id in range(len(keypoints)):
        # Map keypoints to body markers/joints
        # This mapping depends on your keypoint detector
        body_joints = keypoints[frame_id]  # Adjust indices based on your format
        
        mocap_data[frame_id] = {
            'body_joints': body_joints.astype(np.float32),
            # Add hand joints if available
        }
    
    return mocap_data


def main():
    parser = argparse.ArgumentParser(description='Create sample mocap data or demonstrate loading')
    parser.add_argument('--mode', type=str, choices=['sample', 'bvh', 'c3d', 'keypoints'],
                        default='sample',
                        help='Mode: create sample data or load from file')
    parser.add_argument('--input', type=str,
                        help='Input file path (for bvh/c3d/keypoints modes)')
    parser.add_argument('--output', type=str, default='sample_mocap_data.pkl',
                        help='Output file path')
    parser.add_argument('--num_frames', type=int, default=10,
                        help='Number of frames (for sample mode)')
    
    args = parser.parse_args()
    
    if args.mode == 'sample':
        create_sample_mocap_data(args.output, args.num_frames)
        print(f"\nNext step: Run fitting with:")
        print(f"python script/fit_mocap_pytorch.py \\")
        print(f"    --input {args.output} \\")
        print(f"    --output fitted_params/ \\")
        print(f"    --smplx_model asset/smplx_v1_1/models \\")
        print(f"    --mano_model asset/mano_v1_2")
    elif args.mode == 'bvh':
        mocap_data = load_mocap_from_bvh(args.input)
        with open(args.output, 'wb') as f:
            pickle.dump(mocap_data, f)
        print(f"Converted BVH to mocap format: {args.output}")
    elif args.mode == 'c3d':
        mocap_data = load_mocap_from_c3d(args.input)
        with open(args.output, 'wb') as f:
            pickle.dump(mocap_data, f)
        print(f"Converted C3D to mocap format: {args.output}")
    elif args.mode == 'keypoints':
        mocap_data = load_mocap_from_keypoints(args.input)
        with open(args.output, 'wb') as f:
            pickle.dump(mocap_data, f)
        print(f"Converted keypoints to mocap format: {args.output}")


if __name__ == '__main__':
    main()
