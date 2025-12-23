#!/usr/bin/env python3
"""
Visualize motion capture data in 3D.

This script loads mocap data (markers, joints) and displays them in an interactive 3D viewer
with animation playback capabilities.

Usage:
    python script/visualize_mocap.py --input <mocap_file.pkl> [options]
"""

import argparse
import pickle
import json
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from matplotlib.animation import FuncAnimation
    import matplotlib.patches as mpatches
except ImportError:
    print("Error: matplotlib is required. Install with: pip install matplotlib")
    sys.exit(1)


def load_mocap_data(input_path: Path) -> Dict:
    """
    Load motion capture data from various formats.
    
    Args:
        input_path: Path to mocap file
    
    Returns:
        Dictionary with frame_id -> data mapping
    """
    input_path = Path(input_path)
    
    if input_path.is_dir():
        # Directory of per-frame files
        return load_mocap_from_directory(input_path)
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


def load_mocap_from_directory(directory: Path) -> Dict:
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


class MocapVisualizer:
    """3D visualizer for motion capture data."""
    
    def __init__(self, mocap_data: Dict, frame_rate: float = 30.0):
        """
        Initialize the visualizer.
        
        Args:
            mocap_data: Dictionary mapping frame_id -> data
            frame_rate: Animation frame rate (frames per second)
        """
        self.mocap_data = mocap_data
        self.frame_ids = sorted(mocap_data.keys())
        self.frame_rate = frame_rate
        self.current_frame_idx = 0
        
        # Setup figure and 3D axis
        self.fig = plt.figure(figsize=(12, 8))
        self.ax = self.fig.add_subplot(111, projection='3d')
        
        # Color scheme
        self.colors = {
            'body_markers': 'blue',
            'body_joints': 'red',
            'left_hand_markers': 'green',
            'right_hand_markers': 'orange',
            'left_hand_joints': 'cyan',
            'right_hand_joints': 'magenta',
        }
        
        # Initialize plot elements
        self.scatters = {}
        self.lines = {}
        
        # Setup interactive controls
        self.setup_controls()
        
    def setup_controls(self):
        """Setup keyboard controls for animation."""
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
    def on_key_press(self, event):
        """Handle keyboard events."""
        if event.key == 'right' or event.key == 'n':
            self.next_frame()
        elif event.key == 'left' or event.key == 'p':
            self.prev_frame()
        elif event.key == ' ':
            self.toggle_animation()
        elif event.key == 'r':
            self.reset_view()
        elif event.key == 'q':
            plt.close(self.fig)
            
    def get_frame_data(self, frame_id: int) -> Dict:
        """Get data for a specific frame."""
        return self.mocap_data.get(frame_id, {})
    
    def plot_frame(self, frame_id: int):
        """Plot a single frame of mocap data."""
        self.ax.clear()
        
        frame_data = self.get_frame_data(frame_id)
        
        # Plot body markers
        if 'body_markers' in frame_data:
            markers = np.array(frame_data['body_markers'])
            if markers.size > 0:
                self.ax.scatter(markers[:, 0], markers[:, 1], markers[:, 2],
                              c=self.colors['body_markers'], s=20, alpha=0.6,
                              label='Body Markers')
        
        # Plot body joints
        if 'body_joints' in frame_data:
            joints = np.array(frame_data['body_joints'])
            if joints.size > 0:
                self.ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
                              c=self.colors['body_joints'], s=50, alpha=0.8,
                              marker='o', label='Body Joints')
                # Draw skeleton connections (simplified)
                self.draw_skeleton(joints, 'body')
        
        # Plot left hand markers
        if 'left_hand_markers' in frame_data:
            markers = np.array(frame_data['left_hand_markers'])
            if markers.size > 0:
                self.ax.scatter(markers[:, 0], markers[:, 1], markers[:, 2],
                              c=self.colors['left_hand_markers'], s=15, alpha=0.6,
                              label='Left Hand Markers')
        
        # Plot right hand markers
        if 'right_hand_markers' in frame_data:
            markers = np.array(frame_data['right_hand_markers'])
            if markers.size > 0:
                self.ax.scatter(markers[:, 0], markers[:, 1], markers[:, 2],
                              c=self.colors['right_hand_markers'], s=15, alpha=0.6,
                              label='Right Hand Markers')
        
        # Plot left hand joints
        if 'left_hand_joints' in frame_data:
            joints = np.array(frame_data['left_hand_joints'])
            if joints.size > 0:
                self.ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
                              c=self.colors['left_hand_joints'], s=40, alpha=0.8,
                              marker='s', label='Left Hand Joints')
                self.draw_hand_skeleton(joints, 'left')
        
        # Plot right hand joints
        if 'right_hand_joints' in frame_data:
            joints = np.array(frame_data['right_hand_joints'])
            if joints.size > 0:
                self.ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2],
                              c=self.colors['right_hand_joints'], s=40, alpha=0.8,
                              marker='s', label='Right Hand Joints')
                self.draw_hand_skeleton(joints, 'right')
        
        # Set labels and title
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        self.ax.set_zlabel('Z (m)')
        self.ax.set_title(f'Frame {frame_id} ({self.current_frame_idx + 1}/{len(self.frame_ids)})')
        
        # Set equal aspect ratio
        self.set_equal_aspect()
        
        # Add legend
        self.ax.legend(loc='upper left', bbox_to_anchor=(0, 1))
        
        # Add instructions
        instructions = (
            "Controls:\n"
            "  → / N: Next frame\n"
            "  ← / P: Previous frame\n"
            "  Space: Toggle animation\n"
            "  R: Reset view\n"
            "  Q: Quit"
        )
        self.fig.text(0.02, 0.02, instructions, fontsize=8,
                      verticalalignment='bottom',
                      bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.draw()
    
    def draw_skeleton(self, joints: np.ndarray, skeleton_type: str):
        """Draw skeleton connections for body joints."""
        if skeleton_type == 'body' and len(joints) >= 21:
            # Simplified SMPL-X skeleton connections
            # This is a basic skeleton - adjust based on your joint order
            connections = [
                # Spine
                (0, 1), (1, 2), (2, 3), (3, 4),
                # Left arm
                (3, 5), (5, 6), (6, 7), (7, 8),
                # Right arm
                (3, 9), (9, 10), (10, 11), (11, 12),
                # Left leg
                (0, 13), (13, 14), (14, 15), (15, 16),
                # Right leg
                (0, 17), (17, 18), (18, 19), (19, 20),
            ]
            
            for i, j in connections:
                if i < len(joints) and j < len(joints):
                    self.ax.plot([joints[i, 0], joints[j, 0]],
                               [joints[i, 1], joints[j, 1]],
                               [joints[i, 2], joints[j, 2]],
                               'k-', alpha=0.5, linewidth=1)
    
    def draw_hand_skeleton(self, joints: np.ndarray, hand_side: str):
        """Draw skeleton connections for hand joints."""
        if len(joints) >= 21:
            # MANO hand skeleton (21 joints: wrist + 5 fingers * 4 joints)
            # Wrist is joint 0
            # Each finger has 4 joints (MCP, PIP, DIP, TIP)
            finger_base_indices = [1, 5, 9, 13, 17]  # MCP joints
            
            # Connect wrist to each finger base
            for base_idx in finger_base_indices:
                if base_idx < len(joints):
                    self.ax.plot([joints[0, 0], joints[base_idx, 0]],
                               [joints[0, 1], joints[base_idx, 1]],
                               [joints[0, 2], joints[base_idx, 2]],
                               'k-', alpha=0.4, linewidth=1)
            
            # Connect joints within each finger
            for finger_start in finger_base_indices:
                for i in range(3):  # 3 connections per finger
                    idx1 = finger_start + i
                    idx2 = finger_start + i + 1
                    if idx2 < len(joints):
                        self.ax.plot([joints[idx1, 0], joints[idx2, 0]],
                                   [joints[idx1, 1], joints[idx2, 1]],
                                   [joints[idx1, 2], joints[idx2, 2]],
                                   'k-', alpha=0.4, linewidth=1)
    
    def set_equal_aspect(self):
        """Set equal aspect ratio for 3D plot."""
        # Get current limits
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        zlim = self.ax.get_zlim()
        
        # Calculate ranges
        x_range = xlim[1] - xlim[0]
        y_range = ylim[1] - ylim[0]
        z_range = zlim[1] - zlim[0]
        
        # Find center and max range
        x_center = (xlim[0] + xlim[1]) / 2
        y_center = (ylim[0] + ylim[1]) / 2
        z_center = (zlim[0] + zlim[1]) / 2
        max_range = max(x_range, y_range, z_range) * 1.1
        
        # Set new limits
        self.ax.set_xlim([x_center - max_range/2, x_center + max_range/2])
        self.ax.set_ylim([y_center - max_range/2, y_center + max_range/2])
        self.ax.set_zlim([z_center - max_range/2, z_center + max_range/2])
    
    def next_frame(self):
        """Move to next frame."""
        if self.current_frame_idx < len(self.frame_ids) - 1:
            self.current_frame_idx += 1
            frame_id = self.frame_ids[self.current_frame_idx]
            self.plot_frame(frame_id)
    
    def prev_frame(self):
        """Move to previous frame."""
        if self.current_frame_idx > 0:
            self.current_frame_idx -= 1
            frame_id = self.frame_ids[self.current_frame_idx]
            self.plot_frame(frame_id)
    
    def toggle_animation(self):
        """Toggle automatic animation."""
        if not hasattr(self, 'anim') or self.anim is None:
            self.start_animation()
        else:
            self.stop_animation()
    
    def start_animation(self):
        """Start automatic animation."""
        def animate(frame_idx):
            if frame_idx < len(self.frame_ids):
                self.current_frame_idx = frame_idx
                frame_id = self.frame_ids[frame_idx]
                self.plot_frame(frame_id)
        
        interval = 1000.0 / self.frame_rate  # milliseconds
        self.anim = FuncAnimation(self.fig, animate, frames=len(self.frame_ids),
                                 interval=interval, repeat=True, blit=False)
        plt.draw()
    
    def stop_animation(self):
        """Stop automatic animation."""
        if hasattr(self, 'anim') and self.anim is not None:
            self.anim.event_source.stop()
            self.anim = None
    
    def reset_view(self):
        """Reset camera view."""
        self.ax.view_init(elev=20, azim=45)
        self.plot_frame(self.frame_ids[self.current_frame_idx])
    
    def show(self, start_frame: Optional[int] = None, animate: bool = False):
        """
        Display the visualization.
        
        Args:
            start_frame: Frame ID to start from (default: first frame)
            animate: Whether to start with animation enabled
        """
        if start_frame is not None and start_frame in self.frame_ids:
            self.current_frame_idx = self.frame_ids.index(start_frame)
        else:
            self.current_frame_idx = 0
        
        frame_id = self.frame_ids[self.current_frame_idx]
        self.plot_frame(frame_id)
        
        if animate:
            self.start_animation()
        
        plt.show()
    
    def save_frames(self, output_dir: Path, frame_range: Optional[tuple] = None):
        """
        Save all frames as images.
        
        Args:
            output_dir: Directory to save images
            frame_range: Tuple (start_idx, end_idx) to save specific range
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        start_idx = frame_range[0] if frame_range else 0
        end_idx = frame_range[1] if frame_range else len(self.frame_ids)
        
        for idx in range(start_idx, end_idx):
            self.current_frame_idx = idx
            frame_id = self.frame_ids[idx]
            self.plot_frame(frame_id)
            
            output_path = output_dir / f"frame_{frame_id:06d}.png"
            self.fig.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Saved frame {idx+1}/{end_idx-start_idx}: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description='Visualize motion capture data in 3D',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive visualization
  python script/visualize_mocap.py --input sample_mocap_data.pkl
  
  # Start at specific frame with animation
  python script/visualize_mocap.py --input sample_mocap_data.pkl --start-frame 5 --animate
  
  # Save all frames as images
  python script/visualize_mocap.py --input sample_mocap_data.pkl --save-frames output_dir/
  
  # Save specific frame range
  python script/visualize_mocap.py --input sample_mocap_data.pkl --save-frames output_dir/ --frame-range 0 10
        """
    )
    parser.add_argument('--input', type=str, required=True,
                       help='Input mocap file (pkl, json, npy, npz) or directory')
    parser.add_argument('--start-frame', type=int, default=None,
                       help='Frame ID to start visualization from')
    parser.add_argument('--animate', action='store_true',
                       help='Start with animation enabled')
    parser.add_argument('--frame-rate', type=float, default=30.0,
                       help='Animation frame rate (fps)')
    parser.add_argument('--save-frames', type=str, default=None,
                       help='Directory to save frame images (if specified, saves instead of showing)')
    parser.add_argument('--frame-range', type=int, nargs=2, metavar=('START', 'END'),
                       help='Frame range to save (only used with --save-frames)')
    
    args = parser.parse_args()
    
    # Load mocap data
    print(f"Loading mocap data from: {args.input}")
    try:
        mocap_data = load_mocap_data(Path(args.input))
        print(f"Loaded {len(mocap_data)} frames")
        
        # Print data structure info
        if mocap_data:
            first_frame = list(mocap_data.values())[0]
            print(f"\nData structure:")
            for key in first_frame.keys():
                if isinstance(first_frame[key], np.ndarray):
                    print(f"  - {key}: shape {first_frame[key].shape}")
                else:
                    print(f"  - {key}: {type(first_frame[key])}")
    except Exception as e:
        print(f"Error loading mocap data: {e}")
        return 1
    
    # Create visualizer
    visualizer = MocapVisualizer(mocap_data, frame_rate=args.frame_rate)
    
    # Save or show
    if args.save_frames:
        frame_range = tuple(args.frame_range) if args.frame_range else None
        visualizer.save_frames(Path(args.save_frames), frame_range)
        print(f"\nSaved frames to: {args.save_frames}")
    else:
        visualizer.show(start_frame=args.start_frame, animate=args.animate)
    
    return 0


if __name__ == '__main__':
    sys.exit(main())

