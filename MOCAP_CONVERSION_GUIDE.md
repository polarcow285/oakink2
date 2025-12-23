# Motion Capture Data Conversion Guide

This guide explains how to convert unlabeled motion capture data into MANO and SMPL-X parameters in PKL format compatible with OakInk2.

## Overview

The OakInk2 repository is a **dataset toolkit** - it expects SMPL-X and MANO parameters to already be in the correct format. It does NOT contain code to convert raw motion capture data (markers, poses, etc.) into these parameters. You need to use external tools for the fitting step.

## Workflow

```
Raw Motion Capture Data
    ↓
[External Fitting Tool] → SMPL-X + MANO Parameters
    ↓
[Conversion Script] → OakInk2 PKL Format
    ↓
OakInk2 Dataset Toolkit
```

## Step 1: Store Your Motion Capture Data

Store your raw motion capture data in any format that your fitting tool can read. Common formats include:

- **BVH files**: For skeleton/animation data
- **C3D files**: Standard motion capture format with markers
- **JSON/NPY/PKL**: Custom formats with marker positions, joint angles, etc.
- **CSV**: Marker trajectories or joint positions over time

**Example directory structure:**
```
your_mocap_data/
├── sequence_001/
│   ├── markers.c3d
│   ├── frames_000000.json
│   ├── frames_000001.json
│   └── ...
└── sequence_002/
    └── ...
```

## Step 2: Fit Motion Capture to SMPL-X and MANO

You need to fit your motion capture data to SMPL-X (full body) and MANO (hands) models. Here are popular tools:

### Option A: FrankMocap
- **GitHub**: https://github.com/facebookresearch/frankmocap
- **What it does**: Fits SMPL-X and MANO from images or videos
- **Input**: Images/videos with people
- **Output**: SMPL-X and MANO parameters

### Option B: ExPose
- **GitHub**: https://github.com/vchoutas/expose
- **What it does**: Full body and hand pose estimation
- **Input**: Images or videos
- **Output**: SMPL-X and MANO parameters

### Option C: SMPL-X Fitting Code
- Use optimization-based fitting if you have marker positions
- Fit SMPL-X body to marker positions
- Fit MANO hands separately

### Option D: PyTorch-based Fitting (Included!)
- **Script**: `script/fit_mocap_pytorch.py` (included in this repo)
- Uses `manotorch` and `SMPLXLayer` from this repo
- Performs optimization to minimize marker/joint error
- Outputs fitted parameters ready for conversion
- See "Using PyTorch-based Fitting (Option D)" section below for details

**Example output format from fitting tools:**
```python
{
    'smplx': {
        'body_shape': np.array([300]),  # or [10] for first 10
        'body_pose': np.array([21, 3]),  # rotation vectors
        'left_hand_pose': np.array([15, 3]),
        'right_hand_pose': np.array([15, 3]),
        'global_orient': np.array([3]),  # rotation vector
        'transl': np.array([3]),
        # optional:
        'expression': np.array([10]),
        'jaw_pose': np.array([1, 3]),
    },
    'mano': {
        'lh': {
            'pose_coeffs': np.array([16, 3]),  # rotation vectors
            'tsl': np.array([3]),
            'betas': np.array([10]),
        },
        'rh': {
            'pose_coeffs': np.array([16, 3]),
            'tsl': np.array([3]),
            'betas': np.array([10]),
        }
    }
}
```

## Using PyTorch-based Fitting (Option D)

This repo includes a PyTorch-based fitting script that directly converts raw motion capture data to SMPL-X and MANO parameters.

### Step 2a: Prepare Your Motion Capture Data

Your mocap data should be organized as a dictionary or per-frame files with the following structure:

**Option 1: Single file (all frames)**
```python
{
    frame_id: {
        'body_markers': np.array([N, 3]),  # 3D marker positions on body
        'body_joints': np.array([21, 3]),  # Body joint positions (optional)
        'left_hand_markers': np.array([M, 3]),  # Left hand markers (optional)
        'right_hand_markers': np.array([M, 3]),  # Right hand markers (optional)
        'left_hand_joints': np.array([21, 3]),  # Left hand joints (optional)
        'right_hand_joints': np.array([21, 3]),  # Right hand joints (optional)
    },
    ...
}
```

**Option 2: Per-frame files**
```
mocap_data/
├── frame_000000.pkl
├── frame_000001.pkl
└── ...
```

Each file should contain a dictionary with the marker/joint data.

### Step 2b: Run PyTorch Fitting

```bash
python script/fit_mocap_pytorch.py \
    --input your_mocap_data.pkl \
    --output fitted_params/ \
    --smplx_model asset/smplx_v1_1/models \
    --mano_model asset/mano_v1_2 \
    --iterations 100 \
    --lr 0.01 \
    --verbose
```

**Arguments:**
- `--input`: Path to mocap data file or directory
- `--output`: Output directory for fitted parameters
- `--smplx_model`: Path to SMPL-X model directory (should contain `SMPLX_NEUTRAL.npz`)
- `--mano_model`: Path to MANO model directory (should contain `models/MANO_LEFT.pkl` and `models/MANO_RIGHT.pkl`)
- `--iterations`: Number of optimization iterations per frame (default: 100)
- `--lr`: Learning rate for optimization (default: 0.01)
- `--device`: Device to use (cuda/cpu), auto-detects if not specified
- `--verbose`: Print optimization progress

**Output:**
The script creates per-frame parameter files in the output directory:
```
fitted_params/
├── frame_000000.pkl
├── frame_000001.pkl
└── fitting_summary.pkl
```

Each frame file contains:
```python
{
    'smplx': {
        'body_shape': torch.Tensor[1, 300],
        'body_pose': torch.Tensor[1, 21, 4],  # quaternions
        'left_hand_pose': torch.Tensor[1, 15, 4],
        'right_hand_pose': torch.Tensor[1, 15, 4],
        # ... other SMPL-X params
    },
    'mano': {
        'lh_pose_coeffs': torch.Tensor[1, 16, 4],
        'lh_tsl': torch.Tensor[1, 3],
        'lh_betas': torch.Tensor[1, 10],
        'rh_pose_coeffs': torch.Tensor[1, 16, 4],
        'rh_tsl': torch.Tensor[1, 3],
        'rh_betas': torch.Tensor[1, 10],
    }
}
```

### Customizing the Fitting

You can modify `fit_mocap_pytorch.py` to:
- Adjust loss weights for different marker types
- Add custom regularization terms
- Handle different marker correspondence schemes
- Optimize different parameter sets

The fitting uses:
- **Optimization**: Adam optimizer
- **Loss**: L2 distance between predicted and target markers/joints
- **Regularization**: Small L2 penalty on pose parameters to encourage natural poses

## Step 3: Convert to OakInk2 Format

Use the provided conversion script to format your fitted parameters:

```bash
python script/convert_mocap_to_oakink2.py \
    --input_dir <path_to_fitted_params> \
    --output_pkl <path_to_output.pkl> \
    --seq_name "scene_0x__y00z++00000000000000000000__YYYY-mm-dd-HH-MM-SS" \
    --start_frame 0 \
    --end_frame 1000
```

### Input Format for Conversion Script

The script expects per-frame parameter files. Organize your fitted parameters like this:

```
fitted_params/
├── frame_000000.pkl  # or .json, .npy
├── frame_000001.pkl
├── frame_000002.pkl
└── ...
```

Each file should contain a dictionary with SMPL-X and MANO parameters:

**Option 1: Separate keys**
```python
{
    'smplx': {
        'body_shape': ...,
        'body_pose': ...,
        # ... other SMPL-X params
    },
    'mano': {
        'lh': {...},  # left hand params
        'rh': {...},  # right hand params
    }
}
```

**Option 2: Flat structure**
```python
{
    'body_shape': ...,
    'body_pose': ...,
    'lh_pose_coeffs': ...,
    'rh_pose_coeffs': ...,
    # ... all params in one dict
}
```

### Customizing the Conversion Script

You may need to modify `convert_mocap_to_oakink2.py` based on your specific data format:

1. **Different file naming**: Change `--frame_id_pattern`
2. **Different data structure**: Modify `load_frame_data_from_dict()` or the loading code in `main()`
3. **Different rotation format**: The script handles both rotation vectors and quaternions, but you may need to adjust

## Step 4: Required Parameter Formats

### SMPL-X Parameters

The OakInk2 format expects:

```python
{
    'body_shape': torch.Tensor[1, 300],        # Body shape parameters (padded to 300)
    'expr_shape': torch.Tensor[1, 10],         # Facial expression (optional)
    'jaw_pose': torch.Tensor[1, 1, 4],         # Jaw rotation (quaternion)
    'leye_pose': torch.Tensor[1, 1, 4],        # Left eye rotation (quaternion)
    'reye_pose': torch.Tensor[1, 1, 4],        # Right eye rotation (quaternion)
    'world_rot': torch.Tensor[1, 4],           # Global rotation (quaternion [w,x,y,z])
    'world_tsl': torch.Tensor[1, 3],           # Global translation
    'body_pose': torch.Tensor[1, 21, 4],       # Body joint rotations (quaternions)
    'left_hand_pose': torch.Tensor[1, 15, 4],  # Left hand rotations (quaternions)
    'right_hand_pose': torch.Tensor[1, 15, 4], # Right hand rotations (quaternions)
}
```

**Important notes:**
- All rotations must be quaternions in `[w, x, y, z]` format
- All tensors must have batch dimension `[1, ...]`
- `body_shape` must be 300-dimensional (will be padded if shorter)
- Lower body parts of `body_pose`, `jaw_pose`, and eye poses are typically not used

### MANO Parameters

The OakInk2 format expects:

```python
{
    'rh__pose_coeffs': torch.Tensor[1, 16, 4],  # Right hand rotations (16 joints: 1 root + 15 hand)
    'lh__pose_coeffs': torch.Tensor[1, 16, 4],  # Left hand rotations
    'rh__tsl': torch.Tensor[1, 3],              # Right hand translation
    'lh__tsl': torch.Tensor[1, 3],              # Left hand translation
    'rh__betas': torch.Tensor[1, 10],           # Right hand shape
    'lh__betas': torch.Tensor[1, 10],           # Left hand shape
}
```

**Important notes:**
- Rotations must be quaternions in `[w, x, y, z]` format
- `pose_coeffs` has 16 joints: 1 root/wrist + 15 finger joints
- All tensors must have batch dimension `[1, ...]`
- Keys must have `lh__` or `rh__` prefix

## Step 5: Create Complete Annotation File

The final PKL file should have this structure:

```python
{
    'cam_def': dict[str, str],                      # Camera serial to name mapping
    'cam_selection': list[str],                     # Selected camera names
    'frame_id_list': list[int],                     # Image frame ID list
    'cam_intr': dict[str, dict[int, np.ndarray]],   # Camera intrinsics [3, 3]
    'cam_extr': dict[str, dict[int, np.ndarray]],   # Camera extrinsics [4, 4]
    'mocap_frame_id_list': list[int],               # Motion capture frame IDs
    'obj_list': list[str],                          # Object part ID list
    'obj_transf': dict[str, dict[int, np.ndarray]], # Object transformations [4, 4]
    'raw_smplx': dict[int, dict[str, torch.Tensor]],# SMPL-X data per frame
    'raw_mano': dict[int, dict[str, torch.Tensor]], # MANO data per frame
}
```

If you don't have camera or object data, you can create minimal annotations with just:
- `mocap_frame_id_list`
- `raw_smplx`
- `raw_mano`
- `frame_id_list` (can be same as `mocap_frame_id_list`)

## Step 6: Verify Your Data

After conversion, verify your PKL file:

```python
import pickle
import torch

# Load the annotation
with open('your_output.pkl', 'rb') as f:
    anno = pickle.load(f)

# Check structure
print("Frame IDs:", anno['mocap_frame_id_list'][:5])
print("SMPL-X keys:", list(anno['raw_smplx'][anno['mocap_frame_id_list'][0]].keys()))
print("MANO keys:", list(anno['raw_mano'][anno['mocap_frame_id_list'][0]].keys()))

# Check shapes
frame_id = anno['mocap_frame_id_list'][0]
smplx = anno['raw_smplx'][frame_id]
mano = anno['raw_mano'][frame_id]

print(f"body_shape: {smplx['body_shape'].shape}")  # Should be [1, 300]
print(f"body_pose: {smplx['body_pose'].shape}")    # Should be [1, 21, 4]
print(f"world_rot: {smplx['world_rot'].shape}")    # Should be [1, 4]
print(f"rh__pose_coeffs: {mano['rh__pose_coeffs'].shape}")  # Should be [1, 16, 4]
```

## Step 7: Use with OakInk2 Toolkit

Once you have the PKL file, you can use it with the OakInk2 toolkit:

```python
from oakink2_toolkit.dataset import OakInk2__Dataset

# Set up your dataset structure
# Place the PKL file in your anno_preview directory:
# data/
#   anno_preview/
#     scene_0x__y00z++00000000000000000000__YYYY-mm-dd-HH-MM-SS.pkl

oi2_data = OakInk2__Dataset(
    dataset_prefix='data',
    return_instantiated=True,
    anno_offset='anno_preview',
)

# Load your sequence
seq_key = "scene_0x__y00z/00000000000000000000__YYYY-mm-dd-HH-MM-SS"
complex_task_data = oi2_data.load_complex_task(seq_key)
```

## Troubleshooting

### "Missing SMPL-X params for frame X"
- Ensure all frames in `mocap_frame_id_list` have corresponding entries in `raw_smplx`
- Check that your frame IDs match

### "Tensor shape mismatch"
- Ensure all tensors have batch dimension `[1, ...]`
- Check rotation format: must be quaternions `[w, x, y, z]`, not `[x, y, z, w]`

### "KeyError: 'body_shape'"
- Ensure your input data has the required keys
- Modify the conversion script to match your data format

### Quaternion format issues
- OakInk2 expects `[w, x, y, z]` format
- Many tools output `[x, y, z, w]` - the conversion script handles this, but verify

## Example: Complete Workflow

### Using PyTorch-based Fitting (Option D)

```bash
# 1. Fit your mocap data to SMPL-X/MANO using PyTorch
python script/fit_mocap_pytorch.py \
    --input your_mocap_data.pkl \
    --output fitted_params/ \
    --smplx_model asset/smplx_v1_1/models \
    --mano_model asset/mano_v1_2 \
    --iterations 100 \
    --verbose

# 2. Convert fitted parameters to OakInk2 format
python script/convert_mocap_to_oakink2.py \
    --input_dir fitted_params/ \
    --output_pkl data/anno_preview/my_sequence.pkl \
    --seq_name "my_sequence__00000000000000000000__2024-01-01-00-00-00" \
    --start_frame 0 \
    --end_frame 500

# 3. Verify
python -c "import pickle; f=open('data/anno_preview/my_sequence.pkl','rb'); d=pickle.load(f); print(len(d['mocap_frame_id_list']))"

# 4. Use with toolkit
python your_script.py  # Using the dataset loader
```

### Using External Fitting Tools

```bash
# 1. Fit your mocap data using your chosen tool (FrankMocap, ExPose, etc.)
python fit_mocap.py --input your_mocap_data/ --output fitted_params/

# 2. Convert to OakInk2 format
python script/convert_mocap_to_oakink2.py \
    --input_dir fitted_params/ \
    --output_pkl data/anno_preview/my_sequence.pkl \
    --seq_name "my_sequence__00000000000000000000__2024-01-01-00-00-00" \
    --start_frame 0 \
    --end_frame 500

# 3. Verify and use with toolkit
python -c "import pickle; f=open('data/anno_preview/my_sequence.pkl','rb'); d=pickle.load(f); print(len(d['mocap_frame_id_list']))"
```

## Additional Resources

- SMPL-X: https://smpl-x.is.tue.mpg.de/
- MANO: https://mano.is.tue.mpg.de/
- FrankMocap: https://github.com/facebookresearch/frankmocap
- ExPose: https://github.com/vchoutas/expose
