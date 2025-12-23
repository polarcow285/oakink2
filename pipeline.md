1. Generate synthetic data from `script/example_pytorch_fitting.py`.
```
python script/example_pytorch_fitting.py
```

2. Visualize data by running `script/visualize_mocap.py`
```
python script/visualize_mocap.py --input sample_mocap_data.pkl
```
3. Fit to SMPLX and MANO parameters by runnning `script/fit_mocap_pytorch.py`.
- Output will be in the `fitted_params` folder.
```  
 python script/fit_mocap_pytorch.py     --input sample_mocap_data.pkl     --output fitted_params/     --smplx_model asset/smplx_v1_1/models     --mano_model asset/mano_v1_2
```
4. Convert to oakink2 pickle format by running `script/convert_mocap_to_oakink2.py` [This hasn't been looked into that much]