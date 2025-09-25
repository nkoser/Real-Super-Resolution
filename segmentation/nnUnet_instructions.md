# Plan and Preprocess Data for nnU-Net
## Template
```nnUNetv2_plan_and_preprocess -d DATASET_ID --verify_dataset_integrity```


# Add before starting training
export TORCHDYNAMO_DISABLE=1
export nnUNet_n_proc_DA=XX

# nnUNETv2: Train
## Template
```nnUNetv2_train DATASET_NAME_OR_ID 3d_fullres 0```


# nnUNETv2: Predict
## Template
```nnUNetv2_predict -i INPUT_FOLDER -o OUTPUT_FOLDER -d DATASET_NAME_OR_ID -c CONFIGURATION --save_probabilities```