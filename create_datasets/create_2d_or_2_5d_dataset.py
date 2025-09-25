import argparse
import gc
import glob
import os
import numpy as np

from os.path import join, basename
from tqdm import tqdm
from config import Config
from utils import load_nifti, save_nifti


def create_2_5d_crops(lr: np.ndarray, hr: np.ndarray, seg: np.ndarray, neighbor_slices: int = 1) -> tuple:
    """
    Create 2.5D crops from 3D volumes.
    :param lr: lr volume (low resolution)
    :param hr: hr volume (high resolution)
    :param seg: seg volume of the proximal femur shape (segmentation)
    :param neighbor_slices: Number of neighboring slices to include in the crop.
    :return: tuple of lists containing crops of lr, hr, and seg volumes.
    """
    crops_lr = []
    crops_hr = []
    crops_seg = []
    depth = lr.shape[0]

    for i in range(neighbor_slices, depth - neighbor_slices):
        # Stack slices from lr volume

        # Proof if Slice is not empty
        if not np.all(seg[i - neighbor_slices:i + neighbor_slices + 1] == 0):
            crop_lr = lr[i - neighbor_slices:i + neighbor_slices + 1]
            crop_seg = seg[i - neighbor_slices:i + neighbor_slices + 1]

            # Take the middle slice from hr volume
            crop_hr = hr[i:i + 1]

            crops_seg.append(crop_seg)
            crops_lr.append(crop_lr)
            crops_hr.append(crop_hr)

    return crops_lr, crops_hr, crops_seg


def create_crops(lr: np.ndarray, hr: np.ndarray, seg: np.ndarray, axis: int = 0, threshold: float = 0.01) -> tuple:
    """
    Create 2D crops from 3D volumes along a specified axis.
    :param lr: low resolution volume (numpy array)
    :param hr: high resolution volume (numpy array)
    :param seg: segmentation volume (numpy array)
    :param axis: Axis along which to create crops (0, 1, or 2).
    :param threshold: Threshold to determine if a crop is valid based on the segmentation mask.
    :return: tuple of lists containing crops of lr, hr, and seg volumes.
    """
    crops_lr = []
    crops_hr = []
    crops_seg = []
    axis_size = lr.shape[axis]

    for i in range(axis_size):
        crop_seg = np.take(seg, [i], axis=axis)

        if crop_seg.mean() >= threshold:
            crop_lr = np.take(lr, [i], axis=axis)
            crop_hr = np.take(hr, [i], axis=axis)

            crops_lr.append(np.moveaxis(crop_lr, axis, 0))
            crops_hr.append(np.moveaxis(crop_hr, axis, 0))
            crops_seg.append(np.moveaxis(crop_seg, axis, 0))

    return crops_lr, crops_hr, crops_seg


def check_mode(mode: str):
    if mode not in ['2d', '2_5d']:
        raise ValueError("Mode must be either '2d' or '2_5d'")


def main():
    parser = argparse.ArgumentParser(description='Create 2D crops from 3D volumes along the axial axis.')
    parser.add_argument('--config', type=str, required=False, help='Path to the config file')

    args = parser.parse_args()
    config_path = args.config

    print(f"Using config from {config_path}")
    config = Config.from_yaml(config_path)

    mode = config.mode
    check_mode(mode)
    print(f"Mode: {mode}")

    # Get paths to low resolution, high resolution, and segmentation volumes
    lr_paths = glob.glob(join(config.k_ct_path, '*', '*.nii.gz'))
    hr_paths = glob.glob(join(config.x_ct_path, "*", '*.nii.gz'))
    seg_paths = glob.glob(join(config.bone_mask_path, '*', '*.nii.gz'))

    # Sort the paths to ensure they are in the same order
    for ls in [lr_paths, hr_paths, seg_paths]:
        ls.sort()

    # Create output directories for crops
    for lr_path, hr_path, seg_path in zip(lr_paths, hr_paths, seg_paths):

        print(f"Processing {basename(lr_path)}, {basename(hr_path)}, {basename(seg_path)}")
        print(f"Loading {basename(lr_path)}, {basename(hr_path)}, {basename(seg_path)}")

        _, seg, seg_meta_dict = load_nifti(seg_path)
        _, lr, lr_meta_dict = load_nifti(lr_path)
        _, hr, hr_meta_dict = load_nifti(hr_path)

        dataset_name = f'{mode}_dataset'

        lr_out_path = join(config.output_dir, dataset_name, 'clinical_ct', basename(lr_path)[:-7])
        hr_out_path = join(config.output_dir, dataset_name, 'xtreme_ct', basename(hr_path)[:-7])
        seg_out_path = join(config.output_dir, dataset_name, 'bone_mask', basename(seg_path)[:-7])

        os.makedirs(lr_out_path, exist_ok=True)
        os.makedirs(hr_out_path, exist_ok=True)
        os.makedirs(seg_out_path, exist_ok=True)

        count = 0

        if mode == '2_5d':
            crops_lr, crops_hr, crops_seg = create_2_5d_crops(lr, hr, seg, neighbor_slices=2)
        else:
            crops_lr, crops_hr, crops_seg = create_crops(lr, hr, seg, axis=0)

        # Process and save each crop
        for crop_lr, crop_hr, crop_seg in tqdm(zip(crops_lr, crops_hr, crops_seg), total=len(crops_lr),
                                               desc="Processing crops"):
            save_nifti(crop_lr, lr_meta_dict, lr_out_path, f"{basename(lr_path)[:-7]}_{count:04d}.nii.gz")
            save_nifti(crop_hr, hr_meta_dict, hr_out_path, f"{basename(hr_path)[:-7]}_{count:04d}.nii.gz")
            save_nifti(crop_seg, seg_meta_dict, seg_out_path, f"{basename(seg_path)[:-7]}_{count:04d}.nii.gz")
            count += 1

            gc.collect()


if __name__ == "__main__":
    main()
