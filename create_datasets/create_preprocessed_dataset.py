import argparse
import gc
import glob
import os
from os.path import join, basename
import numpy as np
import SimpleITK as sitk
from tqdm import tqdm

from config import Config
from utils import NormalizeCT, load_nifti


def main():
    parser = argparse.ArgumentParser(description="Create preprocessed dataset")
    parser.add_argument('--config', type=str, required=True, help="Path to the config file")
    args = parser.parse_args()

    config_path = args.config
    config = Config.from_yaml(config_path)

    # Add your dataset creation logic here using the config
    print(f"Using config from {config_path}")

    k_ct_path = config.k_ct_path
    x_ct_path = config.x_ct_path
    bone_mask_path = config.bone_mask_path

    output_dir = config.output_dir

    # Get all k_cts, x_cts,  bone_masks
    k_ct_paths = glob.glob(join(k_ct_path, '*', '*.nii.gz'))
    x_ct_paths = glob.glob(join(x_ct_path, '*', '*.nii.gz'))
    bone_mask_paths = glob.glob(join(bone_mask_path, '*', '*.nii.gz'))

    # Sort the paths to ensure matching order
    k_ct_paths.sort()
    x_ct_paths.sort()
    bone_mask_paths.sort()

    normalizer = NormalizeCT()

    for k_ct, x_ct, bone_mask in tqdm(zip(k_ct_paths, x_ct_paths, bone_mask_paths), desc="Preprocessing dataset"):
        print(f"Processing {basename(k_ct)}, {basename(x_ct)}, {basename(bone_mask)}")

        # Load the images
        sitk_k_ct, k_ct_array, k_ct_meta = load_nifti(k_ct)
        sitk_x_ct, x_ct_array, x_ct_meta = load_nifti(x_ct)
        sitk_bone_mask, bone_mask_array, bone_mask_meta = load_nifti(bone_mask)

        # Normalize the CT images
        norm_k_ct, norm_x_ct = normalizer(k_ct_array, x_ct_array)

        masked_k_ct = apply_maks(bone_mask_array, norm_k_ct, sitk_k_ct)
        masked_x_ct = apply_maks(bone_mask_array, norm_x_ct, sitk_x_ct)

        # Create save dir if not exist
        save_k_ct_path = join(output_dir, 'clinical_ct_preprocessed', basename(k_ct)[:-7], basename(k_ct))
        save_x_ct_path = join(output_dir, 'xtreme_ct_preprocessed', basename(k_ct)[:-7], basename(k_ct))

        os.makedirs(os.path.dirname(save_k_ct_path), exist_ok=True)
        os.makedirs(os.path.dirname(save_x_ct_path), exist_ok=True)

        sitk.WriteImage(masked_k_ct, save_k_ct_path)
        sitk.WriteImage(masked_x_ct, save_x_ct_path)

        del masked_k_ct, masked_x_ct, sitk_x_ct, sitk_k_ct, sitk_bone_mask
        gc.collect()

        print(f"Saved preprocessed images to {save_k_ct_path} and {save_x_ct_path}")


def apply_maks(bone_mask_array: np.ndarray, norm_x_ct: np.ndarray, volume: sitk.Image) -> sitk.Image:
    """
    Apply the bone mask to the CT images.
    :param bone_mask_array: segmentation mask array
    :param norm_x_ct: normalized CT image array
    :param volume: original CT image (SimpleITK)
    :return: masked_volume: masked CT image (SimpleITK)
    """
    # Mask the CT images with the bone mask
    masked_volume_np = np.where(bone_mask_array == 1, norm_x_ct, 0)
    # Convert the masked volume back to a SimpleITK image
    masked_volume = sitk.GetImageFromArray(masked_volume_np)
    masked_volume.CopyInformation(volume)

    return masked_volume


if __name__ == "__main__":
    main()
