import glob
import os
import numpy as np
import matplotlib.pyplot as plt

from tqdm import tqdm
from os.path import join

from config import Config
from utils import load_nifti, save_nifti, crop_around_femur


def main():
    # Crop CT images and femur segmentation masks around the femur.

    config = Config.from_yaml('../segmentation_config/config_crop_femur_dataset.yaml')

    # Change the data_dir to your dataset path
    data_dir =  config.data_dir

    # Get the paths to the CT images and femur segmentation masks
    ct_images = glob.glob(os.path.join(data_dir, "TotalSegmentator","*", "*.nii.gz"))
    femur_left_seg = glob.glob(os.path.join(data_dir, "TotalSegmentator","*", 'segmentations', "femur_left.nii.gz"))
    femur_right_seg = glob.glob(os.path.join(data_dir, "TotalSegmentator","*", 'segmentations', "femur_right.nii.gz"))

    ct_images.sort()
    femur_right_seg.sort()
    femur_left_seg.sort()

    output_directory = join(data_dir, "TotalSegmentator_cropped")
    os.makedirs(output_directory, exist_ok=True)
    count = 0

    # Iterate through the CT images and their corresponding femur segmentation masks
    for ct_path, femur_left_path, femur_right_path in tqdm(zip(ct_images, femur_left_seg, femur_right_seg),
                                                           total=len(ct_images),
                                                           desc="Processing CT images and femur segmentation masks of the TotalSegmentator dataset"):
        try :
            # Load the CT image and the femur segmentation masks
            def crop_and_save(ct_image_arr, femur_seg_arr, ct_meta_dict, output_directory, count):
                cropped_ct, cropped_femur = crop_around_femur(ct_image_arr, femur_seg_arr)
                save_nifti(cropped_ct, ct_meta_dict, output_directory, f'{count:04d}_0000.nii.gz')
                save_nifti(cropped_femur, ct_meta_dict, output_directory, f'{count:04d}_seg.nii.gz')

            ct_image, ct_image_arr, ct_meta_dict = load_nifti(ct_path)
            femur_left_seg, femur_left_seg_arr, femur_left_meta_dict = load_nifti(femur_left_path)
            femur_right_seg, femur_right_seg_arr, femur_right_meta_dict = load_nifti(femur_right_path)

            # Linkes Femur croppen und speichern
            crop_and_save(ct_image_arr, femur_left_seg_arr, ct_meta_dict, output_directory, count)
            count += 1

            # Rechtes Femur croppen und speichern
            crop_and_save(ct_image_arr, femur_right_seg_arr, ct_meta_dict, output_directory, count)
            count += 1



        except Exception as e:
            print(f"Error: {e}")
            continue

if __name__ == "__main__":
    main()

