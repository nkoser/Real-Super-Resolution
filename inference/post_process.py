import glob
import os
from os.path import join
import SimpleITK as sitk
import numpy as np
import torch
from tqdm import tqdm
from utils import load_nifti, get_device, PostProcessing


def main():
    # Post-process 2.5D SR images using segmentation masks

    # Change the root_dir and seg_name to your dataset paths
    root_dir = '/views/ext-acc/Platte_1/SR_EVAL'
    seg_name = '/home/sukin707/Dataset/views/data-acc/RW/sukin707/Dataset'
    exp_name ='SRImages_Real_ESRGAN_2_5D_Patches_clamp_02_512'

    device_nr = 0  # Change this to the appropriate device number if needed
    device = get_device(device_nr=0)

    # Define the directory where the SR images are stored
    data_dir = join(root_dir,exp_name)

    # Get paths to SR images and segmentation masks
    sr_paths = glob.glob(join(data_dir, '*.nii.gz'))
    seg_paths = glob.glob(join(seg_name, 'K_CT_Seg_full_res_postprocessed', '*.nii.gz'))

    # Sort the paths to ensure they are in the same order
    test_data = np.load('patient_information/split_data/test_list.npy')
    seg_paths = [path for path in seg_paths if os.path.basename(path).split('_')[-2] in test_data]
    sr_paths.sort()
    seg_paths.sort()

    # Ensure that the number of SR images and segmentation masks match
    for sr_path,seg_path in zip(sr_paths,seg_paths):

        # Load the SR image and segmentation mask
        post_processing = PostProcessing().to(device)
        outputs = []

        # Load the SR image and segmentation mask using the utility function
        _, sr, sr_meta_dict = load_nifti(sr_path)
        _, seg, seg_meta_dict = load_nifti(seg_path)

        # Ensure the SR image and segmentation mask have the same shape
        for i in tqdm(range(sr.shape[0]), desc="Processing slices"):
            slice = torch.tensor(sr[i]).unsqueeze(0).unsqueeze(0).to(device)
            seg_slice = torch.tensor(seg[i]).unsqueeze(0).unsqueeze(0).to(device)
            slice = post_processing(slice,seg_slice)
            outputs.append(slice.cpu().squeeze().squeeze().numpy())

        # Stack the outputs and save as a NIfTI file
        outputs = np.stack(outputs, axis=0)
        sitk_image = sitk.GetImageFromArray(outputs)
        sitk_image.SetSpacing(sr_meta_dict['spacing'])
        sitk_image.SetOrigin(sr_meta_dict['origin'])
        sitk_image.SetDirection(sr_meta_dict['direction'])
        sitk.WriteImage(sitk_image, join(root_dir,exp_name, f'{os.path.basename(sr_path)}_postprocessed.nii.gz'))

if __name__ == "__main__":
    main()