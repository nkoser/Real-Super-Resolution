import glob

import yaml
from batchgenerators.utilities.file_and_folder_operations import *
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json

import SimpleITK as sitk
from tqdm import tqdm

from config import Config

if __name__ == '__main__':

    # Load configuration from YAML file
    config = Config.from_yaml('../segmentation_config/nnUNetv2_dataset_totalsegmentator.yaml')

    # Define paths and parameters from the configuration
    nnUNet_raw = config.nnunet_raw
    target_dataset_id = config.target_dataset_id
    target_dataset_name = f"Dataset{target_dataset_id:03.0f}_{config.target_dataset_name}"
    images_dir = config.images_dir
    labels_dir = config.labels_dir
    max_workers = config.max_workers

    # create directories for the dataset
    maybe_mkdir_p(join(nnUNet_raw, target_dataset_name))
    imagesTr = join(nnUNet_raw, target_dataset_name, 'imagesTr')
    labelsTr = join(nnUNet_raw, target_dataset_name, 'labelsTr')
    maybe_mkdir_p(imagesTr)
    maybe_mkdir_p(labelsTr)

    # extracted training files
    imgs = glob.glob(join(images_dir,'*_0000.nii.gz'))
    lbls = glob.glob(join(labels_dir,'*_seg.nii.gz'))

    # filter out files that do not match the expected pattern
    imgs.sort()
    lbls.sort()

    # ensure that the number of images and labels match
    for i, (img, label) in enumerate(tqdm(zip(imgs, lbls), total=len(imgs))):

        # read the image and label using SimpleITK
        im = sitk.ReadImage(img)
        sitk.WriteImage(im, join(imagesTr, f"{i:04d}" + '_0000.nii.gz'))

        # read the label and write it to the labels directory
        seg = sitk.ReadImage(label)
        sitk.WriteImage(seg, join(labelsTr, f"{i:04d}"+ '.nii.gz'))

    # define the labels for the dataset
    labels = {
        "background": 0,
        "femur": 1,
    }

    # generate the dataset JSON file
    generate_dataset_json(
        join(nnUNet_raw, target_dataset_name),
        {0: 'CT'},
        labels,
        len(imgs),
        '.nii.gz',
        None,
        target_dataset_name,
        license='see ref'
    )
