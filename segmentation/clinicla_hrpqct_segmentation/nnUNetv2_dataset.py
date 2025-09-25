import glob
import yaml
import SimpleITK as sitk

from concurrent.futures import ThreadPoolExecutor
from batchgenerators.utilities.file_and_folder_operations import *
from nnunetv2.dataset_conversion.generate_dataset_json import generate_dataset_json
from tqdm import tqdm
from config import Config

if __name__ == '__main__':

    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)


    config = Config.from_yaml(join(config.root_dir, 'segmentation_config/config_convert_dicom_to_nifti.yaml'))

    nnUNet_raw = config.nnunet_raw
    target_dataset_id = config.target_dataset_id
    target_dataset_name = f"Dataset{target_dataset_id:03.0f}_{config.target_dataset_name}"
    images_dir = config.images_dir
    labels_dir = config.labels_dir
    max_workers = config.max_workers

    # Create directories for the dataset
    maybe_mkdir_p(join(nnUNet_raw, target_dataset_name))
    imagesTr = join(nnUNet_raw, target_dataset_name, 'imagesTr')
    labelsTr = join(nnUNet_raw, target_dataset_name, 'labelsTr')
    maybe_mkdir_p(imagesTr)
    maybe_mkdir_p(labelsTr)

    # Extracted training files
    imgs = glob.glob(join(images_dir, '*.nii.gz'))
    lbls = glob.glob(join(labels_dir, '*.nii.gz'))

    # Filter out files that do not match the expected pattern
    ids = [os.path.basename(x).split('_')[0] for x in imgs]
    imgs = [x for x in imgs if os.path.basename(x).split('_')[0] not in ids]
    ids = [os.path.basename(x).split('_')[0] for x in imgs]
    lbls = [x for x in lbls if os.path.basename(x).split('_')[0][:-3] in ids]

    imgs.sort()
    lbls.sort()

    imgs = imgs
    lbls = lbls


    def process_image(i:int, img:str, label:str) -> None:
        """
        Process a single image and its corresponding label.
        :param i: Index of the image in the dataset.
        :param img: Path to the image file.
        :param label: Path to the label file.
        :return: None
        """
        im = sitk.ReadImage(img)
        seg = sitk.ReadImage(label)
        sitk.WriteImage(im, join(imagesTr, f"{i:04d}" + '_0000.nii.gz'))
        sitk.WriteImage(seg, join(labelsTr, f"{i:04d}" + '.nii.gz'))


    # Use ThreadPoolExecutor to process images in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        executor.map(lambda args: process_image(args[0], *args[1]), tqdm(enumerate(zip(imgs, lbls))))


    # Ensure that the number of images and labels match
    labels = {
        "background": 0,
        "cortical": 1,
    }


    # Define the channel names and other parameters for the dataset
    channel_names = {0: "CT"}  # Modality pro Kanal

    # Number of training cases and file ending
    num_training_cases = len(imgs)
    file_ending = ".nii.gz"

    # Generate the dataset JSON file
    generate_dataset_json(
        output_dir=join(nnUNet_raw, target_dataset_name),
        channel_names=channel_names,
        labels=labels,
        num_training_cases=num_training_cases,
        file_ending=file_ending,
        dataset_name=target_dataset_name,
    )