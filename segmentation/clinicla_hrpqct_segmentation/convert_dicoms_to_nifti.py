import glob
import os

from os.path import join
from tqdm import tqdm

from config import Config
from utils import convert_dicom_to_nifti


def main():

    config = Config.from_yaml('../segmentation_config/config_convert_and_resample_clinical_cts.yaml')
    #k_cts = glob.glob(join('/views/data-acc/RW/sukin707/Dataset/UKE_masked', '*','preprocessed_k_ct','*'))
    x_cts = glob.glob(join('/views/data-acc/RW/sukin707/Dataset/UKE_NEU', '*', 'preprocessed_x_ct', '*'))

    #k_cts.sort()
    ids = ['H121', 'H123', 'H129', 'H141', 'H142', 'H143', 'H148', 'H153', 'H163', 'H168', 'H173', 'H243', 'H244',
           'H247', 'H248', 'H252', 'H255', 'H258', 'H260', 'H261']

    x_cts = [x for x in x_cts if x.split(os.sep)[-3][:-3] not in ids][:15]

    output_path_x_ct = '/views/data-acc/RW/sukin707/Dataset/UKE_niftis_train'

   # os.makedirs(output_path_k_ct, exist_ok=True)
    os.makedirs(output_path_x_ct, exist_ok=True)
    c = 1
    #for k_ct,x_ct in tqdm(zip(k_cts,x_cts), desc="Converting DICOM to NIfTI"):
    for x_ct in tqdm(x_cts, desc="Converting DICOM to NIfTI"):
       # convert_dicom_to_nifti(k_ct, join(output_path_k_ct, os.path.dirname(k_ct).split(os.sep)[-2][:4]+f'_{c:03d}'+ '_0000.nii.gz'))
        convert_dicom_to_nifti(x_ct, join(output_path_x_ct, os.path.dirname(x_ct).split(os.sep)[-2][:4]+f'_{c:03d}'+ '_0000.nii.gz'))
        c += 1


if __name__ == "__main__":
    main()