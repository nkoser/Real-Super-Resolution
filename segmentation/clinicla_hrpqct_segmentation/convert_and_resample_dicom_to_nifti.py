import glob
import os

from os.path import join
from tqdm import tqdm

from config import Config
from utils import convert_dicom_to_nifti

def main():
    # Load configuration
    config = Config.from_yaml('../segmentation_config/config_convert_and_resample_clinical_cts.yaml')

    # Get the list of clinical CT directories
    k_cts = glob.glob(join(config.root_dir, '*','preprocessed_k_ct','*'))
    output_path = config.output_dir

    # Make sure the output directory exists
    os.makedirs(output_path, exist_ok=True)
    c = 1

    # Iterate through each clinical CT directory and convert DICOM to NIfTI
    for k_ct in tqdm(k_cts, desc="Converting DICOM to NIfTI for Clinical CTs"):
        convert_dicom_to_nifti(k_ct,
                               join(output_path, os.path.dirname(k_ct).split(os.sep)[-2][:4]+f'_{c:03d}'+ '_0000.nii.gz', ),
                               new_spacing=config.spacing,
                               )
        c+=1

if __name__ == "__main__":
    main()