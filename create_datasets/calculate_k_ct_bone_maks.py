import argparse
import glob
from os.path import join, basename
from config import Config
from create_datasets.nnUnetv2_net import nnUnetV2Predictor
from utils import get_device


def main():
    parser = argparse.ArgumentParser(description="Calculating K-CT maks")
    parser.add_argument('--k_ct_path', type=str, required=True, help='Path to the k_ct files')
    parser.add_argument('--config_path', type=str, required=True, help='Path to the config file')

    args = parser.parse_args()

    k_ct_path = args.k_ct_path
    config_path = args.config_path

    print(f"Using K-CT path: {k_ct_path}")
    print(f"Using config file: {config_path}")
    config = Config.from_yaml(config_path)


    print(f"Calculating K-CT maks for: {k_ct_path}")
    device = get_device(config.predictor.device_nr)
    # build list of k_ct files
    k_ct_files = glob.glob(join(k_ct_path, '*', '*.nii.gz'))

    output_dir = config.predictor.output_dir

    # sort the files
    k_ct_seg_paths = [join(output_dir, basename(path)[:-7], basename(path)[:-7] + '_bone_mask.nii.gz') for path in
                      k_ct_files]


    predictor = nnUnetV2Predictor(config=config, device=device)

    # Predict and save the segmentations
    predictor.predict_from_folder(k_ct_files, k_ct_seg_paths)


if __name__ == "__main__":
    main()
