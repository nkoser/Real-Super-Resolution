import numpy as np
import os
import pandas as pd
from config import Config
from create_datasets.nnUnetv2_net import nnUnetV2Predictor
from utils import get_device, load_nifti, save_nifti
import SimpleITK as sitk


class RoiExtraction:
    def __init__(self, config):
        self.config = config
        self.root_dir = self.config.root_dir
        self.eval_dir = self.config.eval_dir
        self.exp_dir = self.config.exp_dir
        self.roi_size = self.config.roi_extraction.roi_size

    def __compute_roi_boundaries(self, coordinates: np.array, roi_size: int) -> list:
        """
        Calculates the boundaries of a region of interest (ROI) around a given center coordinate.

        Parameters:
            coordinates (np.array): Center coordinates of the ROI.
            roi_size (int): Size of the ROI.

        Returns:
            boundaries (list): List of the boundaries of the ROI [x0, x1, y0, y1, z0, z1].
        """
        coordinates = np.round(coordinates, 0).astype(int)
        half_roi = roi_size / 2
        x0 = coordinates[0] - half_roi
        x1 = coordinates[0] + half_roi
        y0 = coordinates[1] - half_roi
        y1 = coordinates[1] + half_roi
        z0 = coordinates[2] - half_roi
        z1 = coordinates[2] + half_roi
        boundaries = [int(x0), int(x1), int(y0), int(y1), int(z0), int(z1)]
        return boundaries


    def __cut_roi(self, voxel_array: np.array, boundaries: list) -> np.array:
        """
        Cuts a region of interest (ROI) from a voxel array based on the given boundaries.

        Parameters:
            voxel_array (np.array): Voxel array as the source.
            boundaries (list): List of the boundaries of the ROI [x0, x1, y0, y1, z0, z1].

        Returns:
            voxel_array_roi (np.array): Voxel array of the ROI extracted from the source voxel_array.
        """
        x0, x1, y0, y1, z0, z1 = boundaries
        voxel_array_roi = voxel_array[x0:x1, y0:y1, z0:z1]
        return voxel_array_roi



    def process(self, folder_list: list, eval_folder: str) -> None:
        center_points = pd.read_csv(os.path.join(self.eval_dir, "pointclouds", "roi_coordinates.csv"))
        nnunet_predictor = nnUnetV2Predictor(config=Config.from_yaml("config/eval/nnunet_bone_structure_config.yaml"), device=get_device(0))

        for folder in folder_list:
            path_rois = os.path.join(self.eval_dir, eval_folder, folder, "rois_"+str(self.roi_size))
            if os.path.exists(path_rois) and os.listdir(path_rois):
                continue
            os.makedirs(path_rois, exist_ok=True)
            

            # Extract the center points from center_points for the folder and save as list using column names
            row = center_points[center_points["Folder"] == folder]
            roi_coordinates = [row["Femur Head"].values[0], row["Femur Neck"].values[0], row["Trochanter"].values[0]]
            roi_boundaries = [self.__compute_roi_boundaries(np.array(coordinate.strip("[]").split(), dtype=float), self.roi_size) for coordinate in roi_coordinates]
            
            # Bone structure mask  
            path_bone_structure_mask = os.path.join(self.eval_dir, eval_folder, folder, "bone_structure_mask.nii.gz")
            if os.path.exists(path_bone_structure_mask):
                _, seg, meta_dict = load_nifti(path_bone_structure_mask)
                
            else: 
                if eval_folder == "baseline_hr":
                    path_ct = os.path.join(self.root_dir, "xtreme_ct_preprocessed", folder, folder+".nii.gz")
                elif eval_folder == "baseline_lr":
                    path_ct = os.path.join(self.root_dir, "clinical_ct_preprocessed", folder, folder+".nii.gz")
                else:
                    path_ct = os.path.join(self.eval_dir, eval_folder, folder, folder+".nii.gz")
                
                img, prop = nnunet_predictor.load_nifti(path_ct)
                meta_dict = prop['sitk_stuff']
                print(f"Predicting bone structure mask for {folder} from {path_ct}")
                seg = nnunet_predictor.predict_from_array(img, prop)
                save_nifti(seg, meta_dict, os.path.dirname(path_bone_structure_mask), "bone_structure_mask.nii.gz")
            

            # ROI Extraction
            for i, roi_name in enumerate(["head", "neck", "trochanter"]): # Only ROIs for head, neck and trochanter are extracted, shaft is not relevant here
                roi = self.__cut_roi(seg, roi_boundaries[i])
                file_name_nii = f"{roi_name}.nii.gz"
                save_nifti(roi, meta_dict, path_rois, file_name_nii)
                print(f"Saved {roi_name} to: {os.path.join(path_rois, file_name_nii)}")
            


    

if __name__ == "__main__":
    pass