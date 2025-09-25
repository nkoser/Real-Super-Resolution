import open3d as o3d
import os

from config import Config
from evaluation.template_matching import TemplateMatching
from evaluation.center_points import CenterPoints
from evaluation.roi_extraction import RoiExtraction
from evaluation.bone_metrics import BoneMetrics
from evaluation.dataset_splits import DatasetSplits

print("""
   _ \                |       ___|                                  _ \                      |         |   _)               
  |   |   _ \   _` |  |     \___ \   |   |  __ \    _ \   __|      |   |   _ \   __|   _ \   |  |   |  __|  |   _ \   __ \  
  __ <    __/  (   |  |           |  |   |  |   |   __/  | _____|  __ <    __/ \__ \  (   |  |  |   |  |    |  (   |  |   | 
 _| \_\ \___| \__,_| _|     _____/  \__,_|  .__/  \___| _|        _| \_\ \___| ____/ \___/  _| \__,_| \__| _| \___/  _|  _| 
                                           _|                                                                               
""")


class Evaluation:
    def __init__(self, config_path:str) -> None:
        self.config = Config.from_yaml(config_path)
        self.root_dir = self.config.root_dir
        self.eval_dir = self.config.eval_dir


        # Create folder structure
        self.subfolders_list = sorted(os.listdir(os.path.join(self.root_dir, "bone_mask")))
        for subfolder in self.subfolders_list:
            os.makedirs(os.path.join(self.eval_dir, "baseline_hr", subfolder), exist_ok=True)
            os.makedirs(os.path.join(self.eval_dir, "baseline_lr", subfolder), exist_ok=True)
            os.makedirs(os.path.join(self.eval_dir, "pointclouds", subfolder), exist_ok=True)

    def dataset_splits(self):
        # Template Matching
        TemplateMatching(self.config).process(self.subfolders_list)
        # Center Points
        CenterPoints(self.config).process(self.subfolders_list)
        # ROI Extraction
        RoiExtraction(self.config).process(self.subfolders_list, "baseline_hr")
        # Bone Metrics
        BoneMetrics(self.config).process(self.subfolders_list, "baseline_hr")
        # Dataset Splits
        DatasetSplits(self.config).process(0.2, 0.2)

    def evaluate_experiment(self, experiment_name: str):
        # ROI Extraction
        RoiExtraction(self.config).process(self.subfolders_list, experiment_name)
        # Bone Metrics
        BoneMetrics(self.config).process(self.subfolders_list, experiment_name)
         



if __name__ == "__main__":
    evaluation = Evaluation("config/eval/evaluation.yaml")
    # Compute HR Bone Metrics and create dataset splits
    evaluation.dataset_splits()
    
    # LR Evaluation
    evaluation.evaluate_experiment("baseline_lr")

    # SR Evaluation for the Experiments
    # evaluation.evaluate_experiment("experiment_1")

    