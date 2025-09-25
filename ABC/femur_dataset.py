import glob
import os
from abc import ABC, abstractmethod
from os.path import join
#from typing import Any

import monai


class FemurBaseDataset(ABC):

    """
    Abstract base class for femur datasets. This class defines the structure for creating
    """

    def __init__(self, data_dir, config, device):
        self.data_dir = data_dir
        self.device = device
        self.config = config

    def get_path_dict(self,data):
        pass

    from typing import Any, Dict, List, Tuple

    def _create_data_dict(self, data) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Create a dictionary of paths for training and validation datasets.
        :param data: The base directory containing the dataset.
        :return: Tuple containing two lists of dictionaries, one for training and one for validation.
        """

        base_dir = glob.glob(join(data, '*'))
        base_dir.sort()

        train_dir = [path for path in base_dir if os.path.basename(path)  in self.config.train_ids]
        val_dir = [path for path in base_dir if os.path.basename(path) in self.config.val_ids]
        test_dir = [path for path in base_dir if os.path.basename(path) in self.config.test_ids]

        # random.shuffle(paths)
        return self.get_path_dict(train_dir), self.get_path_dict(val_dir)

    @abstractmethod
    def _define_train_transforms(self) -> monai.transforms.Compose:
        """
        Define the transformations for the training dataset.
        :return:
        """
        pass

    @abstractmethod
    def _define_val_transforms(self) -> monai.transforms.Compose:
        """
        Define the transformations for the validation dataset.
        :return:
        """
        pass

    @abstractmethod
    def get_train_dataset(self):
        """
        Create and return the training dataset.
        :return:
        """
        pass

    @abstractmethod
    def get_val_dataset(self):
        """
        Create and return the validation dataset.
        :return:
        """
        pass