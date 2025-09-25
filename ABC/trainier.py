import pandas as pd

print(r"""
   _ \                |       ___|                                  _ \                      |         |   _)               
  |   |   _ \   _` |  |     \___ \   |   |  __ \    _ \   __|      |   |   _ \   __|   _ \   |  |   |  __|  |   _ \   __ \  
  __ <    __/  (   |  |           |  |   |  |   |   __/  | _____|  __ <    __/ \__ \  (   |  |  |   |  |    |  (   |  |   | 
 _| \_\ \___| \__,_| _|     _____/  \__,_|  .__/  \___| _|        _| \_\ \___| ____/ \___/  _| \__,_| \__| _| \___/  _|  _| 
                                           _|                                                                               
""")


import os
from abc import ABC, abstractmethod
from datetime import datetime
from os.path import join
import torch
import wandb
from matplotlib import pyplot as plt
from monai.data import DataLoader

from Datasets.srgan_dataset import SRGAN2dPatchesDataset, SRGAN2_5dDataSet
from config import Config
from utils import get_device, get_random_sampler

class Trainer(ABC):

    """Base class for training models with various configurations and datasets."""

    def __init__(self, config_path:str) -> None:
        """
        Initializes the Trainer with a configuration file.
        :param config_path: Path to the configuration YAML file.
        :return: None
        """

        self.config = Config.from_yaml(config_path)
        self.device = get_device(self.config.device_nr)
        self.exp_output_path = join(self.config.root_dir, self.config.exp_name)
        self.img_path = join(self.exp_output_path, "images")
        self.model_path = join(self.exp_output_path, "models")
        self.get_splits()
        self._setup_directories()
        self._save_config()

        if self.config.use_wandb:
            self._init_wandb()

    def get_splits(self):
        df = pd.read_csv(join(self.config.root_dir, 'dataset_splits', 'dataset_splits.csv'))

        self.config.add_config('train_ids', df[df['split'] == 'train']['Folder'].tolist())
        self.config.add_config('val_ids', df[df['split'] == 'validation']['Folder'].tolist())
        self.config.add_config('test_ids', df[df['split'] == 'test']['Folder'].tolist())




    def load_checkpoint(self, model : torch.nn.Module, checkpoint_path:str):
        """
        Loads a model checkpoint if available.
        :param model: The model to load the checkpoint into.
        :param checkpoint_path: Path to the checkpoint file.
        :return: None
        """
        if checkpoint_path:
            model.load_state_dict(torch.load(checkpoint_path))
            print(f"Checkpoint loaded from {checkpoint_path}")
        else:
            print("No checkpoint found")

    def _setup_directories(self) -> None:
        """
        Sets up the necessary directories for output, images, and models.
        :return: None
        """
        os.makedirs(self.exp_output_path, exist_ok=True)
        os.makedirs(self.img_path, exist_ok=True)
        os.makedirs(self.model_path, exist_ok=True)

    def _save_config(self) -> None:
        """
        Saves the configuration to a YAML file in the experiment output path.
        :return: None
        """
        self.config.to_yaml(join(self.exp_output_path, "config.yaml"))


    def _init_dataloaders(self, *args, **kwargs) -> None:
        """
        Initializes the dataloaders based on the specified dataset in the configuration.
        :param args:
        :param kwargs:
        :return: None
        """
        if self.config.dataset.name == 'SRGAN2dPatchesDataset':
            dataset = SRGAN2dPatchesDataset(self.config.data_dir, self.config, self.device)
        elif self.config.dataset.name == 'SRGAN2_5dDataSet':
            dataset = SRGAN2_5dDataSet(self.config.data_dir, self.config, self.device)
        else:
            raise NotImplementedError(f"Dataset {self.config.dataset.name} is not implemented.")

        train_dataset = dataset.get_train_dataset()
        val_dataset = dataset.get_val_dataset()

        sampler = get_random_sampler(train_dataset, self.config.num_samples)

        if self.config.micro_batch_size is not None:
            batch_size = self.config.micro_batch_size
        else:
            batch_size = self.config.batch_size

        self.train_dataloader = DataLoader(train_dataset,
                                           batch_size=batch_size,
                                           shuffle=False,
                                           num_workers=self.config.num_workers,
                                           pin_memory= True,
                                           sampler=sampler,
                                           drop_last=True,
                                           #persistent_workers=True,
                                           #timeout=10000
                                           )


        if self.config.num_validation_samples is None:
            self.val_dataloader = DataLoader(val_dataset,
                                             batch_size=1,
                                             shuffle=False,
                                             num_workers=8,)
                                             #timeout=100000,
                                             #persistent_workers=True,
                                             #num_workers=self.config.num_workers, )

        else:

            sampler = get_random_sampler(val_dataset, self.config.num_validation_samples)

            self.val_dataloader = DataLoader(val_dataset,
                                             batch_size=1,
                                             shuffle=False,
                                             num_workers=6,#self.config.num_workers,
                                             sampler=sampler,)
                                             #timeout=1000)

    def _init_wandb(self)-> None:
        """
        Initializes Weights & Biases for experiment tracking.
        :return: None
        """
        wandb.init(project=self.config.exp_name, name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    @abstractmethod
    def _init_optimizers(self,*args, **kwargs) -> None:
        """
        Initializes the optimizers for training.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    @abstractmethod
    def _init_scalers(self, *args, **kwargs) -> None:
        """
        Initializes the scalers for mixed precision training.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    @abstractmethod
    def train(self, *args, **kwargs) -> None:
        """
        Main training loop that orchestrates the training and validation process.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    @abstractmethod
    def _train_epoch(self, *args, **kwargs) -> None:
        """
        Runs a single training epoch.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    @abstractmethod
    def _validate_epoch(self, *args, **kwargs) -> None:
        """
        Runs a single validation epoch.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    @abstractmethod
    def _init_models(self, *args, **kwargs)-> None:
        """
        Initializes the models for training.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    def _save_images(self, epoch, images, reconstructions) -> None:
        """
        Saves images and their reconstructions to the specified image path.
        :param epoch: Current epoch number for naming the saved images.
        :param images: original images to be saved.
        :param reconstructions: reconstructed images to be saved.
        :return:
        """
        fig, ax = plt.subplots(len(images), 2, figsize=(10, 20))

        for i, (image, reconstruction) in enumerate(zip(images, reconstructions)):

            if len(image.shape) == 5:
                image = image[0, 0]
                reconstruction = reconstruction[0, 0]
            elif len(image.shape) == 4:
                image = image[0]
                reconstruction = reconstruction[0]

            ax[i, 0].imshow(image[image.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 0].axis("off")
            ax[i, 1].imshow(reconstruction[reconstruction.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 1].axis("off")

        fig.tight_layout()
        fig.savefig(join(self.img_path, f"reconstruction_{epoch}.png"))



    @abstractmethod
    def init_losses(self, *args, **kwargs)-> None:
        """
        Initializes the loss functions for training.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

