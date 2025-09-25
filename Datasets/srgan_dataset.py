import glob
from os.path import join

import monai
from monai.data import CacheDataset, ITKReader, Dataset

from ABC.femur_dataset import FemurBaseDataset
from Datasets.custom_transforms import Repeatd, GetOneSlice

class SRGAN2_5dDataSet(FemurBaseDataset):

    """
    This class handles the dataset for 2.5D SRGAN training.
    """

    def __init__(self, data_dir, config, device):
        super().__init__(data_dir, config, device)
        self.data_dir = data_dir
        self.device = device
        self.config = config
        self.data_dict, self.val_dict = self._create_data_dict(data_dir)

    def _define_val_transforms(self) -> monai.transforms.Compose:
        """
        Defines the validation transforms for the dataset.
        :return: monai.transforms.Compose
        """
        return monai.transforms.Compose([
            monai.transforms.LoadImaged(keys=['lr', 'hr','seg'],
                                        reader="NibabelReader",
                                        ensure_channel_first=True,
                                        image_only=True),
            Repeatd(keys=['hr'],repeat_dims= [1,1,1,5]),
            monai.transforms.RandCropByPosNegLabeld(keys=['hr', 'lr', 'seg'],
                                                    spatial_size=self.config.spatial_size,
                                                    label_key='seg',
                                                    pos=1,
                                                    neg=0),
            GetOneSlice(keys=['hr','lr','seg'],hr_key = 'hr'),
            #monai.transforms.ToTensord(keys=['hr', 'lr', 'seg'], device=self.device),
            ])

    def _define_train_transforms(self) -> monai.transforms.Compose:
        """
        Defines the training transforms for the dataset.
        :return: monai.transforms.Compose
        """
        return monai.transforms.Compose([
            monai.transforms.LoadImaged(keys=['lr', 'hr','seg'], reader="NibabelReader", ensure_channel_first=True),
            Repeatd(keys=['hr'],repeat_dims= [1,1,1,5]),
            monai.transforms.RandCropByPosNegLabeld(keys=['hr', 'lr', 'seg'],
                                                    spatial_size=self.config.spatial_size,
                                                    label_key='seg',
                                                    pos=1,
                                                    neg=0),
            GetOneSlice(keys=['hr','lr','seg'],hr_key = 'hr'),
            #monai.transforms.ToTensord(keys=['hr', 'lr', 'seg'], device=self.device),
            monai.transforms.RandFlipd(keys=['hr', 'lr', 'seg'], spatial_axis=0, prob=0.5),
            monai.transforms.RandRotate90d(keys=['hr', 'lr', 'seg'], spatial_axes=(0, 1), prob=0.5, max_k=3),
            ])

    def get_train_dataset(self) -> Dataset:
        """
        Creates the training dataset with defined transforms.
        :return: Dataset
        """
        return Dataset(self.data_dict,
                            self._define_train_transforms(),)
                            #cache_rate=self.config.cache_rate,
                            #num_workers=self.config.num_workers)

    def get_val_dataset(self) -> Dataset:
        """
        Creates the validation dataset with defined transforms.
        :return: Dataset
        """
        return Dataset(self.val_dict,
                            self._define_val_transforms(),)
                            #cache_rate=self.config.cache_rate,
                            #num_workers=self.config.num_workers)

    def get_path_dict(self, data:list[str]) -> list[dict[str, str]]:
        """
        Retrieves the paths for low-resolution, high-resolution, and segmentation images from the dataset.
        :param data: list[str]
        :return: list[dict[str, str]]
        """
        lr_paths = []
        hr_paths = []
        seg_paths = []
        for path in data:
            lr_paths += glob.glob(join(path, 'clinical_ct','*', '*.nii.gz'))
            hr_paths += glob.glob(join(path, 'xtreme_ct', '*','*.nii.gz'))
            seg_paths += glob.glob(join(path, 'bone_mask', '*','*.nii.gz'))
        hr_paths.sort()
        lr_paths.sort()
        seg_paths.sort()
        paths = [{"hr": hr, 'seg': seg, 'lr': lr}
                 for hr, seg, lr in zip(hr_paths, seg_paths, lr_paths)]
        return paths

class SRGAN2dPatchesDataset(FemurBaseDataset):
    """
    This class handles the dataset for 2D patches used in SRGAN training.
    """

    def __init__(self, data_dir, config, device):
        super().__init__(data_dir, config, device)
        self.data_dict, self.val_dict = self._create_data_dict(data_dir)
        self.length = len(self.data_dict)

    def get_path_dict(self, data:list[str]) -> list[dict[str, str]]:
        """
        Retrieves the paths for low-resolution, high-resolution, and segmentation images from the dataset.
        :param data: list[str]
        :return: list[dict[str, str]]
        """
        lr_paths = []
        hr_paths = []
        seg_paths = []
        for path in data:
            lr_paths += glob.glob(join(path, 'clinical_ct','*', '*.nii.gz'))
            hr_paths += glob.glob(join(path, 'xtreme-ct', '*', '*.nii.gz'))
            seg_paths += glob.glob(join(path, 'bone_mask', '*', '*.nii.gz'))
        hr_paths.sort()
        lr_paths.sort()
        seg_paths.sort()
        paths = [{"hr": hr, 'seg': seg, 'lr': lr}
                 for hr, seg, lr in zip(hr_paths, seg_paths, lr_paths)]
        return paths

    def _define_train_transforms(self) -> monai.transforms.Compose:
        """
        Defines the training transforms for the dataset.
        :return: monai.transforms.Compose
        """
        return monai.transforms.Compose([
            monai.transforms.LoadImaged(keys=['hr', 'lr', 'seg'], reader=ITKReader, ensure_channel_first=True),
            monai.transforms.SqueezeDimd(keys=['hr', 'lr', 'seg'], dim=-1),
            monai.transforms.RandCropByPosNegLabeld(keys=['hr', 'lr', 'seg'],
                                                    spatial_size=self.config.spatial_size,
                                                    label_key='seg',
                                                    pos=1,
                                                    neg=0),
            #monai.transforms.ToTensord(keys=['hr', 'lr', 'seg'], device=self.device),
            monai.transforms.RandFlipd(keys=['hr', 'lr', 'seg'], spatial_axis=0, prob=1),
            monai.transforms.RandRotate90d(keys=['hr', 'lr', 'seg'], spatial_axes=(0, 1), prob=1, max_k=3),
            # monai.transforms.Resized(keys=['lr'],spatial_size=[64,64])
        ])

    def _define_val_transforms(self) -> monai.transforms.Compose:
        """
        Defines the validation transforms for the dataset.
        :return: monai.transforms.Compose
        """
        return monai.transforms.Compose([
            monai.transforms.LoadImaged(keys=['hr', 'lr', 'seg'], reader=ITKReader, ensure_channel_first=True),
            monai.transforms.SqueezeDimd(keys=['hr', 'lr', 'seg'], dim=-1),
            monai.transforms.RandCropByPosNegLabeld(keys=['hr', 'lr', 'seg'],
                                                    spatial_size=self.config.spatial_size,
                                                    label_key='seg',
                                                    pos=1,
                                                    neg=0),
           # monai.transforms.ToTensord(keys=['hr', 'lr', 'seg'], device=self.device),
        ])

    def get_train_dataset(self)-> CacheDataset:
        """
        Creates the training dataset with defined transforms.
        :return: CacheDataset
        """
        return CacheDataset(self.data_dict,
                            self._define_train_transforms(),
                            cache_rate=self.config.cache_rate,
                            num_workers=self.config.num_workers)

    def get_val_dataset(self) -> CacheDataset:
        """
        Creates the validation dataset with defined transforms.
        :return: CacheDataset
        """
        return CacheDataset(self.val_dict,
                            self._define_val_transforms(),
                            cache_rate=self.config.cache_rate,
                            num_workers=self.config.num_workers)