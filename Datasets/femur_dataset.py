import glob
from os.path import join
import monai
from monai.data import CacheDataset, ITKReader, Dataset
from ABC.femur_dataset import FemurBaseDataset
from Datasets.custom_transforms import Repeatd, GetOneSlice, PermuteSlice


class FemurHR2DPatchDataset(FemurBaseDataset):
    """
    Dataset for Femur HR 2D patches.
    """

    def __init__(self, data_dir, config, device):
        super().__init__(data_dir, config, device)
        self.data_dict, self.val_dict = self._create_data_dict(data_dir)
        self.length = len(self.data_dict)

    def get_path_dict(self, data:list[str]) -> list[dict[str, str]]:
        """
        Get the paths of HR and segmentation images from the dataset.
        :param data:
        :return:
        """
        hr_paths = []
        seg_paths = []
        for path in data:
            hr_paths += glob.glob(join(path, 'xtreme_ct', '*', '*.nii.gz'))
            seg_paths += glob.glob(join(path, 'bone_mask', '*', '*.nii.gz'))
        hr_paths.sort()
        seg_paths.sort()

        paths = [{"hr": hr,"seg":seg} for hr,seg in zip(hr_paths,seg_paths)]
        return paths

    def _define_train_transforms(self) -> monai.transforms.Compose:
        """
        Define the training transforms for the dataset.
        :return: monai.transforms.Compose
        """
        return monai.transforms.Compose([
            monai.transforms.LoadImaged(keys=['hr', 'seg'], reader="NibabelReader", ensure_channel_first=True),
            monai.transforms.SqueezeDimd(keys=['hr', 'seg'], dim=-1),
            #monai.transforms.ToTensor(device=self.device),
            #monai.transforms.CenterSpatialCropD(keys=['hr', 'seg'], roi_size=(256, 256)),
            monai.transforms.RandCropByPosNegLabeld(keys=['hr', 'seg'], label_key='seg', spatial_size=(512, 512),pos=1,neg=0),
            monai.transforms.RandFlipd(keys=['hr', 'seg'], spatial_axis=0, prob=0.5),
            monai.transforms.RandRotate90d(keys=['hr', 'seg'], spatial_axes=(0, 1), prob=0.5, max_k=3),
        ])

    def _define_val_transforms(self) -> monai.transforms.Compose:
        """
        Define the validation transforms for the dataset.
        :return: monai.transforms.Compose
        """
        return monai.transforms.Compose([
            monai.transforms.LoadImaged(keys=['hr', 'seg'], reader="NibabelReader", ensure_channel_first=True),
            monai.transforms.SqueezeDimd(keys=['hr', 'seg'], dim=-1),
            #monai.transforms.ToTensor(device=self.device),
            #monai.transforms.CenterSpatialCropD(keys=['hr', 'seg'], roi_size=(256, 256)),
            monai.transforms.RandCropByPosNegLabeld(keys=['hr', 'seg'], label_key='seg', spatial_size=(512, 512),pos=1,neg=0),
            ])

    def get_train_dataset(self) -> Dataset:
        """
        Get the training dataset for Femur HR 2D patches.
        :return: monai.data.Dataset
        """
        return CacheDataset(#self.data_dict[:int(0.7*self.length)+1],
                self.data_dict,
                self._define_train_transforms(),
                            cache_rate=self.config.cache_rate,
                            num_workers=self.config.num_workers)

    def get_val_dataset(self) -> Dataset:
        """
        Get the validation dataset for Femur HR 2D patches.
        :return: monai.data.Dataset
        """
        return CacheDataset(self.val_dict,
                            self._define_val_transforms(),
                            cache_rate=self.config.cache_rate,
                            num_workers=self.config.num_workers)


