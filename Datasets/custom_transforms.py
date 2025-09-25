import random

import torch
import nibabel as nib
import numpy as np
from monai.utils import fall_back_tuple
from monai.transforms import MapTransform, Randomizable
from monai.transforms.utils import ensure_tuple_rep, ensure_tuple
from monai.transforms import LoadImage
from monai.data.image_reader import NibabelReader
class Repeatd(MapTransform):
    """
    Extended `LoadImaged`-class that, when using NibabelReader,
    loads only the proxy array (`dataobj`) to enable lazy loading.
    """

    def __init__(
            self,
            keys,
            repeat_dims: [int],
            allow_missing_keys: bool = False,
            *args,
            **kwargs,
    ):
        """
        See documentation of the original `LoadImaged`-class.
        """
        super().__init__(keys, allow_missing_keys)
        self.repeat_dims = repeat_dims

    def __call__(self, data, reader=None):
        """
        Loads images from a file, but uses lazy loading for the NibabelReader.
        :param data:
        :param reader:
        :return:
        """
        d = dict(data)
        for key in self.keys:
            d[key] = d[key].repeat(tuple(self.repeat_dims))
        return d



class GetOneSlice(MapTransform):
    """
    Extended `LoadImaged`-class that, when using NibabelReader,
    """

    def __init__(
            self,
            keys,
            hr_key,
            allow_missing_keys: bool = False,
            *args,
            **kwargs,
    ):
        """
        Look at the documentation of the original `LoadImaged`-class.
        :param keys:
        :param hr_key:
        :param allow_missing_keys:
        :param args:
        :param kwargs:
        """
        super().__init__(keys, allow_missing_keys)
        self.hr_key = hr_key

    def __call__(self, data, reader=None):
        """
        Loads images from a file, but uses lazy loading for the NibabelReader.
        :param data:
        :param reader:
        :return:
        """
        d = dict(data)
        for key in self.keys:
            d[key] = d[key].permute(0,3,1,2)[0]
        if self.hr_key in d:
            d[self.hr_key] = d[self.hr_key][:1]
        return d

class PermuteSlice(MapTransform):
    """
    Extended MapTransform that permutes the dimensions of the loaded images.
    """

    def __init__(
            self,
            keys,
            allow_missing_keys: bool = False,
            *args,
            **kwargs,
    ):
        super().__init__(keys, allow_missing_keys)

    def __call__(self, data, reader=None):
        """
        Permutes the dimensions of the loaded images.
        :param data:
        :param reader:
        :return:
        """
        d = dict(data)
        for key in self.keys:
            d[key] = d[key].permute(0,3,1,2)[0]
        return d

class LoadImagedLazy(MapTransform):
    """
    Extended `LoadImaged`-class that, when using NibabelReader,
    """

    def __init__(
            self,
            keys,
            reader: type[NibabelReader] | str | None = None,
            dtype: np.dtype = np.float32,
            meta_keys=None,
            meta_key_postfix: str = "meta_dict",
            overwriting: bool = False,
            image_only: bool = True,
            ensure_channel_first: bool = False,
            allow_missing_keys: bool = False,
            *args,
            **kwargs,
    ):
        super().__init__(keys, allow_missing_keys)
        self._loader = LoadImage(
            reader,
            image_only,
            dtype,
            ensure_channel_first,
            *args,
            **kwargs,
        )
        self.reader = reader
        if not isinstance(meta_key_postfix, str):
            raise TypeError(f"meta_key_postfix must be a str but is {type(meta_key_postfix).__name__}.")
        self.meta_keys = ensure_tuple_rep(None, len(self.keys)) if meta_keys is None else ensure_tuple(meta_keys)
        if len(self.keys) != len(self.meta_keys):
            raise ValueError(
                f"meta_keys should have the same length as keys, got {len(self.keys)} and {len(self.meta_keys)}."
            )
        self.meta_key_postfix = ensure_tuple_rep(meta_key_postfix, len(self.keys))
        self.overwriting = overwriting

    def __call__(self, data, reader=None):
        """
        Loads images from a file, but uses lazy loading for the NibabelReader.
        :param data:
        :param reader:
        :return:
        """
        d = dict(data)
        for key, meta_key, meta_key_postfix in self.key_iterator(d, self.meta_keys, self.meta_key_postfix):
            # Wähle den Leser aus, entweder manuell oder aus der bestehenden Konfiguration
            if reader is None:
                reader = self._loader.readers[-1]

            if isinstance(reader, NibabelReader) or reader == "NibabelReader":

                img = nib.load(d[key])  # NIfTI-Datei laden

                if key == 'seg':
                    d[key] = img.dataobj[:]
                    d[meta_key] = {"affine": img.affine, "original_shape": img.shape}
                    #foreground_voxels = np.argwhere(d[key] > 0)
                    d[key+'_foreground_voxels'] = torch.stack(torch.where(torch.tensor(d[key]) > 0), dim=1)
                else:
                    d[key] = img.dataobj  # Proxy-Array laden
                    meta_key = meta_key or f"{key}_{meta_key_postfix}"
                    d[meta_key] = {"affine": img.affine, "original_shape": img.shape}

            else:
                # Fallback: Standard-LoadImage-Verhalten
                data = self._loader(d[key], reader)
                if self._loader.image_only:
                    d[key] = data
                else:
                    if not isinstance(data, (tuple, list)):
                        raise ValueError(
                            f"loader muss ein Tuple oder eine Liste zurückgeben (da image_only=False verwendet wurde), erhalten: {type(data)}."
                        )
                    d[key] = data[0]
                    if not isinstance(data[1], dict):
                        raise ValueError(f"metadata muss ein dict sein, erhalten: {type(data[1])}.")
                    meta_key = meta_key or f"{key}_{meta_key_postfix}"
                    if meta_key in d and not self.overwriting:
                        raise KeyError(f"Metadata mit key {meta_key} existiert bereits und overwriting=False.")
                    d[meta_key] = data[1]
        return d


class RandCropBySegLabelProxy(MapTransform, Randomizable):
    """
    Randomly crop fixed-sized regions from the volumes specified in the `keys` based on a segmentation label volume.
    All volumes are lazily loaded from ProxyArrays only at the moment of cropping.

    Args:
        keys (list): Keys of the items to transform in the dictionary.
        seg_key (str): Key of the segmentation label in the dictionary.
        crop_size (tuple or int): Size of the crops (width, height, depth).
        num_crops (int): Number of random crops to generate.
        allow_padding (bool): Whether to allow padding if the crop region exceeds the volume boundaries.
    """

    def __init__(self, keys, seg_key, crop_size, num_crops=1, allow_padding=True):
        super().__init__(keys)
        self.seg_key = seg_key
        self.crop_size = fall_back_tuple(crop_size,default=(64,64,64))  # Ensure crop_size is a 3D tuple
        self.num_crops = num_crops
        self.allow_padding = allow_padding

    def _get_random_center(self, foreground_voxels):
        """
        Get a random center from the foreground (non-zero) pixels of the segmentation array.

        Args:
            seg_proxy (ProxyArray): The segmentation ProxyArray.

        Returns:
            tuple: Random (z, y, x) center coordinate.
        """
        #seg_array = seg_proxy[:]  # Load segmentation array fully
        #foreground_voxels = np.argwhere(seg_array > 0)  # Find all non-zero (foreground) voxel indices
        if len(foreground_voxels) == 0:
            raise ValueError("No foreground voxels found in the segmentation label.")
        random_index = torch.randint(0, len(foreground_voxels), (1,)).item()
        random_voxel = tuple([x.item() for x in foreground_voxels[random_index]])
        return random_voxel

    def _crop_volume(self, proxy_array, center, crop_size):
        """
        Crop a volume around the given center with the specified crop size.
        The volume is lazily loaded from the ProxyArray during cropping.

        Args:
            proxy_array (ProxyArray): The input volume (ProxyArray) to crop.
            center (tuple): The center coordinate (z, y, x) of the crop.
            crop_size (tuple): The size of the crop (z, y, x).

        Returns:
            ndarray: The cropped volume of shape `crop_size`.
        """
        # Determine crop region around the center
        half_size = np.array(crop_size) // 2
        start = np.array(center) - half_size
        end = start + np.array(crop_size)

        # Handle padding if necessary
        pad_before = np.maximum(0, -start)
        pad_after = np.maximum(0, end - np.array(proxy_array.shape))
        if np.any(pad_before > 0) or np.any(pad_after > 0):
            if not self.allow_padding:
                raise ValueError("Crop region exceeds volume boundaries, and padding is not allowed.")

        # Adjust start and end to crop within the ProxyArray volume
        start = np.maximum(0, start)
        end = np.minimum(proxy_array.shape, end)

        # Lazily load only the required slices
        slices = tuple(slice(start[i], end[i]) for i in range(3))
        cropped = proxy_array[slices]

        # Handle padding to match the crop size if necessary
        if cropped.shape != tuple(crop_size):
            padding_needed = np.maximum(0, np.array(crop_size) - np.array(cropped.shape))
            cropped = np.pad( cropped,[(0, padding_needed[i]) for i in range(3)], mode="constant")
        return cropped

    def __call__(self, data):
        """
        Args:
            data (dict): Input dictionary containing ProxyArrays and the segmentation label.

        Returns:
            dict: Dictionary with cropped volumes and segmentation labels.
        """
        d = dict(data)

        # Get random centers based on the segmentation label
        centers = []
        seg_array = d[self.seg_key]  # Load segmentation array fully
        foreground_voxels = d[self.seg_key +'_foreground_voxels']

        for _ in range(self.num_crops):
            center = self._get_random_center(foreground_voxels)  # Lazy access to segmentation ProxyArray
            centers.append(center)

        # Perform lazy cropping for each center
        crops = {key: [] for key in self.keys}  # Initialize lists for crops
        #crops[self.seg_key] = []  # Include segmentation crops

        for center in centers:
            for key in list(self.keys):# + [self.seg_key]:
                cropped = self._crop_volume(d[key], center, self.crop_size)  # Lazy crop
                crops[key].append(torch.tensor(cropped))#.unsqueeze(0))

        # Convert lists of crops to tensors with batch dimension
        for key in crops:
            d[key] = torch.stack(crops[key], dim=0)  # Shape: (num_crops, *crop_size)

        return d



class LoadSmallVolumeFromSlices(MapTransform, Randomizable):
    """
    Randomly crop fixed-sized regions from the volumes specified in the `keys` based on a segmentation label volume.
    All volumes are lazily loaded from ProxyArrays only at the moment of cropping.

    Args:
        keys (list): Keys of the items to transform in the dictionary.
        seg_key (str): Key of the segmentation label in the dictionary.
        crop_size (tuple or int): Size of the crops (width, height, depth).
        num_crops (int): Number of random crops to generate.
        allow_padding (bool): Whether to allow padding if the crop region exceeds the volume boundaries.
    """

    def __init__(self, keys, neighbor_slices):
        super().__init__(keys)
        self.neighbor_slices = neighbor_slices

    def _get_random_slice__nr(self, num_slices):
        return random.randint(0+self.neighbor_slices, num_slices-self.neighbor_slices)

    def __call__(self, data):
        """
        Args:
            data (dict): Input dictionary containing ProxyArrays and the segmentation label.

        Returns:
            dict: Dictionary with cropped volumes and segmentation labels.
        """
        d = dict(data)

        slices = d[self.keys[0]].shape[-1]
        random_slice_nr = self._get_random_slice__nr(slices)
        for data_key in self.keys:
            d[data_key] = d[data_key][:,:,random_slice_nr-self.neighbor_slices:random_slice_nr+self.neighbor_slices+1]

        for key in self.keys:
            # Add Channel-Dimension
            d[key] = torch.tensor(d[key]).permute(2,1,0).unsqueeze(0)
        return d

