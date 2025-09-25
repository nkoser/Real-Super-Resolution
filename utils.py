import gc
import os

import numpy as np
import monai
import torch.nn.functional as F
import yaml
import torch
import SimpleITK as sitk

from os.path import join

from matplotlib import pyplot as plt
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from monai.data import Dataset
from torch import nn

from model.RealESRGAN.imgproc import USMSharp


def load_yaml(config_file: str) -> dict:
    """
    Load a yaml file and return the dictionary
    :param config_file:
    :return: dictionary of the yaml file
    """
    with open(config_file, 'r') as file:
        return yaml.safe_load(file)


def load_nifti(path: str) -> tuple[sitk.Image, np.ndarray, dict]:
    """
    Load a NIfTI file and return the image, its array representation, and metadata.
    :param path: Path to the NIfTI file.
    :return: tuple containing the SimpleITK image, numpy array of the image, and a dictionary with metadata.
    """
    meta_dict = {}
    sitk_image = sitk.ReadImage(path)
    meta_dict['spacing'] = sitk_image.GetSpacing()
    meta_dict['origin'] = sitk_image.GetOrigin()
    meta_dict['direction'] = sitk_image.GetDirection()

    return sitk_image, sitk.GetArrayFromImage(sitk_image), meta_dict


def convert_dicom_to_nifti(dicom_dir: str, output_file: str, new_spacing: tuple | None = None) -> None:
    """
    Convert a DICOM directory to a NIfTI file and save it.
    :param dicom_dir: str: Directory containing DICOM files.
    :param output_file: str: Path where the output NIfTI file will be saved.
    :param new_spacing: tuple|None: Optional new spacing for the NIfTI file. If None, the original spacing is used.
    :return: None
    """

    reader = sitk.ImageSeriesReader()
    dicom_series = reader.GetGDCMSeriesFileNames(dicom_dir)
    reader.SetFileNames(dicom_series)
    image = reader.Execute()

    if new_spacing is not None:
        image = resample_volume(image, new_spacing)

    sitk.WriteImage(image, output_file)
    print(f"NIfTI-Datei gespeichert: {output_file}")


class NormalizeCT(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transforms_x_ct = monai.transforms.Compose([
            monai.transforms.ClipIntensityPercentiles(lower=0.3, upper=99.7),
            monai.transforms.ScaleIntensity(minv=0, maxv=1),
        ])

        # For k_ct, we only scale the intensity, because it has no outliers
        self.transforms_k_ct = monai.transforms.Compose([
            monai.transforms.ScaleIntensity(minv=0, maxv=1),
        ])

    def forward(self, k_ct,x_ct) -> tuple[torch.Tensor, torch.Tensor]:
        x_ct = self.transforms_x_ct(x_ct)
        k_ct = self.transforms_k_ct(k_ct)
        return k_ct, x_ct


def apply_mask_to_sitk_volume(dicom_dir: str,
                              segmentation_mask: sitk.Image,
                              outside_value: int = -1,
                              output_dir: str | None = None,
                              sample_nr: int = 0):
    """
    Apply a segmentation mask to a volume read from a DICOM directory and save the masked volume as a NIfTI file.
    :param dicom_dir: str - Directory containing DICOM files.
    :param segmentation_mask: sitk.Image - The segmentation mask to apply to the volume.
    :param outside_value: int - Value to assign to pixels outside the segmentation mask.
    :param output_dir: str|None - Directory to save the masked volume. If None, the masked volume will not be saved.
    :param sample_nr:  int - Sample number to append to the output filename.
    :return: None
    """

    # Read the volume from the DICOM directory
    volume = read_sitk_volume_from_dicom_dir(dicom_dir)

    # Extract the name from the directory structure
    path = dicom_dir.split(os.path.sep)
    name = path[-3]

    # Define the transforms for x_ct and k_ct
    transforms_x_ct = monai.transforms.Compose([
        monai.transforms.ClipIntensityPercentiles(lower=0.3, upper=99.7),
        monai.transforms.ScaleIntensity(minv=0, maxv=1),
    ])

    # For k_ct, we only scale the intensity, because it has no outliers
    transforms_k_ct = monai.transforms.Compose([
        monai.transforms.ScaleIntensity(minv=0, maxv=1),
    ])

    # Convert segmentation mask to numpy array
    segmentation_mask_np = sitk.GetArrayFromImage(segmentation_mask)

    # Apply the mask to the volume
    volume_np = sitk.GetArrayFromImage(volume)
    volume_np = transforms_x_ct(volume_np) if os.path.basename(output_dir) != 'k_cts' else transforms_k_ct(volume_np)

    masked_volume_np = np.where(segmentation_mask_np == 1, volume_np, outside_value)

    # Convert the masked volume back to a SimpleITK image
    masked_volume = sitk.GetImageFromArray(masked_volume_np)
    masked_volume.CopyInformation(volume)

    # Save the masked volume
    sitk.WriteImage(masked_volume, join(output_dir, name + f'_{sample_nr:03d}' + '_0000' + '.nii.gz'))

    del volume, masked_volume, volume_np, masked_volume_np
    gc.collect()


def read_sitk_volume_from_dicom_dir(dicom_dir: str) -> sitk.Image:
    """
    Reads a volume from a directory containing DICOM files.
    :param dicom_dir: str - Directory containing DICOM files.
    :return: sitk.Image - The volume read from the DICOM files.
    """

    reader = sitk.ImageSeriesReader()
    dicom_files = reader.GetGDCMSeriesFileNames(dicom_dir)
    reader.SetFileNames(dicom_files)
    volume = reader.Execute()
    return volume


def crop_around_femur(ct_image: np.ndarray, femur_seg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Crop the CT image and the femur segmentation mask around the femur.
    :param ct_image: image as a numpy array.
    :param femur_seg: segmentation mask as a numpy array.
    :return: tuple[np.ndarray, np.ndarray] cropped CT image and cropped femur segmentation mask.
    """
    # Find the bounding box of the femur segmentation mask
    bbox = get_bounding_box(femur_seg)

    # Crop the CT image and the femur segmentation mask
    cropped_ct_image = ct_image[bbox[0][0]:bbox[0][1], bbox[1][0]:bbox[1][1], bbox[2][0]:bbox[2][1]]
    cropped_femur_seg = femur_seg[bbox[0][0]:bbox[0][1], bbox[1][0]:bbox[1][1], bbox[2][0]:bbox[2][1]]

    return cropped_ct_image, cropped_femur_seg


def get_bounding_box(seg: np.ndarray) -> tuple:
    """
    Get the bounding box of the non-zero elements in a segmentation mask.
    :param seg: segmentation mask as a numpy array.
    :return: tuple of tuples containing the minimum and maximum indices along each axis.
    """
    # Get the indices of the non-zero elements
    non_zero_indices = np.nonzero(seg)

    if len(non_zero_indices) > 0:
        min_indices = np.min(non_zero_indices, axis=1)
        max_indices = np.max(non_zero_indices, axis=1)

        # add margin
        margin = 10
        min_indices = np.maximum(min_indices - margin, 0)
        max_indices = np.minimum(max_indices + margin, np.array(seg.shape))
    else:
        plt.imshow(seg[seg.shape[0] // 2], cmap='gray')
        plt.show()
        raise ValueError("no non-zero elements found in the segmentation mask")

    # Create the bounding box
    bbox = tuple(zip(min_indices, max_indices))

    return bbox


def resample_volume(image: sitk.Image, new_spacing: tuple,
                    new_size: tuple | None = None, interpolator=sitk.sitkLinear) -> sitk.Image:
    """
    Resample a SimpleITK image to a new spacing and size, preserving the original origin and direction.
    :param image: sitk.Image: The input image to be resampled.
    :param new_spacing: tuple: The desired spacing for the output image.
    :param new_size: tuple|None: The desired size for the output image. If None, it will be calculated based on the original size and spacing.
    :param interpolator: sitk.InterpolatorEnum: The interpolator to use for resampling. Default is sitk.sitkLinear.
    :return: sitk.Image: The resampled image with the specified spacing and size.
    """

    # Original spacing and size
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    # Preserve original origin and direction
    original_origin = image.GetOrigin()
    original_direction = image.GetDirection()

    if new_size is None:
        # Automatically calculate new size
        new_size = [
            int(original_size[i] * (original_spacing[i] / new_spacing[i]))
            for i in range(3)
        ]

    # Configure resample filter
    resample = sitk.ResampleImageFilter()
    resample.SetOutputSpacing(new_spacing)
    resample.SetSize(new_size)
    resample.SetOutputOrigin(original_origin)
    resample.SetOutputDirection(original_direction)
    resample.SetInterpolator(interpolator)

    # Preserve pixel type
    resample.SetOutputPixelType(image.GetPixelID())

    # Perform resampling
    resampled_image = resample.Execute(image)
    return resampled_image


def get_device(device_nr: int = 0) -> torch.device:
    """
    Get the device to be used for PyTorch operations.
    :param device_nr: int: The index of the GPU to use (default is 0 for the first GPU).
    :return: torch.device: The device object representing the selected GPU or CPU.
    """

    device = torch.device(f"cuda:{device_nr}")  # Erster GPU (Index 0)

    # Check if CUDA is available
    if torch.cuda.is_available():
        print(f"Using device: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA ist nicht verfügbar. CPU wird verwendet.")

    return device


def is_state_dict_similiar_to_gen_dict(state_dict: dict, gen_dict: dict) -> bool:
    """
    Check if the state_dict is similar to the gen_dict by comparing keys and shapes.
    :param state_dict: torch.state_dict: The state dictionary of the model.
    :param gen_dict:  dict: The generator dictionary containing expected keys and shapes.
    :return: bool: True if all keys match and shapes are compatible, False otherwise.
    """
    mismatched_keys = []
    mismatched_shape = []
    for name, param in state_dict.items():
        if name in gen_dict:
            if gen_dict[name].shape != param.shape:
                mismatched_keys.append(name)
                mismatched_shape.append((state_dict[name].shape, param.shape))
        else:
            mismatched_keys.append(name)

    print("Mismatched keys:", mismatched_keys)
    print("Mismatched shape:", mismatched_shape)

    return len(mismatched_keys) == 0


def fit_state_dict(loaded_weights, model_state_dict) -> dict:
    """
    Fit the loaded weights to the model's state dictionary by checking for compatible keys and shapes.
    :param loaded_weights: dict: The dictionary containing the loaded weights.
    :param model_state_dict:  dict: The model's state dictionary to which the weights should be fitted.
    :return: dict: A new state dictionary containing only the compatible weights.
    """
    new_state_dict = {}
    for key, value in loaded_weights.items():
        if key in model_state_dict and model_state_dict[key].size() == value.size():
            new_state_dict[key] = value  # Nur passende Gewichte übernehmen
        else:
            print(
                f"Skipping incompatible weight: {key} (model: {model_state_dict[key].size()}, loaded: {value.size()})")

    return new_state_dict


def get_random_sampler(dataset: Dataset, num_samples: int) -> torch.utils.data.RandomSampler:
    """
    Create a random sampler for the dataset, sampling a specified number of samples.
    :param dataset: Dataset: The dataset from which to sample.
    :param num_samples: int: The number of samples to draw from the dataset.
    :return: torch.utils.data.RandomSampler: A sampler that randomly selects indices from the dataset.
    """
    indices = torch.randperm(len(dataset))
    indices = indices[:num_samples].tolist()
    return torch.utils.data.RandomSampler(indices)


def save_nifti(image: np.array, meta_dict: dict, path: str, name: str) -> None:
    """
    Save a numpy array as a NIfTI file with specified metadata.
    :param image: np.array: The image data to be saved.
    :param meta_dict: dict: A dictionary containing metadata such as spacing, origin, and direction.
    :param path: str: The directory path where the NIfTI file will be saved.
    :param name: str: The name of the NIfTI file to be created.
    :return: None
    """
    sitk_image = sitk.GetImageFromArray(image)
    sitk_image.SetSpacing(meta_dict['spacing'])
    sitk_image.SetOrigin(meta_dict['origin'])
    sitk_image.SetDirection(meta_dict['direction'])
    sitk.WriteImage(sitk_image, join(path, name))
    del sitk_image
    return


class PostProcessing(nn.Module):
    """
    Post-processing module that applies USM sharpening to the input tensor and masks the output.
    """

    def __init__(self, radius=50, sigma=0, spatial_dims=2):
        super(PostProcessing, self).__init__()
        self.usm_sharpening = USMSharp(radius=radius, sigma=sigma, spatial_dims=spatial_dims)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Apply USM sharpening to the input tensor and mask the output.
        :param x: input tensor of shape (B, C, D, H, W) or (B, C, H, W)
        :param mask: mask tensor of shape (B, C, D, H, W) or (B, C, H, W)
        :return: torch.Tensor: Sharpened and masked output tensor of the same shape as input x.
        """
        # apply mask
        # x = x.permute(0, 1, 3, 2)
        # mask = mask.permute(0, 1, 3, 2)
        #
        x = self.usm_sharpening(x)
        x = x * mask
        return x


def median_filter3d(x: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    """
    Apply a 3D median filter to the input tensor.
    :param x: torch.Tensor: Input tensor of shape (B, C, D, H, W) where B is batch size, C is number of channels,
    :param kernel_size: int: Size of the kernel to be used for the median filter. Must be an odd integer.
    :return: torch.Tensor: Output tensor of the same shape as input x, with median filtering applied.
    """

    # Calculate padding size based on kernel size
    padding = kernel_size // 2
    # Apply padding to the input tensor
    x_padded = F.pad(x, (padding, padding, padding, padding, padding, padding), mode='reflect')

    # Original shape of the input tensor
    B, C, D, H, W = x.shape

    # Objective: Create a sliding window view of the padded tensor.
    # (kernel_size, kernel_size, kernel_size) is the size of the sliding window.
    # The resulted shape should be (B, C, D, H, W, k, k, k).
    window_shape = (B, C, D, H, W, kernel_size, kernel_size, kernel_size)

    # Get Strides of the padded tensor
    sB, sC, sD, sH, sW = x_padded.stride()
    # Strides for the sliding window view
    window_strides = (sB, sC, sD, sH, sW, sD, sH, sW)

    # Create a sliding window view of the padded tensor
    x_windows = x_padded.as_strided(window_shape, window_strides)
    # Reshape the sliding window view to (B, C, D, H, W, k^3)
    x_windows = x_windows.contiguous().view(B, C, D, H, W, -1)

    # Compute the median along the last dimension (k^3)
    median, _ = x_windows.median(dim=-1)

    return median


def compute_psnr(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> float:
    """
    Compute the Peak Signal-to-Noise Ratio (PSNR) between predicted and ground truth images, masked by a given mask.
    :param pred: np.ndarray: Predicted image.
    :param gt: np.ndarray: Ground truth image.
    :param mask: np.ndarray: Mask to apply to the images before computing PSNR.
    :return: float: The PSNR value. Returns np.inf if the mask is empty (mean of mask is 0).
    """
    if np.mean(mask) == 0:
        return np.inf
    pred_masked = pred[mask.astype(bool)]
    gt_masked = gt[mask.astype(bool)]
    return peak_signal_noise_ratio(gt_masked, pred_masked)


def compute_ssim(pred, gt, mask) -> float | None:
    # Determine the data range for SSIM calculation
    coords = np.argwhere(mask)
    if coords.size == 0:
        return None  # No valid coordinates in the mask

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1  # +1 to include the last coordinate

    # Extract the relevant regions from the images
    pred_cropped = pred[y0:y1, x0:x1]
    gt_cropped = gt[y0:y1, x0:x1]
    mask_cropped = mask[y0:y1, x0:x1].astype(bool)

    # Calculate the data range for SSIM
    data_range = gt_cropped.max() - gt_cropped.min()
    ssim_result = structural_similarity(gt_cropped, pred_cropped, full=True, data_range=data_range)

    # Check if the result is a tuple (SSIM score and SSIM map)
    if isinstance(ssim_result, tuple):
        ssim_score, ssim_map = ssim_result
    else:
        ssim_map = ssim_result

    # Process the SSIM map based on the mask
    if np.isscalar(ssim_map) or ssim_map.shape == ():
        ssim_value = ssim_map
    else:
        ssim_value = np.mean(ssim_map[mask_cropped])
    return ssim_value


def gradient_ssim_monai(image1: torch.Tensor, image2: torch.Tensor) -> float:
    """
    Compute the Gradient Structural Similarity Index (GSSIM) between two images using MONAI's SSIM metric.
    :param image1: predicted image tensor.
    :param image2: ground truth image tensor.
    :return: float: The GSSIM score between the two images.
    """
    # Ensure the images are tensors
    if not isinstance(image1, torch.Tensor):
        image1 = torch.tensor(image1)
    if not isinstance(image2, torch.Tensor):
        image2 = torch.tensor(image2)

    # Compute image gradients using Sobel operators
    sobel_x = torch.tensor([[[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]]], dtype=torch.float32)
    sobel_y = torch.tensor([[[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]]], dtype=torch.float32)

    grad_x1 = torch.nn.functional.conv2d(image1, sobel_x, padding=1)
    grad_y1 = torch.nn.functional.conv2d(image1, sobel_y, padding=1)
    grad_x2 = torch.nn.functional.conv2d(image2, sobel_x, padding=1)
    grad_y2 = torch.nn.functional.conv2d(image2, sobel_y, padding=1)

    # Compute gradient magnitudes
    grad_mag1 = torch.sqrt(grad_x1 ** 2 + grad_y1 ** 2)
    grad_mag2 = torch.sqrt(grad_x2 ** 2 + grad_y2 ** 2)

    # Compute SSIM on gradient magnitudes using MONAI's SSIM metric
    ssim_metric = monai.metrics.SSIMMetric(spatial_dims=2, data_range=grad_mag2.max() - grad_mag2.min())
    gssim_score = ssim_metric(grad_mag1, grad_mag2)

    return gssim_score.item()


class CalculateMetrics(nn.Module):
    """
    Calculate SSIM and PSNR metrics for the output and target images.
    """

    def __init__(self, spatial_dims: int) -> None:
        """
        Initialize the CalculateMetrics class.
        :param spatial_dims: int: The number of spatial dimensions (2D or 3D).
        :return: None
        """
        super().__init__()
        self.spatial_dims = spatial_dims
        self.avg_metric = {'ssim': [], 'ssim_std': [], 'psnr': [], 'psnr_std': []}
        self.ssim = monai.metrics.SSIMMetric(spatial_dims=spatial_dims)
        self.psnr = monai.metrics.PSNRMetric(max_val=1.0)

    def forward(self, output, target):
        ssim = self.ssim(output, target)
        psnr = self.psnr(output, target)
        return ssim, psnr
