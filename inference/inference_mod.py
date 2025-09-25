import gc
import glob
import os
import time
import numpy as np
import pandas as pd
import torch

from abc import abstractmethod, ABC
from concurrent.futures import ThreadPoolExecutor
from os.path import join
from monai.networks.nets import DiffusionModelUNet, AutoencoderKL
from monai.networks.schedulers import DDIMScheduler
from tqdm import tqdm
from inference.sliding_window import SlidingWindowInferer
from config import Config
from model import SRGAN
from model.FeatureExtractor import FeatureExtractor
from model.RealESRGAN.xinntao_esrgan import RRDBNet
from model.ResShift.models.script_util import create_gaussian_diffusion
from model.ResShift.models.unet import UNetModelSwin
from utils import save_nifti, get_device, PostProcessing, load_nifti, CalculateMetrics


class AbstractInference(ABC):
    """
    Abstract base class for inference tasks. This class provides methods to load patient data,
    """

    def __init__(self, config_path: str) -> None:
        """
        Initializes the AbstractInference class with a configuration file path.
        :param config_path: Path to the configuration file in YAML format.
        """
        self.config = Config.from_yaml(config_path)
        self.device = get_device(self.config.device_nr)
        self.sr_axis = self.config.sr_axis
        self.output_path = join(self.config.root_dir, self.config.exp_name, f'SRImages_{self.config.exp_name}')
        os.makedirs(self.output_path, exist_ok=True)

        self.init_model()

        self.postprocessing = PostProcessing(spatial_dims=self.config.spatial_dims).to(self.device)
        self.calculate_metrics = CalculateMetrics(spatial_dims=self.config.spatial_dims).to(self.device)

    def load_patient(self, patient_id: str) -> None:
        """
        Loads the patient data from the specified directory.
        :param patient_id: ID of the patient to load data for.
        :return: None
        """
        self.patient_dir = join(self.config.data_dir, 'clinical_ct_preprocessed', patient_id, patient_id + '.nii.gz')
        self.sitk_image, self.image_arr, self.meta_dict, = load_nifti(self.patient_dir)

    def load_hr_patient(self, patient_id: str) -> None:
        """
        Loads the high-resolution patient data from the specified directory.
        :param patient_id: ID of the patient to load high-resolution data for.
        :return: None
        """
        self.hr_patient_dir = join(self.config.data_dir, 'xtreme_ct_preprocessed', patient_id, patient_id + '.nii.gz')
        self.sitk_hr_image, self.hr_image_arr, self.hr_meta_dict, = load_nifti(self.hr_patient_dir)

    def load_patient_mask(self, patient_id: str) -> None:
        """
        Loads the segmentation mask for the patient from the specified directory.
        :param patient_id: ID of the patient to load the mask for.
        :return: None
        """
        self.mask_dir = join(self.config.data_dir, 'bone_mask', patient_id, patient_id + '_bone_mask.nii.gz')
        self.sitk_mask, self.mask_arr, self.meta_dict_mask = load_nifti(self.mask_dir)

    def preprocess(self, slice: int) -> tuple:
        """
        Preprocesses the image and mask for a specific slice.
        :param slice: Index of the slice to preprocess.
        :return: tuple containing the preprocessed image, mask, and high-resolution image.
        """
        hr_image = np.take(self.hr_image_arr, slice, axis=self.sr_axis)
        hr_image = torch.tensor(hr_image).unsqueeze(0).unsqueeze(0).to(self.device)
        mask = np.take(self.mask_arr, slice, axis=self.sr_axis)
        mask = torch.tensor(mask).unsqueeze(0).unsqueeze(0).to(self.device)

        if self.config.mode == '2D':
            image = np.take(self.image_arr, slice, axis=self.sr_axis)
            image = torch.tensor(image).unsqueeze(0).unsqueeze(0).to(self.device)

        elif self.config.mode == '2.5D':
            total_slices = self.image_arr.shape[self.sr_axis]  # Anzahl der Schichten entlang der Achse

            # 1. Berechne Start- und Endindex für die 5 Schichten
            start_idx = max(slice - 2, 0)
            end_idx = min(slice + 3, total_slices)  # +3, weil range() exklusiv ist

            # 2. Extrahiere vorhandene Schichten
            image = np.take(self.image_arr, range(start_idx, end_idx), axis=self.sr_axis)

            # 3. Falls weniger als 5 Schichten extrahiert wurden → Padding anwenden
            missing_slices = 5 - image.shape[0]

            if slice - 2 < 0:
                # Zu wenige Schichten vorne → vorne auffüllen
                pad_shape = [(missing_slices, 0) if i == self.sr_axis else (0, 0) for i in range(image.ndim)]
            elif slice + 2 >= total_slices:
                # Zu wenige Schichten hinten → hinten auffüllen
                pad_shape = [(0, missing_slices) if i == self.sr_axis else (0, 0) for i in range(image.ndim)]
            else:
                pad_shape = None  # Kein Padding nötig

            if pad_shape:
                image = np.pad(image, pad_shape, mode='constant')

            # 4. Konvertiere zu PyTorch-Tensoren
            image = torch.tensor(image).unsqueeze(0).to(self.device)

        return image, mask, hr_image

    @abstractmethod
    def init_model(self, *args, **kwargs):
        pass

    @abstractmethod
    def init_sliding_window(self, *args, **kwargs):
        pass

    @abstractmethod
    def run_inference(self):
        pass

    def run_inference_for_patient_2(self, patient_id, sliding_window_method):
        # ... (Vorinitialisierung wie zuvor)
        self.load_patient(patient_id)
        self.load_hr_patient(patient_id)
        self.load_patient_mask(patient_id)
        outputs = []
        metrics = {'slice_nr': [], 'ssim': [], 'psnr': []}

        # Batch-Größe für Slices (experimentell anpassen)
        slice_batch_size = 4  # Nutze GPU-Speicher optimal aus

        def process_batch(batch_indices):
            with torch.no_grad():
                # Lade Batch von Slices auf die GPU
                batch_images = []
                batch_hr = []
                for idx in batch_indices:
                    image, mask, hr = self.preprocess(idx)
                    batch_images.append(image)
                    batch_hr.append(hr)

                # Konkateniere zu einem Tensor
                batch_images = torch.cat(batch_images, dim=0)  # Shape: (batch_size, C, H, W)
                batch_output = sliding_window_method(batch_images)  # Verarbeitung aller Slices im Batch
                batch_output = self.postprocessing(batch_output, mask)  # Postprocessing
                # Metriken berechnen
                batch_hr = torch.cat(batch_hr, dim=0)

                ssim, psnr = self.calculate_metrics(batch_output, batch_hr)
                ssim = ssim.squeeze(-1).cpu().numpy()
                psnr = psnr.squeeze(-1).cpu().numpy()
                return batch_indices, batch_output.squeeze(1).cpu().numpy(), ssim, psnr

        # Batch-Indizes generieren
        all_indices = list(range(self.image_arr.shape[0]))
        batches = [all_indices[i:i + slice_batch_size]
                   for i in range(0, len(all_indices), slice_batch_size)]

        # Verarbeite Batches
        start_time = time.time()
        with ThreadPoolExecutor(max_workers=2) as executor:  # Weniger Threads, da GPU gebunden
            for batch_indices, output, ssim, psnr in tqdm(
                    executor.map(process_batch, batches),
                    total=len(batches),
                    desc="Batch-Verarbeitung"
            ):
                outputs.extend(output)
                metrics['slice_nr'].extend(batch_indices)
                metrics['ssim'].extend(ssim)
                metrics['psnr'].extend(psnr)

        end_time = time.time()
        elapsed_time = end_time - start_time
        gc.collect()

        return outputs, metrics, elapsed_time

    def run_inference_for_patient(self, patient_id, sliding_window_method, sliding_window_params):
        self.load_patient(patient_id)
        self.load_hr_patient(patient_id)
        self.load_patient_mask(patient_id)
        outputs = []
        metrics = {'slice_nr': [], 'ssim': [], 'psnr': []}

        def process_slice(slice):
            with torch.no_grad():
                image, mask, hr = self.preprocess(slice)
                # sliding_window_params['inputs'] = image
                output = sliding_window_method(image)  # sliding_window_method(**sliding_window_params)
                output = self.postprocessing(output, mask)
                ssim, psnr = self.calculate_metrics(output, hr)
                return slice, output.cpu().squeeze(0).squeeze(0).numpy(), ssim.item(), psnr.item()

        start_time = time.time()
        with ThreadPoolExecutor(self.config.num_workers) as executor:
            for slice, output, ssim, psnr in tqdm(
                    executor.map(process_slice, range(self.image_arr.shape[self.sr_axis])),
                    desc="Processing slices"):
                # for slice, output, ssim, psnr in tqdm(executor.map(process_slice, range(100,150)),
                #                                     desc="Processing slices"):
                metrics['slice_nr'].append(slice)
                metrics['ssim'].append(ssim)
                metrics['psnr'].append(psnr)
                outputs.append(output)
                if slice % 200 == 0:  # Reduce the frequency of garbage collection and cache clearing
                    gc.collect()
                    torch.cuda.empty_cache()
        end_time = time.time()
        elapsed_time = end_time - start_time
        del output
        gc.collect()

        return outputs, metrics, elapsed_time

    def save_results(self, patient_id, outputs, metrics, elapsed_time):
        outputs = np.stack(outputs, axis=self.sr_axis)
        df = pd.DataFrame(metrics)
        avg_std = df.agg(['mean', 'std']).rename(index={'mean': 'avg', 'std': 'std'})
        df = pd.concat([df, avg_std])
        df['elapsed_time'] = elapsed_time
        df.to_csv(join(self.output_path, f'{patient_id}_time_metrics.csv'))
        save_nifti(outputs, self.meta_dict, self.output_path,
                   f'{self.config.exp_name}_{self.config.mode}_{patient_id}_axis_{self.sr_axis}_time.nii.gz')

        del self.sitk_mask
        del self.sitk_hr_image
        del self.sitk_image

        gc.collect()


class RealESRGANInference(AbstractInference):
    """
    inference class for Real-ESRGAN model. This class initializes
    """

    def __init__(self, config_path: str) -> None:
        """
        Initializes the RealESRGANInference class with a configuration file path.
        :param config_path: Path to the configuration file in YAML format.
        """
        super().__init__(config_path)
        self.init_sliding_window()

    def __load_checkpoint(self) -> None:
        """
        Loads the model checkpoint from the specified path in the configuration.
        :return: None
        """
        self.model.load_state_dict(
            torch.load(join(self.config.model_dir,
                            self.config.exp_name,
                            self.config.model.g.checkpoint), map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def init_model(self) -> None:
        """
        Initializes the Real-ESRGAN model based on the configuration parameters.
        :return: None
        """
        self.model = RRDBNet(num_in_ch=self.config.model.g.in_channels,
                             num_out_ch=self.config.model.g.out_channels,
                             scale=self.config.model.g.upscale_factor,
                             num_feat=self.config.model.g.channels,
                             num_block=self.config.model.g.num_rrdb,
                             num_grow_ch=self.config.model.g.growth_channels,
                             spatial_dims=self.config.spatial_dims)
        self.__load_checkpoint()

    def init_sliding_window(self) -> None:
        """
        Initializes the sliding window inferer for the Real-ESRGAN model.
        :return: None
        """
        self.sliding_window = SlidingWindowInferer(model=self.model,
                                                   autoencoder=None,
                                                   base_diffusion=None,
                                                   autoencoderlr=None,
                                                   window_size=self.config.sliding_window.roi_size,
                                                   overlap=int(self.config.sliding_window.overlap *
                                                               self.config.sliding_window.roi_size[0]),
                                                   device=self.device,
                                                   batch_size=self.config.sliding_window.sw_batch_size,
                                                   upscale_factor=1)
        # self.sliding_window = SlidingWindowInfererAdapt(roi_size=self.config.sliding_window.roi_size,
        #                                                sw_batch_size=self.config.sliding_window.sw_batch_size,
        #                                                overlap=self.config.sliding_window.overlap,
        #                                                mode=self.config.sliding_window.mode,
        #                                                sigma_scale=self.config.sliding_window.sigma_scale,
        #                                                padding_mode=self.config.sliding_window.padding_mode,
        #                                                cval=self.config.sliding_window.cval,
        #                                                sw_device=self.config.sliding_window.sw_device,
        #                                                device=self.config.sliding_window.device,
        #                                                progress=self.config.sliding_window.progress,
        #                                                cache_roi_weight_map=self.config.sliding_window.cache_roi_weight_map,
        #                                                cpu_thresh=self.config.sliding_window.cpu_thresh,
        #                                                buffer_steps=self.config.sliding_window.buffer_steps,
        #                                                buffer_dim=self.config.sliding_window.buffer_dim,
        #                                                with_coord=self.config.sliding_window.with_coord)

    def run_inference(self) -> None:
        """
        Runs inference for each patient specified in the configuration.
        :return: None
        """
        for patient_id in self.config.patient_id:
            outputs, metrics, elapsed_time = self.run_inference_for_patient(patient_id,

                                                                            self.sliding_window.sliding_window,
                                                                            {},
                                                                            )
            # batch_slices=4)
            self.save_results(patient_id, outputs, metrics, elapsed_time)


class SRGANInference(RealESRGANInference):
    """
    inference class for SRGAN model. This class inherits from RealESRGANInference
    """

    def __init__(self, config_path: str) -> None:
        """
        Initializes the SRGANInference class with a configuration file path.
        :param config_path: Path to the configuration file in YAML format.
        """
        super().__init__(config_path)

    def __load_checkpoint(self) -> None:
        """
        Loads the SRGAN model checkpoint from the specified path in the configuration.
        :return: None
        """
        self.model.load_state_dict(
            torch.load(join(self.config.model_dir, self.config.exp_name, self.config.srgan.g.checkpoint)))
        self.model.to(self.device)
        self.model.eval()

    def init_model(self) -> None:
        """
        Initializes the SRGAN model based on the configuration parameters.
        :return: None
        """
        self.model = SRGAN.__dict__[self.config.srgan.g.name](in_channels=self.config.srgan.g.in_channels,
                                                              out_channels=self.config.srgan.g.out_channels,
                                                              channels=self.config.srgan.g.channels,
                                                              num_rcb=self.config.srgan.g.num_rcb)
        self.model.to(self.device)
        self.model.eval()
        self.__load_checkpoint()


class LDMInference(AbstractInference):
    """
    inference class for Latent Diffusion Model (LDM). This class initializes the model and
    """

    def __init__(self, config_path: str) -> None:
        """
        Initializes the LDMInference class with a configuration file path.
        :param config_path: Path to the configuration file in YAML format.
        """
        super().__init__(config_path)
        self.scale_factor = self.config.diffusion_model.scale_factor
        self.init_sliding_window()

    def init_sliding_window(self) -> None:
        """
        Initializes the sliding window inferer for the Latent Diffusion Model.
        :return: None
        """
        self.sliding_window = SlidingWindowInferer(model=self.unet,
                                                   autoencoder=self.autoencoder,
                                                   base_diffusion=None,
                                                   autoencoderlr=self.autoencoderlr,
                                                   window_size=self.config.sliding_window.roi_size,
                                                   overlap=int(self.config.sliding_window.overlap *
                                                               self.config.sliding_window.roi_size[0]),
                                                   device=self.device,
                                                   batch_size=self.config.sliding_window.sw_batch_size,
                                                   upscale_factor=1,
                                                   scale_factor=self.scale_factor,
                                                   scheduler=self.scheduler,
                                                   num_inference_steps=self.config.num_inference_steps,
                                                   latent_channels=self.config.autoencoderkl.params.latent_channels,
                                                   feature_extractor=self.feature_extractor)

    def __load_checkpoint(self) -> None:
        """
        Loads the Latent Diffusion Model checkpoint from the specified path in the configuration.
        :return: None
        """
        pass

    def init_model(self) -> None:
        """
        Initializes the Latent Diffusion Model and its components based on the configuration parameters.
        :return: None
        """
        self.unet = DiffusionModelUNet(spatial_dims=self.config.diffusion_model.spatial_dims,
                                       in_channels=self.config.diffusion_model.in_channels,
                                       out_channels=self.config.diffusion_model.out_channels,
                                       num_res_blocks=self.config.diffusion_model.num_res_blocks,
                                       channels=self.config.diffusion_model.channels,
                                       attention_levels=self.config.diffusion_model.attention_levels,
                                       num_head_channels=self.config.diffusion_model.num_head_channels)

        model_path = join(self.config.model_dir, self.config.exp_name)
        self.unet.load_state_dict(torch.load(join(model_path, self.config.diffusion_model.checkpoint)))
        self.unet.to(self.device)
        self.unet.eval()

        self.autoencoder = AutoencoderKL(**self.config.autoencoderkl.params._to_dict())
        self.autoencoder.load_state_dict(torch.load(self.config.autoencoderkl.weights))
        self.autoencoder.to(self.device)
        self.autoencoder.eval()

        if self.config.autoencoderkllr.weights:
            self.autoencoderlr = AutoencoderKL(**self.config.autoencoderkllr.params._to_dict())
            self.autoencoderlr.load_state_dict(torch.load(self.config.autoencoderkl.weights))
            self.autoencoderlr.to(self.device)
            self.autoencoderlr.eval()
        else:
            self.autoencoderlr = None

        if self.config.feature_extractor.weights:
            self.feature_extractor = FeatureExtractor(**self.config.feature_extractor.params._to_dict())
            self.feature_extractor.load_state_dict(torch.load(self.config.feature_extractor.weights))
            self.feature_extractor.to(self.device)
        else:
            self.feature_extractor = None

        self.scheduler = DDIMScheduler(num_train_timesteps=1000,
                                       schedule="linear_beta",
                                       beta_start=0.0015,
                                       beta_end=0.0195)

    def run_inference(self) -> None:
        """
        Runs inference for each patient specified in the configuration.
        :return: None
        """
        for patient_id in self.config.patient_id:
            outputs, metrics, elapsed_time = self.run_inference_for_patient(patient_id,
                                                                            self.sliding_window.sliding_window,
                                                                            {},
                                                                            )
            # batch_slices=4)
            self.save_results(patient_id, outputs, metrics, elapsed_time)


class ResShiftInference(AbstractInference):
    """
    inference class for ResShift model. This class initializes
    """

    def __init__(self, config_path: str) -> None:
        """
        Initializes the ResShiftInference class with a configuration file path.
        :param config_path: Path to the configuration file in YAML format.
        """
        super().__init__(config_path)
        self.init_sliding_window()

    def init_sliding_window(self) -> None:
        """
        Initializes the sliding window inferer for the ResShift model.
        :return: None
        """
        self.sliding_window = SlidingWindowInferer(model=self.model,
                                                   autoencoder=self.autoencoder,
                                                   base_diffusion=self.base_diffusion,
                                                   autoencoderlr=None,
                                                   window_size=self.config.sliding_window.roi_size,
                                                   overlap=int(self.config.sliding_window.overlap *
                                                               self.config.sliding_window.roi_size[0]),
                                                   device=self.device,
                                                   batch_size=self.config.sliding_window.sw_batch_size,
                                                   upscale_factor=1)
        # self.sliding_window = SlidingWindowInferenceResShift(config=self.config,
        #                                                     base_diffusion=self.base_diffusion,
        #                                                     autoencoder=self.autoencoder,
        #                                                     unet=self.model,
        #                                                     device=self.device)

    def init_model(self) -> None:
        """
        Initializes the ResShift model and its components based on the configuration parameters.
        :return: None
        """
        params = self.config.model.params._to_dict()
        model = UNetModelSwin(**params).to(self.device)
        self.model = model
        self.model.load_state_dict(
            torch.load(join(self.config.model_dir, self.config.exp_name, 'models', self.config.model.checkpoint), map_location=self.device))
        self.model.eval()

        if self.config.autoencoder.weights:
            self.autoencoder = AutoencoderKL(**self.config.autoencoder.params._to_dict())
            # self.autoencoder = Autoencoder(self.config).get_autoencoder()
            self.autoencoder.load_state_dict(torch.load(self.config.autoencoder.weights))
            self.autoencoder.to(self.device)
            self.autoencoder.eval()
        else:
            self.autoencoder = None

        self.base_diffusion = create_gaussian_diffusion(**self.config.diffusion.params._to_dict())

    def run_inference(self) -> None:
        """
        Runs inference for each patient specified in the configuration.
        :return: None
        """
        for patient_id in self.config.patient_id:
            # sliding_window_params = self.config.sliding_window._to_dict()
            # sliding_window_params['network'] = self.model
            outputs, metrics, elapsed_time = self.run_inference_for_patient(patient_id,
                                                                            self.sliding_window.sliding_window,
                                                                            {},
                                                                            )
            # batch_slices=4)
            self.save_results(patient_id, outputs, metrics, elapsed_time)
