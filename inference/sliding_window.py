# Adapted from the MONAI Consortium
# Licensed under the Apache License, Version 2.0 (the "License");
from __future__ import annotations
import itertools
import numpy as np
import torch
import torch.nn.functional as F
import math

from monai.networks.nets import DiffusionModelUNet
from monai.utils import ensure_tuple
from torch import autocast
from collections.abc import Mapping, Sequence
from model.RealESRGAN.ops import pixel_unshuffle
from model.RealESRGAN.xinntao_esrgan import RRDBNet
from model.ResShift.models.unet import UNetModelSwin
from model.SRGAN import SRResNet


class SlidingWindowInferer:
    def __init__(self, model,
                 autoencoder,
                 base_diffusion,
                 autoencoderlr,
                 window_size,
                 overlap,
                 upscale_factor=1,
                 batch_size=1,
                 device='cuda',
                 latent_channels = 6, 
                 scheduler=None,
                 scale_factor=1.0,
                 num_inference_steps=50,
                 feature_extractor = None,
                 ):

        """
        Sliding Window Inferer for super-resolution tasks.
        :param model: model to be used for inference, e.g., RRDBNet, UNetModelSwin, DiffusionModelUNet, SRResNet.
        :param autoencoder: autoencoder model for encoding/decoding images (used for Diffusion).
        :param base_diffusion: ddpm or ddim model for diffusion process.
        :param autoencoderlr: autoencoder for low-resolution images, used for encoding inputs.
        :param window_size: tuple of (height, width) for the sliding window.
        :param overlap: overlap size for the sliding window, can be a single value or a tuple.
        :param upscale_factor: factor by which to upscale the images.
        :param batch_size: batch size for processing images in sliding windows.
        :param device: device to run the model on, e.g., 'cuda' or 'cpu'.
        :param latent_channels: number of channels in the latent space for the diffusion model.
        :param scheduler: scheduler for the diffusion process, e.g., DDIMScheduler or DDPMScheduler.
        :param scale_factor: scale factor for the autoencoder output, used to adjust the output image size.
        :param num_inference_steps: number of inference steps for the diffusion process.
        :param feature_extractor: optional feature extractor for low-resolution images, e.g., a pixel unshuffle operation.
        """

        self.feature_extractor = feature_extractor
        self.num_inference_steps = num_inference_steps
        self.scale_factor = scale_factor
        self.scheduler = scheduler
        self.latent_channels = latent_channels
        self.base_diffusion = base_diffusion
        self.model = model.to(device)
        self.autoencoder = autoencoder
        self.autoencoderlr = autoencoderlr
        self.device = device
        self.window_height, self.window_width = window_size
        self.overlap_height, self.overlap_width = [overlap] * 2
        self.upscale_factor = upscale_factor
        self.batch_size = batch_size

    def _generate_latents_and_noise(self, lr:torch.Tensor,
                                    noise_level:np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generate latents and noise for the diffusion process.
        :param lr:
        :param noise_level:
        :return:
        """
        if self.autoencoderlr:
            lr = self.autoencoderlr.encode_stage_2_inputs(lr)
        elif self.feature_extractor:
            lr = self.feature_extractor(lr)
        else:
            lr = pixel_unshuffle(lr, scale=8)

        h, w = lr.shape[-2:]
        bz = lr.shape[0]
        latents = torch.randn((bz, self.latent_channels, h, w)).to(self.device)
        low_res_noise = torch.randn_like(lr).to(self.device)
        noise_level_tensor = torch.Tensor((noise_level,)).long().to(self.device)
        noisy_low_res_image = self.scheduler.add_noise(
            original_samples=lr,
            noise=low_res_noise,
            timesteps=noise_level_tensor,
        )
        return latents, noisy_low_res_image, noise_level_tensor

    def _perform_diffusion(self, latents:torch.Tensor,
                           noisy_low_res_image:torch.Tensor,
                           noise_level_tensor:torch.Tensor,
                           num_inference_steps:int) -> torch.Tensor:

        """
        Perform the diffusion process on the latents.
        :param latents: latents to be processed.
        :param noisy_low_res_image: noisy low-resolution image.
        :param noise_level_tensor: tensor containing noise levels.
        :param num_inference_steps: Number of inference steps for the diffusion process.
        :return: diffused latents.
        """
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps)
        for t in self.scheduler.timesteps:
            with torch.no_grad():
                with autocast(enabled=True, device_type='cuda'):
                    latent_model_input = torch.cat([latents, noisy_low_res_image], dim=1)
                    noise_pred = self.model(
                        x=latent_model_input,
                        timesteps=torch.Tensor((t,)).to(self.device),
                        class_labels=noise_level_tensor,
                    )
                latents, _ = self.scheduler.step(noise_pred, t, latents)
        return latents

    def _decode_latents(self, latents:int)-> torch.Tensor:
        """
        Decode the latents to obtain the final image.
        :param latents: Latents to be decoded.
        :return: decoded image.
        """
        with torch.no_grad():
            decoded = self.autoencoder.decode_stage_2_outputs(latents / self.scale_factor)
        return decoded

    def reconstruct(self, lr_img:torch.Tensor)-> torch.Tensor:
        """
        Reconstruct the super-resolution image from the low-resolution input.
        :param lr_img: Low-resolution image tensor.
        :return: decoded: Decoded super-resolution image tensor.
        """
        latents, noisy_low_res_image, noise_level_tensor = self._generate_latents_and_noise(lr_img, 20)
        latents = self._perform_diffusion(latents, noisy_low_res_image, noise_level_tensor,
                                          self.num_inference_steps)
        decoded = self._decode_latents(latents)
        return decoded

    def generate_sr_image(self, lr_image:torch.Tensor) -> torch.Tensor:
        """
        Generate a super-resolution image from the low-resolution input using the diffusion model.
        :param lr_image: Low-resolution image tensor.
        :return: im_sr_progress: Super-resolution image tensor.
        """
        with torch.no_grad():
            indices = np.linspace(
                0,
                self.base_diffusion.num_timesteps,
                self.base_diffusion.num_timesteps if self.base_diffusion.num_timesteps < 5 else 4,
                endpoint=False,
                dtype=np.int64,
            ).tolist()
            if not (self.base_diffusion.num_timesteps - 1) in indices:
                indices.append(self.base_diffusion.num_timesteps - 1)

            model_kwargs = {'lq': lr_image}
            tt = torch.tensor(
                [self.base_diffusion.num_timesteps] * lr_image.shape[0],
                dtype=torch.int64,
            ).to(self.device)

            for sample in self.base_diffusion.p_sample_loop_progressive(
                    y=lr_image[:, lr_image.shape[1] // 2].unsqueeze(1),
                    model=self.model,
                    first_stage_model=self.autoencoder,
                    noise=None,
                    clip_denoised=True if self.autoencoder is None else False,
                    model_kwargs=model_kwargs,
                    device=self.device,
                    progress=False,
            ):
                sample_decode = {}
                for key, value in sample.items():
                    if key in ['sample']:
                        sample_decode[key] = self.base_diffusion.decode_first_stage(
                            value,
                            self.autoencoder,
                        ).clamp(0, 1.0)
                im_sr_progress = sample_decode['sample']

            return im_sr_progress

    def predict(self, lr:torch.Tensor)-> torch.Tensor:
        """
        Predict the super-resolution image from the low-resolution input. Chooses the appropriate method based on the model type.
        :param lr: Low-resolution image tensor.
        :return: Super-resolution image tensor.
        """
        with torch.amp.autocast(device_type='cuda'):
            with torch.no_grad():
                if isinstance(self.model, RRDBNet):
                    return self.model(lr)
                elif isinstance(self.model, UNetModelSwin):
                    return self.generate_sr_image(lr)
                elif isinstance(self.model, DiffusionModelUNet):
                    return self.reconstruct(lr)
                elif isinstance(self.model, SRResNet):
                    return self.model(lr)
                else:
                    raise ValueError("Model not supported")


    def create_window_weight_maps(self) -> Mapping[tuple, torch.Tensor]:
        """
        Create weight maps for the sliding window to handle overlaps.
        :return: Mapping of weight maps for different window positions.
        """
        wh, ww = self.window_height, self.window_width
        oh, ow = self.overlap_height, self.overlap_width

        left_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        left_fade[:, :ow] = torch.linspace(0, 1, ow, device=self.device).unsqueeze(0)

        right_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        right_fade[:, -ow:] = torch.linspace(1, 0, ow, device=self.device).unsqueeze(0)

        top_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        top_fade[:oh, :] = torch.linspace(0, 1, oh, device=self.device).unsqueeze(1)

        bottom_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        bottom_fade[-oh:, :] = torch.linspace(1, 0, oh, device=self.device).unsqueeze(1)

        return {
            (0, 0): right_fade * bottom_fade,
            (0, 'mid'): left_fade * right_fade * bottom_fade,
            (0, 'end'): left_fade * bottom_fade,
            ('mid', 0): right_fade * top_fade * bottom_fade,
            ('mid', 'mid'): left_fade * right_fade * top_fade * bottom_fade,
            ('mid', 'end'): left_fade * top_fade * bottom_fade,
            ('end', 0): right_fade * top_fade,
            ('end', 'mid'): left_fade * right_fade * top_fade,
            ('end', 'end'): left_fade * top_fade,
        }


    def sliding_window(self, image_batch:torch.Tensor)-> torch.Tensor:
        """
        Perform sliding window inference on a batch of images.
        :param image_batch:  Batch of images to be processed, shape (b, c, h, w).
        :return: output: Super-resolution output image tensor, shape (b, 1, H * upscale_factor, W * upscale_factor).
        """
        b, c, h, w = image_batch.shape
        stride_h = self.window_height - self.overlap_height
        stride_w = self.window_width - self.overlap_width

        # padding to ensure the image dimensions are multiples of the stride
        pad_r = math.ceil((w - self.window_width) / stride_w) * stride_w + self.window_width - w
        pad_b = math.ceil((h - self.window_height) / stride_h) * stride_h + self.window_height - h
        image_batch = F.pad(image_batch.to(self.device), (0, pad_r, 0, pad_b), mode='constant', value=0)
        H, W = image_batch.shape[2], image_batch.shape[3]

        output = torch.zeros((b, 1, H * self.upscale_factor, W * self.upscale_factor),
                             dtype=torch.float32, device=self.device)
        weight_map = torch.zeros_like(output)
        weight_maps = self.create_window_weight_maps()

        patch_list = []
        positions = []

        # Iterate over the image with a sliding window approach
        for y in range(0, H - stride_h, stride_h):
            for x in range(0, W - stride_w, stride_w):
                y1, y2, x1, x2 = y, y + self.window_height, x, x + self.window_width
                patch_list.append(image_batch[:, :, y1:y2, x1:x2])
                positions.append((y1, y2, x1, x2))

                if len(patch_list) == self.batch_size:
                    patches = torch.stack(patch_list, dim=0).view(-1, c, self.window_height, self.window_width)
                    window_sr = self.predict(patches)

                    for i, (y1, y2, x1, x2) in enumerate(positions):
                        y1_up, y2_up = y1 * self.upscale_factor, y2 * self.upscale_factor
                        x1_up, x2_up = x1 * self.upscale_factor, x2 * self.upscale_factor
                        y_key = 0 if y1 == 0 else ('end' if y2 == H else 'mid')
                        x_key = 0 if x1 == 0 else ('end' if x2 == W else 'mid')
                        weight = weight_maps[(y_key, x_key)].unsqueeze(0).unsqueeze(0)

                        output[:, :, y1_up:y2_up, x1_up:x2_up] += window_sr[i] * weight
                        weight_map[:, :, y1_up:y2_up, x1_up:x2_up] += weight

                    patch_list = []
                    positions = []

        if patch_list:
            patches = torch.stack(patch_list, dim=0).view(-1, c, self.window_height, self.window_width)
            window_sr = self.predict(patches)

            for i, (y1, y2, x1, x2) in enumerate(positions):
                y1_up, y2_up = y1 * self.upscale_factor, y2 * self.upscale_factor
                x1_up, x2_up = x1 * self.upscale_factor, x2 * self.upscale_factor
                y_key = 0 if y1 == 0 else ('end' if y2 == H else 'mid')
                x_key = 0 if x1 == 0 else ('end' if x2 == W else 'mid')
                weight = weight_maps[(y_key, x_key)].unsqueeze(0).unsqueeze(0)

                output[:, :, y1_up:y2_up, x1_up:x2_up] += window_sr[i] * weight
                weight_map[:, :, y1_up:y2_up, x1_up:x2_up] += weight

        # crop output and weight_map to original size
        output = output[:, :, :h * self.upscale_factor, :w * self.upscale_factor]
        weight_map = weight_map[:, :, :h * self.upscale_factor, :w * self.upscale_factor]
        return output / weight_map


    def predict_2(self, lr:torch.Tensor) -> torch.Tensor:
        """
        Predict the super-resolution image from the low-resolution input using the appropriate model.
        :param lr: Low-resolution image tensor.
        :return: Super-resolution image tensor.
        """
        with torch.amp.autocast(device_type='cuda'):
            with torch.no_grad():
                if isinstance(self.model, RRDBNet):
                    return self.model(lr)
                elif isinstance(self.model, UNetModelSwin):
                    return self.generate_sr_image(lr)
                elif isinstance(self.model, DiffusionModelUNet):
                    return self.reconstruct(lr)
                elif isinstance(self.model, SRResNet):
                    return self.model(lr)
                else:
                    raise ValueError("Model not supported")

    def create_window_weight_maps_2(self) -> Mapping[tuple, torch.Tensor]:

        """
        Create weight maps for the sliding window to handle overlaps.
        :return: Mapping of weight maps for different window positions.
        """
        wh, ww = self.window_height, self.window_width
        oh, ow = self.overlap_height, self.overlap_width

        left_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        left_fade[:, :ow] = torch.linspace(0, 1, ow, device=self.device).unsqueeze(0)

        right_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        right_fade[:, -ow:] = torch.linspace(1, 0, ow, device=self.device).unsqueeze(0)

        top_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        top_fade[:oh, :] = torch.linspace(0, 1, oh, device=self.device).unsqueeze(1)

        bottom_fade = torch.ones((wh, ww), dtype=torch.float32, device=self.device)
        bottom_fade[-oh:, :] = torch.linspace(1, 0, oh, device=self.device).unsqueeze(1)

        return {
            (0, 0): right_fade * bottom_fade,
            (0, 'mid'): left_fade * right_fade * bottom_fade,
            (0, 'end'): left_fade * bottom_fade,
            ('mid', 0): right_fade * top_fade * bottom_fade,
            ('mid', 'mid'): left_fade * right_fade * top_fade * bottom_fade,
            ('mid', 'end'): left_fade * top_fade * bottom_fade,
            ('end', 0): right_fade * top_fade,
            ('end', 'mid'): left_fade * right_fade * top_fade,
            ('end', 'end'): left_fade * top_fade,
        }

    def sliding_window_2(self, image_batch:torch.Tensor) -> torch.Tensor:
        """
        Perform sliding window inference on a batch of images with explicit dimensions management.
        :param image_batch: Batch of images to be processed, shape (b, c, h, w).
        :return: output: Super-resolution output image tensor, shape (b, 1, H * upscale_factor, W * upscale_factor).
        """
        b, c, h, w = image_batch.shape
        window_h, window_w = self.window_height, self.window_width
        stride_h = window_h - self.overlap_height
        stride_w = window_w - self.overlap_width

        # padding with reflect mode
        pad_r = max((math.ceil((w - window_w) / stride_w) * stride_w + window_w - w), 0)
        pad_b = max((math.ceil((h - window_h) / stride_h) * stride_h + window_h - h), 0)
        image_batch = F.pad(image_batch.to(self.device), (0, pad_r, 0, pad_b), mode='reflect')
        H, W = image_batch.shape[2], image_batch.shape[3]

        # Extrahiere Patches mit expliziter Dimensionsverwaltung
        patches = image_batch.unfold(2, window_h, stride_h).unfold(3, window_w,
                                                                   stride_w)  # Shape: (b, c, num_h, num_w, win_h, win_w)
        num_patches_h = patches.size(2)
        num_patches_w = patches.size(3)

        # Umformung: Trenne Channels von Patches
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()  # (b, num_h, num_w, c, win_h, win_w)
        patches = patches.view(-1, c, window_h, window_w)  # (b * num_h * num_w, c, win_h, win_w)

        # Verarbeite Patches
        sr_patches = self.predict(patches)  # (b * num_patches, 1, kh, kw)
        kh, kw = window_h * self.upscale_factor, window_w * self.upscale_factor

        # Gewichte für räumliche Patches (unabhängig von Channels)
        weight_maps = self.create_window_weight_maps()
        weights = []
        for i in range(num_patches_h):
            for j in range(num_patches_w):
                y_key = 0 if i == 0 else ('end' if i == num_patches_h - 1 else 'mid')
                x_key = 0 if j == 0 else ('end' if j == num_patches_w - 1 else 'mid')
                weights.append(weight_maps[(y_key, x_key)])
        weights = torch.stack(weights, dim=0).to(self.device)  # (num_patches, kh, kw)
        weights = weights.repeat(b, 1, 1, 1).view(-1, kh, kw)  # (b * num_patches, kh, kw)

        # Kombiniere gewichtete Patches mit Channel-Trennung
        weighted_sr = sr_patches * weights.unsqueeze(1)  # (b * num_patches, 1, kh, kw)
        weighted_sr = weighted_sr.view(b, num_patches_h * num_patches_w, -1).permute(0, 2,
                                                                                     1)  # (b, c*kh*kw, num_patches)

        # Fold mit Channel-Erhaltung
        output_stride_h = stride_h * self.upscale_factor
        output_stride_w = stride_w * self.upscale_factor
        output = F.fold(
            weighted_sr,
            output_size=(H * self.upscale_factor, W * self.upscale_factor),
            kernel_size=(kh, kw),
            stride=(output_stride_h, output_stride_w),
            padding=0
        )

        # Normalisierung
        total_weight = F.fold(
            weights.view(b, num_patches_h * num_patches_w, -1).permute(0, 2, 1),
            output_size=(H * self.upscale_factor, W * self.upscale_factor),
            kernel_size=(kh, kw),
            stride=(output_stride_h, output_stride_w),
            padding=0
        )

        return output[:, :, :h * self.upscale_factor, :w * self.upscale_factor] / (total_weight + 1e-8)


def _create_buffered_slices(slices, batch_size, sw_batch_size, buffer_dim, buffer_steps):
    """rearrange slices for buffering"""
    slices_np = np.asarray(slices)
    slices_np = slices_np[np.argsort(slices_np[:, buffer_dim, 0], kind="mergesort")]
    slices = [tuple(slice(c[0], c[1]) for c in i) for i in slices_np]
    slices_np = slices_np[:, buffer_dim]

    _, _, _b_lens = np.unique(slices_np[:, 0], return_counts=True, return_index=True)
    b_ends = np.cumsum(_b_lens).tolist()  # possible buffer flush boundaries
    x = [0, *b_ends][:: min(len(b_ends), int(buffer_steps))]
    if x[-1] < b_ends[-1]:
        x.append(b_ends[-1])
    n_per_batch = len(x) - 1
    windows_range = [
        range(b * x[-1] + x[i], b * x[-1] + x[i + 1], sw_batch_size)
        for b in range(batch_size)
        for i in range(n_per_batch)
    ]
    b_slices = []
    for _s, _r in enumerate(windows_range):
        s_s = slices_np[windows_range[_s - 1].stop % len(slices) if _s > 0 else 0, 0]
        s_e = slices_np[(_r.stop - 1) % len(slices), 1]
        b_slices.append((_r.stop, s_s, s_e))  # buffer index, slice start, slice end
    windows_range = itertools.chain(*windows_range)  # type: ignore
    return slices, n_per_batch, b_slices, windows_range


def _compute_coords(coords, z_scale, out, patch):
    """sliding window batch spatial scaling indexing for multi-resolution outputs."""
    for original_idx, p in zip(coords, patch):
        idx_zm = list(original_idx)  # 4D for 2D image, 5D for 3D image
        if z_scale:
            for axis in range(2, len(idx_zm)):
                idx_zm[axis] = slice(
                    int(original_idx[axis].start * z_scale[axis - 2]), int(original_idx[axis].stop * z_scale[axis - 2])
                )
        out[idx_zm] += p


def _get_scan_interval(
        image_size: Sequence[int], roi_size: Sequence[int], num_spatial_dims: int, overlap: Sequence[float]
) -> tuple[int, ...]:
    """
    Compute scan interval according to the image size, roi size and overlap.
    Scan interval will be `int((1 - overlap) * roi_size)`, if interval is 0,
    use 1 instead to make sure sliding window works.

    """
    if len(image_size) != num_spatial_dims:
        raise ValueError(f"len(image_size) {len(image_size)} different from spatial dims {num_spatial_dims}.")
    if len(roi_size) != num_spatial_dims:
        raise ValueError(f"len(roi_size) {len(roi_size)} different from spatial dims {num_spatial_dims}.")

    scan_interval = []
    for i, o in zip(range(num_spatial_dims), overlap):
        if roi_size[i] == image_size[i]:
            scan_interval.append(int(roi_size[i]))
        else:
            interval = int(roi_size[i] * (1 - o))
            scan_interval.append(interval if interval > 0 else 1)
    return tuple(scan_interval)


def _flatten_struct(seg_out):
    dict_keys = None
    seg_probs: tuple[torch.Tensor, ...]
    if isinstance(seg_out, torch.Tensor):
        seg_probs = (seg_out,)
    elif isinstance(seg_out, Mapping):
        dict_keys = sorted(seg_out.keys())  # track predictor's output keys
        seg_probs = tuple(seg_out[k] for k in dict_keys)
    else:
        seg_probs = ensure_tuple(seg_out)
    return dict_keys, seg_probs


def _pack_struct(seg_out, dict_keys=None):
    if dict_keys is not None:
        return dict(zip(dict_keys, seg_out))
    if isinstance(seg_out, (list, tuple)) and len(seg_out) == 1:
        return seg_out[0]
    return ensure_tuple(seg_out)
