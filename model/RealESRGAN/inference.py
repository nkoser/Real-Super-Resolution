# Copyright Lornatang. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from pathlib import Path
import glob
import cv2
import SimpleITK as sitk
import os

import math
import numpy as np


__all__ = [
    "LargeImageSuperResolutionInferencer",
]

import torch
import torch.nn.functional as F

from matplotlib import pyplot as plt

from model.RealESRGAN.ops import get_window_position
from model.RealESRGAN.superresolution import SuperResolutionInferencer


class LargeImageSuperResolutionInferencer(SuperResolutionInferencer):
    def __init__(self, config, device) -> None:
        super().__init__(config,device)
        self.config = config
        self.upscale_factor = config.upscale_factor
        self.window_width = config.window_width
        self.window_height = config.window_height
        self.overlap_width = config.overlap_width
        self.overlap_height = config.overlap_height

    def upscale_with_overlap_1(self, img):
        b, c, h, w = img.shape
        tile_size = self.config.spatial_size[0]
        overlap = self.config.overlap_width

        upscaled_image = torch.zeros(b, c, h, w).float()  # Scale = 1 -> Output hat dieselbe Größe wie Input

        stride = tile_size - overlap
        tiles_x = math.ceil((w - overlap) / stride)
        tiles_y = math.ceil((h - overlap) / stride)

        for y in range(tiles_y):
            for x in range(tiles_x):
                # Tile-Koordinaten berechnen
                x_start = x * stride
                y_start = y * stride
                x_end = min(x_start + tile_size, w)
                y_end = min(y_start + tile_size, h)

                tile = img[:, :, y_start:y_end, x_start:x_end]

                # Modell-Inferenz
                upscaled_tile = self.model(tile)

                # Tile in das Ausgabebild einsetzen
                output_x_start = x_start
                output_y_start = y_start
                output_x_end = output_x_start + upscaled_tile.shape[3]
                output_y_end = output_y_start + upscaled_tile.shape[2]

                upscaled_image[:, :, output_y_start:output_y_end, output_x_start:output_x_end] = upscaled_tile

        return upscaled_image

    def upscale_with_overlap(self,img):
        b,c, h, w, = img.shape
        scale = self.config.upscale_factor
        tile_size = self.config.spatial_size[0]
        overlap = self.config.overlap_width

        output_h, output_w = h * scale, w * scale
        upscaled_image = torch.zeros(b, c, output_h, output_w).float()

        # Berechnung der Anzahl an Tiles
        stride = tile_size - overlap
        tiles_x = (w - overlap) // stride
        tiles_y = (h - overlap) // stride

        for y in range(tiles_y):
            for x in range(tiles_x):
                # Tile-Startkoordinaten (Input-Bereich)
                x_start = x * stride
                y_start = y * stride
                tile = img[:,:,y_start:y_start + tile_size, x_start:x_start + tile_size]

                # Modell-Inferenz
                upscaled_tile = self.model(tile)

                # Tile-Endkoordinaten (Output-Bereich)
                output_x_start = x_start * scale
                output_y_start = y_start * scale
                output_tile_h = (tile_size - 2 * overlap) * scale
                output_tile_w = (tile_size - 2 * overlap) * scale

                #plt.imshow(upscaled_tile.squeeze().squeeze().numpy(),'gray')
                #plt.show()

                # Überlappende Bereiche ausschneiden
                upscaled_tile = upscaled_tile[:,:,overlap * scale: -overlap * scale,
                                overlap * scale: -overlap * scale]

                #plt.imshow(upscaled_tile.squeeze().squeeze().numpy(),'gray')
                #plt.show()

                # Output-Tile einfügen
                upscaled_image[:,:,output_y_start:output_y_start + output_tile_h,
                output_x_start:output_x_start + output_tile_w] = upscaled_tile

        return upscaled_image

    def tile_process(self,img):
        """It will first crop input images to tiles, and then process each tile.
        Finally, all the processed tiles are merged into one images.

        Modified from: https://github.com/ata4/esrgan-launcher

        """

        scale = self.config.upscale_factor

        pre_pad = self.config.pre_pad

        # pre_pad
        if pre_pad != 0:
            img = F.pad(img, (0, pre_pad, 0, pre_pad), 'reflect')

        if scale == 2:
            mod_scale = 2
        elif scale == 1:
            mod_scale = 4
        else :
            mod_scale = None

        if mod_scale is not None:
            mod_pad_h, mod_pad_w = 0, 0
            _, _, h, w = img.size()
            if (h % mod_scale != 0):
                mod_pad_h = (mod_scale - h % mod_scale)
            if (w % mod_scale != 0):
                mod_pad_w = (mod_scale - w % mod_scale)
            img = F.pad(img, (0, mod_pad_w, 0, mod_pad_h), 'reflect')


        batch, channel, height, width = img.shape
        output_height = height * self.config.upscale_factor
        output_width = width * self.config.upscale_factor

        output_shape = (batch, channel, output_height, output_width)

        # start with black image
        output = img.new_zeros(output_shape)
        tile_size = self.config.spatial_size[0]
        tile_pad = self.config.tile_pad
        tiles_x = math.ceil(width / tile_size)
        tiles_y = math.ceil(height / tile_size)

        # loop over all tiles
        for y in range(tiles_y):
            for x in range(tiles_x):
                # extract tile from input image
                ofs_x = x * tile_size
                ofs_y = y * tile_size
                # input tile area on total image
                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, height)

                # input tile area on total image with padding
                input_start_x_pad = max(input_start_x - tile_pad, 0)
                input_end_x_pad = min(input_end_x + tile_pad, width)
                input_start_y_pad = max(input_start_y - tile_pad, 0)
                input_end_y_pad = min(input_end_y + tile_pad, height)

                # input tile dimensions
                input_tile_width = input_end_x - input_start_x
                input_tile_height = input_end_y - input_start_y
                tile_idx = y * tiles_x + x + 1
                input_tile = img[:, :, input_start_y_pad:input_end_y_pad, input_start_x_pad:input_end_x_pad]

                # upscale tile
                try:
                    with torch.no_grad():
                        output_tile = self.model(input_tile)
                except RuntimeError as error:
                    print('Error', error)
                print(f'\tTile {tile_idx}/{tiles_x * tiles_y}')

                # output tile area on total image
                output_start_x = input_start_x * scale
                output_end_x = input_end_x * scale
                output_start_y = input_start_y * scale
                output_end_y = input_end_y * scale

                # output tile area without padding
                output_start_x_tile = (input_start_x - input_start_x_pad) * scale
                output_end_x_tile = output_start_x_tile + input_tile_width * scale
                output_start_y_tile = (input_start_y - input_start_y_pad) * scale
                output_end_y_tile = output_start_y_tile + input_tile_height * scale

                # put tile into output image
                output[:, :, output_start_y:output_end_y,
                output_start_x:output_end_x] = output_tile[:, :, output_start_y_tile:output_end_y_tile,
                                               output_start_x_tile:output_end_x_tile]

        # remove extra pad
        if mod_scale is not None:
            _, _, h, w = output.size()
            output = output[:, :, 0:h - mod_pad_h * scale, 0:w - mod_pad_w * scale]
            # remove prepad
        if pre_pad != 0:
            _, _, h, w = output.size()
            output = output[:, :, 0:h - pre_pad * scale, 0:w - pre_pad *scale]
        return output

    def sliding_window_inference(self,img, tile_pad=32, device='cuda'):
        """Perform sliding window inference to avoid visible seams between tiles.

        Args:
            img (numpy.ndarray): Input image.
            model (torch.nn.Module): The defined network.
            scale (int): Upsampling scale factor used in the networks.
            tile_size (int): Tile size for processing.
            tile_pad (int): The pad size for each tile, to remove border artifacts.
            device (str): Device to run inference on ('cuda' or 'cpu').

        Returns:
            numpy.ndarray: The upscaled image.
        """
        # Pre-process the image
        #img = torch.from_numpy(np.transpose(img, (2, 0, 1))).float().unsqueeze(0).to(device)
        self.model = self.model#.to(self.device)
        img = img#.to(self.device)
        img = F.pad(img, (tile_pad, tile_pad, tile_pad, tile_pad), 'reflect')

        scale = self.config.upscale_factor

        batch, channel, height, width = img.shape
        output_height = (height - 2 * tile_pad) * scale
        output_width = (width - 2 * tile_pad) * scale
        output_shape = (batch, channel, output_height, output_width)

        # Start with black image
        output = img.new_zeros(output_shape)
        tile_size= self.config.spatial_size[0]
        stride = tile_size - tile_pad * 2

        tiles_x = math.ceil((width - 2 * tile_pad) / stride)
        tiles_y = math.ceil((height - 2 * tile_pad) / stride)

        for y in range(tiles_y):
            for x in range(tiles_x):
                # Extract tile from input image
                ofs_x = x * stride
                ofs_y = y * stride

                input_start_x = ofs_x
                input_end_x = min(ofs_x + tile_size, width)
                input_start_y = ofs_y
                input_end_y = min(ofs_y + tile_size, height)

                input_tile = img[:, :, input_start_y:input_end_y, input_start_x:input_end_x]

                # Upscale tile
                with torch.no_grad():
                    output_tile = self.model(input_tile)

                output_start_x = ofs_x * scale
                output_end_x = output_start_x + tile_size * scale
                output_start_y = ofs_y * scale
                output_end_y = output_start_y + tile_size * scale

                # Blend the overlapping areas
                output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] += output_tile
                output[:, :, output_start_y:output_end_y, output_start_x:output_end_x] /= 2

        # Post-process the output
        _, _, h, w = output.size()
        output = output[:, :, 0:h - tile_pad * scale, 0:w - tile_pad * scale]
        output = output.data.squeeze().float().cpu().clamp_(0, 1).numpy()
        output = np.transpose(output[[2, 1, 0], :, :], (1, 2, 0))

        return output

    def infer(self, image) -> torch.Tensor:
        b, c, height, width = image.shape
        windows = []  # List to store the windows
        stride_width = self.window_width - self.overlap_width
        stride_height = self.window_height - self.overlap_height

        image = image.to(self.device)  # Move input image to CUDA

        for pos_y in range(0, height, stride_height):
            for pos_x in range(0, width, stride_width):
                window_position = get_window_position(pos_x, pos_y, width, height, self.window_width,
                                                      self.window_height)
                window = image[:, :, window_position[1]:window_position[3], window_position[0]:window_position[2]]

                sr_tensor = self.model(window)
                windows.append(sr_tensor)  # Add the window to the list

        splicing_image = torch.zeros((b, c, height * self.upscale_factor, width * self.upscale_factor),
                                     dtype=torch.float32, device=self.device)
        weight_map = torch.zeros_like(splicing_image)

        i = 0  # Index to keep track of the current window

        for pos_y in range(0, height, stride_height):
            for pos_x in range(0, width, stride_width):
                window_position = get_window_position(pos_x, pos_y, width, height, self.window_width,
                                                      self.window_height)
                window = windows[i]  # Get the window from the list
                i += 1  # Increment the index
                y1 = window_position[1] * self.upscale_factor
                y2 = y1 + window.shape[2]
                x1 = window_position[0] * self.upscale_factor
                x2 = x1 + window.shape[3]

                splicing_image[:, :, y1:y2, x1:x2] += window
                weight_map[:, :, y1:y2, x1:x2] += 1

        return splicing_image / torch.maximum(weight_map, torch.tensor(1.0, device=self.device))

    def inference(self) -> None:
        # Load all Slices from this folder
        lr_image_names = glob.glob(os.path.join(self.inputs, '*.nii.gz'))
        if len(lr_image_names) == 0:
            raise ValueError(f"No images found in `{self.inputs}`.")

        for lr_image_name in lr_image_names:
            lr_image, meta_dict = self.pre_process(lr_image_name)
            #sr_tensor = self.upscale_with_overlap(lr_image.unsqueeze(0))
            sr_tensor = self.infer(lr_image.unsqueeze(0))
            sr_image = self.post_process(sr_tensor, meta_dict)
            sr_image_path = os.path.join(self.output, os.path.basename(lr_image_name))
            sitk.WriteImage(sr_image, sr_image_path)