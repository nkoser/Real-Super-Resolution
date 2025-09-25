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
import glob
from abc import ABC, abstractmethod
from os.path import join
from pathlib import Path
import SimpleITK as sitk
import cv2
import os
import monai
import numpy as np
import torch
from matplotlib import pyplot as plt
from torch import Tensor

__all__ = [
    "SuperResolutionInferencer",
]

from model.RealESRGAN.backend import SuperResolutionBackend


class SuperResolutionInferencer(ABC):
    def __init__(self, config,device ) -> None:
        # load inference config
        self.device = device
        self.weights_path = join(config.root_dir,config.exp_name,'models',config.model.g.name)
        self.inputs = config.data_dir
        self.output = join(config.root_dir,config.exp_name,'output',config.patient_id)

        # load model
        self.model = SuperResolutionBackend(config, self.weights_path,self.device)
        self.model.eval()

        # disable gradients
        torch.set_grad_enabled(False)

        # Create a result folder
        self.output = Path(self.output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)

    def pre_process(self, image: np.ndarray | str):
        if isinstance(image, str):
            image, meta_dict = sitk_to_tensor(image)
            return image, meta_dict
        elif isinstance(image, np.ndarray):
            return monai.transforms.Compose([
                monai.transforms.ToTensor(),
            ])(image).unsqueeze(0).unsqueeze(0)

    @staticmethod
    def post_process(tensor, meta_dict:dict) -> np.ndarray | sitk.Image:
        return tensor_to_sitk(tensor, meta_dict)


    @abstractmethod
    def inference(self,*args, **kwargs) -> None:
        pass



def sitk_to_tensor(path):

    transforms = monai.transforms.Compose([
        monai.transforms.LoadImage(reader='NibabelReader',ensure_channel_first=True),
        monai.transforms.SqueezeDim(dim=-1),
    ])

    image= transforms(path)

    # Get metadata from SimpleITK
    sitk_image = sitk.ReadImage(path)
    meta_dict = {
        "origin": sitk_image.GetOrigin(),
        "spacing": sitk_image.GetSpacing(),
        "direction": sitk_image.GetDirection(),
    }

    return image, meta_dict

def tensor_to_sitk(tensor,meta_dict):
    if tensor.is_cuda:
        tensor = tensor.cpu()
    if tensor.ndim == 4:
        tensor = tensor.squeeze(0).squeeze(0).unsqueeze(-1)
    plt.imshow(tensor[:,:,0],'gray')
    plt.show()
    sitk_image = sitk.GetImageFromArray(tensor.numpy())
    sitk_image.SetOrigin(meta_dict["origin"])
    sitk_image.SetSpacing(meta_dict["spacing"])
    sitk_image.SetDirection(meta_dict["direction"])

    return sitk_image

def tensor_to_numpy(tensor):
    return tensor.detach().cpu().numpy()



