import functools
from collections import OrderedDict
from copy import deepcopy
from os.path import join
from random import random

import math
import monai.losses
import numpy as np
import torch.amp
import wandb
from einops import rearrange
from matplotlib import pyplot as plt
from monai.data import DataLoader
from monai.networks.nets import AutoencoderKL
from tqdm import tqdm

from ABC.trainier import Trainer
from Datasets.srgan_dataset import SRGAN2dPatchesDataset, SRGAN2_5dDataSet, SRGAN3dDataSet
from model.ResShift.models.gaussian_diffusion import GaussianDiffusion
from model.ResShift.models.script_util import create_gaussian_diffusion
from model.ResShift.models.unet import UNetModelSwin
from model.ResShift.utils import util_common, util_net, util_image
from utils import get_random_sampler


class ResShiftTrainer(Trainer):
    """
    Trainer for ResShift model, inheriting from the base Trainer class.
    """

    def __init__(self, config_path):
        super().__init__(config_path)
        self._init_models()
        self._init_optimizers()
        self._init_dataloaders()
        self._init_scalers()
        self.init_metrics()
        self._init_schedulers()
        self.print_model_info()

    def _init_optimizers(self, *args, **kwargs) -> None:
        """
        Initializes the optimizer for the model.
        :param args:
        :param kwargs:
        :return: None
        """
        self.optimizer = torch.optim.AdamW(self.model.parameters(),
                                           lr=self.config.train.lr,
                                           weight_decay=self.config.train.weight_decay)

    def _init_scalers(self, *args, **kwargs) -> None:
        """
        Initializes the gradient scaler for mixed precision training.
        :param args:
        :param kwargs:
        :return: None
        """

        self.scaler = torch.amp.GradScaler(device=self.device)


    def train(self, *args, **kwargs) -> None:
        """
        Main training loop for the ResShift model.
        :param args:
        :param kwargs:
        :return: None
        """

        n_epochs = self.config.train.iterations//len(self.train_dataloader)

        for epoch in range(n_epochs):
            self._train_epoch(epoch)
            self.lr_scheduler.step()
            self._validate_epoch(epoch)

            if (epoch+1) % 20 == 0:
                torch.save(self.model.state_dict(), join(self.model_path, f"model_{epoch}.pth"))
            torch.save(self.model.state_dict(), join(self.model_path, f"model_final.pth"))

    def backward_step(self, dif_loss_wrapper, num_grad_accumulate) -> tuple:
        """
        Performs a backward step for the diffusion loss wrapper.
        :param dif_loss_wrapper: warper function for computing diffusion losses.
        :param num_grad_accumulate: Number of gradient accumulation steps.
        :return: losses, z0_pred, z_t: A tuple containing the computed losses, predicted z0, and z_t.
        """
        with torch.amp.autocast(device_type='cuda'):
            losses, z_t, z0_pred = dif_loss_wrapper()
            losses['loss'] = losses['mse']
            loss = losses['loss'].mean() / num_grad_accumulate
        if self.scaler is None:
            loss.backward()
        else:
            self.scaler.scale(loss).backward()

        return losses, z0_pred, z_t

    def adjust_lr(self, current_iters=None) -> None:
        """
        Adjusts the learning rate based on the current iteration count.
        :param current_iters:
        :return: None
        """
        base_lr = self.config.train.lr
        warmup_steps = self.config.train.warmup_iterations
        current_iters = self.current_iters if current_iters is None else current_iters
        if current_iters <= warmup_steps:
            for params_group in self.optimizer.param_groups:
                params_group['lr'] = (current_iters / warmup_steps) * base_lr
        else:
            if hasattr(self, 'lr_scheduler'):
                self.lr_scheduler.step()

    def _train_epoch(self, epoch:int) -> None:

        """
        Trains the model for one epoch.
        :param epoch: The current epoch number.
        :return: None
        """
        self.model.train()

        losses_epoch = 0
        progress_bar = tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), desc="Training")
        progress_bar.set_description(f"Epoch {epoch+1}")

        if self.config.micro_batch_size is not None:
            accumulation_steps = self.config.batch_size // self.config.micro_batch_size
        else:
            accumulation_steps = 1

        for step, batch in progress_bar:
            lr = batch['lr'].to(self.device)
            hr = batch['hr'].to(self.device)

            self.current_iters = epoch * len(self.train_dataloader) + step

            #usm_hr = USMSharp(hr)

            # Forward pass
            tt = torch.randint(
                    0, self.base_diffusion.num_timesteps,
                    size=(hr.shape[0],),
                    device=self.device,
                    )

            if self.autoencoder:
                noise_chn = self.config.autoencoder.params.latent_channels
                latent_downsamping_sf = 2 ** (len(self.config.autoencoder.params.channels) - 1)
                latent_resolution = hr.shape[-1] // latent_downsamping_sf
            else:
                noise_chn = hr.shape[1]
                latent_downsamping_sf = 2 ** 0
                latent_resolution = hr.shape[-1] // latent_downsamping_sf

            noise = torch.randn(
                size=(hr.shape[0], noise_chn,) + (latent_resolution,) * 2,
                device=hr.device,
            )


            compute_losses = functools.partial(
                self.base_diffusion.training_losses,
                self.model,
                hr,
                lr[:,2:3,:,:] if self.config.dataset.name== 'SRGAN2_5dDataSet' else  lr,
                tt,
                first_stage_model=self.autoencoder,
                model_kwargs={'lq':lr,},
                noise=noise,
            )

            losses, z0_pred, z_t = self.backward_step(compute_losses, micro_data=None, num_grad_accumulate=1, tt=tt)


            if (step+1) % accumulation_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()

                self.model.zero_grad()

            #self.update_ema_model()
            losses_epoch+=losses['loss'].mean().item()

            metric_dict = {'loss': losses_epoch/(step+1)}

            progress_bar.set_postfix(metric_dict)
        wandb.log(metric_dict,step=epoch)


    def load_autoencoder (self, path:str) -> None:
        """
        Loads the pretrained autoencoder model from the specified path.
        :param path: The path to the pretrained autoencoder weights.
        :return: None
        """
        if self.config.autoencoder.weights is not None:
            self.autoencoder = AutoencoderKL(**self.config.autoencoder.params._to_dict())
            self.autoencoder.load_state_dict(torch.load(path))
            self.autoencoder.to(self.device)
            self.autoencoder.eval()
        else:
            self.autoencoder = None

    def _validate_epoch(self, epoch:int, *args, **kwargs) -> None:
        """
        Validates the model for one epoch.
        :param epoch: The current epoch number.
        :param args:
        :param kwargs:
        :return: None
        """
        #if self.rank == 0:
         #   if self.configs.train.use_ema_val:
         #       self.reload_ema_model()
         #       self.ema_model.eval()
         #   else:
        self.model.eval()

        save_val_epoch = len(self.val_dataloader)//5

        sum_loss = 0
        sum_psnr = 0
        sum_lpips = 0
        sum_ssim = 0

        lr_images = []
        hr_images = []
        sr_images = []

        indices = np.linspace(
                0,
                self.base_diffusion.num_timesteps,
                self.base_diffusion.num_timesteps if self.base_diffusion.num_timesteps < 5 else 4,
                endpoint=False,
                dtype=np.int64,
                ).tolist()
        if not (self.base_diffusion.num_timesteps-1) in indices:
            indices.append(self.base_diffusion.num_timesteps-1)

        #batch_size = self.configs.train.batch[1]
        #num_iters_epoch = math.ceil(len(self.datasets[phase]) / batch_size)
        #mean_psnr = mean_lpips = 0
        progessbar = tqdm(enumerate(self.val_dataloader), total=len(self.val_dataloader), desc="Validation")

        for step, batch in progessbar:
            if 'hr' in batch:
                im_lq, im_gt = batch['lr'].to(self.device), batch['hr'].to(self.device)
            else:
                im_lq = batch['lr'].to(self.device)
            num_iters = 0

            if self.config.model.params.cond_lq:
                model_kwargs = {'lq':batch['lr'].to(self.device),}
                if 'mask' in batch:
                    model_kwargs['mask'] = batch['mask']
            else:
                model_kwargs = None

            tt = torch.tensor(
                    [self.base_diffusion.num_timesteps, ]*im_lq.shape[0],
                    dtype=torch.int64,
                    ).to(self.device)

            for sample in self.base_diffusion.p_sample_loop_progressive(
                    y=im_lq[:,2:3,:,:] if self.config.dataset.name== 'SRGAN2_5dDataSet' else  im_lq,
                    model=self.model,
                    first_stage_model=self.autoencoder,
                    noise=None,
                    clip_denoised=True if self.autoencoder is None else False,
                    model_kwargs=model_kwargs,
                    device=self.device,
                    progress=False,
                    ):

                sample_decode = {}
                if num_iters in indices:
                    for key, value in sample.items():
                        if key in ['sample', ]:
                            sample_decode[key] = self.base_diffusion.decode_first_stage(
                                    value,
                                    self.autoencoder,
                                    ).clamp(0, 1.0)
                    im_sr_progress = sample_decode['sample']

                    if num_iters + 1 == 1:
                        im_sr_all = im_sr_progress
                    else:
                        im_sr_all = torch.cat((im_sr_all, im_sr_progress), dim=1)
                num_iters += 1
                tt -= 1

            sum_loss += torch.nn.functional.mse_loss(im_sr_progress, im_gt).item()

            if (step) % save_val_epoch == 0:
                lr_images.append(im_lq)
                hr_images.append(im_gt)
                sr_images.append(im_sr_progress)

            if 'hr' in batch:
                sum_psnr += self.psnr(im_sr_progress, im_gt).item()
                sum_ssim += self.ssim(im_sr_progress, im_gt).item()
            else:
                sum_psnr += 0
                sum_ssim += 0

            metric_dict = {'loss': sum_loss/(step+1),
                           'psnr': sum_psnr/(step+1),
                           'ssim': sum_ssim/(step+1)}

            progessbar.set_postfix(metric_dict)

        wandb.log(metric_dict, step=epoch)
        self.save_image(epoch, lr_images, hr_images, sr_images)


        #self.logger.info("="*100)

        #if not (self.configs.train.use_ema_val and hasattr(self.configs.train, 'ema_rate')):
         #   self.model.train()

    def _init_models(self, *args, **kwargs) -> None:
        """
        Initializes the model for training.
        :param args:
        :param kwargs:
        :return: None
        """
        params = self.config.model.params._to_dict()
        model = UNetModelSwin(**params).to(self.device)
        self.model = model

        # EMA
        if self.config.train.use_ema:
            self.ema_model = deepcopy(model)
            self.ema_state = OrderedDict(
                {key: deepcopy(value.data) for key, value in self.model.state_dict().items()}
            )
            self.ema_ignore_keys = [x for x in self.ema_state.keys() if ('running_' in x or 'num_batches_tracked' in x)]

        # Get pretrained autoencoder
        self.load_autoencoder(self.config.autoencoder.weights)


        # LPIPS metric
        self.lpips = monai.losses.PerceptualLoss(spatial_dims=self.config.spatial_dims,network_type='vgg',).to(self.device)

        self.lpips_loss = monai.losses.PerceptualLoss(spatial_dims=self.config.spatial_dims,network_type='vgg',).to(self.device)


        # Diffuson Model
        self.base_diffusion = create_gaussian_diffusion(**self.config.diffusion.params._to_dict())

    def _init_schedulers(self) -> None:
        """
        Initializes the learning rate scheduler for the optimizer.
        :return: None
        """
        if self.config.train.lr_schedule == 'cosin':
            self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer=self.optimizer,
                T_max=self.config.train.iterations - self.config.train.warmup_iterations,
                eta_min=self.config.train.lr_min,
            )

    def init_losses(self, *args, **kwargs)-> None:
        """
        Initializes the loss functions for the model.
        :param args:
        :param kwargs:
        :return: None
        """
        pass

    def print_model_info(self) -> None:
        """
        Prints the number of parameters in the model.
        :return: None
        """
        num_params = util_net.calculate_parameters(self.model) / 1000 ** 2
        print(f"Number of parameters: {num_params:.2f}M")

    @torch.no_grad()
    def update_ema_model(self)-> None:
        """
        Updates the Exponential Moving Average (EMA) of the model parameters.
        :return: None
        """
        source_state = self.model.state_dict()
        rate = self.ema_rate
        for key, value in self.ema_state.items():
            if key in self.ema_ignore_keys:
                self.ema_state[key] = source_state[key]
            else:
                self.ema_state[key].mul_(rate).add_(source_state[key].detach().data, alpha=1 - rate)

    def init_metrics(self)-> None:
        """
        Initializes the metrics used for evaluation during training.
        :return: None
        """
        self.psnr = monai.metrics.PSNRMetric(max_val=1)
        self.ssim= monai.metrics.SSIMMetric(spatial_dims=self.config.spatial_dims)

    def save_image(self, epoch:int, input_images:list[torch.Tensor], images:list[torch.Tensor], reconstructions:list[torch.Tensor]) -> None:
        """
        Saves the input images, original images, and reconstructions as a grid of images.
        :param epoch: current epoch number for naming the saved image.
        :param input_images: input images to be displayed.
        :param images: images to be compared against the reconstructions.
        :param reconstructions: reconstructions generated by the model.
        :return: None
        """
        fig, ax = plt.subplots(len(images), 3, figsize=(10, 20))

        for i, (input_image, reconstruction,image) in enumerate(zip(input_images, reconstructions, images)):

            input_image = input_image.cpu()
            image = image.cpu()
            reconstruction = reconstruction.cpu()

            if len(image.shape) == 5:
                image = image[0, 0]
                reconstruction = reconstruction[0, 0]
                input_image = input_image[0, 0]
            elif len(image.shape) == 4:
                image = image[0]
                reconstruction = reconstruction[0]
                input_image = input_image[0]

            ax[i, 0].imshow(input_image[input_image.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 0].set_title("Input Image")
            ax[i, 0].axis("off")
            ax[i, 1].imshow(reconstruction[reconstruction.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 1].set_title("Reconstruction")
            ax[i, 1].axis("off")
            ax[i, 2].imshow(image[image.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 2].set_title("Original Image")
            ax[i, 2].axis("off")

        fig.tight_layout()
        fig.savefig(join(self.img_path, f"reconstruction_{epoch}.png"))
        plt.clf()


if __name__ == '__main__':

    # Set resource limits for file descriptors
    import resource

    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))

    trainer = ResShiftTrainer('config/train/config_resshift.yaml')
    trainer.train()