from os.path import join
from typing import Any
import monai
import numpy as np
import torch
import wandb
from matplotlib import pyplot as plt
from torch import nn, optim
from tqdm import tqdm

from ABC.trainier import Trainer
from model.RealESRGAN.discriminator_unet import discriminator_for_unet
from model.RealESRGAN.ema import ModelEMA
from model.RealESRGAN.feature_loss import FeatureLoss
from model.RealESRGAN.imgproc import USMSharp
from model.RealESRGAN.rrdbnet import rrdbnet_x2, rrdbnet_x3, rrdbnet_x4
from model.RealESRGAN.xinntao_esrgan import RRDBNet
from utils import fit_state_dict


class ESRGANTrainer(Trainer):
    """
    Trainer for ESRGAN model, inheriting from the base Trainer class.
    """
    def __init__(self, config) -> None:
        super().__init__(config)
        self._init_models()
        self._init_optimizers()
        self._init_dataloaders()
        self._init_scalers()
        self.init_losses()
        self.best_val_loss = np.inf
        self.best_ssim = 0
        self.best_feature_loss = np.inf


    def _init_optimizers(self, *args, **kwargs) -> None:
        """
        Initialize the optimizers for the generator and discriminator.
        :param args:
        :param kwargs:
        :return: None
        """
        self.g_optimizer = self.get_g_optimizer(self.config.solver.g.optim.lr_psnr)
        self.d_optimizer = self.get_d_optimizer()

    def _init_scheduler(self,total_iters):
        """
        Initialize the learning rate schedulers for the generator and discriminator.
        :param total_iters:
        :return: None
        """
        self.g_lr_scheduler = self.get_g_lr_scheduler(total_iters)
        self.d_lr_scheduler = self.get_d_lr_scheduler(total_iters)

    def _init_scalers(self, *args, **kwargs) -> None:
        """
        Initialize the gradient scaler for mixed precision training.
        :param args:
        :param kwargs:
        :return: None
        """
        self.scaler =  torch.amp.GradScaler(device=self.device)

    def train(self, *args, **kwargs) -> None:
        """
        Main training loop for the ESRGAN model.
        :param args:
        :param kwargs:
        :return: None
        """
        num_epochs = self.config.n_epochs
        warmup = self.config.warm_up_n_epochs
        self.g_optimizer = self.get_g_optimizer(self.config.solver.g.optim.lr_gan)
        self._init_scheduler(warmup)
        start_gan_first_time = True

        for epoch in range(num_epochs):
            if epoch < warmup:
                self._train_gen_epoch(epoch)
                self._validate_epoch(epoch,mode='psnr')
            else:
                if start_gan_first_time:
                    self.g_optimizer = self.get_g_optimizer(self.config.solver.g.optim.lr_gan)
                    self._init_scheduler(num_epochs - warmup)
                    start_gan_first_time = False
                self._train_epoch(epoch)
                self._validate_epoch(epoch,mode='gan')

            if (epoch+1) % 20 == 0:
                torch.save(self.g_model.state_dict(), join(self.model_path, f"esrgan_gen_epoch_{epoch}.pth"))
            torch.save(self.g_model.state_dict(), join(self.model_path, f"esrgan_gen_end.pth"))

            torch.save(self.ema.state_dict(), join(self.model_path, "end_ema_generator.pth"))

    def _init_models(self, *args, **kwargs) -> None:
        """
        Init models for ESRGAN training.
        :param args:
        :param kwargs:
        :return: None
        """

        self.g_model = self.get_g_model()
        self.load_checkpoint(self.g_model,self.config.model.g.checkpoint)
        self.d_model = self.get_d_model()
        self.ema = ModelEMA(self.g_model)
        if self.config.spatial_dims == 2:
            radius = 50
        else:
            radius = [9,9,9]
        self.usm_sharpener = USMSharp(radius=radius,spatial_dims=self.config.spatial_dims).to(self.device)

    def init_losses(self, *args, **kwargs) -> None:
        """
        Initialize the loss functions for ESRGAN training.
        :param args:
        :param kwargs:
        :return: None
        """

        self.percerptual_loss = monai.losses.PerceptualLoss(spatial_dims=self.config.spatial_dims,
                                                            network_type='radimagenet_resnet50').to(self.device)
        self.pixel_criterion = self.get_loss(self.config.loss.pixel.type)
        self.pixel_weight = self.config.loss.pixel.weight
        if self.config.spatial_dims == 2:
            self.feature_criterion = monai.losses.PerceptualLoss(spatial_dims=self.config.spatial_dims,
                                                                network_type='radimagenet_resnet50').to(self.device)
            #self.feature_criterion = self.get_loss(self.config.loss.feature.type)
        else:
            self.feature_criterion = monai.losses.PerceptualLoss(spatial_dims=self.config.spatial_dims,
                                                            network_type=self.config.loss_model_type,
                                                                 is_fake_3d=False).to(self.device)
        self.feature_weight = self.config.loss.feature.layer_weight_dict
        self.feature_normalize = self.config.loss.feature.normalize
        self.adv_loss_weight = self.config.loss.adv.weight
        self.adv_criterion = self.get_loss(self.config.loss.adv.type)
        self.ssim_criterion = monai.losses.SSIMLoss(spatial_dims=self.config.spatial_dims).to(self.device)
        self.ssim_weight = self.config.loss.ssim.weight

    def _train_gen_epoch(self, epoch:int) -> None:
        """
        Train the generator model for one epoch.
        :param epoch: int, current epoch number
        :return: None
        """
        self.g_model.train()
        pixel_loss_epoch = 0
        ssim_epoch = 0

        if self.config.micro_batch_size is not None:
            accumulation_steps = self.config.batch_size // self.config.micro_batch_size
        else:
            accumulation_steps = 1

        progress_bar = tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), desc="Training Epoch",
                            ncols=120)

        for step, batch in progress_bar:

            # Initialize the generator gradient
            hr = batch['hr'].to(self.device)
            lr = batch['lr'].to(self.device)
            usm_hr = hr
            usm_hr = self.usm_sharpener(usm_hr).to(device=self.device)

            self.g_optimizer.zero_grad()

            # Mixed precision training
            with torch.amp.autocast(device_type='cuda'):
                sr = self.g_model(lr)
                loss = self.pixel_weight * self.pixel_criterion(sr, usm_hr)
               # feature_loss = self.percerptual_loss(sr, usm_hr) *0.001

                #ssim_loss = self.ssim_weight * self.ssim_criterion(sr, usm_hr)
                #loss +=feature_loss

            # Backpropagation
            self.scaler.scale(loss).backward()

            ssim = monai.metrics.SSIMMetric(spatial_dims=self.config.spatial_dims)(sr, usm_hr).mean()

            if (step + 1) % accumulation_steps == 0:
                # update generator weights
                self.scaler.step(self.g_optimizer)
                self.scaler.update()


            # update exponential average model weights
            #self.ema.update(self.g_model)

            # Statistical loss value for terminal data output
            pixel_loss_epoch += loss.item()
            ssim_epoch += ssim.item()
            #feature_loss_epoch += feature_loss.item()

            losses_dict = {
                " Pixel Loss": pixel_loss_epoch / (step + 1),
                " SSIM": ssim_epoch / (step + 1),
                #"Val Feature Loss": feature_loss_epoch / (step + 1),
            }

            progress_bar.set_postfix(losses_dict)
        if self.config.use_wandb:
            wandb.log(losses_dict, step=epoch)
        # update g lr
        self.g_lr_scheduler.step()

        # update attributes for ema model
        self.ema.update_attr(self.g_model)

    def _train_epoch(self, epoch:int)-> None:
        """
        Train the ESRGAN model for one epoch.
        :param epoch: int, current epoch number
        :return: None
        """

        pixel_loss_epoch = 0
        feature_loss_epoch = 0
        adv_loss_epoch = 0
        d_gt_prob_epoch = 0
        d_sr_prob_epoch = 0
        d_loss_epoch = 0

        if self.config.micro_batch_size is not None:
            accumulation_steps = self.config.batch_size // self.config.micro_batch_size
        else:
            accumulation_steps = 1

        self.g_model.train()
        self.d_model.train()

        progress_bar = tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), desc="Training Epoch",
                            ncols=180)
        for step, batch in progress_bar:

            hr = batch['hr'].to(device=self.device)
            usm_hr = hr
            usm_hr = self.usm_sharpener(usm_hr).to(device=self.device)
            lr = batch['lr'].to(device=self.device)

            # Set the real sample label to 1, and the false sample label to 0
            if self.config.spatial_dims == 2:
                batch_size, _, height, width = hr.shape
                real_label = torch.full([batch_size, 1, height, width], 1.0, dtype=torch.float16, device=self.device)
                fake_label = torch.full([batch_size, 1, height, width], 0.0, dtype=torch.float16, device=self.device)
            elif self.config.spatial_dims == 3:
                batch_size, _, depth, height, width = hr.shape
                real_label = torch.full([batch_size, 1, depth, height, width], 1.0, dtype=torch.float16, device=self.device)
                fake_label = torch.full([batch_size, 1, depth, height, width], 0.0, dtype=torch.float16, device=self.device)
            else :
                raise NotImplementedError(f"spatial dims {self.config.spatial_dims} is not implemented.")

            # Start training the generator model
            # Initialize generator model gradients
            self.g_optimizer.zero_grad()

            # During generator training, turn off discriminator backpropagation
            for d_parameters in self.d_model.parameters():
                d_parameters.requires_grad = False

            # Calculate the perceptual loss of the generator, mainly including pixel loss, feature loss and adversarial loss
            # Mixed precision training
            with torch.amp.autocast(device_type='cuda'):
                # Use the generator model to generate fake samples
                sr = self.g_model(lr)
                pixel_loss = self.pixel_weight * self.pixel_criterion(sr, usm_hr)*0.3
                feature_loss = self.feature_criterion(sr, usm_hr)
                adv_loss = self.adv_loss_weight * self.adv_criterion(self.d_model(sr), real_label)
                # Calculate the generator total loss value
                g_loss = pixel_loss + feature_loss + adv_loss
            # Call the gradient scaling function in the mixed precision API to
            # bp the gradient information of the fake samples
            self.scaler.scale(g_loss).backward()
            # Encourage the generator to generate higher quality fake samples, making it easier to fool the discriminator
            if (step + 1) % accumulation_steps == 0:
                self.scaler.step(self.g_optimizer)
                self.scaler.update()
            # Finish training the generator model

            # Start training the discriminator model
            # Initialize the discriminator model gradients
            self.d_optimizer.zero_grad()

            # During discriminator model training, enable discriminator model backpropagation
            for d_parameters in self.d_model.parameters():
                d_parameters.requires_grad = True

            # Calculate the classification score of the discriminator model for real samples
            with torch.amp.autocast(device_type='cuda'):
                gt_output = self.d_model(hr)
                d_loss_gt = self.adv_criterion(gt_output, real_label)
            # Call the gradient scaling function in the mixed precision API to
            # bp the gradient information of the fake samples
            self.scaler.scale(d_loss_gt).backward()

            # Calculate the classification score of the discriminator model for fake samples
            with torch.amp.autocast(device_type='cuda'):
                sr_output = self.d_model(sr.detach().clone())
                d_loss_sr = self.adv_criterion(sr_output, fake_label)
            # Calculate the total discriminator loss value
            d_loss = d_loss_gt + d_loss_sr

            # Call the gradient scaling function in the mixed precision API to
            # bp the gradient information of the fake samples
            self.scaler.scale(d_loss_sr).backward()
            # Improve the discriminator model's ability to classify real and fake samples
            if (step + 1) % accumulation_steps == 0:
                self.scaler.step(self.d_optimizer)
                self.scaler.update()

            # Finish training the discriminator model

            # update exponential average model weights
            self.ema.update(self.g_model)

            # Calculate the score of the discriminator on real samples and fake samples,
            # the score of real samples is close to 1, and the score of fake samples is close to 0
            d_gt_prob = torch.sigmoid_(torch.mean(gt_output.detach()))
            d_sr_prob = torch.sigmoid_(torch.mean(sr_output.detach()))

            pixel_loss_epoch += pixel_loss.item()
            feature_loss_epoch += feature_loss.item()
            adv_loss_epoch += adv_loss.item()
            d_gt_prob_epoch += d_gt_prob.item()
            d_sr_prob_epoch += d_sr_prob.item()
            d_loss_epoch += d_loss.item()

            # Statistical accuracy and loss value for terminal data output
            losses_dict = {
                "pixel_loss": pixel_loss_epoch / (step + 1),
                "feature_loss": feature_loss_epoch / (step + 1),
                "adv_loss": adv_loss_epoch / (step + 1),
                "d_gt_prob": d_gt_prob_epoch / (step + 1),
                "d_sr_prob": d_sr_prob_epoch / (step + 1),
                'd_loss': d_loss_epoch / (step + 1)
            }

            progress_bar.set_postfix(losses_dict)

        if self.config.use_wandb:
            wandb.log(losses_dict, step=epoch)

        # update g lr
        self.g_lr_scheduler.step()
        self.d_lr_scheduler.step()

        # update attributes for ema model
        self.ema.update_attr(self.g_model)

    def _validate_epoch(self, epoch:int ,mode:str='psnr') -> None:
        """
        Validate the ESRGAN model for one epoch.
        :param epoch: int, current epoch number
        :param mode: str, validation mode, either 'psnr' or 'gan'
        :return: None
        """
        self.g_model.eval()
        val_loss = 0
        val_ssim = 0
        val_psnr = 0
        val_feature_loss = 0
        val_imgs = []
        val_input_imgs = []
        val_sharped_imgs = []
        val_reconstructions = []

        save_img_epoch = len(self.val_dataloader) // 5

        progress_bar = tqdm(enumerate(self.val_dataloader), total=len(self.val_dataloader), desc="Validation Epoch",
                            ncols=100)

        with torch.no_grad():
            for val_step, batch in progress_bar:
                images = batch["hr"].to(self.device)
                lr = batch["lr"].to(self.device)
                sharped_images = self.usm_sharpener(images).to(self.device)

                reconstruction= self.g_model(lr)
                recons_loss = self.pixel_criterion(reconstruction, images)
                val_loss += recons_loss.item()
                val_psnr += monai.metrics.PSNRMetric(max_val=1)(reconstruction, images).item()
                val_ssim += monai.metrics.SSIMMetric(spatial_dims=self.config.spatial_dims)(reconstruction, images).item()
                val_feature_loss += self.feature_criterion(reconstruction, images).item()

                if val_step % save_img_epoch == 0:
                    val_input_imgs.append(lr)
                    val_sharped_imgs.append(sharped_images)
                    val_imgs.append(images)
                    val_reconstructions.append(reconstruction)

                metric_dict = {
                    "val_feature_loss": val_feature_loss / (val_step + 1),
                    "val loss": val_loss / (val_step + 1),
                    "Val psnr": val_psnr / (val_step + 1),
                    "Val ssim": val_ssim / (val_step + 1),
                }

                progress_bar.set_postfix(metric_dict)


        print(f"epoch {epoch + 1} val loss: {val_loss/(val_step+1):.4f}")
        print(f"epoch {epoch + 1} val psnr: {val_psnr/(val_step+1):.4f}")
        print(f"epoch {epoch + 1} val ssim: {val_ssim/(val_step+1):.4f}")

        if self.config.use_wandb:
            wandb.log(metric_dict, step=epoch)

        self._compare_gt_img_to_reconstruct_img(epoch, val_input_imgs, val_imgs, val_reconstructions, val_sharped_imgs)

        if mode == 'psnr':
            if metric_dict['Val ssim'] > self.best_ssim:
                self.best_ssim = metric_dict['Val ssim']
                torch.save(self.g_model.state_dict(), join(self.model_path, mode+"_generator.pth"))
                #torch.save(self.d_model.state_dict(), join(self.model_path, "discriminator.pth"))
        else:
            if metric_dict["val_feature_loss"] < self.best_feature_loss:
                self.best_val_loss = metric_dict["val_feature_loss"]
                torch.save(self.g_model.state_dict(), join(self.model_path, mode+"feature_generator.pth"))
                torch.save(self.ema.state_dict(), join(self.model_path, mode+"feature_ema_generator.pth"))

    def get_loss(self, loss_type: str) -> Any:
        if loss_type not in ["l1_loss", "l2_loss", "feature_loss", "bce_with_logits_loss"]:
            raise NotImplementedError(
                f"Loss type {loss_type} is not implemented. Only support [`l1_loss`, `l2_loss`, `feature_loss`, `bce_with_logits_loss`].")

        if loss_type == "l1_loss":
            criterion = nn.L1Loss()
        elif loss_type == "l2_loss":
            criterion = nn.MSELoss()
        elif loss_type == "feature_loss":
            criterion = FeatureLoss(
                self.config.loss.feature.arch_name,
                self.config.loss.feature.layer_weight_dict._to_dict(),
                self.config.loss.feature.normalize,
            )
        else:
            criterion = nn.BCEWithLogitsLoss()

        criterion = criterion.to(device=self.device)
        return criterion

    def load_gen_weights(self, path):
        self.g_model.load_state_dict(torch.load(path))

    def get_g_model(self):

        model_g_type = self.config.model.g.type
        if model_g_type == "rrdbnet_x1":
            g_model = RRDBNet(num_in_ch=self.config.model.g.in_channels,
                              num_out_ch=self.config.model.g.out_channels,
                            scale=self.config.upscale_factor,
                                        num_feat=self.config.model.g.channels,
                                        num_block=self.config.model.g.num_rrdb,
                                        num_grow_ch=self.config.model.g.growth_channels,
                              spatial_dims=self.config.spatial_dims)
            #g_model = rrdbnet_x1(in_channels=self.config.model.g.in_channels,
            #                        out_channels=self.config.model.g.out_channels,
            #                        channels=self.config.model.g.channels,
            #                        growth_channels=self.config.model.g.growth_channels,
            #                        num_rrdb=self.config.model.g.num_rrdb)
        elif model_g_type == "rrdbnet_x2":
            g_model = rrdbnet_x2(in_channels=self.config.model.g.in_channels,
                                    out_channels=self.config.model.g.out_channels,
                                    channels=self.config.model.g.channels,
                                    growth_channels=self.config.model.g.growth_channels,
                                    num_rrdb=self.config.model.g.num_rrdb)
        elif model_g_type == "rrdbnet_x3":
            g_model = rrdbnet_x3(in_channels=self.config.model.g.in_channels,
                                    out_channels=self.config.model.g.out_channels,
                                    channels=self.config.model.g.channels,
                                    growth_channels=self.config.model.g.growth_channels,
                                    num_rrdb=self.config.model.g.num_rrdb)
        elif model_g_type == "rrdbnet_x4":
            g_model = rrdbnet_x4(in_channels=self.config.model.g.in_channels,
                                    out_channels=self.config.model.g.out_channels,
                                    channels=self.config.model.g.channels,
                                    growth_channels=self.config.model.g.growth_channels,
                                    num_rrdb=self.config.model.g.num_rrdb)
        else:
            raise NotImplementedError(f"Model type `{model_g_type}` is not implemented.")

        if self.config.weights.pretrained:
            pre_trained_weights_dict = torch.load(self.config.weights.path)['params_ema']
            g_model_state_dict = g_model.state_dict()

            new_state_dict = fit_state_dict(pre_trained_weights_dict, g_model_state_dict)
            g_model_state_dict.update(new_state_dict)
            g_model.load_state_dict(g_model_state_dict)


        g_model = g_model.to(self.device)

        return g_model


    def get_d_model(self) -> nn.Module:
        """
        Get the discriminator model based on the configuration.
        :return: nn.Module, the discriminator model
        """
        model_d_type = self.config.model.d.type
        if model_d_type == "discriminator_for_unet":
            d_model = discriminator_for_unet( spatial_dims=self.config.spatial_dims,
                                              in_channels=self.config.model.d.in_channels,
                                             out_channels=self.config.model.d.out_channels,
                                             channels=self.config.model.d.channels,
                                             upsample_method= self.config.model.d.upsample_method)
        else:
            raise NotImplementedError(f"Model type `{model_d_type}` is not implemented.")
        return d_model.to(self.device)


    def get_g_optimizer(self,lr:float) -> optim.Optimizer:
        """
        Get the optimizer for the generator model based on the configuration.
        :param lr: float, learning rate for the optimizer
        :return: optim.Optimizer, the optimizer for the generator model
        """

        optim_type = self.config.solver.g.optim.type
        if optim_type not in ["adam"]:
            raise NotImplementedError(f"G optimizer {optim_type} is not implemented. Only support `adam`.")

        g_optimizer = optim.Adam(self.g_model.parameters(),
                                 lr=lr,
                                 betas=self.config.solver.g.optim.betas)

        return g_optimizer


    def get_d_optimizer(self)-> optim.Optimizer:
        """
        Get the optimizer for the discriminator model based on the configuration.
        :return: optim.Optimizer, the optimizer for the discriminator model
        """
        optim_type = self.config.solver.d.optim.type

        if optim_type not in ["adam"]:
            raise NotImplementedError(f"D optimizer {optim_type} is not implemented. Only support `adam`.")

        d_optimizer = optim.Adam(self.d_model.parameters(),
                                 lr=self.config.solver.d.optim.lr,
                                 betas=self.config.solver.d.optim.betas)
        return d_optimizer


    def get_g_lr_scheduler(self,total_iters:int)-> optim.lr_scheduler.LRScheduler:
        """
        Get the learning rate scheduler for the generator model based on the configuration.
        :param total_iters: int, total number of iterations for the training
        :return: optim.lr_scheduler.LRScheduler, the learning rate scheduler for the generator model
        """

        lr_scheduler_type = self.config.solver.g.lr_scheduler.type
        if lr_scheduler_type not in ["step_lr", "multistep_lr", "constant"]:
            raise NotImplementedError(
                f"G scheduler {lr_scheduler_type} is not implemented. Only support [`step_lr`, `multistep_lr`, `constant`].")

        if lr_scheduler_type == "step_lr":
            g_lr_scheduler = optim.lr_scheduler.StepLR(
                self.g_optimizer,
                step_size=self.config.solver.g.lr_scheduler.step_size,
                gamma=self.config.solver.g.lr_scheduler.gamma)
        elif lr_scheduler_type == "multistep_lr":
            g_lr_scheduler = optim.lr_scheduler.MultiStepLR(
                self.g_optimizer,
                milestones=self.config.solver.g.lr_scheduler.milestones,
                gamma=self.config.solver.g.lr_scheduler.gamma)
        else:
            g_lr_scheduler = optim.lr_scheduler.ConstantLR(
                self.g_optimizer,
                factor=self.config.solver.g.lr_scheduler.factor,
                total_iters=total_iters)
        return g_lr_scheduler


    def get_d_lr_scheduler(self,total_iters:int) -> optim.lr_scheduler.LRScheduler:
        """
        Get the learning rate scheduler for the discriminator model based on the configuration.
        :param total_iters: int, total number of iterations for the training
        :return: optim.lr_scheduler.LRScheduler, the learning rate scheduler for the discriminator model
        """

        lr_scheduler_type = self.config.solver.d.lr_scheduler.type
        if lr_scheduler_type not in ["step_lr", "multistep_lr", "constant"]:
            raise NotImplementedError(
                f"G scheduler {lr_scheduler_type} is not implemented. Only support [`step_lr`, `multistep_lr`, `constant`].")

        if lr_scheduler_type == "step_lr":
            d_lr_scheduler = optim.lr_scheduler.StepLR(
                self.d_optimizer,
                step_size=self.config.solver.d.lr_scheduler.step_size,
                gamma=self.config.solver.d.lr_scheduler.gamma)
        elif lr_scheduler_type == "multistep_lr":
            d_lr_scheduler = optim.lr_scheduler.MultiStepLR(
                self.d_optimizer,
                milestones=self.config.solver.d.lr_scheduler.milestones,
                gamma=self.config.solver.d.lr_scheduler.gamma)
        else:
            d_lr_scheduler = optim.lr_scheduler.ConstantLR(
                self.d_optimizer,
                factor=self.config.solver.d.lr_scheduler.factor,
                total_iters=total_iters)

        return d_lr_scheduler


    def _compare_gt_img_to_reconstruct_img(self, epoch,
                     input_images:list[torch.Tensor],
                     images:list[torch.Tensor],
                     reconstructions:list[torch.Tensor],
                     usm_images:list[torch.Tensor]):
        """
        Save images for visualization during training.
        :param epoch: int, current epoch number
        :param input_images: list[torch.Tensor], list of input images
        :param images: list[torch.Tensor], list of original images
        :param reconstructions: list[torch.Tensor], list of reconstructed images
        :param usm_images: list[torch.Tensor], list of USM sharpened images
        :return: None
        """
        fig, ax = plt.subplots(len(images), 4, figsize=(10, 20))

        for i, (input_image, reconstruction, usm_image,image) in enumerate(zip(input_images, reconstructions, usm_images, images)):

            input_image = input_image.cpu()
            usm_images = usm_image.cpu()
            image = image.cpu()
            reconstruction = reconstruction.cpu()

            if len(image.shape) == 5:
                image = image[0, 0]
                reconstruction = reconstruction[0, 0]
                usm_image = usm_images[0, 0]
                input_image = input_image[0, 0]
            elif len(image.shape) == 4:
                image = image[0]
                reconstruction = reconstruction[0]
                usm_image = usm_images[0]
                input_image = input_image[0]

            if self.config.spatial_dims == 2:
                ax[i, 0].imshow(input_image[input_image.shape[0] // 2].cpu(), cmap="gray")
                ax[i, 0].set_title("Input Image")
                ax[i, 0].axis("off")
                ax[i, 1].imshow(reconstruction[reconstruction.shape[0] // 2].cpu(), cmap="gray")
                ax[i, 1].set_title("Reconstruction")
                ax[i, 1].axis("off")
                ax[i, 2].imshow(usm_image[usm_image.shape[0] // 2].cpu(), cmap="gray")
                ax[i, 2].set_title("USM Image")
                ax[i, 2].axis("off")
                ax[i, 3].imshow(image[image.shape[0] // 2].cpu(), cmap="gray")
                ax[i, 3].set_title("Original Image")
                ax[i, 3].axis("off")
            else :
                ax[i, 0].imshow(input_image[:,:,input_image.shape[-1] // 2].cpu(), cmap="gray")
                ax[i, 0].set_title("Input Image")
                ax[i, 0].axis("off")
                ax[i, 1].imshow(reconstruction[:,:,reconstruction.shape[-1] // 2].cpu(), cmap="gray")
                ax[i, 1].set_title("Reconstruction")
                ax[i, 1].axis("off")
                ax[i, 2].imshow(usm_image[:,:,usm_image.shape[-1] // 2].cpu(), cmap="gray")
                ax[i, 2].set_title("USM Image")
                ax[i, 2].axis("off")
                ax[i, 3].imshow(image[:,:,image.shape[-1] // 2].cpu(), cmap="gray")
                ax[i, 3].set_title("Original Image")
                ax[i, 3].axis("off")

        fig.tight_layout()
        fig.savefig(join(self.img_path, f"reconstruction_{epoch}.png"))
        plt.clf()

if __name__ == '__main__':

    # Set the maximum number of open file descriptors to 4096
    import resource

    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))

    trainer = ESRGANTrainer('config/config_real_esrgan.yaml')
    trainer.train()
