import os
from os.path import join
from typing import Any

import monai
import torch
import tqdm
import wandb
from matplotlib import pyplot as plt
from torch import nn, optim
from torch.cuda import amp
from torch.optim import lr_scheduler
from torch.optim.swa_utils import AveragedModel

from ABC.trainier import Trainer
from Datasets.srgan_dataset import SRGAN2dPatchesDataset
from model import SRGAN


class SRGANTrainer(Trainer):

    def __init__(self, config_path):
        super().__init__(config_path)
        self._init_models()
        self._init_dataloaders()
        self.init_losses()
        self._init_optimizers()
        self._init_scalers()
        self._init_scheduler()
        self.best_ssim = 0


    def _init_models(self):
        self.g_model, self.ema_g_model, self.d_model = self.__build_model()


    def _init_scalers(self):
        self.scaler = torch.amp.GradScaler(device=self.device)


    def init_losses(self):
        self.pixel_criterion, self.content_criterion, self.adversarial_criterion = self.__define_loss()
        self.monai_perceptual_loss = monai.losses.PerceptualLoss(spatial_dims=2,
                                                                 network_type="radimagenet_resnet50").to(self.device)

    def _init_optimizers(self):
        self.g_optimizer, self.d_optimizer = self.define_optimizer()

    def _init_scheduler(self):
        self.g_scheduler, self.d_scheduler = self.define_scheduler()


    def train(self):
        val_interval = 1

        pixel_weight = torch.Tensor(self.config.srgan.losses.pixel_loss.weight).to(self.device)
        feature_weight = torch.Tensor(self.config.srgan.losses.content_loss.weight).to(self.device)
        adversarial_weight = torch.Tensor(self.config.srgan.losses.adversarial_loss.weight).to(self.device)

        batch_size = self.config.micro_batch_size if self.config.micro_batch_size is not None else self.config.batch_size

        if self.config.srgan.d.name == "discriminator_for_vgg":
            real_label = torch.full([batch_size, 1], 1.0, dtype=torch.float, device=self.device)
            fake_label = torch.full([batch_size, 1], 0.0, dtype=torch.float, device=self.device)
        elif self.config.srgan.d.name  == "discriminator_for_unet":
            image_height = self.config.srgan.gt_image_size
            image_width = self.config.srgan.gt_image_size
            real_label = torch.full([batch_size, 1, image_height, image_width], 1.0, dtype=torch.float, device=self.device)
            fake_label = torch.full([batch_size, 1, image_height, image_width], 0.0, dtype=torch.float, device=self.device)
        else:
            raise ValueError(f"The `{self.config.srgan.d.name}` is not supported.")

        for epoch in range(self.config.n_epochs):
            if self.config.warm_up_n_epochs > 0 and epoch < self.config.warm_up_n_epochs:
                self._train_gen_epoch(epoch, pixel_weight)
            else:
                self._train_epoch(epoch, real_label, fake_label, pixel_weight, feature_weight, adversarial_weight)
            if (epoch + 1) % val_interval == 0:
                self._validate_epoch(epoch)

            if (epoch+1) % 20 == 0:
                torch.save(self.g_model.state_dict(), join(self.model_path, f"srgan_gen_epoch_{epoch}.pth"))
            torch.save(self.g_model.state_dict(), join(self.model_path, f"srgan_end.pth"))



    def _train_gen_epoch(self, epoch, pixel_weight):

        self.g_model.train()

        pixel_loss_epoch = 0
        loss_g_epoch = 0

        if self.config.micro_batch_size is not None:
            accumulation_steps = self.config.batch_size // self.config.micro_batch_size
        else:
            accumulation_steps = 1


        progress_bar = tqdm.tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), ncols=110)

        for step, batch in progress_bar:

            lr = batch['lr'].to(self.device)
            hr = batch['hr'].to(self.device)

            self.g_optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda'):
                sr = self.g_model(lr)
                pixel_loss = self.pixel_criterion(sr, hr)

                pixel_loss = torch.sum(torch.mul(pixel_weight, pixel_loss))
                g_loss = pixel_loss

            loss_g_epoch += g_loss.item()
            pixel_loss_epoch += pixel_loss.item()

            self.scaler.scale(g_loss).backward()

            if (step+1) % accumulation_steps == 0:
                self.scaler.step(self.g_optimizer)
                self.scaler.update()

            losses = {
                "loss_g_epoch": loss_g_epoch/(step+1),
            }

            progress_bar.set_postfix(losses)

        wandb.log(losses, step=epoch)


    def _train_epoch(self, epoch, real_label, fake_label, pixel_weight, feature_weight, adversarial_weight):
        self.d_model.train()
        self.g_model.train()

        loss_epoch = 0
        loss_g_epoch = 0
        loss_d_epoch = 0
        loss_pixel_epoch =0
        loss_feature_epoch = 0
        loss_adversarial_epoch = 0

        progress_bar = tqdm.tqdm(enumerate(self.train_dataloader), total=len(self.train_dataloader), ncols=110)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in progress_bar:

            lr = batch["lr"].to(self.device)
            hr = batch["hr"].to(self.device)

            for d_parameters in self.d_model.parameters():
                d_parameters.requires_grad = False

            self.g_model.zero_grad(set_to_none=True)

            with amp.autocast():
                sr = self.g_model(lr)
                pixel_loss = self.pixel_criterion(sr, hr)
                feature_loss = self.content_criterion(sr, hr)
                adversarial_loss = self.adversarial_criterion(self.d_model(sr), real_label)

                pixel_loss = torch.sum(torch.mul(pixel_weight, pixel_loss))
                feature_loss = torch.sum(torch.mul(feature_weight, feature_loss))
                adversarial_loss = torch.sum(torch.mul(adversarial_weight, adversarial_loss))

                g_loss = pixel_loss + feature_loss + adversarial_loss

            # backpropagation
            self.scaler.scale(g_loss).backward()
            self.scaler.step(self.g_optimizer)
            self.scaler.update()

            # start training the discriminator model
            # During discriminator model training, enable discriminator model backpropagation
            for d_parameters in self.d_model.parameters():
                d_parameters.requires_grad = True

            self.d_model.zero_grad(set_to_none=True)

            with amp.autocast():
                gt_output = self.d_model(hr)
                d_loss_gt = self.adversarial_criterion(gt_output, real_label)

            self.scaler.scale(d_loss_gt).backward()

            with amp.autocast():
                sr_output = self.d_model(sr.detach().clone())
                d_loss_sr = self.adversarial_criterion(sr_output, fake_label)

            self.scaler.scale(d_loss_sr).backward()

            d_loss = d_loss_gt + d_loss_sr
            self.scaler.step(self.d_optimizer)
            self.scaler.update()

            if self.config.srgan.ema.enabled:
                self.ema_g_model.update_parameters(self.g_model)


            loss_g_epoch += g_loss.item()
            loss_d_epoch += d_loss.item()
            loss_pixel_epoch += pixel_loss.item()
            loss_feature_epoch += feature_loss.item()
            loss_adversarial_epoch += adversarial_loss.item()

            losses = {
                "loss_g_epoch": loss_g_epoch/(step+1),
                "loss_feature": loss_feature_epoch/(step+1),
                "loss_d_epoch": loss_d_epoch/(step+1),
                "loss_pixel_epoch": loss_pixel_epoch/(step+1),
                "loss_adversarial_epoch": loss_adversarial_epoch/(step+1)
            }

            progress_bar.set_postfix(losses)

        self.d_scheduler.step()
        self.g_scheduler.step()

        wandb.log(losses, step=epoch)

    def _validate_epoch(self, epoch):

        #epoch += self.config.warm_up_n_epochs
        self.g_model.eval()

        progress_bar = tqdm.tqdm(enumerate(self.val_dataloader), total=len(self.val_dataloader), ncols=110)
        progress_bar.set_description(f"Validation Epoch {epoch}")

        psnr_epoch= 0
        ssim_epoch = 0
        pixel_loss_epoch = 0

        sr_images = []
        lr_images = []
        gt_images = []

        for step, batch in progress_bar:

            with torch.no_grad():
                # Load batches of data
                gt = batch["hr"].to(self.device)
                lr = batch["lr"].to(self.device)

                # Reasoning
                sr = self.g_model(lr)

                # Calculate the pixel loss
                pixel_loss = self.pixel_criterion(sr, gt)


                # Calculate the image sharpness evaluation index
                psnr = monai.metrics.PSNRMetric(max_val=1)(sr, gt)
                ssim = monai.metrics.SSIMMetric(spatial_dims=self.config.srgan.spatial_dims)(sr, gt)

                psnr_epoch += psnr.item()
                ssim_epoch += ssim.item()
                pixel_loss_epoch += pixel_loss.item()

                metrics = {
                    "psnr": psnr_epoch/(step+1),
                    "ssim": ssim_epoch/(step+1),
                    "pixel_loss": pixel_loss_epoch/(step+1),
                }

                if len(sr_images) <= 6:
                    sr_images.append(sr)
                    lr_images.append(lr)
                    gt_images.append(gt)

                progress_bar.set_postfix(metrics)

        if metrics['ssim'] > self.best_ssim:
            self.best_ssim = metrics['ssim']
            torch.save(self.g_model.state_dict(), join(self.model_path, "_generator.pth"))

        self._save_comparison_images(epoch, gt_images, lr_images, sr_images)
        wandb.log(metrics, step=epoch)


    def _save_comparison_images(self, epoch, gt_images, lr_images, sr_images):
        fig, ax = plt.subplots(len(gt_images), 4, figsize=(15, 20))

        for i, (gt, lr, sr) in enumerate(zip(gt_images, lr_images, sr_images)):
            if len(gt.shape) == 4:
                gt = gt[0]
                lr = lr[0]
                sr = sr[0]
            elif len(gt.shape) == 5:
                gt = gt[0, 0]
                lr = lr[0, 0]
                sr = sr[0, 0]

            ax[i, 0].imshow(gt[gt.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 0].axis("off")
            ax[i, 0].set_title("Ground Truth")

            ax[i, 1].imshow(lr[lr.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 1].axis("off")
            ax[i, 1].set_title("Low Resolution")

            ax[i, 2].imshow(sr[sr.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 2].axis("off")
            ax[i, 2].set_title("Super Resolution")

            ax[i, 3].imshow(sr[sr.shape[0] // 2].cpu() - gt[gt.shape[0] // 2].cpu(), cmap="gray")
            ax[i, 3].axis("off")
            ax[i, 3].set_title("Difference")

        fig.tight_layout()
        fig.savefig(join(self.img_path, f"comparison_{epoch}.png"))

    def __build_model(self) -> [nn.Module, nn.Module or Any, nn.Module]:
        g_model = SRGAN.__dict__[self.config.srgan.g.name](in_channels=self.config.srgan.g.in_channels,
                                                           out_channels=self.config.srgan.g.out_channels,
                                                           channels=self.config.srgan.g.channels,
                                                           num_rcb=self.config.srgan.g.num_rcb, )
        if self.config.srgan.g.checkpoint:
            g_model.load_state_dict(torch.load(self.config.srgan.g.checkpoint))

        d_model = SRGAN.__dict__[self.config.srgan.d.name](in_channels=self.config.srgan.d.in_channels,
                                                           out_channels=self.config.srgan.d.out_channels,
                                                           channels=self.config.srgan.d.channels, )

        g_model = g_model.to(self.device)
        d_model = d_model.to(self.device)

        if self.config.srgan.ema.enabled:
            # Generate an exponential average model based on a generator to stabilize model training
            ema_decay = self.config.srgan.ema.decay
            ema_avg_fn = lambda averaged_model_parameter, model_parameter, num_averaged: \
                (1 - ema_decay) * averaged_model_parameter + ema_decay * model_parameter
            ema_g_model = AveragedModel(g_model, device=self.device, avg_fn=ema_avg_fn)
        else:
            ema_g_model = None

        # compile model
        if self.config.srgan.g.compiled:
            g_model = torch.compile(g_model)
        if self.config.srgan.d.compiled:
            d_model = torch.compile(d_model)
        if self.config.srgan.ema.compiled and ema_g_model is not None:
            ema_g_model = torch.compile(ema_g_model)

        return g_model, ema_g_model, d_model

    def __define_loss(self):
        if self.config.srgan.losses.pixel_loss.name == "mseloss":
            pixel_criterion = nn.MSELoss()
        else:
            raise NotImplementedError(f"Loss {self.config.srgan.pixel_loss.name} is not implemented.")

        if self.config.srgan.losses.content_loss.name == "contentloss":
            content_criterion = SRGAN.ContentLoss(
                self.config.srgan.losses.content_loss.net_cfg_name,
                self.config.srgan.losses.content_loss.batch_norm,
                self.config.srgan.losses.content_loss.num_classes,
                self.config.srgan.losses.content_loss.model_weights_path,
                self.config.srgan.losses.content_loss.feature_nodes,
                self.config.srgan.losses.content_loss.feature_normalize_mean,
                self.config.srgan.losses.content_loss.feature_normalize_std,
            )
        else:
            raise NotImplementedError(f"Loss {self.config.srgan.losses.conten_loss.name} is not implemented.")

        if self.config.srgan.losses.adversarial_loss.name == "vanilla":
            adversarial_criterion = nn.BCEWithLogitsLoss()
        else:
            raise NotImplementedError(
                f"Loss {self.config.srgan.losses.adversarial_loss} is not implemented.")

        pixel_criterion = pixel_criterion.to(self.device)
        content_criterion = content_criterion.to(self.device)
        adversarial_criterion = adversarial_criterion.to(self.device)

        return pixel_criterion, content_criterion, adversarial_criterion

    def define_optimizer(self):
        if self.config.srgan.optim.name == "adam":
            g_optimizer = optim.Adam(params=self.g_model.parameters(),
                                    lr=self.config.srgan.optim.lr,
                                    betas=self.config.srgan.optim.betas,
                                    eps=self.config.srgan.optim.eps,
                                    weight_decay=self.config.srgan.optim.weight_decay)
            d_optimizer = optim.Adam(self.d_model.parameters(),
                                        self.config.srgan.optim.lr,
                                        self.config.srgan.optim.betas,
                                        self.config.srgan.optim.eps,
                                        self.config.srgan.optim.weight_decay)

        else:
            raise NotImplementedError(f"Optimizer {self.config.srgan.optim.name} is not implemented.")

        return g_optimizer, d_optimizer

    def define_scheduler(self):
        if self.config.srgan.lr_scheduler.name == "multisteplr":
            g_scheduler = lr_scheduler.MultiStepLR(self.g_optimizer,
                                                    self.config.srgan.lr_scheduler.milestones,
                                                    self.config.srgan.lr_scheduler.gamma)
            d_scheduler = lr_scheduler.MultiStepLR(self.d_optimizer,
                                                   self.config.srgan.lr_scheduler.milestones,
                                                   self.config.srgan.lr_scheduler.gamma)

        else:
            raise NotImplementedError(f"LR Scheduler {self.config.srgan.lr_scheduler.name} is not implemented.")

        return g_scheduler, d_scheduler



if __name__ == '__main__':

    import resource

    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))


    trainer = SRGANTrainer("config/train/config_srgan.yaml")
    trainer.train()