import os
from datetime import datetime
from os.path import join
import wandb
import monai
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torchinfo import summary
from monai.data import DataLoader
from monai.losses import PatchAdversarialLoss, PerceptualLoss
from monai.networks.nets import PatchDiscriminator
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from ABC.trainier import Trainer
from Datasets.femur_dataset import FemurHRSlicesDataset, FemurHRPatchesDataset, FemurHR2DPatchDataset, \
    FemurHR2_5DPatchDataset
from model.Autoencoder import Autoencoder
from utils import get_random_sampler


class AutoencoderTrainer(Trainer):
    def __init__(self, config_path:str) -> None:
        super().__init__(config_path)
        self.perceptual_loss = None
        self.best_val_loss = np.inf
        self._setup_directories()
        self._init_models()
        self.init_losses()
        self._init_scheduler()
        self._init_optimizers()
        self._init_scalers()
        self._init_dataloaders()
        self._save_config()
        self.best_val_ssim =0

    def show_model(self) -> None:
        """
        Print a summary of the autoencoder model to visualize its architecture.
        :return: None
        """

        if self.config.autoencoderkl.spatial_dims == 2:
            x = torch.randn(1, 1, 1376, 1504).to(self.device)
        else:
            x = torch.randn(1, 1, 128, 128, 128).to(self.device)
        summary(self.autoencoderkl, input_data=x)

    def _save_config(self)-> None:
        """
        Save the configuration to a YAML file in the experiment output path.
        :return: None
        """

        self.config.to_yaml(join(self.exp_output_path, "config.yaml"))

    def _setup_directories(self)-> None:
        """
        Create necessary directories for saving models and images.
        :return: None
        """

        os.makedirs(self.model_path, exist_ok=True)
        os.makedirs(self.img_path, exist_ok=True)

    def _init_scheduler(self):
        """
        Initialize the learning rate scheduler for the optimizers.
        :return: None
        """
        pass

    def _init_wandb(self) -> None:
        """
        Initialize Weights & Biases for experiment tracking.
        :return: None
        """

        wandb.init(project=self.config.exp_name, name=f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    def _init_models(self) -> None:
        """
        Initialize the autoencoder and discriminator models based on the configuration.
        :return: None
        """

        self.autoencoderkl = Autoencoder(self.config).get_autoencoder().to(self.device)
        self.discriminator = PatchDiscriminator(
            spatial_dims=self.config.patchdiscriminator.spatial_dims,
            in_channels=self.config.patchdiscriminator.in_channels,
            num_layers_d=self.config.patchdiscriminator.num_layers_d,
            channels=self.config.patchdiscriminator.channels,
        ).to(self.device)

    def _init_optimizers(self) -> None:
        """
        Initialize the optimizers for the autoencoder and discriminator models.
        :return: None
        """

        self.optimizer_g = torch.optim.Adam(self.autoencoderkl.parameters(), self.config.g.lr)
        self.optimizer_d = torch.optim.Adam(self.discriminator.parameters(), self.config.d.lr)

    def _init_scalers(self) -> None:
        """
        Initialize the gradient scalers for mixed precision training.
        :return: None
        """

        self.scaler_g = GradScaler()
        self.scaler_d = GradScaler()

    def _init_dataloaders(self)-> None:
        """
        Initialize the data loaders for training and validation datasets based on the configuration.
        :return: None
        """

        if self.config.dataset == 'HRSlices':
            train_dataset = FemurHRSlicesDataset(self.config.data_dir, self.config, self.device)
        elif self.config.dataset == 'HRPatches':
            train_dataset = FemurHRPatchesDataset(self.config.data_dir, self.config, self.device)
        elif self.config.dataset == 'HR2DPatches':
            train_dataset = FemurHR2DPatchDataset(self.config.data_dir, self.config, self.device)
        elif self.config.dataset == 'HR2.5DPatches':
            train_dataset = FemurHR2_5DPatchDataset(self.config.data_dir, self.config, self.device)
        else:
            raise ValueError(f"Dataset {self.config.dataset} not supported")

        sampler = get_random_sampler(train_dataset.get_train_dataset(), self.config.num_samples)

        if self.config.micro_batch_size is not None:
            batch_size = self.config.micro_batch_size
        else:
            batch_size = self.config.batch_size

        self.train_loader = DataLoader(
            train_dataset.get_train_dataset(),
            batch_size=batch_size,
            num_workers=self.config.num_workers,
            shuffle=False,
            sampler=sampler
        )

        if self.config.num_validation_samples is None:
            self.val_loader = DataLoader(
                train_dataset.get_val_dataset(),
                batch_size=1,
                num_workers=self.config.num_workers,
                shuffle=False,)
        else:
            sampler = get_random_sampler(train_dataset.get_val_dataset(), self.config.num_validation_samples)

            self.val_loader = DataLoader(
                train_dataset.get_val_dataset(),
                batch_size=1,
                num_workers=self.config.num_workers,
                shuffle=False,
                sampler=sampler
            )

    def train(self, val_interval=1)-> None:
        """
        Train the autoencoder model for a specified number of epochs.
        :param val_interval:  Interval for validation during training.
        :return: None
        """

        kl_weight = self.config.kl_loss.weight
        perceptual_weight = self.config.perceptual_loss.weight
        adv_weight = self.config.adv_loss.weight
        autoencoder_warm_up_n_epochs = self.config.autoencoder_warm_up_n_epochs

        for epoch in range(self.config.n_epochs):
            self._train_epoch(epoch, kl_weight, perceptual_weight, adv_weight, autoencoder_warm_up_n_epochs)
            if (epoch + 1) % val_interval == 0:
                self._validate_epoch(epoch)

        torch.save(self.autoencoderkl.state_dict(), join(self.model_path,'autoencoder_end.pth'))

    def _train_epoch(self, epoch:int,
                     kl_weight:float,
                     perceptual_weight:float,
                     adv_weight:float,
                     autoencoder_warm_up_n_epochs:int) -> None:
        """
        Train the model for one epoch.
        :param epoch (int): Current epoch number.
                kl_weight (float): Weight for KL divergence loss.
                perceptual_weight (float): Weight for perceptual loss.
                adv_weight (float): Weight for adversarial loss.
                autoencoder_warm_up_n_epochs (int): Number of warm-up epochs for the autoencoder.
        :returns: None
        """

        self.autoencoderkl.train()
        self.discriminator.train()
        epoch_loss = 0
        gen_epoch_loss = 0
        disc_epoch_loss = 0
        if self.config.micro_batch_size is not None:
            accumulation_steps = self.config.batch_size // self.config.micro_batch_size
        else:
            accumulation_steps = 1
        progress_bar = tqdm(enumerate(self.train_loader), total=len(self.train_loader), ncols=110)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in progress_bar:

            # Get images from the batch and move them to the device
            images = batch['hr'].to(self.device)


            self.optimizer_g.zero_grad(set_to_none=True)

            with autocast(enabled=True, dtype=torch.float16):

                # Forward pass through the autoencoder
                reconstruction, z_mu, z_sigma = self.autoencoderkl(images)
                #reconstruction = torch.clamp(reconstruction, 0, 1)
                recons_loss = F.l1_loss(reconstruction.float(), images.float())

                p_loss = self.perceptual_loss(reconstruction.float(), images.float())
                kl_loss = 0.5 * torch.sum(z_mu.pow(2) + z_sigma.pow(2) - torch.log(z_sigma.pow(2)) - 1, dim=[1, 2, 3])
                kl_loss = torch.sum(kl_loss) / kl_loss.shape[0]
                loss_g = recons_loss + (kl_weight * kl_loss) + (perceptual_weight * p_loss)

                if epoch==autoencoder_warm_up_n_epochs:
                    torch.save(self.autoencoderkl, join(self.model_path,'autoencoderkl_warump.pth'))

                if epoch > autoencoder_warm_up_n_epochs:
                    logits_fake = self.discriminator(reconstruction.contiguous().float())[-1]
                    generator_loss = PatchAdversarialLoss(criterion="least_squares")(logits_fake, target_is_real=True, for_discriminator=False)
                    loss_g += adv_weight * generator_loss

            self.scaler_g.scale(loss_g).backward()

            if (step + 1) % accumulation_steps == 0:
                self.scaler_g.step(self.optimizer_g)
                self.scaler_g.update()

            if epoch > autoencoder_warm_up_n_epochs:
                self.optimizer_d.zero_grad(set_to_none=True)
                with autocast(enabled=True):
                    logits_fake = self.discriminator(reconstruction.contiguous().detach())[-1]
                    loss_d_fake = PatchAdversarialLoss(criterion="least_squares")(logits_fake, target_is_real=False, for_discriminator=True)
                    logits_real = self.discriminator(images.contiguous().detach())[-1]
                    loss_d_real = PatchAdversarialLoss(criterion="least_squares")(logits_real, target_is_real=True, for_discriminator=True)
                    discriminator_loss = (loss_d_fake + loss_d_real) * 0.5
                    loss_d = adv_weight * discriminator_loss

                self.scaler_d.scale(loss_d).backward()
                if (step + 1) % accumulation_steps == 0:
                    self.scaler_d.step(self.optimizer_d)
                    self.scaler_d.update()

            epoch_loss += recons_loss.item()
            if epoch > autoencoder_warm_up_n_epochs:
                gen_epoch_loss += generator_loss.item()
                disc_epoch_loss += discriminator_loss.item()

            train_progress_dict = {
                "recons_loss": epoch_loss / (step + 1),
                "gen_loss": gen_epoch_loss / (step + 1),
                "disc_loss": disc_epoch_loss / (step + 1),
            }

            progress_bar.set_postfix(train_progress_dict)
            wandb.log(train_progress_dict, step=epoch)

        progress_bar.close()

    def _validate_epoch(self, epoch:int) -> None:
        """
        Validate the model for one epoch.
        :param epoch: Current epoch number.
        :return: None
        """
        self.autoencoderkl.eval()
        val_loss = 0
        val_ssim = 0
        val_psnr = 0
        val_imgs = []
        val_reconstructions = []

        with torch.no_grad():
            for val_step, batch in enumerate(self.val_loader, start=1):
                images = batch["hr"].to(self.device)
                reconstruction, z_mu, z_sigma = self.autoencoderkl(images)
                recons_loss = F.l1_loss(images.float(), reconstruction.float())
                val_loss += recons_loss.item()
                val_psnr += monai.metrics.PSNRMetric(max_val=1)(reconstruction, images).item()
                val_ssim += monai.metrics.SSIMMetric(spatial_dims=self.config.spatial_dims)(reconstruction, images).item()
                if len(val_imgs) < 5:
                    val_imgs.append(images)
                    val_reconstructions.append(reconstruction)

        val_loss /= val_step
        val_psnr /= val_step
        val_ssim /= val_step

        print(f"epoch {epoch + 1} val loss: {val_loss:.4f}")
        print(f"epoch {epoch + 1} val psnr: {val_psnr:.4f}")
        print(f"epoch {epoch + 1} val ssim: {val_ssim:.4f}")

        val_metrics = {
            "val_loss": val_loss,
            "val_psnr": val_psnr,
            "val_ssim": val_ssim,
        }
        wandb.log(val_metrics, step=epoch)

        self._save_images(epoch, val_imgs, val_reconstructions)

        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            torch.save(self.autoencoderkl.state_dict(), join(self.model_path, "autoencoderkl.pth"))
            torch.save(self.discriminator.state_dict(), join(self.model_path, "discriminator.pth"))

        if val_ssim > self.best_val_ssim:
            self.best_val_ssim = val_ssim
            torch.save(self.autoencoderkl.state_dict(), join(self.model_path, "autoencoderkl_ssim.pth"))


    def _save_images(self, epoch:int, images:list[torch.Tensor], reconstructions:list[torch.Tensor]) -> None:
        """
        Save original images, reconstructions, and their differences as images.
        :param epoch:
        :param images:
        :param reconstructions:
        :return: None
        """

        fig, ax = plt.subplots(len(images), 3, figsize=(10, 20))

        for i, (image, reconstruction) in enumerate(zip(images, reconstructions)):

            if len(image.shape) == 5:
                image = image[0, 0]
                reconstruction = reconstruction[0, 0]
            elif len(image.shape) == 4:
                image = image[0,0]
                reconstruction = reconstruction[0,0]

            if self.config.spatial_dims == 2:
                ax[i, 0].imshow(image.cpu(), cmap="gray")
                ax[i, 0].set_title("Original")
                ax[i, 0].axis("off")
                ax[i, 1].imshow(reconstruction.cpu(), cmap="gray")
                ax[i, 1].set_title("Reconstruction")
                ax[i, 1].axis("off")
                ax[i, 2].imshow(torch.abs(image - reconstruction).cpu(), cmap="gray")
                ax[i, 2].set_title("Difference")
                ax[i, 2].axis("off")
            else:
                ax[i, 0].imshow(image[:,:,image.shape[-1]//2].cpu(), cmap="gray")
                ax[i,0].set_title("Original")
                ax[i, 0].axis("off")
                ax[i, 1].imshow(reconstruction[:,:,reconstruction.shape[-1] // 2].cpu(), cmap="gray")
                ax[i, 1].set_title("Reconstruction")
                ax[i, 1].axis("off")
                ax[i, 2].imshow(torch.abs(image - reconstruction)[:,:,image.shape[-1] // 2].cpu(), cmap="gray")
                ax[i, 2].set_title("Difference")
                ax[i, 2].axis("off")


        fig.tight_layout()
        fig.savefig(join(self.img_path, f"reconstruction_{epoch}.png"))
        plt.clf()

    def init_losses(self) -> None:

        """
        Initialize the loss functions used in training.
        :return: None
        """

        self.perceptual_loss = PerceptualLoss(
            spatial_dims=self.config.perceptual_loss.spatial_dims,
            network_type=self.config.perceptual_loss.network,
            is_fake_3d=self.config.perceptual_loss.is_fake_3d
        ).to(self.device)


if __name__ == '__main__':

    # Uncomment the following lines if you want to increase the file descriptor limit
    #import resource


    #rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    #resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))


    trainer = AutoencoderTrainer("config/train/config_autoencoder.yaml")
    trainer.train()
