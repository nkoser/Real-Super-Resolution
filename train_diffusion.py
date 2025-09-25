import torch
import wandb

from os.path import join
from matplotlib import pyplot as plt
from monai.networks.nets import DiffusionModelUNet
from monai.networks.schedulers import DDPMScheduler, DDIMScheduler
from monai.utils import first
from torch import nn
from torch.cuda.amp import autocast
from tqdm import tqdm
from ABC.trainier import Trainer
from model.Autoencoder import Autoencoder
from model.FeatureExtractor import FeatureExtractor
from model.RealESRGAN.ops import pixel_unshuffle


class StableDiffusionTrainer(Trainer):
    """
    Trainer for Stable Diffusion model.
    """

    def __init__(self, config_path) -> None:
        super().__init__(config_path)
        self.max_noise_level = None
        self.low_res_scheduler = None
        self.scheduler = None
        self.scale_factor = None
        self._init_dataloaders()
        self._init_models()
        self._init_optimizers()
        self._init_scalers()
        self.init_losses()
        self.init_schedulers()
        self.init_scaling_factor()

    def _init_optimizers(self, *args, **kwargs)-> None:
        """
        Initializes the optimizers for the model.
        :param args:
        :param kwargs:
        :return: None
        """

        self.optimizer_g = torch.optim.Adam(list(self.unet.parameters())+list(self.feature_extractor.parameters())
                                            if self.feature_extractor else self.unet.parameters(), lr=self.config.lr)

    def _init_scalers(self, *args, **kwargs) -> None:
        """
        Initializes the gradient scaler for mixed precision training.
        :param args:
        :param kwargs:
        :return: None
        """
        self.scaler = torch.amp.GradScaler(device=self.device)

    def init_schedulers(self) -> None:
        """
        Initializes the schedulers for the diffusion model.
        :return: None
        """
        self.scheduler = DDPMScheduler(num_train_timesteps=1000,
                                       schedule="linear_beta",
                                       beta_start=0.0015,
                                       beta_end=0.0195)
        self.low_res_scheduler = DDPMScheduler(num_train_timesteps=1000,
                                               schedule="linear_beta",
                                               beta_start=0.0015,
                                               beta_end=0.0195)
        self.max_noise_level = 350

    def train(self, *args, **kwargs) -> None:
        """
        Trains the Stable Diffusion model.
        :param args:
        :param kwargs:
        :return: None
        """
        n_epoch = self.config.n_epoch
        val_interval = self.config.val_interval
        for epoch in range(n_epoch):
            self._train_epoch(epoch)
            if epoch % val_interval == 0:
                self._validate_epoch(epoch)
            if (epoch+1) % 20 == 0:
                torch.save(self.unet.state_dict(), join(self.model_path, f"unet_diff_epoch_{epoch}.pth"))
                if self.feature_extractor:
                    torch.save(self.feature_extractor.state_dict(), join(self.model_path, f"feature_extractor_epoch_{epoch}.pth"))
            torch.save(self.unet.state_dict(), join(self.model_path, f"unet_diff.pth"))
            if self.feature_extractor:
                torch.save(self.feature_extractor.state_dict(), join(self.model_path, f"feature_extractor.pth"))

    def _train_epoch(self, epoch:int) -> None:
        """
        Trains the model for one epoch.
        :param epoch: current epoch number
        :return: None
        """
        self.unet.train()
        self.autoencoder.eval()

        if self.feature_extractor:
            self.feature_extractor.train()

        if self.config.micro_batch_size is not None:
            accumulation_steps = self.config.batch_size // self.config.micro_batch_size
        else:
            accumulation_steps = 1

        epoch_loss = 0
        progress_bar = tqdm(enumerate(self.train_dataloader), total= len(self.train_dataloader),ncols=200)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in progress_bar:
            lr = batch['lr'].to(self.device)
            if self.feature_extractor:
                lr = self.feature_extractor(lr)
            else:
                scale = (2**(len(self.config.autoencoderkl.num_channels)-1))
                lr = pixel_unshuffle(lr, scale = scale)
            hr = batch['hr'].to(self.device)


            self.optimizer_g.zero_grad()

            with torch.amp.autocast(device_type='cuda'):
                with torch.no_grad():
                    latent = self.autoencoder.encode_stage_2_inputs(hr) * self.scale_factor

                # Noise augmentation
                noise = torch.randn_like(latent).to(self.device)
                lr_noise = torch.randn_like(lr).to(self.device)

                timesteps = torch.randint(0, self.scheduler.num_train_timesteps, (latent.shape[0],),
                                          device=latent.device).long()
                low_res_timesteps = torch.randint(
                    0, self.max_noise_level, (lr.shape[0],), device=lr.device
                ).long()

                noisy_latent = self.scheduler.add_noise(original_samples=latent,noise=noise, timesteps=timesteps)
                noisy_lr = self.low_res_scheduler.add_noise(original_samples=lr, noise=lr_noise, timesteps=low_res_timesteps)

                latent_model_input = torch.cat([noisy_latent, noisy_lr], dim=1)

                noise_pred = self.unet(x=latent_model_input, timesteps=timesteps, class_labels=low_res_timesteps)
                loss = self.reconstruction_loss(noise_pred.float(), noise.float())

            self.scaler.scale(loss).backward()

            if (step+1) % accumulation_steps == 0:
                self.scaler.step(self.optimizer_g)
                self.scaler.update()

            epoch_loss += loss.item()

            metric_dict = {'Training Loss': epoch_loss/(step+1)}

            progress_bar.set_postfix(metric_dict)

        if self.config.use_wandb:
            wandb.log(metric_dict, epoch)


    def _validate_epoch(self, epoch:int) -> None:
        """
        Validates the model for one epoch.
        :param epoch: current epoch number
        :return: None
        """
        self.unet.eval()
        if self.feature_extractor:
            self.feature_extractor.eval()

        n_samples = len(self.val_dataloader)
        save_img_epoch = n_samples//5

        val_loss = 0
        val_lr_imgs = []
        val_hr_imgs = []
        progress_bar = tqdm(enumerate(self.val_dataloader), total=len(self.val_dataloader), ncols=200)
        progress_bar.set_description(f"Validation Epoch {epoch}")

        for val_step, batch in progress_bar:
            images = batch["hr"].to(self.device)
            low_res_image = batch["lr"].to(self.device)

            if self.feature_extractor:
                lr = self.feature_extractor(low_res_image)
            else:
                scale = (2**(len(self.config.autoencoderkl.num_channels)-1))
                lr = pixel_unshuffle(low_res_image, scale=scale)

            with torch.no_grad():
                with autocast(enabled=True):
                    latent = self.autoencoder.encode_stage_2_inputs(images) * self.scale_factor
                    # Noise augmentation
                    noise = torch.randn_like(latent).to(self.device)
                    low_res_noise = torch.randn_like(lr).to(self.device)
                    timesteps = torch.randint(
                        0, self.scheduler.num_train_timesteps, (latent.shape[0],), device=latent.device
                    ).long()
                    low_res_timesteps = torch.randint(
                        0, self.max_noise_level, (lr.shape[0],), device=lr.device
                    ).long()

                    noisy_latent = self.scheduler.add_noise(original_samples=latent, noise=noise, timesteps=timesteps)
                    noisy_low_res_image = self.scheduler.add_noise(
                        original_samples=lr, noise=low_res_noise, timesteps=low_res_timesteps
                    )

                    latent_model_input = torch.cat([noisy_latent, noisy_low_res_image], dim=1)
                    noise_pred = self.unet(x=latent_model_input, timesteps=timesteps, class_labels=low_res_timesteps)
                    loss = self.reconstruction_loss(noise_pred.float(), noise.float())

            val_loss += loss.item()


            metric_dict = {
                "val loss": val_loss / (val_step + 1),
            }

            progress_bar.set_postfix(metric_dict)

            if (val_step+1) % save_img_epoch== 0:
                val_lr_imgs.append(low_res_image)
                val_hr_imgs.append(images)

        if self.config.use_wandb:
            wandb.log(metric_dict, epoch)

        self.visualize_results(val_lr_imgs, val_hr_imgs, epoch)

        print(f"Epoch {epoch} val loss: {val_loss/(val_step+1):.4f}")

        print("Saving validation images")


    def visualize_results(self, lr:list[torch.Tensor], hr:list[torch.Tensor], epoch:int) -> None:
        """
        Visualizes the results of the validation step by plotting low-res, reconstructed, and high-res images.
        :param lr: list of low-resolution images
        :param hr: list of high-resolution images
        :param epoch: learning epoch number
        :return:
        """
        fig, ax = plt.subplots(nrows=len(lr), ncols=3, figsize=(20, 25))

        for i, (lr_img, hr_img) in enumerate(zip(lr, hr)):
            latents, noisy_low_res_image, noise_level_tensor = self._generate_latents_and_noise(lr_img, 20)
            latents = self._perform_diffusion(latents, noisy_low_res_image, noise_level_tensor, self.config.num_inference_steps)
            decoded = self._decode_latents(latents)

            ax[i, 0].imshow(lr_img[0,0].cpu(), 'gray')
            ax[i, 0].set_title("Low-res Image")
            ax[i, 0].axis("off")

            ax[i, 1].imshow(decoded[0,0].cpu(), 'gray')
            ax[i, 1].set_title("Reconstructed Image")
            ax[i, 1].axis("off")

            ax[i, 2].imshow(hr_img[0,0].cpu(), 'gray')
            ax[i, 2].set_title("High-res Image")
            ax[i, 2].axis("off")

        fig.savefig(join(self.img_path, f"sampled_image_epoch_{epoch}.png"))


    def _init_models(self, *args, **kwargs) -> None:
        """
        Initializes the models for the Stable Diffusion training.
        :param args:
        :param kwargs:
        :return: None
        """

        self.autoencoder = self.get_autoencoder().to(self.device)
        self.unet = self.get_diffusion_model().to(self.device)
        if self.config.feature_extractor is None:
            self.feature_extractor = None
        else:
            self.feature_extractor = FeatureExtractor(**self.config.feature_extractor.params._to_dict()).to(self.device)

    def get_diffusion_model(self) -> DiffusionModelUNet:
        """
        Initializes the diffusion model UNet.
        :return: DiffusionModelUNet
        """
        diffusion_model = DiffusionModelUNet(spatial_dims=self.config.diffusion_model.spatial_dims,
                                            in_channels=self.config.diffusion_model.in_channels,
                                            out_channels=self.config.diffusion_model.out_channels,
                                            num_res_blocks=self.config.diffusion_model.num_res_blocks,
                                            channels=self.config.diffusion_model.channels,
                                            attention_levels=self.config.diffusion_model.attention_levels,
                                            num_head_channels=self.config.diffusion_model.num_head_channels,
                                             )
        return diffusion_model

    def get_autoencoder(self) -> Autoencoder:
        """
        Initializes the autoencoder model.
        :return: Autoencoder
        """
        autoencoder = Autoencoder(self.config).get_autoencoder()
        autoencoder = self.load_weights(autoencoder, torch.load(self.config.autoencoderkl.weights))
        return autoencoder

    def init_scaling_factor(self)-> None:
        """
        Initializes the scaling factor for the autoencoder outputs.
        :return: None
        """
        with torch.no_grad():
            with torch.amp.autocast(device_type='cuda'):
                z = self.autoencoder.encode_stage_2_inputs(first(self.train_dataloader)['hr'].to(self.device))

        self.scale_factor = 1 / torch.std(z)

    def load_weights(self, model: nn.Module ,state_dict:torch.state_dict) -> nn.Module:
        """
        Loads the state dictionary into the model.
        :param model: nn.Module
        :param state_dict: torch.state_dict
        :return: None
        """
        model.load_state_dict(state_dict)
        return model

    def init_losses(self, *args, **kwargs) -> None:
        """
        Initializes the loss function for the Stable Diffusion model.
        :param args:
        :param kwargs:
        :return: None
        """
        self.reconstruction_loss = nn.MSELoss()

    def _generate_latents_and_noise(self, lr, noise_level:int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Generates latents and noise for the diffusion process.
        :param lr: learning rate or low-resolution image tensor
        :param noise_level: noise level for the diffusion process
        :return: tuple of latents, noisy low-resolution image, and noise level tensor
        """
        if self.feature_extractor:
            lr = self.feature_extractor(lr)
        else:
            scale = (2**(len(self.config.autoencoderkl.num_channels)-1))
            lr = pixel_unshuffle(lr, scale=scale)

        h, w = lr.shape[-2:]
        latents = torch.randn((1, self.config.autoencoderkl.latent_channels,h , w)).to(self.device)
        low_res_noise = torch.randn_like(lr).to(self.device)
        noise_level_tensor = torch.Tensor((noise_level,)).long().to(self.device)
        noisy_low_res_image = self.scheduler.add_noise(
            original_samples=lr,
            noise=low_res_noise,
            timesteps=noise_level_tensor,
        )
        return latents, noisy_low_res_image, noise_level_tensor

    def _perform_diffusion(self, latents, noisy_low_res_image, noise_level_tensor, num_inference_steps) -> torch.Tensor:
        """
        Performs the diffusion process on the latents using the UNet model.
        :param latents: torch.Tensor
        :param noisy_low_res_image: torch.Tensor
        :param noise_level_tensor: torch.Tensor
        :param num_inference_steps: int
        :return: None
        """
        self.scheduler.set_timesteps(num_inference_steps=num_inference_steps)
        for t in tqdm(self.scheduler.timesteps, ncols=110):
            with torch.no_grad():
                with autocast(enabled=True):
                    latent_model_input = torch.cat([latents, noisy_low_res_image], dim=1)
                    noise_pred = self.unet(
                        x=latent_model_input,
                        timesteps=torch.Tensor((t,)).to(self.device),
                        class_labels=noise_level_tensor,
                    )
                latents, _ = self.scheduler.step(noise_pred, t, latents)
        return latents

    def _decode_latents(self, latents) -> torch.Tensor:
        """
        Decodes the latents using the autoencoder's decode stage 2 outputs.
        :param latents: torch.Tensor
        :return: torch.Tensor
        """
        with torch.no_grad():
            decoded = self.autoencoder.decode_stage_2_outputs(latents / self.scale_factor)
        return decoded


def main():
    # for reproducibility purposes set a seed
    #set_determinism(42)

    # Uncomment the following lines if you want to increase the file descriptor limit
    #import resource

    #rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    #resource.setrlimit(resource.RLIMIT_NOFILE, (4096, rlimit[1]))

    stable_diffusion = StableDiffusionTrainer('config/train/config_diffusion.yaml')
    stable_diffusion.train()


if __name__ == '__main__':
    main()


