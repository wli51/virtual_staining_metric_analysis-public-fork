"""Model training recipes."""

import torch
from torchmetrics.image import MultiScaleStructuralSimilarityIndexMeasure
from virtual_stain_flow.losses.wgan_losses import (
    AdversarialLoss,
    GradientPenaltyLoss,
    WassersteinLoss,
)
from virtual_stain_flow.models.discriminator import PatchBasedDiscriminator
from virtual_stain_flow.models.unet import UNet
from virtual_stain_flow.models.unext import ConvNeXtUNet
from virtual_stain_flow.trainers.logging_gan_trainer import LoggingWGANTrainer
from virtual_stain_flow.trainers.logging_trainer import SingleGeneratorTrainer

# (batch size, generator and critic learning rate)
# unext is significantly larger therefore for the sake of ensuring training fits
# on the average cuda device smaller batch sizes are used for unext.
DEFAULTS = {"unet": (32, 2e-4), "unext": (16, 1e-4), "wgan": (32, 2e-4)}


def make_trainer(
    args: object, train: torch.utils.data.DataLoader, validation: torch.utils.data.DataLoader
):
    """
    Create a trainer instance based on the specified model type and arguments.

    :param args: Command-line arguments or configuration object containing model type, seed, learning rate, etc.
    :param train: Training data loader.
    :param validation: Validation data loader.
    :return: An instance of the appropriate trainer class based on the model type.
    """
    # Determine the device and set up the list of devices for RNG forking.
    device = torch.device(args.device)
    devices = [torch.cuda.current_device()] if device.type == "cuda" else []

    # Fork the random number generator for reproducibility across devices.
    # Model initialization happens within the fork to ensure reproducibility.
    with torch.random.fork_rng(devices=devices):
        # The original UNet and WGAN shared their generator initialization.
        torch.manual_seed(args.seed if args.model == "unext" else args.seed + 1)
        if args.model == "unext":
            model = ConvNeXtUNet(
                in_channels=1,
                out_channels=1,
                decoder_up_block="pixelshuffle",
                decoder_compute_block="convnext",
                act_type="sigmoid",
            )
        else:
            model = UNet(
                in_channels=1,
                out_channels=1,
                depth=4,
                encoder_down_block="conv",
                decoder_up_block="convt",
                act_type="sigmoid",
            )
        model.to(device=device, dtype=torch.float32)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            betas=(0.9, 0.999),
            weight_decay=1e-5,
            foreach=False,
            fused=False,
        )

        # VSF monitors the first loss (validation L1) for the best checkpoint.
        losses, weights = [torch.nn.L1Loss()], [1.0]
        # Append additional loss functions based on the specified argument.
        if args.loss == "msssim":
            losses.append(
                MultiScaleStructuralSimilarityIndexMeasure(
                    data_range=(0.0, 1.0), kernel_size=11, sigma=1.5
                )
            )
            weights.append(-1.0)

        # Set up the data loaders dictionary for passing to the trainer.
        loaders = {
            "device": device,
            "train_loader": train,
            "val_loader": validation,
            "test_loader": None,
        }
        if args.model != "wgan":
            # single generator setup exits here
            return SingleGeneratorTrainer(
                model=model, optimizer=optimizer, losses=losses, loss_weights=weights, **loaders
            )

        # wGAN specific setup from here

        # discriminator setup for wGAN, all configuration parameters are specified explicitly.
        critic = PatchBasedDiscriminator(
            in_channels=2,
            base_filters=64,
            n_down_sample_layer=3,
            n_additional_layer=1,
            channel_multiplier=2,
            _leaky_relu_alpha=0.2,
            _batch_norm=True,
        ).to(device=device, dtype=torch.float32)

        # Return the configured LoggingWGANTrainer instance.
        return LoggingWGANTrainer(
            generator=model,
            generator_optimizer=optimizer,
            generator_losses=losses,
            generator_loss_weights=weights,
            generator_adverserial_loss=AdversarialLoss(),
            generator_adverserial_loss_weight=0.1,
            discriminator=critic,
            discriminator_optimizer=torch.optim.AdamW(
                critic.parameters(), lr=args.lr, betas=(0.0, 0.999), weight_decay=1e-5
            ),
            discriminator_loss=WassersteinLoss(),
            discriminator_loss_weight=1.0,
            discriminator_gradient_penalty_loss=GradientPenaltyLoss(),
            discriminator_gradient_penalty_loss_weight=10.0,
            n_discriminator_steps=3,
            **loaders,
        )
