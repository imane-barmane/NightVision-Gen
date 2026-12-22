
"""Modèle C : diffusion conditionnelle Retinex + Edge Loss."""

import torch
import torch.nn.functional as F

from models.retinex import RetinexConditionedDiffusion


def sobel_gradients(image):
    """Calcule les gradients horizontaux et verticaux par canal."""

    channels = image.shape[1]

    kernel_x = image.new_tensor([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ]) / 8.0

    kernel_y = kernel_x.T.contiguous()

    kernel_x = kernel_x.view(1, 1, 3, 3).repeat(
        channels, 1, 1, 1
    )

    kernel_y = kernel_y.view(1, 1, 3, 3).repeat(
        channels, 1, 1, 1
    )

    padded = F.pad(image, (1, 1, 1, 1), mode="replicate")

    gx = F.conv2d(padded, kernel_x, groups=channels)
    gy = F.conv2d(padded, kernel_y, groups=channels)

    return gx, gy


def sobel_edge_loss(predicted, target):
    """Erreur L1 des gradients Sobel, calculée par image."""

    pred_x, pred_y = sobel_gradients(predicted)
    target_x, target_y = sobel_gradients(target)

    loss_x = (pred_x - target_x).abs().mean(dim=(1, 2, 3))
    loss_y = (pred_y - target_y).abs().mean(dim=(1, 2, 3))

    return (loss_x + loss_y) / 2


class EdgeRetinexDiffusion(RetinexConditionedDiffusion):
    """Modèle C : modèle B enrichi par une perte de contours."""

    def __init__(
        self,
        model,
        sigma=5.0,
        lambda_edge=0.1,
        **kwargs
    ):
        super().__init__(model, sigma=sigma, **kwargs)
        self.lambda_edge = float(lambda_edge)

    def forward(self, x0, low, return_all=False):

        # Perte DDPM et variables intermédiaires
        noise_loss, info = super().forward(
            x0,
            low,
            return_all=True
        )

        # Calcul de l'Edge Loss en FP32 pour la stabilité
        with torch.autocast(
            device_type=x0.device.type,
            enabled=False
        ):

            t = info["t"]

            # Reconstruction estimée de l'image propre
            predicted_x0 = self.predict_x0(
                info["x_t"].float(),
                t,
                info["eps"].float()
            ).clamp(-1, 1)

            # Comparaison des gradients Sobel dans [0, 1]
            predicted = (predicted_x0 + 1) / 2
            target = (x0.float() + 1) / 2

            edge_per_image = sobel_edge_loss(
                predicted,
                target
            )

            # Pondération temporelle contre l'amplification
            # des gradients aux niveaux de bruit élevés
            time_weight = self.sqrt_ac[t].float()

            edge_loss = (
                time_weight * edge_per_image
            ).mean()

        total_loss = (
            noise_loss + self.lambda_edge * edge_loss
        )

        if return_all:
            info["noise_loss"] = noise_loss
            info["edge_loss"] = edge_loss
            info["predicted_x0"] = predicted_x0

            return total_loss, info

        return total_loss
