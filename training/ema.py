
import copy
import torch


class EMA:
    """Moyenne exponentielle des paramètres d'un modèle."""

    def __init__(self, model, decay=0.995):
        self.decay = decay

        # Copie indépendante du modèle
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()

        for param in self.ema_model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        # Mise à jour des paramètres
        for ema_param, param in zip(
            self.ema_model.parameters(),
            model.parameters()
        ):
            ema_param.lerp_(param.detach(), 1 - self.decay)

        # Synchronisation des buffers
        for ema_buffer, buffer in zip(
            self.ema_model.buffers(),
            model.buffers()
        ):
            ema_buffer.copy_(buffer.detach())

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict):
        self.ema_model.load_state_dict(state_dict)
