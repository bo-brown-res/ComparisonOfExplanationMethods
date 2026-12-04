import os

import numpy as np
import torch

from models import AutoModel


def save_torch_training_checkpoint(whole_model, save_path):
    checkpoint = {
        'model_state': {k: v.cpu() for k, v in whole_model.state_dict().items()},
        'optimizer_state': whole_model.optimizer.state_dict(),
    }
    if hasattr(whole_model, 'lr_scheduler'):
        checkpoint['lr_scheduler'] = whole_model.lr_scheduler()

    torch.save(checkpoint, save_path)


def load_torch_checkpoint(model, config, optimizer=None, load_path=None):
    checkpoint_file_path = load_path or config['best_model_loc']
    if not os.path.isfile(checkpoint_file_path):
        raise FileNotFoundError(f"Checkpoint {checkpoint_file_path} not found")

    print(f"Loading checkpoint {checkpoint_file_path}")
    checkpoint = torch.load(checkpoint_file_path, weights_only=False, map_location=config['device'])
    model.load_state_dict(checkpoint['model_state'], strict=False)
    model.to(config['device'])

    if optimizer:
        optimizer.load_state_dict(checkpoint['optimizer_state'])

    del checkpoint
    torch.cuda.empty_cache()
    print(f"Checkpoint {checkpoint_file_path} loaded.")


class BaseTorchModel(torch.nn.Module, AutoModel):
    def __init__(self, config):
        super().__init__()
        self.device = config['device']
        config['model_type'] = 'torch'
        self.config = config

        if config.get('use_autocast', False):
            from torch.cuda.amp import GradScaler
            self.scaler = GradScaler()

        self.inp_shape = config['input_shape']
        self.inp_c = config['input_shape'][-1]
        self.inp_t = config['input_shape'][-2]
        self.out_shape = config['output_shape']
        self.fin_shape = tuple([-1] + list(self.out_shape))

    def configure_optimizers(self):
        optimizer_config = self.config.get('optimizer')
        if optimizer_config is None:
            from torch.optim import AdamW
            optimizer_config = {'class': AdamW, 'betas': [0.9, 0.999]}

        optim_args = {
            "lr": self.config['lr'],
            "betas": optimizer_config['betas'],
        }
        weight_decay = self.config.get('weight_decay', 0)
        if weight_decay > 0:
            optim_args['weight_decay'] = weight_decay

        self.optimizer = optimizer_config['class'](self.parameters(), **optim_args)

    def predict(self, batch):
        z = self.forward(batch)
        return z.argmax(dim=-1)

    def predict_proba(self, batch):
        return torch.nn.functional.softmax(self.forward(batch), dim=-1)

    def post_epoch(self, **kwargs):
        self.last_train_loss = np.mean(kwargs['epoch_loss_vals'])

    def pre_iter(self, **kwargs):
        pass

    def post_iter(self, **kwargs):
        pass
