import os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', "3")

import torch
from .main import CLIPLightningModule


def get_clip(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)

    # Lightning's save_hyperparameters() stashes bookkeeping keys (e.g. `_instantiator`)
    # next to the real hparams; only the real ones belong in __init__.
    hparams = {k: v for k, v in ckpt["hyper_parameters"].items() if not k.startswith("_")}
    lightning_model = CLIPLightningModule(**hparams).to(device)
    lightning_model.load_state_dict(ckpt["state_dict"])
    lightning_model.eval()
    return lightning_model.model
