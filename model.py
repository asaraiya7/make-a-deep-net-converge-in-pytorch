"""
Make a Deep Net Converge in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - fashion_loaders
import numpy as np
from pathlib import Path
import tempfile
import gzip
import urllib.request

from torch.utils.data import DataLoader, TensorDataset
import torch 

from typing import Any

BASE_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"

IMG_NET_MEAN = 0.2860
IMG_NET_STD = 0.3530

def load_idx(filename, offset):
    path = Path(tempfile.gettempdir()) / f"fashion_{filename}"

    # Download only if not already cached
    if not path.exists():
        urllib.request.urlretrieve(BASE_URL + filename, path)

    # Decompress and parse
    with gzip.open(path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8, offset=offset)

    return data


def preproc_imgs(imgs: torch.tensor, eps: float=1e-5):
    # Scaling to 0-1 
    imgs_scaled = (imgs - torch.min(imgs)) / (torch.max(imgs) - torch.min(imgs) + eps)
    # Img net normalization 
    imgs_norm = (imgs_scaled - IMG_NET_MEAN) /  IMG_NET_STD
    # Flatten img
    imgs_flat = imgs_norm.view(imgs_norm.shape[0], -1)

    return imgs_flat


def fashion_loaders(n_train=5000, n_val=1000, batch_size=64, seed=42) -> dict[str, Any]:
    # TODO: cached idx download, parse, standardize, flatten; seeded train loader and a val loader.
    
    ## Cache index download and parse
    # Total set with labels : Input: (N x 28 x 28), Labels: (N,) 
    X_tot_np = load_idx("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y_tot_np = load_idx("train-labels-idx1-ubyte.gz", 8)
    # Test set with labels : Input: (N x 28 x 28), Labels: (N,) 
    X_test_np = load_idx("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
    y_test_np = load_idx("t10k-labels-idx1-ubyte.gz", 8)

    ## Extract n_train and standardize train datasets 
    # Extract splits 
    X_train_np = X_tot_np[:n_train, :, :]
    X_val_np = X_tot_np[n_train : n_train + n_val, :, :]
    y_train_np = y_tot_np[:n_train]
    y_val_np = y_tot_np[n_train : n_train + n_val]

    # Convert to tensor 
    X_train = torch.tensor(X_train_np, dtype=torch.float32)
    X_val = torch.tensor(X_val_np, dtype=torch.float32)
    y_train = torch.tensor(y_train_np, dtype=torch.long)
    y_val = torch.tensor(y_val_np, dtype=torch.long)

    # Ensure shapes of labels and inputs are similar
    assert X_train.shape[0] == y_train.shape[0], f"Shapes mismatch. Input (X): {X_train.shape[0]}, Labels (y): {y_train.shape[0]}"
    assert X_val.shape[0] == y_val.shape[0], f"Shapes mismatch. Input (X): {X_val.shape[0]}, Labels (y): {y_val.shape[0]}"

    # Standardize imgs 
    X_train = preproc_imgs(X_train)
    X_val = preproc_imgs(X_val)
    n_feats = X_train.shape[1]

    ## Initialize train and val tensor datasets
    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    # Initialize torch generator
    generator = torch.Generator()
    generator.manual_seed(seed)

    ## Initialize and return dataloaders
    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return {
        "train": train_dataloader,
        "val": val_dataloader,
        "n_features": n_feats
    }

# Step 2 - DeepNet
import torch.nn as nn
import torch.nn.functional as F

class DeepNet(nn.Module):
    def __init__(self, n_features=784, n_hidden=100, n_layers=10, activation="sigmoid", batchnorm=False, dropout=0.0, n_classes=10):
        super().__init__()
        self.activ = nn.ReLU() if activation == "relu" else nn.Sigmoid()
        layers = []
        for i in range(0, n_layers):
            lin = nn.Linear(n_features, n_hidden) if i == 0 else nn.Linear(n_hidden, n_hidden)
            layers.append(lin)
            if batchnorm:
                layers.append(nn.BatchNorm1d(n_hidden))
            layers.append(self.activ)
            if dropout:
                layers.append(nn.Dropout(p=dropout))

        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(n_hidden, n_classes)

    def forward(self, x):
        x_feat = self.body(x)
        x_out = self.head(x_feat)

        return x_out

