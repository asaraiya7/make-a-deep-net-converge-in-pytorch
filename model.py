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

# Step 3 - train_epochs
from enum import Enum 
from collections import defaultdict

class ModelMode(Enum):
    TRAIN=1
    VALIDATION=2

def _one_epoch(model : DeepNet, loader: DataLoader, mode : ModelMode, 
               criterion : nn.Module, optimizer:torch.optim.Optimizer, 
               scheduler=None, clip=None):

    # Initialize vars for metric tracking in this epoch
    total_loss = 0
    total_correct_samples = 0 
    total_samples = 0 
    acc = 0

    # Put in train mode
    if mode == ModelMode.TRAIN:
        model.train()
    else:
        model.eval()

    for X, y in loader:
        if mode == ModelMode.TRAIN:
            # Zero out grads from prev. epoch 
            optimizer.zero_grad()

        # Ensure grads are only calculated for training mode 
        with torch.set_grad_enabled(mode == ModelMode.TRAIN):
            # Perform forward pass
            y_logits = model(X)
            # Calculate loss 
            loss = criterion(y_logits, y)

        if mode == ModelMode.TRAIN:
            # Backprop
            loss.backward()
            # Grads need to be computed before you can clip
            if clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            # Update model params 
            optimizer.step()
            # Step scheduler if provided
            if scheduler:
                scheduler.step()
        # Returns mean loss per batch (not total loss)
        total_loss+= loss.item() * X.shape[0]
        total_samples+= X.shape[0]

        # Compute preds 
        y_preds = torch.argmax(y_logits, dim=1)
        # Find total correct samples
        total_correct_samples+= (y_preds == y).sum().item()
        
    # Compute agg stats
    loss_epoch= total_loss / total_samples
    acc = total_correct_samples / total_samples

    return (loss_epoch, acc)


def train_epochs(model, loaders, optimizer, epochs=2, scheduler=None, clip=None):

    train_loader = loaders['train']
    val_loader = loaders['val']
    criterion = nn.CrossEntropyLoss()

    history = defaultdict(list)

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    for i in range(0, epochs):

        # Train 1 epoch 
        train_loss, train_acc = _one_epoch(model=model, 
                                           loader=train_loader, 
                                           mode=ModelMode.TRAIN,
                                           criterion=criterion, 
                                           optimizer=optimizer, 
                                           scheduler=scheduler, 
                                           clip=clip
                                           )

        # Validate
        val_loss, val_acc = _one_epoch(model=model, 
                                       loader=val_loader, 
                                       mode=ModelMode.VALIDATION,
                                       criterion=criterion, 
                                       optimizer=None, 
                                       scheduler=None, 
                                       clip=None
                                       )

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

    return {
        "train_loss" : train_losses,
        "val_acc": val_accs,
    }

# Step 4 - gradient_norms
def gradient_norms(model: DeepNet, xb : torch.tensor, yb : torch.tensor):
    # Zero existing grads
    model.zero_grad()
    # Perform forward pass 
    yb_logits = model(xb)
    # Compute loss 
    criterion = nn.CrossEntropyLoss()
    loss = criterion(yb_logits, yb)
    # Backprop
    loss.backward()

    # Compute L2 grad norms 
    l2_grad_norms = []
    # Get L2 norms of grads 
    for module in model.body:
        if isinstance(module, nn.Linear):
            assert module.weight.requires_grad == True, "Required grad is False, can't compute grad norm"
            l2_grad_norms.append(torch.linalg.norm(module.weight.grad, ord=2).item())

    return l2_grad_norms

# Step 5 - apply_he_init
def apply_he_init(model : DeepNet):
    # TODO: kaiming_normal_(weight, nonlinearity='relu') and zero bias for every nn.Linear; return model.
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model

# Step 6 - compare_configs
def compare_configs(loaders, configs, epochs=2, lr=0.1, seed=42):
    torch.manual_seed(seed=seed)
    config_runs = {}
    for config_name, config in configs.items():
        he_init = config.pop("he_init", False)
        model = DeepNet(**config)
        if he_init:
            apply_he_init(model=model)
        history = train_epochs(model=model, loaders=loaders, 
                               epochs=epochs, optimizer=torch.optim.SGD(model.parameters(), 
                               lr=lr)
                               )
        config_runs[config_name] = history["val_acc"][-1]

    return config_runs

# Step 7 - dropout_effect
def dropout_effect(loaders, rate=0.5, epochs=3, seed=42):
    model_name_to_dropout_rate_dict : dict[str, float] = {
        "no_dropout" : 0.0,
        "dropout" : rate,
    }

    results = {}
    for model_name, dropout_rate in model_name_to_dropout_rate_dict.items():
        torch.manual_seed(seed=seed)

        if loaders["train"].generator is not None:
            loaders["train"].generator.manual_seed(seed)

        model = DeepNet(activation="relu", batchnorm=True, 
                        dropout=dropout_rate, 
                        n_layers=3)
        model = apply_he_init(model=model)
        history = train_epochs(model, loaders, optimizer=torch.optim.SGD(model.parameters(), lr=0.1), epochs=epochs)

        # Train dataloader but model is in eval mode
        _, train_acc = _one_epoch(
            model=model,
            loader=loaders["train"],
            mode=ModelMode.VALIDATION,
            criterion=nn.CrossEntropyLoss(),
            optimizer=None
        )

        results[model_name] = {
            "train_acc" : train_acc,
            "val_acc" : history["val_acc"][-1],
        }

    return results

# Step 8 - make_optimizer
import torch.optim as optim


def make_optimizer(model : DeepNet, name : str, lr : float=0.01) -> optim.Optimizer:
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr)
    elif name == "momentum":
        return optim.SGD(model.parameters(), momentum=0.9, lr=lr)
    elif name == "nesterov":
        return optim.SGD(model.parameters(), momentum=0.9, nesterov=True, lr=lr)
    elif name == "adam":
        return optim.Adam(model.parameters(), lr=lr)
    elif name == "adamw":
        return optim.AdamW(model.parameters(), weight_decay=0.01, lr=lr)
    else:
        raise ValueError(f"Optimizer {name} not supported")

# Step 9 - compare_optimizers
def compare_optimizers(loaders, names, epochs=2, lr=0.01, seed=42):
    results = {}
    for name in names:
        torch.manual_seed(seed=seed)

        if loaders["train"].generator is not None:
            loaders["train"].generator.manual_seed(seed)

        model = DeepNet(activation="relu", batchnorm=True, n_layers=3)
        model = apply_he_init(model=model)
        history = train_epochs(model, loaders, optimizer=make_optimizer(model=model, name=name, lr=lr), epochs=epochs)

        results[name] = history['val_acc'][-1]

    return results

# Step 10 - one_cycle
def one_cycle(loaders, max_lr=0.1, epochs=2, seed=42):
    # TODO: SGD+momentum with OneCycleLR stepped per batch; record lrs; return val_acc, lr_start, lr_peak, lr_end.
    torch.manual_seed(seed=seed)

    if loaders["train"].generator is not None:
        loaders["train"].generator.manual_seed(seed)

    model = DeepNet(activation="relu", batchnorm=True, n_layers=3)
    model = apply_he_init(model=model)
    optimizer = make_optimizer(model=model, name="momentum", lr=max_lr)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=max_lr, total_steps=epochs * len(loaders["train"]))
    
    lrs = [optimizer.param_groups[0]["lr"]]
    original_step = scheduler.step
    def wrapped_step():
        original_step()
        lrs.append(optimizer.param_groups[0]["lr"])
    scheduler.step = wrapped_step

    history = train_epochs(model, loaders, optimizer=optimizer, scheduler=scheduler, epochs=epochs)
    return {
        "val_acc": history["val_acc"][-1],
        "lr_start": lrs[0],
        "lr_peak": max(lrs),
        "lr_end": lrs[-1]
    }

# Step 11 - clipping_effect
def clipping_effect(model, xb, yb, max_norm=1.0):
    model.zero_grad()
    criterion = nn
    yb_logits = model(xb)
    criterion = nn.CrossEntropyLoss()
    loss = criterion(yb_logits, yb)

    loss.backward()

    # Compute pre-clipping norm 
    grad_params = [p for p in model.parameters() if p.grad is not None]
    pre_clip_norm = torch.nn.utils.clip_grad_norm_(grad_params, max_norm=max_norm)
    post_clip_norm = torch.sqrt(
        sum(torch.linalg.vector_norm(p.grad)**2 for p in grad_params)
    ).item()

    return {
        "before" : pre_clip_norm.item(),
        "after": post_clip_norm,
        "clipped": pre_clip_norm.item() > max_norm
    }

# Step 12 - split_by_class
import torch
from torch.utils.data import TensorDataset, DataLoader


def split_by_class(loaders, held_out=(5, 7), batch_size=64, seed=42):
    held_out = sorted(set(held_out))

    # Define classes for each task
    classes_A = [c for c in range(10) if c not in held_out]
    classes_B = held_out

    tasks = {}

    for task, classes in [("A", classes_A), ("B", classes_B)]:
        tasks[task] = {"n_classes": len(classes)}

        for split in ["train", "val"]:
            X, y = loaders[split].dataset.tensors

            # Select samples belonging to this task
            mask = torch.isin(y, y.new_tensor(classes))
            X_task = X[mask]
            y_task = y[mask]

            # Re-index labels to consecutive integers starting at 0
            y_new = torch.empty_like(y_task, dtype=torch.long)

            for new_label, old_label in enumerate(classes):
                y_new[y_task == old_label] = new_label

            dataset = TensorDataset(X_task, y_new)

            # Create reproducible data loaders
            tasks[task][split] = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=(split == "train"),
                generator=torch.Generator().manual_seed(seed)
            )

    return tasks

# Step 13 - transfer_head
import torch
import torch.nn as nn
import copy 

def transfer_head(pretrained : DeepNet, n_classes : int, freeze_body : bool=True) -> DeepNet:
    # TODO: deepcopy, new head, optionally freeze body parameters; return the new model.
    transf_model = copy.deepcopy(pretrained)
    # Replace head with a fresh linear layer
    transf_model.head = nn.Linear(transf_model.head.in_features, n_classes)
    # Set params of the body of model to have requires grad = False (frozen)
    if freeze_body: transf_model.body.requires_grad_(False)

    return transf_model

def trainable_parameters(model : DeepNet) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Step 14 - transfer_experiment
import torch


def transfer_experiment(tasks, epochs=2, seed=42):
    results = {}

    task_A = tasks["A"]
    task_B = tasks["B"]

    # 1. Pretrain on task A
    torch.manual_seed(seed)

    pretrained = apply_he_init(
        DeepNet(
            n_layers=3,
            activation="relu",
            batchnorm=True,
            n_classes=task_A["n_classes"]
        )
    )

    optimizer = make_optimizer(pretrained, "momentum", lr=0.05)
    train_epochs(pretrained, task_A, optimizer, epochs=epochs)

    # 2. Train from scratch on task B
    torch.manual_seed(seed)

    scratch = apply_he_init(
        DeepNet(
            n_layers=3,
            activation="relu",
            batchnorm=True,
            n_classes=task_B["n_classes"]
        )
    )

    optimizer = make_optimizer(scratch, "momentum", lr=0.05)
    history = train_epochs(scratch, task_B, optimizer, epochs=epochs)

    results["scratch"] = float(history["val_acc"][-1])

    # 3. Transfer learning with frozen body
    torch.manual_seed(seed)

    frozen = transfer_head(
        pretrained,
        n_classes=task_B["n_classes"],
        freeze_body=True
    )

    optimizer = torch.optim.SGD(
        filter(lambda p: p.requires_grad, frozen.parameters()),
        lr=0.05,
        momentum=0.9
    )

    history = train_epochs(frozen, task_B, optimizer, epochs=epochs)

    results["frozen"] = float(history["val_acc"][-1])

    # 4. Fine-tune the previously frozen model
    frozen.body.requires_grad_(True)

    optimizer = make_optimizer(frozen, "momentum", lr=0.005)
    history = train_epochs(frozen, task_B, optimizer, epochs=epochs)

    results["finetuned"] = float(history["val_acc"][-1])

    return results

# Step 15 - save_deepnet
import torch

def save_deepnet(model, config, path):
    torch.save({
        "state_dict": model.state_dict(),
        "config": config
    }, path)


def load_deepnet(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    model = DeepNet(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model

