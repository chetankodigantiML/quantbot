from __future__ import annotations

import copy
import itertools
import logging

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.stats import spearmanr
from sklearn.metrics import log_loss, mean_squared_error, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .features import FEATURES

log = logging.getLogger(__name__)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

BATCH_SIZE = 64
N_EPOCHS = 20

GRID = {
    "n_chans1": [32, 64],
    "n_blocks": [2, 10],
    "dropout": [0.0, 0.4],
    "weight_decay": [1e-3],
    "lr": [1e-2, 3e-3],
}
QUICK_GRID = {**GRID, "n_chans1": [32], "n_blocks": [2], "dropout": [0.0], "lr": [1e-2]}


class ResBlock(nn.Module):

    def __init__(self, n_chans):
        super(ResBlock, self).__init__()
        self.linear = nn.Linear(n_chans, n_chans, bias=False)
        self.batch_norm = nn.BatchNorm1d(num_features=n_chans)
        torch.nn.init.kaiming_normal_(self.linear.weight, nonlinearity="relu")
        torch.nn.init.constant_(self.batch_norm.weight, 0.5)
        torch.nn.init.zeros_(self.batch_norm.bias)

    def forward(self, x):
        out = self.linear(x)
        out = self.batch_norm(out)
        out = torch.relu(out)
        return out + x


class NetResDeep(nn.Module):

    def __init__(self, n_in=len(FEATURES), n_chans1=32, n_blocks=10, dropout=0.0, n_out=2):
        super().__init__()
        self.n_chans1 = n_chans1
        self.fc0 = nn.Linear(n_in, n_chans1)
        self.fc0_dropout = nn.Dropout(p=dropout)
        self.resblocks = nn.Sequential(*[ResBlock(n_chans=n_chans1) for _ in range(n_blocks)])
        self.fc1 = nn.Linear(n_chans1, 32)
        self.fc1_dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(32, n_out)

    def forward(self, x):
        out = self.fc0_dropout(torch.relu(self.fc0(x)))
        out = self.resblocks(out)
        out = self.fc1_dropout(torch.relu(self.fc1(out)))
        out = self.fc2(out)
        return out


class Normalize:

    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean, self.std = mean, std

    @classmethod
    def fit(cls, X) -> "Normalize":
        X = np.asarray(X, dtype=np.float64)
        std = X.std(axis=0)
        return cls(X.mean(axis=0), np.where(std > 0, std, 1.0))

    def __call__(self, X) -> torch.Tensor:
        return torch.tensor((np.asarray(X, dtype=np.float64) - self.mean) / self.std, dtype=torch.float32)


def make_model(kind: str, params: dict) -> NetResDeep:
    return NetResDeep(n_chans1=params["n_chans1"], n_blocks=params["n_blocks"], dropout=params["dropout"],
                      n_out=2 if kind == "clf" else 1).to(device=device)


def make_loss_fn(kind: str):
    return nn.CrossEntropyLoss() if kind == "clf" else nn.MSELoss()


def _targets(kind: str, y) -> torch.Tensor:
    if kind == "clf":
        return torch.tensor(np.asarray(y), dtype=torch.long)
    return torch.tensor(np.asarray(y), dtype=torch.float32).unsqueeze(1)


@torch.no_grad()
def validate(model, loss_fn, loader) -> float:
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device=device), y.to(device=device)
        total += loss_fn(model(x), y).item() * len(x)
        n += len(x)
    return total / n


@torch.no_grad()
def predict_outputs(model, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + 8192].to(device=device)).cpu() for i in range(0, len(X), 8192)])


def training_loop(n_epochs, optimizer, model, loss_fn, train_loader, val_loader=None):
    history, best = [], (np.inf, 0, None)
    for epoch in range(1, n_epochs + 1):
        model.train()
        loss_train = 0.0
        for x, y in train_loader:
            x = x.to(device=device)
            y = y.to(device=device)
            outputs = model(x)
            loss = loss_fn(outputs, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_train += loss.item()
        if val_loader is None:
            continue
        loss_val = validate(model, loss_fn, val_loader)
        history.append({"epoch": epoch, "train_loss": loss_train / len(train_loader), "val_loss": loss_val})
        if epoch == 1 or epoch % 10 == 0:
            log.info("Epoch %d, Training loss %.4f, Validation loss %.4f", epoch, loss_train / len(train_loader),
                     loss_val)
        if loss_val < best[0]:
            best = (loss_val, epoch, copy.deepcopy(model.state_dict()))
    if val_loader is not None:
        model.load_state_dict(best[2])
    return model, pd.DataFrame(history), best[1]


def train_model(kind: str, params: dict, X: torch.Tensor, y: torch.Tensor, n_epochs: int, seed: int,
                X_val: torch.Tensor | None = None, y_val: torch.Tensor | None = None):
    torch.manual_seed(seed)
    model = make_model(kind, params)
    optimizer = optim.SGD(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    train_loader = DataLoader(TensorDataset(X, y), batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = None
    if X_val is not None:
        val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=1024, shuffle=False)
    return training_loop(n_epochs, optimizer, model, make_loss_fn(kind), train_loader, val_loader)


class ResNetEnsemble:

    def __init__(self, kind: str, params: dict, models: list, norm: Normalize, y_scale: float = 1.0):
        self.kind, self.params, self.models, self.norm, self.y_scale = kind, params, models, norm, y_scale

    @classmethod
    def fit(cls, kind: str, params: dict, n_epochs: int, X, y, n_seeds: int, spw: float = 1.0) -> "ResNetEnsemble":
        norm = Normalize.fit(X)
        y = np.asarray(y, dtype=np.float64)
        y_scale = 1.0 if kind == "clf" else float(y.std())
        yt = _targets(kind, y / y_scale)
        models = [train_model(kind, params, norm(X), yt, n_epochs, s)[0] for s in range(n_seeds)]
        return cls(kind, params, models, norm, y_scale)

    def _raw(self, X) -> np.ndarray:
        Xt = self.norm(X)
        if self.kind == "clf":
            return np.mean([F.softmax(predict_outputs(m, Xt), dim=1)[:, 1].numpy() for m in self.models], axis=0)
        return np.mean([predict_outputs(m, Xt)[:, 0].numpy() for m in self.models], axis=0) * self.y_scale

    def predict_proba(self, X) -> np.ndarray:
        p = self._raw(X)
        return np.column_stack([1 - p, p])

    def predict(self, X) -> np.ndarray:
        return self._raw(X)

    def size(self) -> str:
        p = self.params
        n = sum(w.numel() for w in self.models[0].parameters())
        return f"{n:,} weights x {len(self.models)} seeds ({p['n_chans1']} channels, {p['n_blocks']} blocks)"

    def save(self, prefix) -> None:
        torch.save({"kind": self.kind, "params": self.params, "mean": self.norm.mean, "std": self.norm.std,
                    "y_scale": self.y_scale, "state_dicts": [m.state_dict() for m in self.models]}, f"{prefix}.pt")

    @classmethod
    def load(cls, prefix, kind: str = "clf", n: int = 0) -> "ResNetEnsemble":
        d = torch.load(f"{prefix}.pt", map_location=device, weights_only=False)
        models = []
        for state in d["state_dicts"]:
            model = make_model(d["kind"], d["params"])
            model.load_state_dict(state)
            model.eval()
            models.append(model)
        return cls(d["kind"], d["params"], models, Normalize(d["mean"], d["std"]), d["y_scale"])


def tune(kind: str, train: pd.DataFrame, val: pd.DataFrame, grid: dict, seed: int, spw: float = 1.0,
         n_epochs: int = N_EPOCHS):
    target = "label_up" if kind == "clf" else "target_ret"
    norm = Normalize.fit(train[FEATURES])
    X_tr, X_va = norm(train[FEATURES]), norm(val[FEATURES])
    ytr_np, yva_np = train[target].values.astype(np.float64), val[target].values.astype(np.float64)
    y_scale = 1.0 if kind == "clf" else float(ytr_np.std())
    y_tr, y_va = _targets(kind, ytr_np / y_scale), _targets(kind, yva_np / y_scale)
    rows, best = [], None
    for params in itertools.product(*grid.values()):
        params = dict(zip(grid, params))
        model, hist, best_epoch = train_model(kind, params, X_tr, y_tr, n_epochs, seed, X_va, y_va)
        out_tr, out_va = predict_outputs(model, X_tr), predict_outputs(model, X_va)
        row = {**params, "best_epoch": best_epoch, "n_params": sum(w.numel() for w in model.parameters())}
        if kind == "clf":
            p_tr, p_va = F.softmax(out_tr, dim=1)[:, 1].numpy(), F.softmax(out_va, dim=1)[:, 1].numpy()
            row.update(train_auc=roc_auc_score(ytr_np, p_tr), val_auc=roc_auc_score(yva_np, p_va),
                       train_logloss=log_loss(ytr_np, p_tr), val_logloss=log_loss(yva_np, p_va))
            score = row["val_auc"]
        else:
            r_tr, r_va = out_tr[:, 0].numpy() * y_scale, out_va[:, 0].numpy() * y_scale
            row.update(train_rmse=float(np.sqrt(mean_squared_error(ytr_np, r_tr))),
                       val_rmse=float(np.sqrt(mean_squared_error(yva_np, r_va))),
                       train_ic=float(spearmanr(ytr_np, r_tr).correlation),
                       val_ic=float(spearmanr(yva_np, r_va).correlation))
            score = row["val_ic"]
        rows.append(row)
        log.info("resnet %s %s -> %.4f best_epoch=%d", kind, params, score, best_epoch)
        if best is None or score > best[0]:
            best = (score, row, hist)
    _, row, hist = best
    scale = (lambda v: v) if kind == "clf" else (lambda v: np.sqrt(v) * y_scale)
    curve = pd.DataFrame({"model": kind, "step": hist["epoch"], "train": scale(hist["train_loss"]),
                          "val": scale(hist["val_loss"]), "best_step": row["best_epoch"]})
    return {k: row[k] for k in grid}, row, int(row["best_epoch"]), curve, pd.DataFrame(rows)
