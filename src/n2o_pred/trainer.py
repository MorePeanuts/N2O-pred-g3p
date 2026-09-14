"""One training and prediction loop for both observation- and daily-step RNNs."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import collate_fn
from .utils import create_logger

logger = create_logger(__name__)


@dataclass
class RNNTrainConfig:
    max_epochs: int = 300
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 30
    gradient_clip: float = 5.0
    device: str = 'auto'
    embedding_dim: int = 32
    hidden_size: int = 256
    num_layers: int = 3
    rnn_type: str = 'LSTM'
    dropout: float = 0.3

    def to_dict(self):
        return asdict(self)

    def model_kwargs(self):
        return {
            k: getattr(self, k)
            for k in ('embedding_dim', 'hidden_size', 'num_layers', 'rnn_type', 'dropout')
        }


@dataclass
class RFTrainConfig:
    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_split: int = 10
    min_samples_leaf: int = 5
    max_features: str = 'sqrt'
    random_state: int = 42
    n_jobs: int = -1

    def to_dict(self):
        return asdict(self)


def resolve_device(device):
    if device == 'auto':
        # Packed sequences have broad CPU/CUDA support; CPU is the portable default.
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    resolved = torch.device(device)
    if resolved.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable; use --device cpu or auto')
    return resolved


def forward_batch(model, batch, device):
    return model(
        *(
            batch[key].to(device)
            for key in (
                'static_numeric',
                'static_categorical',
                'dynamic_numeric',
                'dynamic_categorical',
                'seq_lengths',
            )
        )
    )


def observed_predictions(predictions, batch, device):
    gathered = predictions.gather(1, batch['observation_indices'].to(device))
    mask = batch['label_mask'].to(device)
    return gathered[mask], batch['targets'].to(device)[mask]


def _epoch(model, loader, device, optimizer=None, gradient_clip=5.0):
    model.train(optimizer is not None)
    total_error, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            pred, target = observed_predictions(forward_batch(model, batch, device), batch, device)
            if not len(target):
                continue
            loss = torch.nn.functional.mse_loss(pred, target)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
                optimizer.step()
            total_error += loss.item() * len(target)
            count += len(target)
    if not count:
        raise ValueError('No measured labels in training/validation partition')
    return total_error / count


def train_rnn_predictor(model, train_dataset, val_dataset, config, save_dir):
    if min(config.max_epochs, config.batch_size, config.patience) < 1:
        raise ValueError('max_epochs, batch_size and patience must be positive')
    if not len(train_dataset) or not len(val_dataset):
        raise ValueError('LSTM requires nonempty growing-season training and validation partitions')
    device = resolve_device(config.device)
    model.to(device)
    train = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, collate_fn=collate_fn
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=max(1, config.patience // 3)
    )
    history, best_loss, stale = [], float('inf'), 0
    best_path = Path(save_dir) / 'best_model.pt'
    best_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, config.max_epochs + 1):
        train_loss = _epoch(model, train, device, optimizer, config.gradient_clip)
        val_loss = _epoch(model, val, device)
        scheduler.step(val_loss)
        history.append(
            {
                'epoch': epoch,
                'train_loss': train_loss,
                'val_loss': val_loss,
                'learning_rate': optimizer.param_groups[0]['lr'],
            }
        )
        logger.info(f'Epoch {epoch}: train={train_loss:.6f}, val={val_loss:.6f}')
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            torch.save(
                {'model_state_dict': model.state_dict(), 'epoch': epoch, 'val_loss': val_loss},
                best_path,
            )
        else:
            stale += 1
            if stale >= config.patience:
                break
    model.load_state_dict(
        torch.load(best_path, map_location=device, weights_only=True)['model_state_dict']
    )
    return {'history': history, 'best_epoch': best_epoch, 'best_val_loss': best_loss}


def predict_rnn(model, dataset, *, device='auto', batch_size=64, return_daily=False):
    device = resolve_device(device)
    model.to(device).eval()
    measured, daily = [], []
    with torch.no_grad():
        for batch in DataLoader(
            dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
        ):
            output = forward_batch(model, batch, device).cpu().numpy()
            for i, length in enumerate(batch['seq_lengths'].tolist()):
                values = dataset.inverse_transform_targets(output[i, :length])
                indices = batch['observation_indices'][i][batch['observation_mask'][i]].numpy()
                measured.extend(values[indices])
                if return_daily:
                    daily.append(values)
    return (np.asarray(measured), daily) if return_daily else np.asarray(measured)
