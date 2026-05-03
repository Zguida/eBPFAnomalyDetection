import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Fixed-point scale used by PackageData.c.
SCALE_FACTOR = 1024
LEAKY_RELU_SLOPE = 0.1

FEATURE_COLS = [
    'read_freq', 'write_freq', 'open_freq',
    'exec_freq', 'getdents_freq', 'socket_freq',
    'connect_freq', 'mmap_freq', 'mprotect_freq',
    'write_read_ratio', 'iat_mean_us', 'iat_variance'
]

# IMPORTANT: These caps define the model's input space and must match PackageData.c.
# Tune from benign data percentiles, then keep them stable for deployment.
DEFAULT_FEATURE_MAX = np.array([
    250.0,      # read_count per window
    250.0,      # write_count per window
    250.0,      # open_count per window
    50.0,       # exec_count per window
    250.0,      # getdents_count per window
    50.0,       # socket_count per window
    50.0,       # connect_count per window
    250.0,      # mmap_count per window
    100.0,      # mprotect_count per window
    16.0,       # write/read ratio
    1_000_000.0,       # iat_mean_us
    1_000_000_000.0,   # iat_variance
], dtype=np.float32)


def choose_feature_max(normal_data: np.ndarray) -> np.ndarray:
    """Pick deployment caps from benign data but never below DEFAULT_FEATURE_MAX."""
    p995 = np.percentile(normal_data, 99.5, axis=0).astype(np.float32)
    # Give a little headroom so benign noise does not immediately saturate.
    caps = np.maximum(DEFAULT_FEATURE_MAX, np.ceil(p995 * 1.25))
    caps[caps <= 0] = 1.0
    return caps.astype(np.float32)


def fixed_preprocess(raw: np.ndarray, feature_max: np.ndarray) -> np.ndarray:
    """Must match the eBPF normalization: clamp(raw, max) / max."""
    raw = raw.astype(np.float32, copy=True)
    clipped = np.minimum(np.maximum(raw, 0.0), feature_max)
    return clipped / feature_max


def prepare_output(path: str):
    """Allow regenerating artifacts that were previously created under sudo."""
    output_dir = os.path.dirname(path) or '.'
    if os.path.exists(path) and not os.access(path, os.W_OK) and os.access(output_dir, os.W_OK):
        os.unlink(path)


class LightweightAE(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 6),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            nn.Linear(6, 3),
        )
        self.decoder = nn.Sequential(
            nn.Linear(3, 6),
            nn.LeakyReLU(LEAKY_RELU_SLOPE),
            nn.Linear(6, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def quantize(value: float) -> int:
    return int(np.round(float(value) * SCALE_FACTOR))


def emit_array_1d(name: str, values: np.ndarray, ctype: str = 'long long') -> str:
    items = ', '.join(str(int(v)) for v in values)
    return f'static const {ctype} {name}[{len(values)}] = {{{items}}};\n'


def emit_array_2d(name: str, values: np.ndarray, ctype: str = 'long long') -> str:
    rows = []
    for row in values:
        rows.append('    {' + ', '.join(str(int(v)) for v in row) + '}')
    return f'static const {ctype} {name}[{values.shape[0]}][{values.shape[1]}] = {{\n' + ',\n'.join(rows) + '\n};\n'


def export_header(model: LightweightAE, feature_max: np.ndarray, ae_threshold_float: float, path: str = 'ae_weights.h'):
    prepare_output(path)
    sd = model.state_dict()

    enc0_w = np.vectorize(quantize)(sd['encoder.0.weight'].cpu().numpy())
    enc0_b = np.vectorize(quantize)(sd['encoder.0.bias'].cpu().numpy())
    enc2_w = np.vectorize(quantize)(sd['encoder.2.weight'].cpu().numpy())
    enc2_b = np.vectorize(quantize)(sd['encoder.2.bias'].cpu().numpy())
    dec0_w = np.vectorize(quantize)(sd['decoder.0.weight'].cpu().numpy())
    dec0_b = np.vectorize(quantize)(sd['decoder.0.bias'].cpu().numpy())
    dec2_w = np.vectorize(quantize)(sd['decoder.2.weight'].cpu().numpy())
    dec2_b = np.vectorize(quantize)(sd['decoder.2.bias'].cpu().numpy())

    # PackageData.c computes sum((x - recon)^2) / SCALE_FACTOR where x/recon are fixed-point.
    ae_threshold_fixed = int(np.ceil(ae_threshold_float * SCALE_FACTOR))
    feature_max_u64 = np.ceil(feature_max).astype(np.uint64)

    header = []
    header.append('#ifndef AE_WEIGHTS_H\n#define AE_WEIGHTS_H\n\n')
    header.append('#define SCALE_FACTOR 1024LL\n')
    header.append('#define AE_THRESHOLD %dULL\n\n' % ae_threshold_fixed)
    header.append(emit_array_1d('feature_max', feature_max_u64, ctype='unsigned long long'))
    header.append('\n')
    header.append(emit_array_2d('encoder_0_weight', enc0_w))
    header.append(emit_array_1d('encoder_0_bias', enc0_b))
    header.append(emit_array_2d('encoder_2_weight', enc2_w))
    header.append(emit_array_1d('encoder_2_bias', enc2_b))
    header.append(emit_array_2d('decoder_0_weight', dec0_w))
    header.append(emit_array_1d('decoder_0_bias', dec0_b))
    header.append(emit_array_2d('decoder_2_weight', dec2_w))
    header.append(emit_array_1d('decoder_2_bias', dec2_b))
    header.append('\n#endif\n')

    Path(path).write_text(''.join(header))


def train_ae():
    print('Loading data for kernel AE training...')
    csv_path = 'vae_training_features.csv'
    if not os.path.exists(csv_path):
        print(f'Error: {csv_path} not found.')
        return

    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURE_COLS + ['label'] if c not in df.columns]
    if missing:
        raise ValueError(f'Missing columns: {missing}')

    normal_data = df[df['label'] == 0][FEATURE_COLS].values.astype(np.float32)
    if len(normal_data) == 0:
        print('Error: no benign data label=0 found.')
        return

    feature_max = choose_feature_max(normal_data)
    prepare_output('feature_max.npy')
    np.save('feature_max.npy', feature_max)
    prepare_output('feature_max.json')
    with open('feature_max.json', 'w') as f:
        json.dump({c: float(v) for c, v in zip(FEATURE_COLS, feature_max)}, f, indent=2)

    normal_scaled = fixed_preprocess(normal_data, feature_max)
    X_train, X_test = train_test_split(normal_scaled, test_size=0.2, random_state=42)
    torch.manual_seed(7)
    np.random.seed(7)
    train_tensor = torch.FloatTensor(X_train)
    test_tensor = torch.FloatTensor(X_test)

    model = LightweightAE(input_dim=len(FEATURE_COLS))
    optimizer = optim.Adam(model.parameters(), lr=0.005, weight_decay=1e-6)
    criterion = nn.MSELoss()

    epochs = 50
    batch_size = 512
    print('Training eBPF-compatible AE...')
    pbar = tqdm(range(epochs), desc='Training AE')
    for epoch in pbar:
        model.train()
        train_loss = 0.0
        perm = torch.randperm(train_tensor.size(0))
        for i in range(0, train_tensor.size(0), batch_size):
            batch = train_tensor[perm[i:i + batch_size]]
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch.size(0)
        avg = train_loss / len(train_tensor)
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            model.eval()
            with torch.no_grad():
                val = criterion(model(test_tensor), test_tensor).item()
            pbar.set_postfix({'train': f'{avg:.5f}', 'val': f'{val:.5f}'})
        else:
            pbar.set_postfix({'train': f'{avg:.5f}'})

    model.eval()
    with torch.no_grad():
        all_tensor = torch.FloatTensor(normal_scaled)
        recon = model(all_tensor)
        losses = torch.sum((recon - all_tensor) ** 2, dim=1).cpu().numpy()

    ae_threshold = float(np.percentile(losses, 97.5))
    # Minimum threshold prevents tiny quantization differences from flooding userspace.
    ae_threshold = max(ae_threshold, 0.005)

    prepare_output('ae_model.pth')
    torch.save(model.state_dict(), 'ae_model.pth')
    prepare_output('ae_threshold.txt')
    with open('ae_threshold.txt', 'w') as f:
        f.write(str(ae_threshold))
    prepare_output('ae_benign_losses.npy')
    np.save('ae_benign_losses.npy', losses)
    export_header(model, feature_max, ae_threshold, 'ae_weights.h')

    print(f'Saved ae_model.pth, ae_weights.h, ae_threshold.txt')
    print(f'AE threshold float: {ae_threshold:.6f}')
    print(f'AE threshold fixed: {int(np.ceil(ae_threshold * SCALE_FACTOR))}')


if __name__ == '__main__':
    train_ae()
