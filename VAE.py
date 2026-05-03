import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from tqdm import tqdm

FEATURE_COLS = [
    'read_freq', 'write_freq', 'open_freq',
    'exec_freq', 'getdents_freq', 'socket_freq',
    'connect_freq', 'mmap_freq', 'mprotect_freq',
    'write_read_ratio', 'iat_mean_us', 'iat_variance'
]

VAE_THRESHOLD_PERCENTILE = 99.5


def fixed_preprocess(raw: np.ndarray, feature_max: np.ndarray) -> np.ndarray:
    raw = raw.astype(np.float32, copy=True)
    clipped = np.minimum(np.maximum(raw, 0.0), feature_max)
    return clipped / feature_max


def prepare_output(path: str):
    """Allow regenerating artifacts that were previously created under sudo."""
    output_dir = os.path.dirname(path) or '.'
    if os.path.exists(path) and not os.access(path, os.W_OK) and os.access(output_dir, os.W_OK):
        os.unlink(path)


class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim=3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 32)
        self.fc2 = nn.Linear(32, 16)
        self.fc3_mu = nn.Linear(16, latent_dim)
        self.fc3_logvar = nn.Linear(16, latent_dim)
        self.fc4 = nn.Linear(latent_dim, 16)
        self.fc5 = nn.Linear(16, 32)
        self.fc6 = nn.Linear(32, input_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def encode(self, x):
        h1 = self.dropout(self.relu(self.fc1(x)))
        h2 = self.dropout(self.relu(self.fc2(h1)))
        return self.fc3_mu(h2), self.fc3_logvar(h2)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z):
        # No decoder dropout. Reconstruction score should be stable.
        h4 = self.relu(self.fc4(z))
        h5 = self.relu(self.fc5(h4))
        return self.fc6(h5)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def loss_function(recon_x, x, mu, logvar, beta=0.05):
    recon = nn.functional.mse_loss(recon_x, x, reduction='sum')
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon + beta * kld


def reconstruction_losses(model: VAE, tensor_data: torch.Tensor) -> torch.Tensor:
    """Deterministic VAE reconstruction score used for thresholding/inference."""
    mu, _ = model.encode(tensor_data)
    recon = model.decode(mu)
    return torch.sum((recon - tensor_data) ** 2, dim=1)


def train_vae():
    print('Loading data for VAE training...')
    if not os.path.exists('vae_training_features.csv'):
        print('Error: vae_training_features.csv not found.')
        return
    if not os.path.exists('feature_max.npy'):
        print('Error: feature_max.npy not found. Run AE.py first.')
        return

    df = pd.read_csv('vae_training_features.csv')
    normal_data = df[df['label'] == 0][FEATURE_COLS].values.astype(np.float32)
    if len(normal_data) == 0:
        print('Error: no benign data found.')
        return

    feature_max = np.load('feature_max.npy').astype(np.float32)
    normal_scaled = fixed_preprocess(normal_data, feature_max)

    X_train, X_test = train_test_split(normal_scaled, test_size=0.2, random_state=42)
    train_tensor = torch.FloatTensor(X_train)
    test_tensor = torch.FloatTensor(X_test)

    model = VAE(input_dim=len(FEATURE_COLS), latent_dim=3)
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)

    epochs = 20
    batch_size = 128
    pbar = tqdm(range(epochs), desc='Training VAE')
    for epoch in pbar:
        model.train()
        total = 0.0
        perm = torch.randperm(train_tensor.size(0))
        for i in range(0, train_tensor.size(0), batch_size):
            batch = train_tensor[perm[i:i + batch_size]]
            optimizer.zero_grad()
            recon, mu, logvar = model(batch)
            loss = loss_function(recon, batch, mu, logvar)
            loss.backward()
            optimizer.step()
            total += loss.item()
        pbar.set_postfix({'loss': f'{total / len(train_tensor):.5f}'})

    prepare_output('vae_model.pth')
    torch.save(model.state_dict(), 'vae_model.pth')

    print('Calculating VAE threshold from benign reconstruction loss...')
    model.eval()
    with torch.no_grad():
        all_tensor = torch.FloatTensor(normal_scaled)
        losses = reconstruction_losses(model, all_tensor).cpu().numpy()

    threshold = float(np.percentile(losses, VAE_THRESHOLD_PERCENTILE))
    prepare_output('vae_threshold.txt')
    with open('vae_threshold.txt', 'w') as f:
        f.write(str(threshold))
    prepare_output('vae_benign_losses.npy')
    np.save('vae_benign_losses.npy', losses)

    print(f'Saved vae_model.pth and vae_threshold.txt')
    print(f'VAE threshold p{VAE_THRESHOLD_PERCENTILE}: {threshold:.6f}')


if __name__ == '__main__':
    train_vae()
