# eBPF Anomaly Detection

An end-to-end **eBPF telemetry collection and unsupervised deep learning pipeline** that monitors low-level system behavior, learns normal/benign patterns using **Autoencoder (AE)** and **Variational Autoencoder (VAE)** models, and flags anomalies such as simulated worm activity.

## Project Goal & Architecture

Modern system threats—like spreading worms or abnormal process/network behavior—often leave subtle footprints at the kernel and syscall/event layer. This project combines:

1. **Kernel-Level Telemetry (`eBPF` / C):** Uses eBPF tooling, `vmlinux.h`, and C/Python collection components to gather system telemetry and package event data (with helper support for WSL environments).
2. **Data Ingestion & Threat Simulation:** Receives telemetry streams (`ReceiveData.py`) and simulates worm behavior (`WormSimulator.py`) to validate anomaly detection under abnormal/anomalous conditions.
3. **Feature Scaling & Reconstruction Models (`AE` & `VAE`):** Normalizes features using reference maximums (`feature_max.json`, `feature_max.npy`) and trains Autoencoder and Variational Autoencoder models on benign baseline data (`vae_training_features.csv`), measuring reconstruction error against learned thresholds (`ae_threshold.txt`, `vae_threshold.txt`).
4. **C Weight Export (`convert_weights.py`):** Converts trained Autoencoder weights (`ae_model.pth`) into a C header (`ae_weights.h`) for low-overhead or C-integrated inference.

## Repository Structure

```text
eBPFAnomalyDetection-main/
├── AE.py                        # Autoencoder training, evaluation, and/or inference
├── VAE.py                       # Variational Autoencoder training, evaluation, and/or inference
├── WormSimulator.py             # Simulates worm activity to test anomaly detection
├── eBPFDataCollection.py        # Collects eBPF telemetry data
├── ReceiveData.py               # Receives / ingests collected telemetry data
├── convert_weights.py           # Exports PyTorch model weights (e.g., to ae_weights.h)
├── HelloWorld.c                 # Minimal eBPF / C sanity-check program
├── PackageData.c                # C / eBPF logic for packaging/exporting event data
├── vmlinux.h                    # Kernel type definitions header for eBPF
├── setup_wsl_headers.sh         # Environment/header setup script for WSL
├── vae_training_features.csv    # Training feature dataset (~12.8 MB)
├── feature_max.json             # Feature normalization max values (JSON)
├── feature_max.npy              # Feature normalization max values (NumPy)
├── ae_model.pth                 # Saved Autoencoder PyTorch weights
├── ae_benign_losses.npy         # Benign reconstruction loss distribution (AE)
├── ae_threshold.txt             # Anomaly score threshold (AE)
├── ae_weights.h                 # Exported C header containing AE weights
├── vae_model.pth                # Saved Variational Autoencoder PyTorch weights
├── vae_benign_losses.npy        # Benign reconstruction loss distribution (VAE)
├── vae_threshold.txt            # Anomaly score threshold (VAE)
└── README.md                    # Project documentation
