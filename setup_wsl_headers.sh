#!/bin/bash
set -e

echo "Updating dnf repositories and installing build dependencies..."
sudo dnf update
sudo dnf install -y gcc make flex bison dwarves openssl-devel elfutils-libelf-devel bc git gawk cpio

KERNEL_VER=$(uname -r)
MAJOR_MINOR=$(echo $KERNEL_VER | cut -d. -f1,2)
BRANCH="linux-msft-wsl-${MAJOR_MINOR}.y"

echo "Detected Kernel Version: $KERNEL_VER"
echo "Target Branch: $BRANCH"

mkdir -p ~/wsl-kernel-headers
cd ~/wsl-kernel-headers

if [ ! -d "WSL2-Linux-Kernel" ]; then
    echo "Cloning Microsoft WSL2 Kernel Source (branch: $BRANCH)..."
    # Shallow clone to save time and disk space
    git clone --depth 1 -b $BRANCH https://github.com/microsoft/WSL2-Linux-Kernel.git
else
    echo "WSL2-Linux-Kernel directory already exists, skipping clone."
fi

cd WSL2-Linux-Kernel

echo "Extracting current kernel configuration..."
zcat /proc/config.gz > .config

echo "Preparing kernel modules (this might take a minute or two)..."
make prepare modules_prepare

echo "Creating symlink for BCC..."
sudo mkdir -p /lib/modules/$KERNEL_VER
sudo ln -snf $(pwd) /lib/modules/$KERNEL_VER/build

echo "Success! BCC should now be able to find the kernel headers."