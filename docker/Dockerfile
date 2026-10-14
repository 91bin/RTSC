# Base image (matches host CUDA 12.9, cuDNN devel variant)
FROM nvidia/cuda:12.9.0-cudnn-devel-ubuntu22.04

# Prevent interactive prompts during apt-get
ENV DEBIAN_FRONTEND=noninteractive

# Build args for aligning container user UID/GID with the host (injected by compose)
ARG USERNAME=vscode
ARG USER_UID=1010
ARG USER_GID=1010

# System packages + create user with the requested UID/GID
RUN apt-get update && \
    apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    git \
    curl \
    wget \
    ca-certificates \
    gnupg2 \
    sudo \
    tar \
    build-essential && \
    groupadd --gid ${USER_GID} ${USERNAME} && \
    useradd --uid ${USER_UID} --gid ${USER_GID} -m --shell /bin/bash ${USERNAME} && \
    echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# CUDA environment (used for source builds inside the container)
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Working directory (the host repo is bind-mounted here)
WORKDIR /app

# No COPY / no chown: the host directory is bind-mounted at /app, and the
# container user's UID matches the host user's UID so permissions align.

USER ${USERNAME}

CMD ["bash"]
