# RunPod Serverless 裸コンテナ用 OptiX + OpenGL/EGL 並列レンダリングワーカー
#
# 設計根拠:
# - nvidia/cuda:12.4.1-runtime-ubuntu22.04 をベースに採用:
#   RTX 4090 (Ada, driver>=550) と RTX 5090 (Blackwell, driver>=570) の両方の
#   RunPod Secure Cloud ホストでドライバ互換エラーなく起動できる。
#   Blender 5.2.1 LTS 自体は独自バイナリ内に sm_89/sm_120 向け OptiX カーネルを同梱し、
#   NVIDIA Container Toolkit 経由でホスト側の libnvoptix.so.1 / libEGL_nvidia.so.0 を直結する。
# - Modal (gVisor) のような OPTIX -> CUDA 強制フォールバックは一切組み込まない。
#   RTX 4090 / RTX 5090 の RT コア (OptiX) と NVIDIA OpenGL/EGL を本来の全速で稼働させる。

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ARG BLENDER_VER=5.2.1
ARG BLENDER_MAJOR_MINOR=5.2
ARG BLENDER_URL="https://download.blender.org/release/Blender${BLENDER_MAJOR_MINOR}/blender-${BLENDER_VER}-linux-x64.tar.xz"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONIOENCODING=utf-8 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# NVIDIA Container Toolkit に OptiX (compute/utility) + OpenGL/EGL (graphics) + NVENC (video) を全開放させる
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all

# OpenGL/EGL ヘッドレス設定（KAGAMI 系 ModernGL / PyOpenGL 用）
ENV PYOPENGL_PLATFORM=egl \
    OPTIX_MGL_HEADLESS_EGL=1

# Blender / OptiX キャッシュ格納先
ENV OPTIX_CACHE_PATH=/tmp/optix_cache \
    XDG_CACHE_HOME=/tmp/xdg_cache \
    BLENDER_DIR=/opt/blender \
    BLENDER=/opt/blender/blender

# 1. システム依存（Python 3.11 / OpenGL・EGL・GLVND / Blender X11最小ランタイム / FFmpeg / zstd）
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    ca-certificates \
    curl \
    xz-utils \
    zstd \
    ffmpeg \
    libglvnd0 \
    libgl1 \
    libglx0 \
    libegl1 \
    libgles2 \
    libopengl0 \
    libx11-6 \
    libxi6 \
    libxxf86vm1 \
    libxfixes3 \
    libxrender1 \
    libsm6 \
    libxkbcommon0 \
    libgomp1 \
    libfontconfig1 \
    libfreetype6 \
    fonts-noto-cjk \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-distutils \
    && curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py \
    && python3.11 /tmp/get-pip.py \
    && rm -f /tmp/get-pip.py \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python \
    && ln -sf /usr/bin/python3.11 /usr/local/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

# 2. NVIDIA GLVND EGL ICD 定義（ヘッドレス NVIDIA GPU 上で ModernGL / OpenGL 4.3+ EGL を有効化）
RUN mkdir -p /usr/share/glvnd/egl_vendor.d && \
    printf '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}\n' \
    > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

# 3. Blender 5.2.1 LTS 本体を焼き込み（OPTIX シムなし・純正バイナリ直結）
RUN mkdir -p /opt/blender /tmp/optix_cache /tmp/xdg_cache \
    && curl -fsSL "${BLENDER_URL}" -o /tmp/blender.tar.xz \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && rm -f /tmp/blender.tar.xz \
    && ln -sf /opt/blender/blender /usr/local/bin/blender \
    && blender --version

# 4. 標準動画制作・後処理・KAGAMI (ModernGL/Skia)・転送圧縮・RunPod SDK の Python 依存
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir \
        "runpod>=1.7.0" \
        "numpy>=2.0.0" \
        "Pillow>=10.4.0" \
        "scipy>=1.14.0" \
        "OpenEXR>=3.2.0" \
        "imageio>=2.35.0" \
        "imageio-ffmpeg>=0.5.1" \
        "moderngl>=5.11.0" \
        "skia-python>=130.0" \
        "fonttools>=4.53.0" \
        "requests>=2.32.0" \
        "zstandard>=0.23.0"

# 5. ヘッドレス ModernGL 既定 EGL フックを site-packages/.pth 経由で安全配置（既存 sitecustomize を上書きしない）
COPY egl_sitecustomize.py /app/optix_egl_setup.py
RUN python -c "import pathlib, site; sp = pathlib.Path(site.getsitepackages()[0]); (sp / 'optix_egl_setup.pth').write_text('/app\nimport optix_egl_setup\n', encoding='utf-8')"

# 6. ワーカー本体を配置
WORKDIR /app
COPY handler.py /app/handler.py

# RunPod Serverless エントリポイント
CMD ["python", "-u", "/app/handler.py"]
