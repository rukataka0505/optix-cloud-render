"""Headless Linux で moderngl.create_standalone_context() を既定 EGL 化する sitecustomize。

KAGAMI 系の engine_core/engine.py のように `moderngl.create_standalone_context(require=430)` を
引数 backend 未指定で呼ぶ既存スクリプトを、コード無改造のまま RunPod 裸コンテナ上の
NVIDIA EGL (libEGL_nvidia.so.0) で動作させるための軽量フック。

- `OPTIX_MGL_HEADLESS_EGL=1`（コンテナ既定）かつ `DISPLAY` 未設定時のみ有効
- 呼び出し側が明示的に `backend=...` を指定した場合はそのまま尊重する
- OPTIX -> CUDA のような GPU バックエンド格下げ処理は一切行わない
"""
from __future__ import annotations

import os
import sys


def _install_mgl_egl_default() -> None:
    if sys.platform != "linux":
        return
    if os.environ.get("OPTIX_MGL_HEADLESS_EGL", "1") != "1":
        return
    if os.environ.get("DISPLAY"):
        return
    try:
        import moderngl
    except Exception:
        return

    if getattr(moderngl, "_optix_cloud_egl_patched", False):
        return

    orig_create = moderngl.create_standalone_context

    def _create_standalone_context_egl(*args, **kwargs):
        if "backend" not in kwargs or kwargs["backend"] is None:
            kwargs["backend"] = "egl"
        return orig_create(*args, **kwargs)

    moderngl.create_standalone_context = _create_standalone_context_egl
    moderngl._optix_cloud_egl_patched = True


_install_mgl_egl_default()
