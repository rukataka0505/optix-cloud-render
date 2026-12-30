"""RunPod Serverless 裸コンテナ用 OptiX + OpenGL/EGL 並列レンダリングワーカー。

設計原則:
1. OPTIX -> CUDA の強制フォールバックは一切行わない。
   裸コンテナ上の RTX 4090 / RTX 5090 の RT コア (OptiX) および NVIDIA OpenGL/EGL を
   本来の全速で使用する。GPU / OptiX 検出失敗時は黙って CPU 落ちせず、
   構造化ログを出力して安全にエラー終了する（課金暴走防止）。
2. 原子保存 (.part -> os.replace) と破損・一時ファイル (.part / .tmp) 除外。
3. 16bit 単層 DWAA EXR 親和性: EXR 統計を自動計測し、未圧縮/多層 EXR 肥大を警告。
4. 転送圧縮 (tar.zst / tar.gz / tar) と 3系統のペイロード受け渡し
   (inline base64 / S3等 presigned URL / RunPod Network Volume) を自動ネゴシエーション。
5. ワーカー内ハードタイムアウト（プロセスグループごと確実に終了し、ゾンビ Blender を残さない）。
"""
from __future__ import annotations

import base64
import ctypes
import ctypes.util
import hashlib
import io
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    import zstandard as zstd  # type: ignore
except ImportError:
    zstd = None


DEFAULT_WORKER_TIMEOUT_SEC = 900
MAX_WORKER_TIMEOUT_SEC = 1800
# RunPod Serverless /status JSON 上限 (~20MB) を安全に下回る既定インライン上限 (12 MiB raw -> ~16 MiB b64)
DEFAULT_INLINE_MAX_BYTES = 12 * 1024 * 1024
TEMP_SUFFIXES = (".part", ".tmp")
TEMP_STEM_SUFFIXES = (".part", ".tmp")
EXR_LARGE_AVG_WARN_BYTES = 4 * 1024 * 1024  # 16bit DWAA (~0.5MB) 比で過大な多層/無圧縮 EXR の検知閾値


def _log(msg: str) -> None:
    print(f"[optix-worker] {msg}", flush=True)


def _is_temp_artifact(path: Path) -> bool:
    """書き込み途中の一時ファイル (.part / .tmp / *.part.exr 等) か判定する。"""
    name_low = path.name.lower()
    if any(name_low.endswith(s) for s in TEMP_SUFFIXES):
        return True
    stem_low = path.stem.lower()
    if any(stem_low.endswith(s) for s in TEMP_STEM_SUFFIXES):
        return True
    return False


def _probe_shared_lib(candidates: list[str]) -> str | None:
    for lib_name in candidates:
        try:
            ctypes.CDLL(lib_name)
            return lib_name
        except OSError:
            continue
    return None


def probe_gpu_environment() -> dict[str, Any]:
    """ホストの NVIDIA GPU・OptiX・EGL ランタイム状態を非破壊で診断する。"""
    info: dict[str, Any] = {
        "platform": sys.platform,
        "gpu_detected": False,
        "gpu_names": [],
        "driver_version": None,
        "vram_mb": [],
        "optix_lib": None,
        "optix_ready": False,
        "egl_lib": None,
        "egl_ready": False,
        "cuda_fallback_forced": False,  # 常に False（Modal 型 CUDA 強制格下げは絶対に行わない）
        "warnings": [],
    }

    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [
                    nvidia_smi,
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                for line in proc.stdout.strip().splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 3:
                        info["gpu_names"].append(parts[0])
                        info["driver_version"] = parts[1]
                        try:
                            info["vram_mb"].append(int(float(parts[2])))
                        except ValueError:
                            pass
                info["gpu_detected"] = len(info["gpu_names"]) > 0
            else:
                info["warnings"].append(
                    f"nvidia-smi returned rc={proc.returncode}: {(proc.stderr or '').strip()[:200]}"
                )
        except Exception as exc:
            info["warnings"].append(f"nvidia-smi probe failed: {exc}")
    else:
        info["warnings"].append("nvidia-smi not found in PATH")

    if sys.platform == "linux":
        optix_lib = _probe_shared_lib(["libnvoptix.so.1", "libnvoptix.so"])
        egl_lib = _probe_shared_lib(["libEGL_nvidia.so.0", "libEGL.so.1"])
        info["optix_lib"] = optix_lib
        info["egl_lib"] = egl_lib
        info["optix_ready"] = bool(info["gpu_detected"] and optix_lib)
        info["egl_ready"] = bool(info["gpu_detected"] and egl_lib)
        if info["gpu_detected"] and not optix_lib:
            info["warnings"].append(
                "NVIDIA GPU は検出されたが libnvoptix.so.1 が見つかりません。"
                "NVIDIA_DRIVER_CAPABILITIES=all および裸コンテナ環境を確認してください。"
            )
        if info["gpu_detected"] and not egl_lib:
            info["warnings"].append(
                "libEGL_nvidia.so.0 / libEGL.so.1 が見つかりません（KAGAMI/ModernGL EGL 非対応の可能性）。"
            )
    elif sys.platform == "win32":
        optix_lib = _probe_shared_lib(["nvoptix.dll"])
        info["optix_lib"] = optix_lib
        info["optix_ready"] = bool(info["gpu_detected"] and optix_lib)
        info["egl_ready"] = bool(info["gpu_detected"])

    return info


def _safe_extract_tar(tf: tarfile.TarFile, dest: Path) -> None:
    """パストラバーサルを防ぎつつ tar を安全展開する。"""
    dest_resolved = dest.resolve()
    for member in tf.getmembers():
        if member.isdev():
            raise ValueError(f"危険なデバイスエントリを拒否しました: {member.name}")
        target = (dest_resolved / member.name).resolve()
        try:
            target.relative_to(dest_resolved)
        except ValueError as exc:
            raise ValueError(f"パストラバーサルを拒否しました: {member.name}") from exc
        if member.issym() or member.islnk():
            link_target = (target.parent / member.linkname).resolve()
            try:
                link_target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"危険なシンボリックリンクを拒否しました: {member.name} -> {member.linkname}") from exc
    if hasattr(tarfile, "data_filter"):
        tf.extractall(dest_resolved, filter="data")
    else:
        tf.extractall(dest_resolved)


def unpack_archive_bytes(data: bytes, dest: Path, compression: str = "auto") -> str:
    """tar.zst / tar.gz / tar バイト列を自動判別して安全に展開する。"""
    comp = (compression or "auto").lower()
    if comp == "auto":
        if data[:4] == b"\x28\xb5\x2f\xfd":
            comp = "zst"
        elif data[:2] == b"\x1f\x8b":
            comp = "gz"
        else:
            comp = "none"

    if comp == "zst":
        if zstd is None:
            raise RuntimeError("zst 圧縮アーカイブを受信しましたが zstandard パッケージが未導入です")
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(io.BytesIO(data)) as reader:
            raw_tar = reader.read()
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
            _safe_extract_tar(tf, dest)
        return "zst"

    if comp == "gz":
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            _safe_extract_tar(tf, dest)
        return "gz"

    if comp in ("none", "tar", "raw"):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
            _safe_extract_tar(tf, dest)
        return "none"

    raise ValueError(f"未対応の圧縮形式: {compression}")


def _choose_output_compression(
    requested: str,
    accepted: list[str] | None,
    files: list[Path],
) -> str:
    """クライアント対応形式とファイル特性から最適な出力圧縮形式を決定する。"""
    allowed = [c.lower() for c in (accepted or ["zst", "gz", "none"])]
    req = (requested or "auto").lower()

    if req != "auto":
        if req == "zst" and zstd is None:
            _log("warn: zst 指定ですが zstandard 未導入のため gz へフォールバックします")
            return "gz" if "gz" in allowed else "none"
        if req not in allowed:
            for fallback in ("zst", "gz", "none"):
                if fallback in allowed and (fallback != "zst" or zstd is not None):
                    return fallback
            return "none"
        return req

    # auto 選択: PNG/MP4/MKV 等が主体なら zst(高速スキップ) または無圧縮 tar、EXR/JSON 等は zst -> gz
    precompressed_exts = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".mkv", ".mov", ".zip", ".zst", ".gz"}
    if files and all(p.suffix.lower() in precompressed_exts for p in files):
        if "none" in allowed:
            return "none"
    if "zst" in allowed and zstd is not None:
        return "zst"
    if "gz" in allowed:
        return "gz"
    return "none"


def pack_outputs_atomic(
    out_root: Path,
    files: list[Path],
    dest_path: Path,
    compression: str,
) -> tuple[Path, int, str]:
    """出力ファイル群を .part へ書き出してから os.replace で原子保存し、(path, size, sha256) を返す。"""
    part_path = dest_path.with_name(dest_path.name + ".part")
    try:
        if compression == "zst":
            if zstd is None:
                raise RuntimeError("zstandard が未導入です")
            cctx = zstd.ZstdCompressor(level=3)
            with open(part_path, "wb") as raw_f:
                with cctx.stream_writer(raw_f, closefd=False) as zf:
                    with tarfile.open(fileobj=zf, mode="w|") as tf:
                        for p in files:
                            tf.add(p, arcname=p.relative_to(out_root).as_posix())
        elif compression == "gz":
            with tarfile.open(part_path, mode="w:gz", compresslevel=4) as tf:
                for p in files:
                    tf.add(p, arcname=p.relative_to(out_root).as_posix())
        elif compression in ("none", "tar"):
            with tarfile.open(part_path, mode="w") as tf:
                for p in files:
                    tf.add(p, arcname=p.relative_to(out_root).as_posix())
        else:
            raise ValueError(f"未対応の出力圧縮形式: {compression}")

        os.replace(part_path, dest_path)
    finally:
        if part_path.exists():
            part_path.unlink(missing_ok=True)

    h = hashlib.sha256()
    size = 0
    with open(dest_path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return dest_path, size, h.hexdigest()


def _download_url(url: str, timeout_sec: int = 180) -> bytes:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        return resp.read()


def _upload_file_put(url: str, file_path: Path, content_type: str = "application/octet-stream", timeout_sec: int = 300) -> None:
    data = file_path.read_bytes()
    req = urllib.request.Request(
        url,
        data=data,
        method="PUT",
        headers={
            "Content-Type": content_type,
            "Content-Length": str(len(data)),
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        if resp.status not in (200, 201, 204):
            raise RuntimeError(f"出力アーカイブ PUT アップロード失敗: HTTP {resp.status}")


def _run_command_with_timeout(
    cmd: str,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int,
) -> tuple[int, str, str, bool]:
    """サブプロセスを実行し、タイムアウト時はプロセスグループごと確実に停止する。"""
    popen_kwargs: dict[str, Any] = {
        "shell": True,
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "posix":
        popen_kwargs["start_new_session"] = True
    elif os.name == "nt":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

    proc = subprocess.Popen(cmd, **popen_kwargs)
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        returncode = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        _log(f"TIMEOUT ({timeout_sec}s): プロセスグループを強制停止します")
        try:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    stdout, stderr = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    stdout, stderr = proc.communicate(timeout=5)
            else:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    timeout=5,
                )
                try:
                    stdout, stderr = proc.communicate(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    stdout, stderr = proc.communicate(timeout=5)
        except Exception:
            proc.kill()
            stdout, stderr = proc.communicate()
        returncode = 124
    return returncode, stdout or "", stderr or "", timed_out


def _analyze_exr_affinity(files: list[Path]) -> dict[str, Any]:
    """16bit 単層 DWAA EXR 親和性の軽量診断（サイズ統計と肥大警告）。"""
    exr_files = [p for p in files if p.suffix.lower() == ".exr"]
    if not exr_files:
        return {"exr_count": 0, "avg_exr_kb": 0.0, "dwaa_affinity_warning": None}
    total_exr_bytes = sum(p.stat().st_size for p in exr_files)
    avg_bytes = total_exr_bytes / len(exr_files)
    warn = None
    if avg_bytes >= EXR_LARGE_AVG_WARN_BYTES:
        warn = (
            f"EXR 平均サイズが {avg_bytes / (1024 * 1024):.2f} MB/枚と大きいです。"
            "単層 16bit DWAA EXR (約0.5MB/枚) へ切り替えると転送・容量を約95%削減できます。"
        )
    return {
        "exr_count": len(exr_files),
        "avg_exr_kb": round(avg_bytes / 1024.0, 1),
        "dwaa_affinity_warning": warn,
    }


def _collect_input_payload(job_input: dict[str, Any]) -> tuple[bytes, str]:
    """入力ソースアーカイブを取得する（inline base64 / URL / Network Volume）。"""
    compression = str(job_input.get("payload_compression", "auto"))
    if job_input.get("payload_b64"):
        return base64.b64decode(job_input["payload_b64"]), compression
    if job_input.get("payload_url"):
        return _download_url(str(job_input["payload_url"])), compression
    if job_input.get("volume_payload_path"):
        vp = Path(str(job_input["volume_payload_path"]))
        if not vp.is_file():
            raise FileNotFoundError(f"Network Volume ペイロードが見つかりません: {vp}")
        return vp.read_bytes(), compression
    raise ValueError("payload_b64 / payload_url / volume_payload_path のいずれかが必須です")


def execute_job(job_input: dict[str, Any]) -> dict[str, Any]:
    """1ワーカー分のジョブを実行して結果辞書を返す（RunPod handler 本体およびテスト共通）。"""
    t0 = time.perf_counter()

    plan = dict(job_input.get("plan") or {})
    worker_id = int(plan.get("worker", 0))
    workers = int(plan.get("workers", 1))
    start = int(plan.get("start", 0))
    end_excl = int(plan.get("end_excl", start + 1))
    end_incl = int(plan.get("end_incl", max(start, end_excl - 1)))
    frames_spec = str(plan.get("frames_spec", f"{start}-{end_incl}" if end_incl > start else str(start)))
    frame_count = int(plan.get("frame_count", max(0, end_excl - start)))

    cmd_template = str(job_input.get("cmd_template") or "")
    if not cmd_template.strip():
        return {
            "ok": False,
            "worker": worker_id,
            "frames_spec": frames_spec,
            "frame_count": frame_count,
            "returncode": 2,
            "error": "cmd_template が空です",
            "wall_sec": round(time.perf_counter() - t0, 2),
        }

    timeout_sec = int(job_input.get("timeout_sec", DEFAULT_WORKER_TIMEOUT_SEC))
    timeout_sec = max(1, min(timeout_sec, MAX_WORKER_TIMEOUT_SEC))
    require_gpu = bool(job_input.get("require_gpu", True))
    require_optix = bool(job_input.get("require_optix", False))
    require_egl = bool(job_input.get("require_egl", False))
    extra_env = dict(job_input.get("extra_env") or {})
    output_compression_req = str(job_input.get("output_compression", "auto"))
    accepted_compressions = job_input.get("accepted_compressions") or ["zst", "gz", "none"]
    inline_max_bytes = int(job_input.get("inline_max_bytes", DEFAULT_INLINE_MAX_BYTES))
    upload_url = job_input.get("upload_url")
    volume_out_path = job_input.get("volume_out_path")

    # 1. GPU / OptiX / EGL 診断（OPTIX -> CUDA 強制格下げは絶対に行わない）
    gpu_diag = probe_gpu_environment()
    _log(
        f"worker={worker_id} frames={frames_spec} gpu_detected={gpu_diag['gpu_detected']} "
        f"gpus={gpu_diag['gpu_names']} optix_ready={gpu_diag['optix_ready']} "
        f"egl_ready={gpu_diag['egl_ready']} cuda_fallback_forced=False"
    )
    for w in gpu_diag.get("warnings", []):
        _log(f"warn: {w}")

    if require_gpu and not gpu_diag["gpu_detected"]:
        err = (
            "NVIDIA GPU を検出できませんでした。"
            "OptiX クラウドワーカーは課金無駄遣いを防ぐため CPU フォールバックせず安全終了します。"
        )
        _log(f"ERROR: {err}")
        return {
            "ok": False,
            "worker": worker_id,
            "frames_spec": frames_spec,
            "frame_count": frame_count,
            "returncode": 101,
            "error": err,
            "gpu_diagnostics": gpu_diag,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "cmd_sec": 0.0,
            "upload_sec": 0.0,
            "file_count": 0,
            "raw_mb": 0.0,
            "transfer_used": "none",
            "stdout_tail": "",
            "stderr_tail": err,
        }

    if require_optix and not gpu_diag["optix_ready"]:
        err = (
            "NVIDIA OptiX ランタイム (libnvoptix) が利用できません。"
            "CUDA への自動格下げは行わず安全終了します（ホストドライバ・裸コンテナ設定を確認してください）。"
        )
        _log(f"ERROR: {err}")
        return {
            "ok": False,
            "worker": worker_id,
            "frames_spec": frames_spec,
            "frame_count": frame_count,
            "returncode": 102,
            "error": err,
            "gpu_diagnostics": gpu_diag,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "cmd_sec": 0.0,
            "upload_sec": 0.0,
            "file_count": 0,
            "raw_mb": 0.0,
            "transfer_used": "none",
            "stdout_tail": "",
            "stderr_tail": err,
        }

    if require_egl and not gpu_diag["egl_ready"]:
        err = "NVIDIA OpenGL/EGL ランタイム (libEGL_nvidia) が利用できません。"
        _log(f"ERROR: {err}")
        return {
            "ok": False,
            "worker": worker_id,
            "frames_spec": frames_spec,
            "frame_count": frame_count,
            "returncode": 103,
            "error": err,
            "gpu_diagnostics": gpu_diag,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "cmd_sec": 0.0,
            "upload_sec": 0.0,
            "file_count": 0,
            "raw_mb": 0.0,
            "transfer_used": "none",
            "stdout_tail": "",
            "stderr_tail": err,
        }

    with tempfile.TemporaryDirectory(prefix="optix_cloud_worker_") as tmp:
        tmp_path = Path(tmp)
        work_root = tmp_path / "proj"
        out_root = tmp_path / "out"
        work_root.mkdir(parents=True, exist_ok=True)
        out_root.mkdir(parents=True, exist_ok=True)

        # 2. 入力アーカイブ取得＆安全展開
        payload_bytes, in_comp_req = _collect_input_payload(job_input)
        expected_in_sha = job_input.get("payload_sha256")
        if expected_in_sha:
            actual_in_sha = hashlib.sha256(payload_bytes).hexdigest()
            if actual_in_sha != expected_in_sha:
                raise RuntimeError(f"入力ペイロード SHA-256 不一致: expected={expected_in_sha} actual={actual_in_sha}")
        in_comp_used = unpack_archive_bytes(payload_bytes, work_root, in_comp_req)

        # 3. コマンド展開（modal_render.py と 100% 同一のプレースホルダ契約）
        cmd = cmd_template.format(
            worker=worker_id,
            workers=workers,
            part=f"{worker_id}/{workers}",
            start=start,
            end=end_excl,
            end_incl=end_incl,
            frames=frames_spec,
            out_dir=str(out_root),
            proj_dir=str(work_root),
        )

        # 4. 実行環境変数（OPTIX 原速維持・CUDA 強制シムは注入しない）
        env = os.environ.copy()
        env.update(
            {
                "DEV": "OPTIX",
                "OPTIX_CLOUD_GPU": "1",
                "OPTIX_CLOUD_WORKER": str(worker_id),
                "OPTIX_CLOUD_WORKERS": str(workers),
                "OPTIX_ATOMIC_SUFFIX": ".part",
                "OPTIX_EXR_CODEC": "DWAA",
                "OPTIX_EXR_DEPTH": "16",
                "OPTIX_MGL_HEADLESS_EGL": "1",
                "PYOPENGL_PLATFORM": "egl",
            }
        )
        # Modal 用のフォールバック変数が誤って引き継がれていても無効化
        env.pop("MODAL_BLENDER_CUDA_FALLBACK", None)
        for k, v in extra_env.items():
            env[str(k)] = str(v)

        t_cmd0 = time.perf_counter()
        returncode, stdout, stderr, timed_out = _run_command_with_timeout(
            cmd=cmd,
            cwd=work_root,
            env=env,
            timeout_sec=timeout_sec,
        )
        cmd_sec = round(time.perf_counter() - t_cmd0, 2)

        # 5. 出力ファイル収集（書き込み途中の .part / .tmp は厳格に除外）
        all_files = [p for p in sorted(out_root.rglob("*")) if p.is_file()]
        skipped_temps = [p.relative_to(out_root).as_posix() for p in all_files if _is_temp_artifact(p)]
        files = [p for p in all_files if not _is_temp_artifact(p)]
        file_count = len(files)
        raw_bytes = sum(p.stat().st_size for p in files)
        exr_stats = _analyze_exr_affinity(files)
        if exr_stats["dwaa_affinity_warning"]:
            _log(f"warn: {exr_stats['dwaa_affinity_warning']}")

        # 6. 原子アーカイブ化＆返却
        upload_sec = 0.0
        transfer_used = "empty"
        out_comp_used = "none"
        output_b64 = ""
        output_sha256 = ""
        output_bytes = 0
        payload_error = None

        if file_count > 0:
            out_comp_used = _choose_output_compression(output_compression_req, accepted_compressions, files)
            ext_map = {"zst": ".tar.zst", "gz": ".tar.gz", "none": ".tar"}
            archive_path = tmp_path / f"worker_{worker_id:03d}{ext_map[out_comp_used]}"
            _, output_bytes, output_sha256 = pack_outputs_atomic(
                out_root=out_root,
                files=files,
                dest_path=archive_path,
                compression=out_comp_used,
            )

            if volume_out_path:
                t_up = time.perf_counter()
                vol_dest = Path(str(volume_out_path))
                vol_dest.parent.mkdir(parents=True, exist_ok=True)
                vol_part = vol_dest.with_name(vol_dest.name + ".part")
                try:
                    shutil.copy2(archive_path, vol_part)
                    os.replace(vol_part, vol_dest)
                finally:
                    if vol_part.exists():
                        vol_part.unlink(missing_ok=True)
                upload_sec = round(time.perf_counter() - t_up, 2)
                transfer_used = "volume"
            elif upload_url:
                t_up = time.perf_counter()
                _upload_file_put(str(upload_url), archive_path)
                upload_sec = round(time.perf_counter() - t_up, 2)
                transfer_used = "s3"
            else:
                if output_bytes > inline_max_bytes:
                    payload_error = (
                        f"出力アーカイブ ({output_bytes / (1024 * 1024):.2f} MB) がインライン上限 "
                        f"({inline_max_bytes / (1024 * 1024):.2f} MB) を超過しました。"
                        "16bit DWAA EXR 化、--max-frames-per-task の縮小、または S3/R2 (OPTIX_S3_*) を設定してください。"
                    )
                    _log(f"ERROR: {payload_error}")
                    transfer_used = "too_large"
                else:
                    output_b64 = base64.b64encode(archive_path.read_bytes()).decode("ascii")
                    transfer_used = "inline"

        ok = (returncode == 0) and (not timed_out) and (payload_error is None)
        result: dict[str, Any] = {
            "ok": ok,
            "worker": worker_id,
            "frames_spec": frames_spec,
            "frame_count": frame_count,
            "returncode": returncode,
            "timed_out": timed_out,
            "error": payload_error or ("worker timeout" if timed_out else None),
            "cmd_sec": cmd_sec,
            "upload_sec": upload_sec,
            "wall_sec": round(time.perf_counter() - t0, 2),
            "file_count": file_count,
            "skipped_temp_files": skipped_temps,
            "raw_mb": round(raw_bytes / (1024 * 1024), 3),
            "archive_mb": round(output_bytes / (1024 * 1024), 3),
            "input_compression": in_comp_used,
            "output_compression": out_comp_used,
            "output_bytes": output_bytes,
            "output_sha256": output_sha256,
            "transfer_used": transfer_used,
            "output_b64": output_b64,
            "volume_out_path": str(volume_out_path) if (volume_out_path and transfer_used == "volume") else None,
            "exr_stats": exr_stats,
            "gpu_diagnostics": gpu_diag,
            "stdout_tail": stdout[-2500:] if stdout else "",
            "stderr_tail": stderr[-2000:] if stderr else "",
        }
        return result


def handler(job: dict[str, Any]) -> dict[str, Any]:
    """RunPod Serverless 標準ハンドラ関数。"""
    job_input = job.get("input") if isinstance(job, dict) else None
    if not isinstance(job_input, dict):
        return {"ok": False, "returncode": 2, "error": "job['input'] が辞書ではありません"}
    try:
        return execute_job(job_input)
    except Exception as exc:
        _log(f"Unhandled exception: {exc}")
        return {
            "ok": False,
            "returncode": 1,
            "error": f"{type(exc).__name__}: {exc}",
            "stderr_tail": f"{type(exc).__name__}: {exc}",
        }


if __name__ == "__main__":
    import runpod  # type: ignore

    _log("Starting RunPod Serverless OptiX worker...")
    diag = probe_gpu_environment()
    _log(
        f"Boot diagnostics: gpu_detected={diag['gpu_detected']} gpus={diag['gpu_names']} "
        f"driver={diag['driver_version']} optix_ready={diag['optix_ready']} egl_ready={diag['egl_ready']}"
    )
    runpod.serverless.start({"handler": handler})
