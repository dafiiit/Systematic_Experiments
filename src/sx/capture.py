"""Automatic capture of everything a run depends on: code, environment, data, hardware."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .store import Store, read_json, write_json

MAX_UNTRACKED_FILE = 1_000_000  # bytes; larger untracked files are listed, not copied
SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".cfg", ".ini", ".txt", ".md", ".sh"}


def _run(cmd: list[str], cwd: Path | None = None, timeout: float = 10) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return out.stdout if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "unknown"


# --------------------------------------------------------------------------- code


def capture_code(run_dir: Path, cwd: Path | None = None) -> dict:
    """Git commit, dirty state, and a patch + untracked sources so a dirty run
    can still be re-run exactly."""
    cwd = Path(cwd or os.getcwd())
    entry = Path(sys.argv[0]).resolve() if sys.argv and sys.argv[0] not in ("", "-c") else None
    info: dict[str, Any] = {
        "entrypoint": str(entry) if entry else None,
        "argv": list(sys.argv),
        "cwd": str(cwd),
    }
    if entry and entry.is_file():
        info["entrypoint_sha256"] = file_sha256(entry)
    top = _run(["git", "rev-parse", "--show-toplevel"], cwd)
    if not top:
        info["git"] = False
        return info
    top_p = Path(top.strip())
    info.update(
        git=True,
        root=str(top_p),
        commit=(_run(["git", "rev-parse", "HEAD"], cwd) or "").strip() or None,
        branch=(_run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd) or "").strip() or None,
        remote=(_run(["git", "config", "--get", "remote.origin.url"], cwd) or "").strip() or None,
    )
    if entry:
        try:
            info["entrypoint_rel"] = str(entry.relative_to(top_p))
        except ValueError:
            pass
    try:
        info["cwd_rel"] = str(cwd.resolve().relative_to(top_p))
    except ValueError:
        info["cwd_rel"] = None
    status = _run(["git", "status", "--porcelain"], cwd) or ""
    lines = [l for l in status.splitlines() if l.strip() and ".sx/" not in l]
    info["dirty"] = bool(lines)
    if lines:
        diff = _run(["git", "diff", "HEAD", "--binary"], cwd, timeout=30) or ""
        if diff:
            (run_dir / "code.diff").write_text(diff, encoding="utf-8")
            info["diff"] = "code.diff"
        untracked = [l[3:] for l in lines if l.startswith("??")]
        copied, skipped = [], []
        for rel in untracked:
            for f in _expand(top_p / rel):
                r = f.relative_to(top_p)
                if f.suffix in SOURCE_SUFFIXES and f.stat().st_size <= MAX_UNTRACKED_FILE:
                    dest = run_dir / "code_untracked" / r
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dest)
                    copied.append(str(r))
                else:
                    skipped.append(str(r))
        info["untracked_copied"] = copied[:500]
        info["untracked_skipped"] = skipped[:500]
    return info


def _expand(p: Path) -> list[Path]:
    if p.is_file():
        return [p]
    if p.is_dir():
        out = []
        for f in p.rglob("*"):
            if f.is_file() and ".sx" not in f.parts and "__pycache__" not in f.parts:
                out.append(f)
                if len(out) > 2000:
                    break
        return out
    return []


# -------------------------------------------------------------------- environment

LOCKFILES = ("uv.lock", "poetry.lock", "Pipfile.lock", "requirements.txt", "requirements.lock", "environment.yml", "pyproject.toml")


def capture_env(run_dir: Path, project_root: Path | None = None) -> dict:
    from importlib import metadata

    pkgs = {}
    for d in metadata.distributions():
        name = d.metadata.get("Name")
        if name:
            pkgs[name.lower()] = d.version
    env = {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": dict(sorted(pkgs.items())),
        "framework": {k: pkgs[k] for k in ("torch", "jax", "tensorflow", "numpy", "mlx", "onnxruntime") if k in pkgs},
        "env_vars": {k: v for k, v in os.environ.items() if k.startswith(("SX_", "CUDA_VISIBLE", "PYTORCH_", "OMP_NUM", "MKL_"))},
    }
    locks = []
    if project_root:
        for name in LOCKFILES:
            p = project_root / name
            if p.is_file():
                dest = run_dir / "env" / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dest)
                locks.append({"file": name, "sha256": file_sha256(p)})
    env["lockfiles"] = locks
    return env


# ------------------------------------------------------------------------- data


def file_sha256(path: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        read = 0
        while chunk := f.read(1 << 20):
            h.update(chunk)
            read += len(chunk)
            if limit and read >= limit:
                break
    return h.hexdigest()


def hash_data(ref: str | os.PathLike, store: Store | None = None, mode: str = "auto") -> dict:
    """Fingerprint a dataset.

    Local paths are hashed (``full`` = content; ``fast`` = names, sizes, mtimes and
    the first MB of each file). Hub-style references (``hf://org/name@rev``) are
    recorded verbatim. Hashes are cached per (path, size, mtime).
    """
    s = str(ref)
    if "://" in s:
        return {"ref": s, "hash": None, "kind": "remote"}
    p = Path(s).expanduser().resolve()
    if not p.exists():
        return {"ref": s, "hash": None, "kind": "missing"}
    files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
    total = sum(f.stat().st_size for f in files)
    if mode == "auto":
        mode = "full" if total <= 2 * 1024**3 else "fast"
    sig = hashlib.sha256(
        json.dumps([(str(f.relative_to(p) if p.is_dir() else f.name), f.stat().st_size, int(f.stat().st_mtime)) for f in files]).encode()
    ).hexdigest()
    cache_path = (store.root if store else Path.home() / ".sx") / "data_hash_cache.json"
    cache = read_json(cache_path, {}) or {}
    key = f"{p}|{mode}"
    if cache.get(key, {}).get("sig") == sig:
        digest = cache[key]["hash"]
    else:
        h = hashlib.sha256()
        for f in files:
            h.update(str(f.relative_to(p) if p.is_dir() else f.name).encode())
            h.update(file_sha256(f, limit=None if mode == "full" else 1 << 20).encode())
            if mode == "fast":
                h.update(str(f.stat().st_size).encode())
        digest = h.hexdigest()
        cache[key] = {"sig": sig, "hash": digest}
        try:
            write_json(cache_path, cache)
        except OSError:
            pass
    return {"ref": str(p), "hash": f"sha256:{digest}", "kind": "local", "files": len(files), "bytes": total, "hash_mode": mode}


# ---------------------------------------------------------------------- hardware


def _sysctl(name: str) -> str | None:
    out = _run(["sysctl", "-n", name])
    return out.strip() if out else None


def detect_hardware() -> dict:
    """Describe this machine. Cheap enough to call at every run start; the slow
    parts (GPU core count) are cached in the device file."""
    host = socket.gethostname().split(".")[0]
    system = platform.system()
    hw: dict[str, Any] = {"host": host, "os": f"{system} {platform.release()}", "machine": platform.machine()}
    if system == "Darwin":
        chip = _sysctl("machdep.cpu.brand_string") or "Apple"
        hw.update(
            chip=chip,
            os=f"macOS {platform.mac_ver()[0]}",
            cpu={
                "cores": int(_sysctl("hw.ncpu") or os.cpu_count() or 0),
                "cores_perf": int(_sysctl("hw.perflevel0.physicalcpu") or 0) or None,
                "cores_eff": int(_sysctl("hw.perflevel1.physicalcpu") or 0) or None,
            },
            memory_gb=round(int(_sysctl("hw.memsize") or 0) / 1024**3, 1),
        )
    else:
        chip = platform.processor() or platform.machine()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
                if line.lower().startswith(("model name", "hardware")):
                    chip = line.split(":", 1)[1].strip()
                    break
        mem = None
        if Path("/proc/meminfo").exists():
            m = re.search(r"MemTotal:\s+(\d+)", Path("/proc/meminfo").read_text())
            if m:
                mem = round(int(m.group(1)) / 1024**2, 1)
        hw.update(chip=chip, cpu={"cores": os.cpu_count()}, memory_gb=mem)
        smi = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if smi:
            hw["gpus"] = [l.strip() for l in smi.splitlines() if l.strip()]
    hw["device_class"] = slugify(hw.get("gpus", [hw["chip"]])[0].split(",")[0])
    hw["device"] = f"{slugify(host)}"
    return hw


def register_device(store: Store, hw: dict) -> dict:
    """Create/refresh devices/<id>.json; keeps calibration results across runs."""
    path = store.root / "devices" / f"{hw['device']}.json"
    rec = read_json(path, {}) or {}
    changed = False
    for k in ("host", "chip", "os", "machine", "cpu", "memory_gb", "gpus", "device_class"):
        if k in hw and rec.get(k) != hw[k]:
            rec[k] = hw[k]
            changed = True
    if "id" not in rec:
        rec["id"] = hw["device"]
        rec["created"] = time.time()
        changed = True
    if platform.system() == "Darwin" and "gpu" not in rec:
        out = _run(["system_profiler", "SPDisplaysDataType", "-json"], timeout=20)
        try:
            gpu = json.loads(out)["SPDisplaysDataType"][0] if out else {}
            rec["gpu"] = {"name": gpu.get("sppci_model"), "cores": int(gpu.get("sppci_cores", 0)) or None, "api": "metal"}
        except (ValueError, KeyError, IndexError, TypeError):
            rec["gpu"] = {"api": "metal"}
        changed = True
    if changed:
        rec["updated"] = time.time()
        write_json(path, rec)
    return rec


def accelerators() -> dict:
    """Which accelerators the installed frameworks can use right now."""
    out: dict[str, Any] = {}
    try:
        import torch

        out["torch"] = {
            "cuda": torch.cuda.is_available(),
            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        }
    except Exception:  # noqa: BLE001 - torch import can fail in many ways
        pass
    return out


def machine_conditions() -> dict:
    """Power source and thermal state; speed numbers are meaningless without them."""
    cond: dict[str, Any] = {}
    if platform.system() == "Darwin":
        batt = _run(["pmset", "-g", "batt"]) or ""
        cond["power"] = "ac" if "AC Power" in batt else ("battery" if "Battery Power" in batt else None)
        therm = _run(["pmset", "-g", "therm"]) or ""
        m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", therm)
        cond["cpu_speed_limit"] = int(m.group(1)) if m else 100
        cond["thermal"] = "nominal" if "No thermal warning" in therm or cond["cpu_speed_limit"] == 100 else "throttled"
    try:
        load = os.getloadavg()
        cond["load_avg_1m"] = round(load[0], 2)
    except OSError:
        pass
    return cond
