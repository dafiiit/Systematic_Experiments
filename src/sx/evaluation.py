"""Standardized evaluation: quality + speed + memory (+ energy when available) of a
model on a runtime × device, plus optional op-level profiles."""

from __future__ import annotations

import gc
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

from . import capture
from .store import Store, get_store, read_json, write_json

# rough op taxonomy for aggregated workload views
OP_CATEGORIES = [
    ("attention", ("attention", "sdpa", "softmax")),
    ("matmul", ("matmul", "mm", "addmm", "bmm", "linear", "gemm", "baddbmm", "einsum")),
    ("conv", ("conv",)),
    ("norm", ("norm", "layer_norm", "batch_norm", "group_norm", "rms")),
    ("activation", ("relu", "gelu", "silu", "sigmoid", "tanh", "hardswish", "elu")),
    ("pool", ("pool",)),
    ("memory", ("copy", "cat", "view", "reshape", "permute", "transpose", "contiguous", "to", "_to_copy", "index", "slice", "expand", "clone", "empty", "zeros", "stack")),
    ("elementwise", ("add", "mul", "sub", "div", "pow", "exp", "sqrt", "neg", "where", "clamp")),
    ("reduction", ("sum", "mean", "max", "min", "argmax", "topk")),
]


def op_category(name: str) -> str:
    n = name.lower().replace("aten::", "")
    for cat, keys in OP_CATEGORIES:
        if any(k == n or n.startswith(k) or k in n for k in keys):
            return cat
    return "other"


def _sync(device: str) -> None:
    try:
        import torch

        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
    except Exception:  # noqa: BLE001
        pass


def _percentile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    if not s:
        return float("nan")
    k = (len(s) - 1) * q
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def time_fn(fn: Callable[[], Any], *, device: str = "cpu", warmup: int = 10, iters: int = 100, max_seconds: float = 20.0) -> dict:
    """Latency distribution of ``fn`` (synchronizing accelerators)."""
    for _ in range(warmup):
        fn()
    _sync(device)
    times = []
    t_end = time.perf_counter() + max_seconds
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        times.append((time.perf_counter() - t0) * 1000)
        if time.perf_counter() > t_end and len(times) >= 10:
            break
    return {
        "latency_ms_p50": _percentile(times, 0.5),
        "latency_ms_p95": _percentile(times, 0.95),
        "latency_ms_mean": statistics.fmean(times),
        "latency_ms_std": statistics.pstdev(times) if len(times) > 1 else 0.0,
        "iters": len(times),
    }


def _peak_memory_mb(device: str) -> float | None:
    try:
        import torch

        if device.startswith("cuda"):
            return torch.cuda.max_memory_allocated() / 1024**2
        if device == "mps":
            return torch.mps.driver_allocated_memory() / 1024**2
    except Exception:  # noqa: BLE001
        return None
    try:
        import resource

        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 1024**2 if platform.system() == "Darwin" else r / 1024
    except (ImportError, OSError):
        return None


def _model_info(model: Any) -> dict:
    try:
        n = sum(p.numel() for p in model.parameters())
        b = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(b.numel() * b.element_size() for b in model.buffers())
        return {"params": int(n), "size_mb": round(b / 1024**2, 3), "class": type(model).__name__}
    except Exception:  # noqa: BLE001
        return {}


# --------------------------------------------------------------------- runtimes


class TorchRuntime:
    name = "torch"

    def __init__(self, model: Any, device: str):
        import torch

        self.torch = torch
        self.device = device
        self.model = model.to(device).eval()

    @property
    def version(self) -> str:
        return self.torch.__version__

    def predict(self, x: Any) -> Any:
        with self.torch.inference_mode():
            return self.model(x.to(self.device)).cpu()

    def call(self, x: Any) -> Callable[[], Any]:
        x = x.to(self.device)

        def f() -> Any:
            with self.torch.inference_mode():
                return self.model(x)

        return f


class OnnxRuntime:
    name = "onnxruntime"

    def __init__(self, model: Any, example_input: Any, device: str, path: Path | None = None):
        import onnxruntime as ort

        from .exporting import export_onnx

        self.ort = ort
        self.path = path or export_onnx(model, example_input)
        providers = ["CPUExecutionProvider"]
        if device == "coreml":
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
        elif device.startswith("cuda"):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.device = device if device in ("coreml", "cuda") else "cpu"
        self.sess = ort.InferenceSession(str(self.path), providers=providers)
        self.input_name = self.sess.get_inputs()[0].name

    @property
    def version(self) -> str:
        return self.ort.__version__

    def predict(self, x: Any) -> Any:
        import torch

        out = self.sess.run(None, {self.input_name: x.cpu().numpy()})[0]
        return torch.from_numpy(out)

    def call(self, x: Any) -> Callable[[], Any]:
        arr = x.cpu().numpy()
        return lambda: self.sess.run(None, {self.input_name: arr})


def make_runtime(name: str, model: Any, example_input: Any, device: str) -> Any:
    if name == "torch":
        return TorchRuntime(model, device)
    if name in ("onnx", "onnxruntime", "ort"):
        return OnnxRuntime(model, example_input, device)
    raise ValueError(f"unknown runtime {name!r} (available: torch, onnxruntime)")


def default_device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001
        pass
    return "cpu"


# ------------------------------------------------------------------------ evaluate


def evaluate(
    model: Any,
    example_input: Any,
    *,
    quality: Callable[[Callable[[Any], Any]], dict] | dict | None = None,
    run: Any = None,
    step: int | None = None,
    benchmark: str | None = None,
    runtime: str = "torch",
    device: str | None = None,
    batch_sizes: tuple[int, ...] = (1,),
    warmup: int = 10,
    iters: int = 100,
    profile: bool = False,
    energy: bool | str = "auto",
    energy_seconds: float = 3.0,
    store: Store | None = None,
    notes: str | None = None,
) -> dict:
    """Measure a model and store an eval record.

    ``quality`` is either a dict of already computed metrics or a function that
    receives ``predict(x) -> y`` (running on the chosen runtime/device) and returns
    metrics — so the *same* quality code is used for every runtime.
    ``energy`` ("auto" = if a power backend is set up, see :mod:`sx.energy`)
    adds joules per inference at the first batch size.
    ``example_input`` is a single batch; latency is measured at each batch size
    by slicing/repeating it.
    """
    import torch

    from .run import current

    store = store or get_store()
    run = run or current()
    run_id = run if isinstance(run, str) else (run.id if run is not None else None)
    if run_id and benchmark is None:
        benchmark = (store.load_manifest(run_id) or {}).get("benchmark")
    device = device or default_device()
    hw = capture.detect_hardware()
    capture.register_device(store, hw)
    cond_start = capture.machine_conditions()
    rt = make_runtime(runtime, model, example_input, device)

    q: dict = {}
    if callable(quality):
        q = dict(quality(rt.predict))
    elif isinstance(quality, dict):
        q = dict(quality)

    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    speed: dict[str, Any] = {"by_batch": {}}
    for bs in batch_sizes:
        x = _batch(example_input, bs)
        t = time_fn(rt.call(x), device=rt.device if runtime == "torch" else "cpu", warmup=warmup, iters=iters)
        t["throughput_per_s"] = bs * 1000.0 / t["latency_ms_p50"] if t["latency_ms_p50"] else None
        speed["by_batch"][str(bs)] = t
    first = speed["by_batch"][str(batch_sizes[0])]
    speed.update({k: first[k] for k in ("latency_ms_p50", "latency_ms_p95", "latency_ms_mean")})
    speed["batch"] = batch_sizes[0]
    speed["throughput_per_s"] = max((v["throughput_per_s"] or 0) for v in speed["by_batch"].values())

    energy_rec: dict = {"j_per_inference": None}
    if energy:
        from .energy import detect_backend, measure_energy, setup_hint

        if detect_backend():
            dev_sync = rt.device if runtime == "torch" else "cpu"
            energy_rec = measure_energy(rt.call(_batch(example_input, batch_sizes[0])), lambda: _sync(dev_sync), seconds=energy_seconds, items_per_call=batch_sizes[0])
            energy_rec["batch"] = batch_sizes[0]
        else:
            energy_rec = {"j_per_inference": None, "backend": None, "note": setup_hint()}
            if energy is True:
                print(setup_hint())

    eid = store.next_id("eval")
    rec = {
        "id": eid,
        "created": time.time(),
        "run": run_id,
        "step": step,
        "benchmark": benchmark,
        "runtime": {"name": rt.name, "version": rt.version, "accelerator": device},
        "device": hw["device"],
        "device_class": hw["device_class"],
        "host": hw["host"],
        "conditions": {"start": cond_start, "end": capture.machine_conditions()},
        "model": _model_info(model),
        "input_shape": list(getattr(example_input, "shape", [])),
        "quality": q,
        "speed": speed,
        "memory": {"peak_mb": _peak_memory_mb(device), "artifact_mb": _model_info(model).get("size_mb")},
        "energy": energy_rec,
        "notes": notes,
    }
    if profile and runtime == "torch":
        rec["profile"] = profile_model(model, _batch(example_input, batch_sizes[0]), device=device, store=store, eval_id=eid, run_id=run_id)["id"]
    store.save_eval(rec)
    return rec


def _batch(x: Any, bs: int) -> Any:
    n = x.shape[0]
    if bs == n:
        return x
    if bs < n:
        return x[:bs]
    import torch

    reps = (bs + n - 1) // n
    return torch.cat([x] * reps)[:bs]


# ------------------------------------------------------------------------- profile


def _numel(shape: Any) -> int:
    try:
        n = 1
        for d in shape:
            n *= int(d)
        return n
    except (TypeError, ValueError):
        return 0


def profile_model(model: Any, x: Any, *, device: str | None = None, store: Store | None = None, eval_id: str | None = None,
                  run_id: str | None = None, iters: int = 5) -> dict:
    """Op-level profile with estimated FLOPs, bytes and roofline position."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    store = store or get_store()
    device = device or default_device()
    model = model.to(device).eval()
    x = x.to(device)
    acts = [ProfilerActivity.CPU]
    if device.startswith("cuda"):
        acts.append(ProfilerActivity.CUDA)
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        _sync(device)
        with profile(activities=acts, record_shapes=True, with_flops=True) as prof:
            for _ in range(iters):
                model(x)
            _sync(device)
    ops: dict[str, dict] = {}
    for ev in prof.key_averages(group_by_input_shape=True):
        name = ev.key
        if not name.startswith("aten::"):
            continue
        self_us = (getattr(ev, "self_device_time_total", 0) or 0) if device.startswith("cuda") else 0
        self_us = self_us or ev.self_cpu_time_total
        o = ops.setdefault(name, {"op": name, "category": op_category(name), "calls": 0, "self_us": 0.0, "total_us": 0.0, "flops": 0, "bytes_est": 0})
        o["calls"] += ev.count
        o["self_us"] += self_us
        o["total_us"] += ev.cpu_time_total
        o["flops"] += int(getattr(ev, "flops", 0) or 0)
        shapes = getattr(ev, "input_shapes", None) or []
        o["bytes_est"] += ev.count * 4 * sum(_numel(s) for s in shapes if isinstance(s, (list, tuple)))
    per_iter = 1.0 / iters
    rows = []
    for o in ops.values():
        o["self_us"] *= per_iter
        o["total_us"] *= per_iter
        o["flops"] = int(o["flops"] * per_iter)
        o["bytes_est"] = int(o["bytes_est"] * per_iter)
        o["calls"] = o["calls"] / iters
        o["intensity"] = o["flops"] / o["bytes_est"] if o["bytes_est"] and o["flops"] else None
        o["achieved_gflops"] = (o["flops"] / (o["self_us"] * 1e-6) / 1e9) if o["self_us"] and o["flops"] else None
        rows.append(o)
    rows.sort(key=lambda r: -r["self_us"])
    total = sum(r["self_us"] for r in rows) or 1.0
    for r in rows:
        r["share"] = r["self_us"] / total
    hw = capture.detect_hardware()
    dev_rec = read_json(store.root / "devices" / f"{hw['device']}.json", {}) or {}
    peaks = (dev_rec.get("peaks") or {}).get(device)
    if peaks and peaks.get("gflops") and peaks.get("gbps"):
        ridge = peaks["gflops"] / peaks["gbps"]
        for r in rows:
            if r["intensity"] is not None:
                r["bound"] = "compute" if r["intensity"] >= ridge else "memory"
    by_cat: dict[str, float] = {}
    for r in rows:
        by_cat[r["category"]] = by_cat.get(r["category"], 0.0) + r["share"]
    pid = store.next_id("profile")
    rec = {
        "id": pid, "created": time.time(), "eval": eval_id, "run": run_id, "device": hw["device"], "device_class": hw["device_class"],
        "accelerator": device, "runtime": "torch", "model": _model_info(model), "input_shape": list(x.shape),
        "total_us": total, "by_category": dict(sorted(by_cat.items(), key=lambda kv: -kv[1])), "ops": rows[:200],
        "peaks": peaks, "note": "self time per inference; bytes are estimated from input shapes assuming 4-byte elements",
    }
    write_json(store.root / "profiles" / f"{pid}.json", rec)
    return rec


# ----------------------------------------------------------------- calibration


def calibrate(store: Store | None = None, devices: list[str] | None = None, size: int = 2048) -> dict:
    """Measure peak matmul GFLOP/s and copy bandwidth (GB/s) per accelerator; used
    for roofline classification of profiled ops."""
    import torch

    store = store or get_store()
    hw = capture.detect_hardware()
    rec = capture.register_device(store, hw)
    devices = devices or ["cpu"] + [d for d in ("mps", "cuda") if (d == "mps" and torch.backends.mps.is_available()) or (d == "cuda" and torch.cuda.is_available())]
    peaks = rec.get("peaks") or {}
    for dev in devices:
        a = torch.randn(size, size, device=dev)
        b = torch.randn(size, size, device=dev)
        t = time_fn(lambda: a @ b, device=dev, warmup=3, iters=20, max_seconds=10)
        gflops = 2 * size**3 / (t["latency_ms_p50"] / 1000) / 1e9
        big = torch.empty(64 * 1024 * 1024 // 4, device=dev)
        t2 = time_fn(lambda: big.clone(), device=dev, warmup=3, iters=20, max_seconds=10)
        gbps = 2 * big.numel() * 4 / (t2["latency_ms_p50"] / 1000) / 1e9
        peaks[dev] = {"gflops": round(gflops, 1), "gbps": round(gbps, 1), "measured": time.time()}
    rec["peaks"] = peaks
    write_json(store.root / "devices" / f"{hw['device']}.json", rec)
    return rec
