"""Systematic Experiments: reproducible, shareable ML experiments.

Minimal use — one line to start recording, one line per metric::

    import sx
    run = sx.init(config=cfg, benchmark="course-task-v1")
    for step in range(start, steps):
        ...
        sx.log({"train/loss": loss, "val/acc": acc}, step=step)
        sx.checkpoint(step, model, optimizer)
        if sx.should_stop():        # early stopping: val loss rising or plateau
            break
    sx.restore_best(model)

Everything else (git commit + diff, environment, hardware, seeds, config, data
fingerprints, exit status) is recorded automatically.
"""

from .compat import SummaryWriter
from .config import Config
from .earlystop import EarlyStopped
from .run import Diverged, Run, restore_best, should_stop, checkpoint, current, device, finish, init, load_checkpoint, log, log_histogram, log_model, log_samples, use_checkpoint, note, restore
from .seeding import generator, seed_everything, worker_init_fn
from .store import Store, get_store
from .sweep import Sweep

__version__ = "0.1.0"


def evaluate(*args, **kwargs):  # noqa: D103 - lazy import keeps `import sx` light
    from .evaluation import evaluate as _evaluate

    return _evaluate(*args, **kwargs)


def profile(*args, **kwargs):  # noqa: D103
    from .evaluation import profile_model

    return profile_model(*args, **kwargs)


def watch(*args, **kwargs):  # noqa: D103
    from .diagnostics import watch as _watch

    return _watch(*args, **kwargs)


def analyze_layers(*args, **kwargs):  # noqa: D103
    from .diagnostics import analyze_layers as _analyze

    return _analyze(*args, **kwargs)


def export(*args, **kwargs):  # noqa: D103
    from .exporting import export as _export

    return _export(*args, **kwargs)


__all__ = [
    "init", "log", "checkpoint", "restore", "finish", "device", "note", "current", "load_checkpoint", "use_checkpoint", "log_samples", "log_model", "log_histogram",
    "should_stop", "restore_best", "EarlyStopped",
    "Run", "Config", "Diverged", "Sweep", "SummaryWriter", "Store", "get_store",
    "seed_everything", "worker_init_fn", "generator", "evaluate", "profile", "export",
    "watch", "analyze_layers",
]
