"""Drop-in replacement for TensorBoard's ``SummaryWriter``.

Change ``from torch.utils.tensorboard import SummaryWriter`` to
``from sx import SummaryWriter`` and existing ``add_scalar`` calls are recorded.
"""

from __future__ import annotations

from typing import Any

from .run import current, init


class SummaryWriter:
    def __init__(self, log_dir: str | None = None, comment: str = "", *, config: Any = None, **init_kwargs: Any):
        self.run = current() or init(config=config, name=init_kwargs.pop("name", None) or (log_dir.rstrip("/").split("/")[-1] if log_dir else None), **init_kwargs)

    def add_scalar(self, tag: str, scalar_value: Any, global_step: int | None = None, walltime: float | None = None, **_: Any) -> None:
        self.run.log({tag: scalar_value}, step=global_step)

    def add_scalars(self, main_tag: str, tag_scalar_dict: dict, global_step: int | None = None, walltime: float | None = None) -> None:
        self.run.log({f"{main_tag}/{k}": v for k, v in tag_scalar_dict.items()}, step=global_step)

    def add_hparams(self, hparam_dict: dict, metric_dict: dict, *_: Any, **__: Any) -> None:
        self.run.m["config"].update({k: v for k, v in hparam_dict.items() if k not in self.run.m["config"]})
        self.run.log(metric_dict)

    def add_text(self, tag: str, text_string: str, global_step: int | None = None, **_: Any) -> None:
        self.run.note(f"**{tag}** (step {global_step}): {text_string}")

    def add_histogram(self, tag: str, values: Any, global_step: int | None = None, bins: Any = "tensorflow", **_: Any) -> None:
        from .run import log_histogram

        log_histogram(tag, values, step=global_step)

    def add_graph(self, model: Any, input_to_model: Any = None, *_: Any, **__: Any) -> None:
        from . import modelinfo

        modelinfo.save(self.run.store, self.run.id, model, input_to_model)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("add_"):
            return lambda *a, **k: None  # images etc.: not recorded (yet)
        raise AttributeError(name)

    def flush(self) -> None:
        self.run._flush(force=True)

    def close(self) -> None:
        self.run.finish()

    def __enter__(self) -> "SummaryWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
