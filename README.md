# Systematic Experiments (`sx`)

Reproducible, shareable ML experiments: every run records its code, environment, hardware, seed, config and data, so it can be re-run, continued or compared later. Sweeps keep every trial, failures included, as knowledge about a dataset. Evaluations measure quality **and** speed on real devices.

The design is in [docs/DESIGN.md](docs/DESIGN.md).

## Setup

```bash
python -m venv venv && source venv/bin/activate
pip install -e ".[all,dev]"   # torch, optuna, onnx/onnxruntime, pytest
sx init                        # creates .sx/ in this project, registers the device
```

## Record a run: one line

```python
import sx

run = sx.init(config=args, benchmark="my-task")      # git commit + diff, env, hardware, seed, config
device = run.device()                                 # best of cuda / mps / cpu, recorded
start = run.restore(model, optimizer)                 # 0, or the step to continue from (sx resume)

for step in range(start, steps):
    ...
    sx.log({"train/loss": loss, "val/acc": acc}, step=step)
    sx.checkpoint(step, model, optimizer)             # retention keeps last/best/pinned
    if sx.should_stop():                              # early stopping (below)
        break
sx.restore_best(model)                                # weights of the best evaluation
```

Uncaught exceptions mark the run `failed`, `oom` or `diverged` (`sx.Diverged`, or `stop_on_nan=True`). Ctrl-C/SIGTERM marks it `killed`. Using TensorBoard already? Replace `from torch.utils.tensorboard import SummaryWriter` with `from sx import SummaryWriter`.

## Early stopping

On by default. While you log, sx watches the val loss (or the run's monitor metric) and decides that more epochs
won't help, with the same two rules the run's findings use afterwards:

- **overfit:** val loss stays more than 15 % above its minimum for 3 evaluations while the train loss fell another 10 %;
- **plateau:** no improvement of more than 0.5 % for 10 evaluations, or for 25 % of the evaluations so far if that is more.

It only *flags*: `sx.should_stop()` turns True and the loop breaks. `sx.restore_best(model)` then loads the checkpoint of
the best evaluation, so checkpoint every evaluation (retention keeps only the last 2 + best). A script that never asks
still gets a finding *Could have stopped early* with how much of the run was wasted.

```python
sx.init(..., early_stop={"patience": 20, "min_delta": 0.001})   # tune (see sx.earlystop.DEFAULTS)
sx.init(..., early_stop=False)                                  # off
sx.init(..., early_stop={"action": "raise"})                    # no script change: sx.log raises sx.EarlyStopped
```

`SX_EARLY_STOP=0 sx run -- python train.py` trains the full length (also `1`, `raise` or a JSON dict of settings).

## Command line

| | |
|---|---|
| `sx run -- python train.py` | run any script as a recorded run (refuses uncommitted code unless `--allow-dirty`) |
| `sx run --seeds 5 -- python train.py` | the same experiment over 5 seeds |
| `sx resume run-0042 --step 8000 --set epochs=60` | continue from a checkpoint as a new child run (lineage) |
| `sx rerun run-0042` | re-execute from the manifest; checks out the recorded commit + diff in a git worktree |
| `sx sweep create sweep.yaml --run` | hyperparameter sweep (`random`, `grid`, `tpe` via Optuna; `--parallel`) |
| `sx sweep report sweep-0001` | best configs, parameter importance, failure regions |
| `sx promote run-0017 --seeds 5` | trial → candidate: re-run its exact config over several seeds |
| `sx benchmark create my-task --metric val/acc --min-seeds 5 --epsilon 0.003` | define what "reproduced" means |
| `sx board my-task` | leaderboard with mean ± std, L0–L2 level, Pareto front per device |
| `sx device calibrate` | measure peak GFLOP/s and GB/s (for roofline analysis) |
| `sx ls`, `sx show`, `sx diff a b` | inspect runs; `diff` shows config/code/env/hardware differences |
| `sx gc` | apply checkpoint retention |
| `sx ui` | web UI at http://127.0.0.1:8765 |
| `sx app` | open the desktop app |

## Reproducibility levels

- **L0 recorded:** all inputs are captured (automatic).
- **L1 re-runnable:** the experiment has been executed more than once (`sx rerun`, more seeds).
- **L2 statistically reproducible:** at least `min_seeds` seeds on one platform, plus a second platform (another device, or another accelerator such as MPS vs. CPU) whose mean lies within the first platform's 95% CI + ε.

Runs that differ only in seed or placement keys (`device`, `num_workers`, …) are repetitions of the same experiment. A benchmark can add keys via `ignore_keys`.

## Evaluation and profiling

```python
rec = sx.evaluate(model, example_batch, quality=lambda predict: {"acc": accuracy(predict(x_val), y_val)},
                  runtime="onnxruntime", device="cpu", batch_sizes=(1, 64), profile=True)
```

The same quality function runs on every runtime (`torch` on cpu/mps/cuda, `onnxruntime`). Each eval records latency p50/p95, throughput, peak memory, power and thermal state. Profiles record time per op, FLOPs, estimated bytes and roofline position. The Devices page aggregates them into a workload view.

## Apps

- **Web:** `sx ui` (or `sx serve --port 8765`).
- **Desktop (macOS, Tauri):** the same UI. It talks to a Python sidecar (`python -m sx serve --stdio`) over stdin/stdout, so it opens no port.

  ```bash
  cd app && npm install
  npm run tauri dev      # development (vite on localhost:5173)
  npm run tauri build    # → app/src-tauri/target/release/bundle/macos/Systematic Experiments.app
  ```

  Move the built app to `/Applications` (`rm -rf "/Applications/Systematic Experiments.app" && mv "app/src-tauri/target/release/bundle/macos/Systematic Experiments.app" /Applications/`): macOS lists only apps in the Applications folders under *Apps*, and a copy left in the build folder shows up there a second time.

- **Linux:** `sx app` serves the web UI locally and opens it in a Chrome/Chromium app window (or the default
  browser). `sx app --install` adds *Systematic Experiments* to the app launcher (GNOME "Show Apps", KDE, …).

  The macOS app uses the Python interpreter recorded in `~/.sx/config.json` by `sx init` (override with `SX_PYTHON`) and opens the most recent workspace. Switch projects in Settings.

## Using several machines

A workspace can be shared through any git remote, e.g. a private GitHub repository. Runs, metrics,
samples, notes, proposals and sweeps are shared (usually tens of MB); checkpoints and the SQLite index stay local.

```bash
sx sync init --remote git@github.com:you/my-experiments.git --device mac   # first machine, empty repo
sx sync init --remote git@github.com:you/my-experiments.git --device pc    # each other machine (empty .sx)
sx sync                                                                    # exchange results, any time
```

New ids get the device tag (`run-0244-mac`, `run-0244-pc`), so machines never collide. JSON files
(notes, proposals, manifests) merge entry by entry. `--checkpoints-dir <folder>` mirrors checkpoints into a
folder another service syncs (Google Drive for desktop); runs fetch missing checkpoints from it. The app has a
*Sync* button in the sidebar and syncs on its own every 15 minutes while it is open (change or turn off under Settings).

**Updating sx:** the app checks every 30 minutes whether the branch this sx checkout follows has new commits and then
shows *Update available* in the sidebar. *Download and install* (Settings → App updates) pulls them, reinstalls
dependencies if they changed, rebuilds the UI (needs Node.js 20+) and on macOS rebuilds and reinstalls the app bundle
(needs Rust); *Restart* then brings the app up on the new version.

## Example

[`examples/spirals`](examples/spirals) trains a small MLP on a synthetic 3-class dataset and shows the full workflow: sweeps, seeds, resume, eval and profiling.

## Layout

```
src/sx/          Python package (recording, store, sweeps, benchmarks, eval, API, CLI)
app/             React UI (web + desktop) and the Tauri shell (app/src-tauri)
.sx/             per-project data: runs/, sweeps/, benchmarks/, devices/, evals/, profiles/, artifacts/, sx.db (index)
```

## License

MIT
