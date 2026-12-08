# Systematic Experiments: Design Document

Status: **Draft v0.1** (2026-12-08). Working CLI name: `sx`.

---

## TL;DR

**The problem.** ML experiments are run on different machines with different hyperparameters, and afterwards they can't be traced. Weights get lost, so a promising run can't be continued. Papers can't be reproduced. Hundreds of sweep trials disappear without a trace, failures included. Nobody can say how fast a model really is on a particular low-power device, or why.

**The idea.** Every experiment is treated as a **recorded function**:

```
Run = f(code@commit, environment, data version, config, seed, hardware)  →  metrics, checkpoints, evals, profiles
```

Each run writes an immutable **manifest** of all its inputs. The tool owns the checkpoints and their retention, and runs can start from other runs' checkpoints, forming a **lineage tree**. As a result, any run can be re-run, continued or compared. The target is **L2 reproducibility**: the same metric, within a tolerance ε defined by the benchmark, across seeds and devices.

**Everything is organized around the benchmark** (dataset + task + evaluation protocol), so the data becomes shared knowledge rather than a private log:
- **Sweeps** are first-class objects. All trials are kept, including diverged and OOM ones. A friend starting on the same dataset sees what was tried, what failed, which hyperparameters matter, and can warm-start from it.
- **Evaluation is separated from training.** An exported model is measured by a standard harness on a given runtime and device. It reports quality *and* speed, memory and energy, and the result is a **Pareto front per device** rather than one leaderboard number.
- **Profiles** (per-operator time, memory traffic, roofline position) show *why* a model is slow on a device. Aggregated across many models, this gives hardware designers real workload data for the next chip generation.

**The plan.**
- **Phase 1:** a small local Python package and CLI on one Mac, proven in a course: get to the top of a benchmark on a given dataset.
- **Phase 2:** multiple personal devices.
- **Phase 3:** a public platform with standardized interfaces for models, datasets, benchmarks, tokenizers, runtimes and devices. It aims to push the industry toward building for the diverse landscape of low-power hardware.

**What we deliberately don't build.** We don't build a metrics dashboard: we reuse TensorBoard or similar. We don't build model or dataset hosting: we reference Hugging Face. The new parts are provenance and lineage, durable sweep knowledge, and cross-device quality and speed evaluation in one consistent data model.

---

## 1. Problem & audiences

| Audience | Question they have | What they need from the system |
|---|---|---|
| **Me (experimenter)** | "Can I continue run X? What config produced that good result? Why did it differ on the other machine?" | Manifests, checkpoints that don't disappear, resume from any step, run comparison |
| **A friend / later researcher** | "What has already been tried on this dataset? What fails? Where should I start?" | Complete sweep histories including failures, hyperparameter sensitivity, warm-start data |
| **Paper reproducer** | "Can I get the published number?" | A published manifest + benchmark definition, L2-verified results |
| **Hardware / runtime designer** | "Where are the bottlenecks of real workloads on our device?" | Op-level profiles per model × runtime × device, aggregated workload mix |
| **Deployer** | "Which model is best *for my device* under a latency or energy budget?" | Pareto front of quality vs. speed/energy per device |

## 2. Design principles

1. **The manifest is the source of truth.** Dashboards, tables and leaderboards are views derived from manifests and records. If it isn't in a manifest, it didn't happen.
2. **Records are immutable and append-only.** Corrections create new records that reference old ones.
3. **Record everything cheaply, keep expensive things selectively.** Metadata is always kept, checkpoints follow a policy, and profiles are sampled.
4. **Failures are data.** Diverged, OOM and killed trials are stored with their cause.
5. **Training is free-form, evaluation is standardized.** People may train however they like. Claims are only comparable when they come from the benchmark's eval harness.
6. **Reuse, don't rebuild.** Use git for code, lockfiles for environments, Hugging Face for model and dataset hosting, and TensorBoard (or similar) for live curves.
7. **Local-first.** Everything works offline on one machine. Syncing and sharing are layers added on top, not prerequisites.
8. **Framework-agnostic core, thin framework adapters.** The core knows nothing about PyTorch. Adapters handle seeding, checkpoint I/O, export and profiling.

## 3. Core concepts (data model)

```
Benchmark ───────────────────────────────────────────────────────────┐
 │  dataset ref + task + eval protocol + metrics + ε rule            │
 │                                                                   │
 ├── Sweep (search space, strategy, budget)                          │
 │     └── Trial (config → metric, status)  ──promote──► Run         │
 │                                                                   │
 ├── Run (manifest) ──parent@step──► Run   (lineage tree)            │
 │     ├── Metric stream (curves)                                    │
 │     ├── Checkpoint (step, retained?)                              │
 │     └── Artifact (exported model: ONNX / CoreML / GGUF / MLX …)   │
 │                                                                   │
 ├── Eval (artifact × runtime × device → quality + speed + energy) ◄─┘
 │     └── Profile (op-level trace, sampled)
 │
 └── Result (aggregated over seeds/devices → mean ± CI, L-level)
```

| Entity | What it is | Typical size | Retention |
|---|---|---|---|
| **Benchmark** | Dataset ref + splits + task + eval protocol + metrics + reproducibility rule | ~KB | forever |
| **Device profile** | Chip, accelerators, RAM, OS, power mode, driver versions | ~KB | forever |
| **Sweep** | Search space, strategy, budget, benchmark ref | ~KB | forever |
| **Trial** | One config in a sweep: final metrics, downsampled curve, status, cause of failure | ~KB | forever, including failures |
| **Run** | Full manifest + metric streams + checkpoint index | ~MB | forever |
| **Checkpoint** | Weights + optimizer + RNG state at a step | MB–GB | retention policy (§7) |
| **Artifact** | Exported, runtime-specific model file | MB–GB | kept if evaluated |
| **Eval** | Standard-harness measurement on one runtime × device | ~KB | forever |
| **Profile** | Per-operator time, FLOPs, bytes, memory; utilization | ~MB | sampled |
| **Result** | Aggregation of evals over seeds/devices with an L-level | ~KB | forever, derived |

IDs are content-addressed where possible (hash of the manifest inputs), plus a short human-readable alias (`run-0042`, `sweep-lr-wd-03`).

## 4. Reproducibility levels

| Level | Name | Meaning | How it is verified |
|---|---|---|---|
| **L0** | Recorded | All inputs are captured in the manifest | Automatic at run start |
| **L1** | Re-runnable | One command reruns it from the manifest on a compatible machine | `sx rerun <id>` succeeds |
| **L2** | Statistically reproducible | Metric lies within the benchmark's ε across seeds **and** devices | See rules below |
| **L3** | Bitwise | Identical outputs on the same device in deterministic mode | Hash comparison of outputs |

**Target: L2.** L3 is optional, because kernels differ across MPS, CUDA and CPU, so bitwise equality across hardware is not a realistic goal.

### L2 rules

1. **The benchmark defines ε**, not the person running it. Example: "Top-1 accuracy; n ≥ 5 seeds; report mean ± std; reproduction counts if its mean lies within the original's 95% CI widened by 0.3 pp."
2. A result is **L2-verified** only when:
   - it has at least n seeds on the original device, **and**
   - there is at least one independent re-run on a *different device class* (or by a different person) that satisfies the ε rule.
3. Results always show their level and sample size. A single-seed number is shown as `L1, n=1`, never as a bare number.
4. **Determinism hygiene** is applied automatically by the adapter: seeding all RNGs, recording dataloader worker seeds, recording deterministic flags, and recording data order (shuffle seed). When cross-device results disagree, the manifest diff shows which input differs.

## 5. Sweeps and the promotion ladder

Hyperparameter search produces most of the runs and most of the knowledge, so sweeps are first-class objects.

```
Sweep  (search space + strategy + budget)
  └─ Trial   L0/L1   cheap: config, final metrics, ~100-point curve, status, failure cause
       │  top-k or hand-picked
       ▼
     Candidate   L1    re-run with more seeds / full schedule, checkpoints kept
       │  passes ε rule across seeds + second device
       ▼
     Result      L2    published on the benchmark's board
```

- **Every trial is kept**, including `diverged`, `oom`, `nan`, `timeout`, `killed` and `crashed`, with the cause and the step it happened at.
- **The search space is stored as data**: ranges, priors, conditionals. The question "what was *not* explored?" can then be answered.
- **Strategy-agnostic.** Grid, random, Bayesian (Optuna) or manual all write the same trial records. Phase 1 wraps Optuna instead of writing a search algorithm.
- **Knowledge views for later users**, per benchmark:
  - hyperparameter importance (e.g. fANOVA)
  - marginal plots per parameter
  - failure regions ("lr > 3e-3 with bs 64 diverges in 80% of trials")
  - best configs per device class
  - warm-start export: past trials can seed a new Optuna study

## 6. Evaluation, profiling and cross-device interfaces

### 6.1 Separation of training and evaluation

```
Run ──export──► Artifact ──┐
                            ├──► Eval harness (fixed by Benchmark) ──► Eval record
   Runtime  ────────────────┤                                      └─► Profile (optional)
   Device   ────────────────┘
```

The eval harness is owned by the benchmark. It fixes the data split, preprocessing, batch sizes, warm-up, number of timed iterations and metric code. This is what makes numbers from different people and devices comparable.

### 6.2 Interfaces (long-term platform contract)

| Interface | Responsibility | Examples |
|---|---|---|
| **Dataset** | Versioned reference + content hash + splits | HF Hub dataset @ revision, local folder + hash |
| **Tokenizer / Preprocessor** | Deterministic input transformation, versioned with the model | HF tokenizer @ revision, torchvision transform spec |
| **Model** | Exported artifact + declared input/output signature | ONNX, CoreML, GGUF, MLX, TorchScript, PyTorch state dict |
| **Runtime** | Loads an artifact and executes it with timing hooks | PyTorch (CPU/MPS/CUDA), ONNX Runtime, CoreML, LiteRT, llama.cpp, MLX |
| **Device** | Describes hardware and measures it (power, thermals) | Mac M-series, Jetson, Raspberry Pi, phones, MCUs |
| **Benchmark** | Ties everything together: data + protocol + metrics + ε rule | `cifar10-cls-v1`, the course benchmark |
| **Metric** | Pure function from predictions + targets to a number | accuracy, F1, perplexity, latency p50/p95, J/inference |

### 6.3 What an eval measures

- **Quality:** the benchmark's metrics.
- **Speed:** latency p50/p95 at batch 1, throughput at the best batch size, time to first token for generative models.
- **Memory:** peak resident memory and artifact size.
- **Energy** (where measurable): J per inference and average power. On macOS this comes from `powermetrics`, on Jetson from `tegrastats`, and from external meters for MCUs.
- **Conditions:** power mode, thermal state at start and end, and background load, because speed numbers are meaningless without them.

The headline view per device is the **Pareto front**: quality vs. latency (or energy), with each point linked to its run and manifest.

### 6.4 Profiles (for hardware and runtime designers)

Sampled per model × runtime × device. They contain:
- a per-operator table: time, call count, FLOPs, bytes read and written, arithmetic intensity
- a roofline position per op: compute-bound vs. memory-bound against the device's measured peaks
- utilization timeline and peak memory
- unsupported or fallback ops, e.g. an op falling back from the accelerator to the CPU

**Aggregated views** combine profiles across all models run on a device class, such as "share of time per op type" and "share of time that is bandwidth-bound". This is workload data a next-generation hardware designer cannot easily get elsewhere.

## 7. Storage and retention

Phase 1 layout (local, inside a project or `~/.sx/`):

```
.sx/
  sx.db                      # SQLite index over all records (rebuildable from files)
  benchmarks/<id>.yaml
  devices/<id>.yaml
  sweeps/<id>/sweep.yaml
  sweeps/<id>/trials.jsonl   # one line per trial, append-only
  runs/<id>/manifest.yaml
  runs/<id>/metrics.jsonl    # or TensorBoard event files alongside
  runs/<id>/notes.md         # free-form notes, linked to the manifest
  runs/<id>/ckpt/step_<n>/   # subject to retention
  evals/<id>.yaml
  profiles/<id>/             # trace + summarized op table
  artifacts/<hash>/          # content-addressed exported models
```

The files are the truth and SQLite is only an index. That keeps everything diffable, syncable (rsync, git-annex, object storage later) and easy to rebuild.

**Default checkpoint retention per run:**
- keep the last N (default 2), the best by the benchmark's main metric, and every k-th step (configurable)
- never delete a checkpoint that is the parent of another run or the source of an evaluated artifact
- sweep trials keep no checkpoints by default, except the top-k (default 3)

## 8. Example records

### 8.1 Run manifest

```yaml
id: run-0042
created: 2026-12-08T21:14:03Z
benchmark: course-task-v1
sweep: null                      # or sweep id + trial id if promoted
parent: { run: run-0031, step: 8000, checkpoint: sha256:… }   # lineage; null for fresh runs
code:
  repo: github.com/<user>/<project>
  commit: 3f2a9c1
  dirty: false                   # if true, diff stored in runs/<id>/code.diff
  entrypoint: train.py
env:
  python: 3.12.7
  lockfile: sha256:…             # uv.lock / requirements lock, stored in artifacts
  framework: { torch: 2.9.1 }
data:
  dataset: hf://org/dataset@rev
  hash: sha256:…
  split: train
config:                          # fully resolved config, no defaults left implicit
  model: resnet18
  optimizer: { name: adamw, lr: 1.0e-3, weight_decay: 0.05 }
  batch_size: 128
  epochs: 30
randomness:
  seed: 1234
  deterministic: true
  dataloader_workers: 4
hardware: device-mbp-m4pro       # ref to devices/<id>.yaml
status: finished                 # running | finished | failed | killed
outcome:
  best: { metric: val/acc, value: 0.9312, step: 27000 }
  reproducibility: L1
```

### 8.2 Trial record (one line in `trials.jsonl`)

```json
{"sweep":"sweep-lr-wd-03","trial":117,"config":{"lr":0.004,"weight_decay":0.01,"bs":64},
 "status":"diverged","failed_at_step":1350,"cause":"loss=nan",
 "final":{"val/acc":null},"curve":[[0,2.30],[100,1.94],[1300,7.8]],
 "duration_s":212,"device":"device-mbp-m4pro","code_commit":"3f2a9c1"}
```

### 8.3 Eval record

```yaml
id: eval-0107
artifact: sha256:…               # exported from run-0042 @ step 27000
format: coreml
runtime: { name: coreml, version: "9.0", compute_units: ALL }
device: device-mbp-m4pro
benchmark: course-task-v1
conditions: { power: ac, thermal_start: nominal, thermal_end: fair }
quality: { acc: 0.9298 }
speed: { latency_ms_p50: 1.8, latency_ms_p95: 2.4, throughput_per_s: 2210, batch: 1 }
memory: { peak_mb: 112, artifact_mb: 44.7 }
energy: { j_per_inference: 0.0031 }
profile: profile-0019            # optional
```

### 8.4 Device profile

```yaml
id: device-mbp-m4pro
class: apple-m4-pro
cpu: { cores_perf: 10, cores_eff: 4 }
gpu: { cores: 20, api: metal }
npu: { name: neural-engine, tops: 38 }
memory_gb: 24
os: macOS 27.0
measured_peaks: { fp32_tflops: …, mem_bw_gbs: … }   # filled by `sx device calibrate`
```

## 9. CLI (Phase 1)

| Command | Purpose |
|---|---|
| `sx init` | Create `.sx/`, register this device (`sx device calibrate` measures peaks) |
| `sx run train.py --config c.yaml [--seeds 5]` | Run with manifest capture; refuses a dirty tree unless `--allow-dirty` (then stores the diff) |
| `sx resume <run> [--step N] [--config-override k=v]` | New child run from a checkpoint (lineage) |
| `sx rerun <run> [--seed S] [--device D]` | Re-execute from the manifest (L1 check / L2 evidence) |
| `sx sweep create space.yaml --strategy optuna --budget 200` | Create a sweep |
| `sx sweep run <sweep> [--parallel N]` | Execute trials, append to `trials.jsonl` |
| `sx sweep report <sweep>` | Importance, marginals, failure regions, top-k |
| `sx promote <sweep> <trial> [--seeds 5]` | Trial → candidate run(s) |
| `sx export <run> [--step N] --format onnx\|coreml\|…` | Produce an artifact |
| `sx eval <run\|artifact> --benchmark B [--runtime R] [--profile]` | Standard-harness evaluation |
| `sx ls / show / diff <a> <b>` | List, inspect, diff manifests (what differed between two runs?) |
| `sx board <benchmark>` | Results table + Pareto front per device |
| `sx gc` | Apply retention policy, report reclaimed space |

**Python API** (used inside `train.py`; minimal intrusion):

```python
import sx

run = sx.init()                       # reads manifest context set up by `sx run`
cfg = run.config
model, opt = build(cfg)
start = run.restore(model, opt)       # returns step 0 or parent checkpoint step
for step in range(start, cfg.steps):
    loss = train_step(...)
    run.log(step, {"train/loss": loss})
    if step % cfg.eval_every == 0:
        run.log(step, {"val/acc": evaluate(...)})
        run.checkpoint(step, model=model, optimizer=opt)   # retention handled by sx
run.finish()
```

## 10. Architecture by phase

**Phase 1: local, single device (course)**
- Python package `sx`: core (records, manifests, SQLite index, retention) plus a PyTorch adapter (seeding, checkpoint I/O, export to ONNX/CoreML, `torch.profiler`)
- Optuna for sweeps; TensorBoard for live curves (the `sx` logger writes event files too)
- Built-in reports in the terminal + one static HTML board per benchmark

**Phase 2: my devices**
- Sync of `.sx/` to object storage or a small self-hosted server; records are append-only, so merging is trivial
- Remote eval agents: `sx agent` runs on a device (Pi, Jetson, phone via a companion app) and pulls eval jobs
- Device class registry and cross-device L2 verification

**Phase 3: public platform**
- Hosted index and web UI: benchmarks, boards, sweep knowledge, aggregated profiles
- Accounts, visibility (private / shared / public), citations, a DOI per L2 result
- Model and dataset hosting delegated to Hugging Face; the platform stores references plus device-measured results
- Community-contributed runtimes and device agents against the published interfaces
- Trust: results are signed by the agent that measured them; "verified" means re-measured by an independent agent

## 11. Course plan (Phase 1 acceptance test)

The course gives a dataset and a target (top of a benchmark, or a given accuracy). The system succeeds in Phase 1 if:

1. The course task is encoded as a Benchmark (`course-task-v1`) with a fixed eval harness and ε rule.
2. All experiments run through `sx`: sweeps, promotions and final runs, with failed trials preserved.
3. The final submission is an **L2 result on two devices**, e.g. Mac MPS and Mac CPU (or a second machine), reporting mean ± CI over ≥ 5 seeds.
4. Any run from the course can be resumed months later from its checkpoint, or re-run from its manifest.
5. A classmate can run `sx sweep report` on the shared `.sx/` and see what worked, what failed, and why.
6. The final model has eval records (quality + latency + memory) and at least one profile on this Mac.

## 12. Related work and positioning

| Tool | Strong at | Gap relative to this project |
|---|---|---|
| TensorBoard | Live curves | No provenance, no lineage, no sharing model |
| MLflow / W&B / Neptune / ClearML / Aim | Tracking, UI, artifacts | Logging is not reproducibility; no standardized cross-device eval; sweep knowledge isn't organized per dataset for others |
| DVC | Data & pipeline versioning | No experiment knowledge, no device eval |
| Optuna | Search algorithms | Storage is per-study and not a shared knowledge base |
| Hugging Face Hub | Hosting models/datasets | No device-measured speed, no lineage of how a model was trained |
| MLPerf / MLPerf Tiny / Mobile | Rigorous hardware benchmarks | Closed submission process, few fixed models, no link to training history |
| Geekbench ML / AI Benchmark | Device speed | Speed only, fixed models, no quality, no training |
| Papers with Code (discontinued 2025) | Quality leaderboards | Single numbers, no reproducibility level, no speed |

**Positioning:** an open, local-first record format and toolchain that links *how a model was made* (lineage, sweeps, failures) to *how it performs on real devices* (quality, speed, energy, bottlenecks), with explicit reproducibility levels.

## 13. Risks

- **Scope creep.** Three products in one. Mitigation: Phase 1 is only what the course needs; everything else needs a concrete user first.
- **Adoption friction.** If `sx` requires restructuring training code, nobody uses it. Mitigation: wrap existing scripts (`sx run python train.py`), keep the API to ~5 calls, and capture as much as possible automatically.
- **Speed measurement is noisy** (thermals, background load, power mode). Mitigation: record conditions, warm up, repeat, and report distributions.
- **Storage growth.** Mitigation: retention policy by default, content-addressed dedup, and `sx gc`.
- **Benchmark gaming** in Phase 3. Mitigation: a held-out test split evaluated only by trusted agents; L2 requires independent re-measurement.
- **Privacy and licensing.** Datasets and code may not be shareable. Mitigation: share references + hashes + results, not the data; visibility per record.

## 14. Open questions

1. **Course specifics:** framework (assumed PyTorch), data modality, model and checkpoint sizes, compute budget.
2. **Custom store vs. MLflow backend.** Current lean: a custom file + SQLite store (manifest-first), with TensorBoard for curves. MLflow could be added later as an export target.
3. **Config system:** plain YAML + overrides, or Hydra/OmegaConf? Lean: OmegaConf without Hydra's run-directory magic.
4. **Environment capture:** `uv` lockfile is the leaning choice. Is a container image needed for L1 on other machines, or is a lockfile enough?
5. **Default ε rule** for benchmarks that don't define one.
6. **Energy measurement on macOS:** `powermetrics` needs sudo. Is that acceptable, or does energy become opt-in?
7. **Name** of the project / CLI.

## Glossary

- **Manifest:** immutable record of all inputs of a run.
- **Lineage:** the parent → child graph of runs created by resuming from checkpoints.
- **Trial:** one configuration evaluated inside a sweep. Cheap, always kept.
- **Promotion:** turning a trial into fully tracked, multi-seed candidate runs.
- **Artifact:** an exported, runtime-specific model file.
- **Eval:** a measurement of an artifact on a runtime × device by the benchmark's harness.
- **Profile:** an op-level performance trace attached to an eval.
- **L0–L3:** reproducibility levels (§4).
- **Pareto front:** the set of models where no other model is both better and faster (or more efficient) on a given device.
