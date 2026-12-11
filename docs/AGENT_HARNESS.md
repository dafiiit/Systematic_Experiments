# sx as a harness for an agent that searches for models

Written while using sx to push I2DL exercise 9 (facial keypoints) from 551 to a 2700+ target.
It describes what an agent (Claude, or a person working like one) needs from an experiment tool
to run a search that is **fast, honest about noise and cheap in compute**, what sx already has,
and what to build next. Items marked ✅ exist; 🔨 are proposed.

## The loop the harness has to support

```
idea ──► make it a config switch ──► A/B test (paired seeds, cheap budget)
  ▲                                          │
  │                       verdict: better / worse / noise, and at what budget it shows
  │                                          ▼
  └── error analysis ◄── combine winners ◄── confirm at full budget ──► export + verify
```

Everything an agent decides comes from this loop, so each arrow must be one command whose output is
machine-readable (`--json`) and whose result survives the session (the next session — or the next
agent — must be able to read what was tried, what it cost and what was concluded).

## 1. Techniques are config switches ✅ (convention, in the training script)

An A/B test is only cheap if a technique is a config diff, not a code branch. exercise 9's
`train.py`/`kpmodel.py` expose every candidate (head type, residual depth, partial labels, teacher,
EMA, TTA, loss, augmentation strength, schedule) as a key. sx records git commit + diff per run, so
a code change is still traceable, but a config switch is what makes the comparison *paired*.

## 2. Paired multi-seed A/B tests ✅ `sx.ablation`

* `create_ablation(name, base, variants, seeds)` → a grid sweep over `seed × variant`, seed-major,
  so a partly finished ablation is balanced and machine drift hits all variants alike.
* `ablation_report` → per variant mean ± sd, **paired** difference vs baseline (same seed ⇒ same init
  and data order: seed noise largely cancels), t-test p-value, verdict
  (better / likely better / inconclusive / likely worse / worse).
* Optional per-sample losses (`per_sample="val_per_sample_mse.npy"`): paired bootstrap over evaluation
  samples. With a 298-image val set this separates "better on this val set" from "val-set luck",
  which matters because the leaderboard is a different (hidden) test set.
* CLI: `sx ablate ls | report <id> [--json] | ladder <group>`.

Rules learned the hard way, enforced by the tool or the script:
* Report the **final** model's metric (`final/score`), never the best epoch — picking the best epoch
  on val is a selection effect that inflates every number by a noise-dependent amount.
* The baseline is re-run inside every ablation, on the same seeds. Never compare to a number from
  last week (different code, different machine load).

🔨 next:
* **Seeds on demand**: estimate the baseline's seed sd from the first seeds, compute the minimum
  detectable effect, add seeds only to variants whose verdict is still open (sequential testing),
  stop variants that are clearly worse early.
* **Interaction step** `combine`: greedy forward selection over the winners (add winners one at a
  time to the base, keep if paired-better) — single-factor wins do not always stack.

## 3. Fidelity: how many epochs is a test worth? ✅ partly

Short runs are cheap but may rank configs differently from long runs (e.g. heavy augmentation or
regularization loses at 20 epochs and wins at 200). The harness should *measure* that instead of
guessing, and spend long runs only on configs that survived short ones.

* ✅ **Successive halving ladder** `sx.ablation.ladder(rungs=[20, 60, 180], keep=0.5)`: all variants
  at the first budget, the best half (+ baseline) at the next, ... Each rung is a full A/B test.
* ✅ **Fidelity agreement**: Spearman correlation + "same winner?" between consecutive rungs
  (`sx ablate ladder <group>`). This is the number that tells the next search how short a screen can
  be on this benchmark. 🔨 store it on the benchmark and let proposers pick their screening budget
  from it.
* ✅ **Budget probes inside one run** (`probes=10,20,40` in exercise 9's train.py): at those epochs the
  run forks itself, cools the LR down to 0 over 20 % of the elapsed epochs, evaluates, and discards the
  fork. One long run thus yields the score it *would* have had at 10, 20, 40 epochs, for ~+20 %
  compute. With a warmup-stable-decay schedule (`sched=wsd`) this is exact: the stable phase does
  not depend on the total budget. `sx.ablation.probe_agreement` correlates probes with final scores
  across runs. 🔨 move the probe mechanism into sx (`sx.probe(fork_fn, at=[...])`) so any script gets it.
* 🔨 **Learning-curve extrapolation**: fit a power law to `val/loss` vs epoch per run, predict the
  final score at any budget with an uncertainty; prune runs whose optimistic extrapolation cannot beat
  the incumbent (ASHA-style, without needing parallel workers).
* 🔨 **Fidelity-aware proposers**: the GP/TPE proposers get `epochs` as an input dimension with a cost
  model, and choose the (config, budget) pair with the best expected-improvement per second
  (multi-fidelity BO, e.g. BOCA/FABOLAS-style).

Rule of thumb until the measurement exists: screen at the shortest budget where the baseline has
reached ~80 % of its long-run score, with ≥ 3 seeds; confirm the top few at full budget.

## 4. Cost model and compute queue 🔨

* Every run logs `time/epoch_s`; regress it on params/FLOPs/resolution/batch size per device
  (sx already profiles devices). Before starting a plan, print "≈ 52 min on this Mac". Agents need
  this to decide between "run now and wait" and "screen shorter".
* One accelerator, several agents/sessions: a **device lock/queue** (`sx queue`) so two sessions do
  not run on the MPS GPU at once and corrupt each other's timings; priorities; the app shows the
  queue; `sx.jobs` already makes loops stoppable/continuable.
* **Completion events** an agent can wait on without polling (a file the job touches + an MCP/HTTP
  long-poll), so a background ablation wakes the agent exactly once, with the report.

## 5. Lineage, teachers, artifacts ✅ partly / 🔨

* Distillation makes runs depend on runs (student ← teacher ensemble). ✅ Load inputs with
  `sx.use_checkpoint("run-0012[@step]")`: it pins that checkpoint (retention and sweep pruning skip it,
  the pin survives `sx reindex`) and records `depends_on` in the active run's manifest. `sx pin <run>`
  pins by hand. A/B tests (`create_ablation`) keep every run's checkpoints by default; sweeps take
  `keep_checkpoints: 0` for the same. (Round 3 of exercise 9 lost 4 of 5 teacher checkpoints to the
  old top-1 default.) 🔨 Show the dependency DAG in the app's lineage view.
* Per-sample artifacts (`val_per_sample_mse.npy`) are first-class: 🔨 the app shows the worst
  images with predicted vs true keypoints, per-keypoint error bars, and which variant fixed which images.

## 6. Constraints and export ✅

* `check(params)` constraints (5 M params) run before any trial; proposers respect them.
* exercise 9's `export.py`: run → submission files → verification with the *course's own code* in the
  course env (shape, param, file-size tests; recomputes the val score and refuses to zip on a > 1 %
  mismatch). 🔨 generalize as a benchmark "submission adapter" so `sx export <run>` does this for any
  benchmark, and record which run was submitted when.

## 6b. Small rounds, agent as proposer ✅ (exercise 9's `round.py`)

Big screens (15 variants × 3 seeds × 2 budgets) answer many questions at once but take an hour
before anything can be acted on. What worked better: **rounds of ≤ 5 runs** — the incumbent plus
≤ 4 variants on one shared seed, ~10 min — then read the report, update the priors (literature +
results so far) and propose the next round. The incumbent is re-run every round on a fresh seed,
so seeds accumulate on whatever is currently best, and the per-sample paired bootstrap gives a
verdict even with one seed per variant.
Each round is an ablation in group `rounds`, registered as a job (stop/continue in the app),
with the agent's reasoning stored as each run's `proposal` (the app's "why this experiment").
Example from exercise 9: round 1 found the soft-argmax head worth +43 % at 40 epochs, which the
20-epoch screen had called "inconclusive" — interactions (with L1 loss and more data) and fidelity
both matter, and short rounds found it in 10 minutes.

🔨 `sx round` as a CLI/MCP primitive: `propose(base, variants, why)` → runs → report; plus a rounds
timeline view in the app (incumbent score over rounds, with the reasoning of each step).

## 7. Agent interface 🔨

* Everything above is reachable as Python and CLI with `--json`. 🔨 An MCP server over the existing
  API (`sx serve --stdio`) with tools: `plan_ablation`, `start`, `status`, `report`, `ladder`,
  `best`, `export`, `notes` — so an agent can drive and read sx without shell parsing.
* 🔨 A **lab notebook** per benchmark: hypothesis → ablation id → verdict → decision, appended by the
  agent (`sx note --benchmark`), shown in the app as a timeline. This is the memory that keeps the
  next session from re-testing what is already known.

## Exercise 9: what the harness is used for (plan)

1. `screen` ladder (20 → 60 epochs, 3 seeds): every technique vs a residual-net base.
2. Combine the winners; tune lr/width/depth with the proposers around the combination.
3. Teachers: a few large unconstrained models (partial labels, long schedule) → ensemble.
4. Student < 5 M: teacher pseudo-labels for the 4905 partly labelled images + distillation term,
   long schedule, EMA, flip-TTA in `forward`.
5. Confirm on seeds, export the best with `export.py`, verify, zip.
