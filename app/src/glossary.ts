/** Plain-language explanations for metrics and technical terms, shown by the ⓘ buttons. */

export type Entry = { title: string; text: string; read?: string };

const E: Record<string, Entry> = {
  // ---- training curves
  "train/loss": { title: "Training loss", text: "The loss the optimizer minimizes, averaged over the training batches of each epoch (with augmentation and any regularization terms). It always falls when the model learns.", read: "Compare it with the validation loss: if training loss keeps falling while validation loss rises, the model is overfitting." },
  "train/eval_loss": { title: "Training loss, evaluated", text: "The loss on a fixed subset of training images, measured the same way as the validation loss (no augmentation, eval mode). Unlike train/loss, it is directly comparable to val/loss.", read: "The gap val/loss − train/eval_loss is the generalization gap. A large, growing gap means overfitting." },
  "val/loss": { title: "Validation loss", text: "Loss on held-out validation images that are never used for training. This is the honest estimate of how well the model works on new data.", read: "Lower is better. Its minimum, not its last value, is often reported as 'best'." },
  "val/score": { title: "Validation score", text: "The task's score on the validation set, after every epoch. For I2DL exercise 9: 1 / (2 · mean squared error) on keypoints normalized to [−1, 1]. 100 passes; ~2000 means keypoints are about 0.7 px off on a 96×96 image.", read: "Higher is better. Noisy from epoch to epoch; the trend matters more than single points." },
  "final/score": { title: "Final score", text: "The score of the model at the end of training (not the best epoch), measured once. This is what gets submitted, so it is not inflated by picking the best epoch on the validation set.", read: "The value to rank runs by." },
  "final/score_notta": { title: "Final score without test-time augmentation", text: "The final score with flip averaging switched off: the model predicts each image once instead of averaging the prediction for the image and its mirror image.", read: "final/score − final/score_notta = what test-time flip averaging contributes." },
  "final/mse": { title: "Final validation MSE", text: "Mean squared error of the final model on the validation set, in normalized coordinates. score = 1 / (2 · mse).", read: "Lower is better." },
  "final/train_mse": { title: "Final training MSE", text: "Mean squared error of the final model on a fixed training subset, measured like final/mse.", read: "Close to final/mse: no overfitting. Much lower than final/mse: the model memorizes the training set." },
  "time/epoch_s": { title: "Seconds per epoch", text: "Wall-clock time of one training epoch.", read: "Jumps usually mean the machine was busy with something else (another run, the GPU shared)." },
  "time/total_s": { title: "Total training time", text: "Wall-clock time of the whole run, in seconds." },
  "model/params": { title: "Parameters", text: "Number of trainable weights in the model. Exercise 9 limits this to under 5 million." },
  "probe/score": { title: "Budget probe", text: "Score of a short cool-down branched off the run at this point: what the run would score if training stopped here with the learning rate annealed.", read: "Tells how much longer training is worth without running separate short runs." },
  lr: { title: "Learning rate", text: "Step size of the optimizer. With a cosine schedule it starts high and decays to near zero at the end, which is why scores often jump in the last epochs." },
  "kp/": { title: "Per-keypoint error", text: "Mean squared error of one keypoint (e.g. left_eye_center) on the validation set, in normalized coordinates.", read: "Shows which facial points the model finds hardest; eyebrows and the mouth bottom are usually worst." },
  "teacher/": { title: "Teacher model", text: "Metrics of the teacher (ensemble) used for distillation, measured before training the student." },
  // ---- generic prefixes
  "train/": { title: "Training metric", text: "Measured on training data during training." },
  "val/": { title: "Validation metric", text: "Measured on held-out validation data, which the model never trains on." },
  "final/": { title: "Final metric", text: "Measured once on the final model at the end of training." },
  "time/": { title: "Timing", text: "Wall-clock time measurements." },
  // ---- metric views
  smoothing: { title: "Smoothing", text: "Exponential moving average over the curve (like TensorBoard). 0 shows the raw values; 0.9 averages over roughly the last 10 points. The faint line is the raw curve." },
  logy: { title: "Logarithmic y-axis", text: "Shows the y-axis on a log scale, so that late, small improvements of a loss remain visible." },
  rate: { title: "Improvement rate", text: "The derivative of the curve: for each point, the slope over a trailing window (10 % of the run), expressed as % change per additional 10 % of training steps. Signed so that above 0 means the metric is still getting better (lower loss, higher score).", read: "Near 0 at the end: more epochs of the same schedule won't help much. Caveat: with a decaying (cosine) learning rate, late improvement comes from the decay itself, so 'still improving' at the end does not prove that a longer run would help; compare runs of different lengths for that." },
  trend: { title: "Trend label", text: "Slope over the last quarter of the curve, in % per additional 10 % of training. 'Still improving' above +0.5 %, 'getting worse' below −0.5 %, otherwise 'flat'." },
  // ---- statistics & reproducibility
  seed: { title: "Seed", text: "The random seed of the run: it fixes the weight initialization, data order and augmentation. Same config + different seeds shows how much of a result is luck." },
  mean: { title: "Mean", text: "Average over all runs (seeds) of the same config." },
  std: { title: "Standard deviation", text: "Spread of the result across seeds. A difference between two configs smaller than this is likely noise." },
  ci: { title: "95 % confidence interval", text: "Range in which the true mean lies with 95 % probability, from the seeds run so far (t-distribution). Shrinks with more seeds.", read: "Two configs whose intervals overlap a lot are not reliably different." },
  n: { title: "n", text: "Number of finished runs (seeds) behind a number." },
  level: { title: "Reproducibility level", text: "L0 recorded: code, config, data hashes and environment are captured. L1 re-runnable: the experiment has been executed more than once. L2 statistically reproducible: enough seeds, and a second platform agrees within the benchmark's tolerance." },
  p: { title: "p-value", text: "Probability of seeing a difference at least this large if the change had no effect (paired over seeds). Below 0.05 is usually called significant.", read: "With 1–3 seeds p-values are weak; prefer the per-sample bootstrap interval." },
  bootstrap: { title: "Per-sample bootstrap", text: "Compares two runs image by image on the same validation set and resamples the images to get a 95 % interval for the difference. Shows whether a difference comes from many images or from a few lucky ones." },
  ablation: { title: "A/B test (ablation)", text: "A base config plus variants that each change one thing, all run on the same seeds, so that the differences can be attributed to the changes." },
  // ---- samples
  top10_share: { title: "Share of the worst 10 %", text: "How much of the total loss the worst 10 % of samples carry.", read: "Around 10–20 %: the error is spread evenly. Above 50 %: a few bad samples (outliers, label errors) dominate, and fixing them pays off." },
  median: { title: "Median", text: "The loss of the typical sample: half the samples are better, half worse. Robust to outliers, unlike the mean." },
  p90: { title: "90th percentile", text: "90 % of samples have a lower loss than this." },
  // ---- layers / diagnostics
  update_ratio: { title: "Update / weight ratio", text: "How much one optimizer step changes a layer's weights, relative to their size.", read: "Healthy around 1e-3. Much larger: training is unstable. Much smaller: the layer barely learns." },
  g_ratio: { title: "Gradient / weight ratio", text: "Gradient norm relative to the weight norm.", read: "A layer far below the others is starved of gradient (vanishing gradients)." },
  dead_frac: { title: "Dead units", text: "Share of a layer's units (channels / neurons) whose output never changes across inputs, e.g. ReLUs that are always 0. They waste capacity." },
  eff_width: { title: "Effective width", text: "Participation ratio of the activations: roughly how many independent directions a layer actually uses. Much smaller than the layer's width means it could be narrower." },
  importance: { title: "Importance", text: "How much the loss increases when the layer is disturbed. Layers with low importance contribute little." },
  // ---- architecture / graph / histograms
  params: { title: "Parameters", text: "Number of trainable weights. For a container module: the sum over everything inside it." },
  share: { title: "Share", text: "This module's share of all parameters." },
  output_shape: { title: "Output shape", text: "Shape of the module's output for one example, without the batch dimension: channels × height × width for convolutions." },
  genome: { title: "Architecture genome", text: "A model described as a list of typed blocks (conv, residual, separable, squeeze-excite, pool, fc) that sx can build, mutate and search over." },
  graph: { title: "Model graph", text: "The dataflow of one forward pass, recorded while the model runs: every layer call and the tensor operations between them (e.g. the add of a residual connection). Containers are collapsed into boxes; click one to open it.", read: "Edges show which output feeds which input. Shapes are per example." },
  histograms: { title: "Histograms over training", text: "The distribution of a layer's values (weights, biases, activations or gradients) at many points during training, stacked from early (back, light) to late (front, dark), like TensorBoard's histogram view.", read: "Weights that stop moving: the layer stopped learning. Activations piling up at 0: dead ReLUs. Gradients collapsing to a spike at 0: vanishing gradients. Distributions that widen without bound: instability." },
  weights: { title: "Weights", text: "Distribution of the layer's weight values." },
  biases: { title: "Biases", text: "Distribution of the layer's bias values." },
  activations: { title: "Activations", text: "Distribution of the layer's outputs on a training batch." },
  gradients: { title: "Gradients", text: "Distribution of the loss gradient with respect to the layer's weights on a training batch." },
  // ---- devices
  roofline: { title: "Roofline", text: "A model's speed limit on a device is set either by compute (FLOP/s) or by memory bandwidth (bytes/s). The ridge point, FLOP per byte, separates the two.", read: "Operations below the ridge are memory-bound: faster memory, not more compute, would speed them up." },
  calibrate: { title: "Calibration", text: "Measures this machine's peak matrix-multiplication throughput and memory bandwidth with a short benchmark (about a minute), needed for the roofline view." },
  pareto: { title: "Pareto front", text: "The models for which no other model is both better and cheaper (faster or less energy)." },
  // ---- search
  proposal: { title: "Proposal", text: "An experiment to run next: a base run, the config changes, and the reasoning. Its runs record the proposal as 'why this experiment', so the result can later be checked against the hypothesis." },
  doctor: { title: "Doctor proposer", text: "Proposes the next experiment from the findings of the best run (e.g. 'underfitting → more capacity', 'vanishing signal → batch norm')." },
  "gp-ei": { title: "GP-EI", text: "Bayesian optimization: a Gaussian process models score as a function of the config, and the next trial maximizes the expected improvement over the best so far." },
  tpe: { title: "TPE", text: "Tree-structured Parzen estimator: models which config values appear among good vs. bad trials and samples where good is more likely." },
  thompson: { title: "Thompson sampling", text: "Draws one plausible score function from the model's uncertainty and picks its best config: balances exploring and exploiting." },
};

/** The entry for a key: exact match, then prefix (kp/…, train/…), then the last path segment. */
export function explain(key: string): Entry | null {
  if (!key) return null;
  const k = key.trim();
  if (E[k]) return E[k];
  const lower = k.toLowerCase();
  if (E[lower]) return E[lower];
  for (const p of ["kp/", "teacher/", "probe/"]) if (k.startsWith(p)) return E[p] ?? null;
  const last = k.split("/").pop()!;
  if (k.includes("/") && E[last]) return E[last];
  const prefix = k.split("/")[0] + "/";
  if (E[prefix]) return { title: k, text: E[prefix].text };
  return null;
}
