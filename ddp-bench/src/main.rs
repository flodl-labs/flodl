//! ddp-bench: DDP validation and benchmark suite for flodl.
//!
//! Tests every common training pattern across all ElChe modes to validate
//! correctness and measure convergence, throughput, and GPU utilization.

mod analyze;
mod cell;
mod config;
mod data;
mod download;
mod harness;
mod models;
mod report;

use flodl_cli::{parse_or_schema, FdlArgs};

use config::{DdpMode, RunConfig};

/// DDP validation and benchmark suite for flodl.
#[derive(FdlArgs, Debug)]
struct Cli {
    /// Run specific model (name or "all"). `--list` prints the registered
    /// names with a line each; the names are not enumerated here because the
    /// registry is the only place that cannot fall out of date.
    #[option]
    model: Option<String>,

    /// Run specific DDP mode (name or "all"). `--list` prints the available
    /// modes.
    #[option]
    mode: Option<String>,

    /// Override epoch count.
    #[option]
    epochs: Option<usize>,

    /// Run each model's own short profile instead of its default run: a
    /// few minutes on a mid-range card, and still long enough to show the
    /// loss falling. What that means is the model's to say: ResNet-20
    /// trains 20 passes, the token models one pass over a 1M-token corpus,
    /// and a model whose default run is already short runs it unchanged.
    /// An explicit --epochs or --train-tokens wins over the profile.
    #[option]
    quick: bool,

    /// Unsupported (loud error): epoch length is the dataset; use
    /// --epochs / --batch-size to scale a run, or --train-tokens to size
    /// the staged corpus on token models.
    #[option]
    batches: Option<usize>,

    /// Slice each data pass into N epochs. `--epochs` keeps counting data
    /// PASSES, so `--epochs 1 --epoch-splits 20` delivers one pass as 20
    /// epochs and sees no sample twice, while `--epochs 2 --epoch-splits
    /// 20` is 40 epochs over two passes.
    /// Eval, checkpointing and the reduce-window cap all follow the
    /// finer boundary. The reason to use it is single-pass training (the
    /// normal regime for LLM pretraining): without it such a run has no
    /// interior boundary, so no checkpoint and no eval until the end.
    /// [default: 1]
    #[option]
    epoch_splits: Option<usize>,

    /// Tokens of the training shard to stage (token models only: olmo,
    /// olmo-graph). Accepts K/M/G suffixes, e.g. `20M`. In real-data mode
    /// the staged corpus IS one data pass, so this is the knob that sizes
    /// a pass. Expressed in tokens rather than bytes so it does not shift
    /// when sequence length changes. Snapped up or down to the nearest
    /// corpus that divides exactly into `--epoch-splits` epochs of whole
    /// batches — the run reports what it staged. [default: 2M (4 MiB)]
    #[option]
    train_tokens: Option<String>,

    /// Held-out text the token models (olmo, olmo-graph) score, named by its
    /// relation to the training domain. "out-of-domain" is OLMo's C4-en
    /// validation slice, web text a books-trained model barely moves at
    /// bench scale; it is the historical metric and stays the default so
    /// existing invocations keep their meaning. "in-domain" is a slice of the
    /// training shard itself at a fixed 1 GiB offset, disjoint from any
    /// staged prefix by construction (refused loudly otherwise), so the eval
    /// curve moves with training and still catches memorisation. Recorded
    /// in the run's log header and metadata. Other models error.
    #[option(default = "out-of-domain", choices = &["out-of-domain", "in-domain"])]
    olmo_eval: String,

    /// Override batch size.
    #[option]
    batch_size: Option<usize>,

    /// Multiply the model's default learning rate. Unset, the default is
    /// used as is, with one exception: a model that trains at a constant
    /// rate (no schedule) and is given more epochs than its default gets
    /// `default * default_epochs / epochs`, so the longer run covers the
    /// same ground in finer steps and stays comparable. A model with a
    /// schedule already stretches it over the run and keeps its peak.
    /// `--lr-scale 1` holds the default rate in every case.
    #[option]
    lr_scale: Option<f64>,

    /// Output directory.
    #[option(default = "runs")]
    output: String,

    /// Dataset source directory. Absent: the cluster host's declared
    /// `data_path:` when there is one, else `data` next to the binary's
    /// working directory.
    #[option]
    data_dir: Option<std::path::PathBuf>,

    /// Training data source: "ram" parses the dataset into memory up
    /// front; "disk" reads per sample from the raw files through
    /// flodl's DataSet layer (CIFAR-10 models: resnet, resnet-graph).
    #[option(default = "ram", choices = &["ram", "disk"])]
    data_source: String,

    /// Live dashboard port.
    #[option]
    monitor: Option<u16>,

    /// RNG seed.
    #[option(default = "42")]
    seed: u64,

    /// Analyze saved runs and write a markdown report (skips training).
    /// Bare `--report` uses the default path; pass a path to override.
    /// Use `-` for stdout.
    #[option(default = "runs/report.md")]
    report: Option<String>,

    /// With `--report`: generate SVG charts for the given model into
    /// `<output>/charts/` and embed them in the report (eval trajectory,
    /// fast-rank share, cumulative reduces, wall time, controller-GPU
    /// idle). One focus model keeps the report readable; tables stay the
    /// numeric record for everything else.
    #[option]
    charts: Option<String>,

    /// GPU selection: comma-separated physical indices ("0,1", "1,2") or "all".
    /// Sets CUDA_VISIBLE_DEVICES before libtorch init; selected GPUs are
    /// renumbered 0..N for the rest of the run (so `solo-N` picks among the
    /// survivors, not the original physical indices).
    #[option(default = "all")]
    gpus: Option<String>,

    /// Static per-rank partition ratios, e.g. "0.55,0.225,0.225".
    /// Values must sum to ~1.0 and the count must match the visible GPU count.
    ///
    /// Currently honored in nccl-sync and cpu-sync modes only (the framework's
    /// progressive dispatch path used by Cadence/Async modes does not consult
    /// these). Solo modes ignore this flag.
    #[option]
    partition_ratios: Option<String>,

    /// Enable ElChe anchor relax-up on stable convergence (default: disabled).
    ///
    /// When set, each `Stable` convergence verdict grows the ElChe anchor
    /// toward `max_anchor` to reduce sync frequency. Opt in to measure the
    /// relax-up regime explicitly. Default keeps the anchor under
    /// overhead-based auto-tune alone, matching pre-relax-up behavior.
    ///
    /// Honored in Cadence/Async modes only; ignored by Sync and solo modes.
    #[option]
    elche_relax_up: bool,

    /// Enable the LR-aware meta-controller above ElChe. Watches the LR
    /// trajectory + anchor trend + convergence-guard verdicts each
    /// averaging cycle and dispatches reactive `nudge_anchor_down` calls on
    /// sharp LR drops or sustained divergence patterns. Off by default
    /// until validation sweep.
    ///
    /// Honored in Cadence/Async modes only; ignored by Sync and solo modes.
    #[option]
    meta_controller: bool,

    /// Override ElChe's anchor upper bound (`max_anchor`, library default
    /// 200). When set, passed to `DdpBuilder::max_anchor(N)`. Used by
    /// the cadence-control study to bracket the point where cadence stops
    /// converging, by walking the cap across multiples of the default (e.g.
    /// 200, 300, 400, 800).
    ///
    /// Honored in Cadence/Async modes only; ignored by Sync and solo modes.
    #[option]
    max_anchor: Option<usize>,

    /// Override ElChe's anchor lower bound (`min_anchor`, defaults to the
    /// initial anchor). Forces the overhead auto-tune above its natural
    /// equilibrium. Combined with `--max-anchor N` (same value) plus
    /// `--guard none`, pins the cadence at exactly N batches per cycle —
    /// the fixed-k probe used by the cadence-control study to walk past the
    /// auto-tune's preferred operating point and locate the cadence ceiling
    /// k*(LR) beyond which a run stops converging. The convergence
    /// guard's `NudgeDown` is the only path that bypasses `min_anchor`;
    /// disabling it via `--guard none` is sufficient for hard pinning.
    ///
    /// Honored in Cadence/Async modes only; ignored by Sync and solo modes.
    #[option]
    min_anchor: Option<usize>,

    /// EASGD elastic averaging weight α (must be in `(0, 1]` when set).
    ///
    /// When set, the cpu-async `load_averaged` path blends
    /// `W_local := (1-α)·W_local + α·W_avg` instead of full overwrite.
    /// Preserves the local progress made during the averaging window
    /// ("ahead-of-sync drift") that current cpu-async discards. Reference:
    /// Zhang, Choromanska, LeCun 2015, "Deep learning with Elastic
    /// Averaging SGD," NeurIPS 2015 (<https://arxiv.org/abs/1412.6651>).
    ///
    /// Honored on cpu-async only; ignored on NCCL paths (which use
    /// in-place AllReduce(Avg) and have no equivalent overwrite step).
    /// `None` (default) preserves current behavior (full overwrite, fast
    /// non-blocking copy_ path).
    #[option]
    easgd_alpha: Option<f64>,

    /// Max batches a rank may run past its planned sync point before being
    /// held (the CpuAsync lookahead bound). `None` (default) lets the
    /// framework auto-tune from a small initial up to its ceiling. Set high
    /// (e.g. `200`) to let the convergence guard, rather than a hard
    /// ceiling, govern how far the fast rank ranges ahead during averaging.
    ///
    /// Honored on cpu-async only; ignored by Sync/Cadence and solo modes.
    #[option]
    max_overshoot: Option<usize>,

    /// Outer optimizer applied to the consensus between reduce and broadcast:
    /// `none` (default, plain weighted averaging), `slowmo` (heavy-ball slow
    /// momentum on the pseudo-gradient), or `diloco` (Nesterov momentum +
    /// disposable inner optimizer — worker resets its inner optimizer each
    /// round; param adoption follows the mode, EASGD-blended on cpu-async).
    /// Honored on both CPU (controller-forged consensus) and NCCL (per-rank
    /// replicated step); pair with `--outer-lr` / `--outer-mu`.
    #[option(default = "none", choices = &["none", "slowmo", "diloco"])]
    outer_optimizer: Option<String>,

    /// Outer learning rate for slowmo/diloco. Default 1.0 (slowmo) / 0.7 (diloco).
    #[option]
    outer_lr: Option<f64>,

    /// Outer momentum for slowmo/diloco. Default 0.9. On an NCCL mode each
    /// rank adopts the stepped global outright, where cpu-async blends it
    /// in, so the momentum acts in full: slowmo at 0.9 trailed plain
    /// averaging on a 3-epoch ResNet-20 run, and 0.5 stayed close to it.
    /// Start lower there.
    #[option]
    outer_mu: Option<f64>,

    /// Consensus allocation-weighting exponent `γ`: rank weighted `nₖ^γ` in
    /// the work-weighted average. `1.0` (default) = plain work-weighting,
    /// `0.0` = unweighted average, `−1.0` = per-step-equal. The diagnostic
    /// for the source of the heterogeneous-cadence regularization effect.
    /// CPU averaging backend only (errors on nccl-* modes when ≠ 1.0).
    #[option]
    gamma: Option<f64>,

    /// Let the attention kernel build the causal pattern itself in the
    /// language models (`olmo`, `olmo-graph`, `gpt-nano`), as PyTorch's
    /// `is_causal=True` does. A few percent faster per step, but its
    /// backward is not bit-reproducible on a GPU, so two runs from one
    /// seed drift apart. Off by default: those models pass a triangular
    /// mask, which repeats exactly.
    #[option]
    causal_flag: bool,

    /// Ship the CPU-averaging plane's model traffic as bfloat16: halves
    /// pinned snapshots, relay fold traffic, and wire payloads (averaging
    /// still accumulates in f32; checkpoints and the final weights stay
    /// exact f32). CPU averaging modes only — errors loudly on nccl-*.
    #[option]
    bf16_wire: bool,

    /// Precision of the training forward. `bf16-mixed` and `f16-mixed` run
    /// it under autocast while parameters, averaging, checkpoints and
    /// evaluation stay f32; `f16-mixed` also scales the loss and unscales
    /// the gradients. bf16 pays on transformers on a card with native
    /// bf16, and a small convolutional model can get slower; f16 is often
    /// the faster of the two on convolutions. Unrelated to `--bf16-wire`,
    /// which is the averaging plane's wire format.
    #[option(default = "f32", choices = &["f32", "bf16-mixed", "f16-mixed"])]
    precision: String,

    /// Keep a rank in f32 when its card only emulates `--precision`
    /// (NVIDIA below compute capability 8.0 for bf16), instead of applying
    /// it on every rank.
    #[option]
    precision_fallback: bool,

    /// Augmentation multiplicity: each sample appears k times per epoch
    /// as distinct schedule picks (flodl `.augment(k)`) — the epoch's
    /// work scales by k and the picks shard/balance exactly like
    /// samples. 1 = off.
    #[option]
    augment: Option<usize>,

    /// With `--augment`: per-view additive input-noise amplitude,
    /// installed as a PickKey-keyed delivery transform (flodl
    /// `.transform`) so the k views carry distinct bytes. 0.0 (default)
    /// = no transform: `--augment` alone measures pure schedule
    /// multiplicity (oversampling).
    #[option]
    augment_noise: Option<f64>,

    /// Fraction of total VRAM each rank's data plane may use (flodl
    /// `.vram_max_usage`, clamped to [0.50, 0.99]). Default 0.90.
    /// A/B lever for the unified budget policy.
    #[option]
    vram_max_usage: Option<f64>,

    /// Fraction of available host RAM each rank's staging tiers may
    /// retain (flodl `.ram_max_usage`, clamped to [0.0, 0.90]);
    /// co-hosted ranks split it by schedule share. Default 0.50; 0.0
    /// disables staging retention AND the delivery reader ring
    /// (single-stage fetch, the pre-ring shape). A/B lever for the
    /// unified budget policy.
    #[option]
    ram_max_usage: Option<f64>,

    /// Pinned RAM sample retention in each rank's staging tier
    /// (flodl `.sample_cache`): "false"/"off" pins the retained cache
    /// at zero — the flow window keeps the whole staging share.
    /// Default: library default (enabled). A/B lever for retention
    /// benefit.
    #[option]
    sample_cache: Option<bool>,

    /// Local-disk overflow tier under each rank's sample cache, in GB
    /// (flodl `.disk_stage`): samples the RAM budget declines spill to
    /// an ephemeral per-rank pack file. Default: library default (off).
    #[option]
    disk_stage: Option<u64>,

    /// Sub-epoch monitor reports per epoch (flodl
    /// `.reports_per_epoch`): the controller emits N per-window metric
    /// reports across each epoch, at reduce boundaries — the loss curve
    /// *between* epoch points. Default: library default (off).
    #[option]
    reports_per_epoch: Option<usize>,

    /// Persist the monitor record stream as append-only JSONL under this
    /// directory (flodl `.record_log`): one bounded, drop-oldest file per
    /// node, mirroring each record's path (`root.log`,
    /// `root/<host>/rank0.log`). Staged on node-local disk and mirrored
    /// here (`.partial` while live, final names at teardown), so a shared
    /// destination can never stall the run. Pair with
    /// `--reports-per-epoch`. Default: library default (live-only,
    /// nothing written).
    #[option]
    record_log: Option<String>,

    /// Save the run's dashboard as one self-contained HTML file
    /// (`<run_dir>/dashboard.html`, beside `timeline.html`): the portal with
    /// every level, both metric cadences, and the model graph SVG baked in.
    /// Open it directly in a browser — no server, no sibling files.
    ///
    /// Written at teardown, so it captures the whole run. Bounded by the live
    /// record ring, so the file stays attachable however long the run was.
    /// Deliberately no path argument: the location is fixed beside the run's
    /// other artifacts, which sidesteps the `--record-log` path ambiguity (a
    /// relative path resolves against the launcher's CWD, and an absolute host
    /// path does not exist inside the container or on a remote worker).
    #[option]
    save_dashboard: bool,

    /// Theme the saved dashboard opens with: "light", "dark", or "auto".
    ///
    /// Unset, the saved page follows the reader's OS preference
    /// (`prefers-color-scheme`), exactly as the live dashboard does. Pass
    /// "light" when the artifact is headed for a paper — a figure should not
    /// change appearance with the reviewer's OS. Requires `--save-dashboard`.
    #[option(choices = &["light", "dark", "auto"])]
    dashboard_theme: Option<String>,

    /// Keep graph profiling OFF under --save-dashboard (the dashboard
    /// otherwise profiles the training graph for its timing heat map).
    /// The measurement lever: two --save-dashboard runs differing only
    /// in this flag isolate the profiling overhead. Default off.
    #[option]
    no_profile_graph: bool,

    /// Run `eval_fn` at the end of every epoch and emit per-epoch
    /// `eval=X.XXXX` into `training.log`. Required to correlate the
    /// divergence growth rate `λ̂` against held-out accuracy. Default off.
    ///
    /// Cluster modes: one consensus eval per epoch, run by the rank the
    /// controller elects (fastest) on the round's averaged parameters, with
    /// its own state restored verbatim afterwards, so the eval never changes
    /// what a rank trains. Under `--epoch-splits` every split is an epoch, so
    /// a single-pass run gets a trajectory. CPU modes score at the first
    /// realized reduce after the epoch boundary, so an epoch with no reduce
    /// carries no point. `solo-trainer` follows this flag like any trainer
    /// mode; the hand-written `solo-N` loop evals every epoch regardless.
    #[option]
    per_epoch_eval: bool,

    /// Execution tier: "managed" (default) runs the framework-driven
    /// `Trainer::builder().run()`; "cooperative" runs `.into_worker()` and
    /// hand-drives the loop in this harness — the *decomposed* form, written
    /// once and scaling unchanged from one device to N to a cluster while the
    /// controller keeps owning cadence / partition / averaging / eval-rank
    /// election. Same builder config feeds both, so a cooperative run is the
    /// managed run's parity twin (that is what the toggle is for).
    ///
    /// Honored on the DDP `Builder` modes (nccl-*/cpu-*); solo modes ignore
    /// it. `--per-epoch-eval` is managed-only for now.
    #[option(default = "managed", choices = &["managed", "cooperative"])]
    tier: String,

    /// Convergence guard selector. The two active guards differ in what they
    /// watch, which is why only `growth` may cut the anchor:
    ///
    /// - `none`: passive baseline; ElChe overhead-tune drives cadence.
    /// - `level`: the divergence LEVEL, via a 3-rises-above-threshold rule.
    ///   Holds anchor growth; never reduces it.
    /// - `growth`: the RATE at which divergence compounds,
    ///   `λ_ema = EMA((1/k_max)·log(D_t/D_{t-1}))`, with a soft (suppress) and
    ///   a hard (nudge-down) threshold.
    #[option(default = "level", choices = &["none", "level", "growth"])]
    guard: Option<String>,

    /// Primary divergence threshold. `level`: the 3-rises-above-threshold
    /// cut-off (default: library default — 0.05, raised to 0.3 when EASGD
    /// blending is active, i.e. cpu-async, whose elastic standing spread would
    /// otherwise keep the guard permanently armed). `growth`: soft
    /// (`SuppressGrowth`) threshold on `λ_ema` (default 1e-3).
    #[option]
    guard_threshold: Option<f64>,

    /// `--guard growth` only: number of consecutive events `λ_ema` must remain
    /// above `--guard-threshold` before `SuppressGrowth` fires. Default 3.
    #[option]
    guard_sustain: Option<usize>,

    /// `--guard growth` only: hard (`NudgeDown`) threshold on `λ_ema`.
    /// Default 1e-2. Set very large (or use `--guard-no-nudge`) to disable.
    #[option]
    guard_nudge_threshold: Option<f64>,

    /// `--guard growth` only: consecutive events `λ_ema` must remain above
    /// `--guard-nudge-threshold` before `NudgeDown` fires. Default 3.
    #[option]
    guard_nudge_sustain: Option<usize>,

    /// `--guard growth` only: anchor reduction factor on `NudgeDown`
    /// (0.0-1.0). Default 0.5 (halve the anchor).
    #[option]
    guard_nudge_factor: Option<f64>,

    /// `--guard growth` only: disable the hard (`NudgeDown`) trigger
    /// entirely. The soft (`SuppressGrowth`) trigger remains active.
    #[option]
    guard_no_nudge: bool,

    /// `--guard growth` only: EMA smoothing coefficient (0.0-1.0).
    /// Default 0.9.
    #[option]
    guard_alpha: Option<f64>,

    /// Which rank fires per-epoch user callbacks (`epoch_fn`,
    /// `checkpoint_fn`, `eval_fn`). Accepts:
    ///
    /// - `rank-N`: explicit rank index (e.g. `rank-0`, `rank-1`).
    ///   Loud-errors at framework validation if `N >= world_size`.
    /// - `fastest`: ElChe picks the rank with the lowest
    ///   smoothed-ms-per-batch at run start, sticky thereafter
    ///   (re-resolved only on rank death). Only supported on the
    ///   process-per-rank cluster path (auto-promote or cluster
    ///   fan-out).
    ///
    /// Default: framework default (`Rank(0)`). Solo modes ignore this.
    #[option]
    epoch_callback_policy: Option<String>,

    /// Per-stage block count for `resnet-graph` (He et al. 2015 CIFAR family,
    /// total depth = 6n+2). Default 3 = ResNet-20.
    ///
    /// Recognized depths with published Table 6 evals:
    ///   n=3 → ResNet-20 (91.25%), n=5 → ResNet-32 (92.49%),
    ///   n=7 → ResNet-44 (92.83%), n=9 → ResNet-56 (93.03%),
    ///   n=18 → ResNet-110 (93.39%).
    /// Other values build a depth-n variant with no published_eval (delta
    /// reporting falls back to absolute eval only).
    ///
    /// Honored only when `--model resnet-graph` (or "all"); ignored by
    /// other models.
    #[option]
    depth_n: Option<usize>,

    /// Cluster checkpoint bundle stem (save side). The consensus forge
    /// writes `<stem>.fdl` (averaged weights) + `<stem>.meta.json`
    /// (trajectory + data-coverage). Pair with `--checkpoint-at-epoch` for
    /// a mid-run snapshot. Progressive (cadence/async) cluster modes only.
    #[option]
    save_path: Option<String>,

    /// Resume a cluster run from a bundle stem. Loads `<stem>.fdl` consensus
    /// weights into each replica AND reconstructs the saved data-coverage so
    /// the coordinator dispatches only the uncovered remainder — no data is
    /// repeated. Progressive (cadence/async) cluster modes only.
    #[option]
    resume_from: Option<String>,

    /// Arm a one-shot mid-run checkpoint at this epoch (the first reduce
    /// where any rank reaches it). Pair with `--save-path`. Progressive
    /// (cadence/async) cluster modes only.
    #[option]
    checkpoint_at_epoch: Option<usize>,

    /// Cluster stop threshold: number of rank losses before the run is
    /// declared unrecoverable and survivors save-and-shutdown. Omit to
    /// tolerate any partial loss (only losing every rank stops the run).
    #[option]
    max_failure: Option<usize>,

    /// Show available models and modes, then exit.
    #[option]
    list: bool,
}

fn main() {
    // Worker-role short-circuit (relay / dial-in agent) BEFORE any GPU
    // enumeration / dataset parsing / the 2-GPU auto-promote path.
    // Binaries that go straight to `Trainer::run` don't need this — the
    // dispatch inside `run()` catches every role. ddp-bench needs it
    // because its harness does GPU/mode/dataset work first, and a
    // worker-role process falling into that gating sees ONE host of a
    // multi-host world and exits without ever joining.
    flodl::distributed::launcher::exit_if_worker_role();
    cell::exit_with_driver();
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// Parse `--epoch-callback-policy` value into an `EpochCallbackPolicy`.
/// Accepts case-insensitive `rank-N` (any non-negative integer) or
/// `fastest`. Loud-errors with a hint on every other input.
fn parse_epoch_callback_policy(
    spec: &str,
) -> flodl::tensor::Result<flodl::distributed::ddp_run::EpochCallbackPolicy> {
    use flodl::distributed::ddp_run::EpochCallbackPolicy;
    let lower = spec.trim().to_ascii_lowercase();
    if lower == "fastest" {
        return Ok(EpochCallbackPolicy::Fastest);
    }
    if let Some(rest) = lower.strip_prefix("rank-") {
        let n: usize = rest.parse().map_err(|_| {
            flodl::tensor::TensorError::new(&format!(
                "invalid --epoch-callback-policy '{spec}': \
                 expected 'rank-N' (N >= 0) or 'fastest'"
            ))
        })?;
        return Ok(EpochCallbackPolicy::Rank(n));
    }
    Err(flodl::tensor::TensorError::new(&format!(
        "invalid --epoch-callback-policy '{spec}': \
         expected 'rank-N' (e.g. rank-0) or 'fastest'"
    )))
}

/// Parse `--partition-ratios "0.55,0.225,0.225"` into a `Vec<f64>`.
///
/// Sum-to-1 and length-vs-world-size validation lives in the framework
/// (the orchestrator checks before dispatch); we only enforce that the
/// string is non-empty, comma-separated, and parses as floats.
fn parse_partition_ratios(spec: &str) -> flodl::tensor::Result<Vec<f64>> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(flodl::tensor::TensorError::new(
            "invalid --partition-ratios: empty value",
        ));
    }
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    let mut out = Vec::with_capacity(parts.len());
    for s in &parts {
        if s.is_empty() {
            return Err(flodl::tensor::TensorError::new(&format!(
                "invalid --partition-ratios value '{spec}': empty entry in list",
            )));
        }
        let v: f64 = s.parse().map_err(|_| flodl::tensor::TensorError::new(&format!(
            "invalid --partition-ratios entry '{s}' (expected float)",
        )))?;
        if !v.is_finite() || v < 0.0 {
            return Err(flodl::tensor::TensorError::new(&format!(
                "invalid --partition-ratios entry '{s}' (must be non-negative finite)",
            )));
        }
        out.push(v);
    }
    Ok(out)
}

/// Validate the `--guard*` flag bundle and return a
/// [`GuardChoice`](crate::config::GuardChoice) that the harness can
/// materialize into a concrete `ConvergenceGuard`.
///
/// Loud-error policy: every guard-specific flag that doesn't apply to the
/// selected `--guard` exits with a clear message rather than being silently
/// ignored. Default guard is `level` (production behavior).
fn validate_guard_selection(cli: &Cli) -> flodl::tensor::Result<crate::config::GuardChoice> {
    use crate::config::GuardChoice;
    let kind = cli
        .guard
        .as_deref()
        .unwrap_or("level")
        .trim()
        .to_lowercase();
    let only_growth = |name: &str, present: bool| -> flodl::tensor::Result<()> {
        if present && kind != "growth" {
            return Err(flodl::tensor::TensorError::new(&format!(
                "--{name} is only valid with --guard growth (current: --guard {kind})",
            )));
        }
        Ok(())
    };
    only_growth("guard-sustain", cli.guard_sustain.is_some())?;
    only_growth("guard-nudge-threshold", cli.guard_nudge_threshold.is_some())?;
    only_growth("guard-nudge-sustain", cli.guard_nudge_sustain.is_some())?;
    only_growth("guard-nudge-factor", cli.guard_nudge_factor.is_some())?;
    only_growth("guard-no-nudge", cli.guard_no_nudge)?;
    only_growth("guard-alpha", cli.guard_alpha.is_some())?;
    if kind == "none" && cli.guard_threshold.is_some() {
        return Err(flodl::tensor::TensorError::new(
            "--guard-threshold is not used by --guard none",
        ));
    }
    match kind.as_str() {
        "none" => Ok(GuardChoice::None),
        "level" => Ok(GuardChoice::Level {
            threshold: cli.guard_threshold,
        }),
        "growth" => Ok(GuardChoice::Growth {
            suppress_threshold: cli.guard_threshold.unwrap_or(1.0e-3),
            suppress_sustain: cli.guard_sustain.unwrap_or(3),
            nudge_threshold: if cli.guard_no_nudge {
                f64::INFINITY
            } else {
                cli.guard_nudge_threshold.unwrap_or(1.0e-2)
            },
            nudge_sustain: cli.guard_nudge_sustain.unwrap_or(3),
            nudge_factor: cli.guard_nudge_factor.unwrap_or(0.5),
            alpha: cli.guard_alpha.unwrap_or(0.9),
        }),
        other => Err(flodl::tensor::TensorError::new(&format!(
            "unknown --guard '{other}' (expected: none, level, growth)",
        ))),
    }
}

/// Validate the `--outer-optimizer*` flag bundle and return an
/// [`OuterOptChoice`](crate::config::OuterOptChoice) the harness materializes
/// into a `flodl` `OuterOptimizer` factory.
///
/// Loud-error policy (matching `--guard`): outer-optimizer-specific flags
/// that don't apply to the selected variant exit with a clear message.
/// Default is `none` (plain weighted averaging).
fn validate_outer_optimizer_selection(
    cli: &Cli,
) -> flodl::tensor::Result<crate::config::OuterOptChoice> {
    use crate::config::OuterOptChoice;
    let kind = cli
        .outer_optimizer
        .as_deref()
        .unwrap_or("none")
        .trim()
        .to_lowercase();
    // --outer-lr / --outer-mu apply to any momentum-bearing variant
    // (slowmo + diloco), not none.
    let only_momentum = |name: &str, present: bool| -> flodl::tensor::Result<()> {
        if present && kind == "none" {
            return Err(flodl::tensor::TensorError::new(&format!(
                "--{name} requires --outer-optimizer slowmo|diloco \
                 (current: --outer-optimizer {kind})",
            )));
        }
        Ok(())
    };
    only_momentum("outer-lr", cli.outer_lr.is_some())?;
    only_momentum("outer-mu", cli.outer_mu.is_some())?;
    match kind.as_str() {
        "none" => Ok(OuterOptChoice::None),
        "slowmo" => Ok(OuterOptChoice::SlowMomentum {
            lr: cli.outer_lr.unwrap_or(1.0),
            mu: cli.outer_mu.unwrap_or(0.9),
        }),
        // DiLoCo reference defaults: smaller outer lr (≈0.7), mu ≈ 0.9.
        "diloco" => Ok(OuterOptChoice::Nesterov {
            lr: cli.outer_lr.unwrap_or(0.7),
            mu: cli.outer_mu.unwrap_or(0.9),
        }),
        other => Err(flodl::tensor::TensorError::new(&format!(
            "unknown --outer-optimizer '{other}' (expected: none, slowmo, diloco)",
        ))),
    }
}

/// Resolve `--gpus` to a `CUDA_VISIBLE_DEVICES` value and set it before
/// libtorch sees any device. `"all"` is a no-op (lets the host env or
/// physical hardware decide).
fn apply_gpu_selection(spec: &str) -> flodl::tensor::Result<()> {
    let spec = spec.trim();
    if spec.is_empty() || spec == "all" {
        return Ok(());
    }
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.iter().any(|s| s.is_empty()) {
        return Err(flodl::tensor::TensorError::new(&format!(
            "invalid --gpus value '{spec}': empty index in list",
        )));
    }
    for s in &parts {
        s.parse::<u32>().map_err(|_| flodl::tensor::TensorError::new(&format!(
            "invalid --gpus index '{s}' (expected non-negative integer)",
        )))?;
    }
    let canonical = parts.join(",");
    eprintln!("ddp-bench: --gpus {spec} -> CUDA_VISIBLE_DEVICES={canonical}");
    // SAFETY: we are still in `main`, no threads spawned, no libtorch
    // touched yet. Setting the masks from a single-threaded context
    // before any FFI call into libtorch is safe. HIP prefers its own
    // variable over CUDA_VISIBLE_DEVICES (first one set wins), so the
    // AMD spelling rides along; it is inert on an NVIDIA box.
    unsafe {
        std::env::set_var("CUDA_VISIBLE_DEVICES", &canonical);
        std::env::set_var("HIP_VISIBLE_DEVICES", &canonical);
    }
    Ok(())
}

fn run() -> flodl::tensor::Result<()> {
    let cli: Cli = parse_or_schema();

    // GPU selection MUST be applied before any libtorch / CUDA init
    // (gpu_device_count() at line ~260 is the first such call). Once
    // libtorch latches onto a device list, CUDA_VISIBLE_DEVICES is ignored.
    if let Some(spec) = cli.gpus.as_deref() {
        apply_gpu_selection(spec)?;
    }

    // ResNet depth-n MUST be set before model_defs are constructed below;
    // `def()` reads the static to populate description / published_eval /
    // reference for the selected variant.
    if let Some(n) = cli.depth_n {
        if n < 1 {
            return Err(flodl::tensor::TensorError::new(
                "--depth-n must be >= 1 (He et al. CIFAR family, depth = 6n+2)",
            ));
        }
        models::resnet_graph::set_depth_n(n);
    }

    let epoch_callback_policy = match cli.epoch_callback_policy.as_deref() {
        None => None,
        Some(spec) => Some(parse_epoch_callback_policy(spec)?),
    };

    let partition_ratios = match cli.partition_ratios.as_deref() {
        None => None,
        Some(spec) => Some(parse_partition_ratios(spec)?),
    };

    let data_source = match cli.data_source.as_str() {
        "ram" => models::DataSource::Ram,
        "disk" => models::DataSource::Disk,
        other => {
            return Err(flodl::tensor::TensorError::new(&format!(
                "--data-source must be \"ram\" or \"disk\", got \"{other}\""
            )))
        }
    };

    // Execution tier. Loud-reject the combos that don't fit the cooperative
    // path yet, rather than silently ignoring them (loud-errors-over-silent).
    let tier = crate::config::Tier::parse(&cli.tier).ok_or_else(|| {
        flodl::tensor::TensorError::new(&format!(
            "--tier must be \"managed\" or \"cooperative\", got \"{}\"",
            cli.tier
        ))
    })?;
    if tier == crate::config::Tier::Cooperative && cli.per_epoch_eval {
        return Err(flodl::tensor::TensorError::new(
            "--per-epoch-eval is managed-only for now; the cooperative tier \
             surfaces the controller-elected final eval via Worker::poll_eval. \
             Drop --per-epoch-eval or use --tier managed.",
        ));
    }

    // Convergence guard selection + flag-compatibility validation.
    // Loud errors when guard-specific flags don't match the chosen guard
    // (the `--guard <name>` selector is the source of truth).
    let guard_choice = validate_guard_selection(&cli)?;
    let outer_opt_choice = validate_outer_optimizer_selection(&cli)?;

    // Map parsed fields to the variable names the rest of this function
    // already uses. Thin bridge keeps the business logic bit-for-bit
    // identical to before the flodl-cli migration.
    let model_filter = cli.model.clone();
    let mode_filter = cli.mode.clone();
    let epochs = cli.epochs;
    let batches = cli.batches;
    // Every registered model loads a real dataset whose length defines the
    // epoch; no dataset factory honors a --batches override. Accepting it
    // silently trained the full dataset while recording N batches into the
    // run metadata — a corrupted artifact, worse than a refusal. Reject
    // until a model actually truncates its epoch to the override.
    if let Some(n) = batches {
        return Err(flodl::tensor::TensorError::new(&format!(
            "--batches {n} is not supported: every model's epoch is its \
             dataset (or staged slice) and no dataset honors the override, \
             so the run would train the full epoch while REPORTING {n} \
             batches. Scale runs with --epochs / --batch-size instead.",
        )));
    }
    // Nonsense input, caught here. Splitting a pass into more epochs than
    // it has batches is the other bad case, and flodl refuses that one
    // centrally (it needs the dataset length, which is not known yet).
    let epoch_splits = cli.epoch_splits;
    if epoch_splits == Some(0) {
        return Err(flodl::tensor::TensorError::new(
            "--epoch-splits 0 is meaningless: a data pass is sliced into at \
             least one epoch. Omit the flag for the default of 1.",
        ));
    }
    // Token models only, matching the --batches precedent: silently
    // ignoring a corpus size would train a different amount of data than
    // the invocation records.
    let train_tokens = match cli.train_tokens.as_deref() {
        None => None,
        Some(raw) => {
            let requested = crate::config::parse_token_count(raw)
                .map_err(|e| flodl::tensor::TensorError::new(&format!("--train-tokens: {e}")))?;
            let target = cli.model.as_deref().unwrap_or("all");
            if !matches!(target, "olmo" | "olmo-graph") {
                return Err(flodl::tensor::TensorError::new(&format!(
                    "--train-tokens sizes a staged TOKEN corpus and only the token \
                     models honor it (olmo, olmo-graph); --model {target} would stage \
                     its own fixed dataset and train a different amount of data than \
                     this invocation records. Pass --model olmo or --model olmo-graph.",
                )));
            }
            Some(requested)
        }
    };
    let batch_size = cli.batch_size;
    let output = cli.output.clone();
    // Dataset source root, in precedence order: an explicit --data-dir,
    // then the source root this cluster host declared, then the
    // historical cwd-relative default. A solo run resolves to `data`
    // exactly as before, since there is no envelope to read.
    let data_dir = match cli.data_dir.clone() {
        Some(p) => p,
        None => flodl::distributed::cluster_data_path()?
            .unwrap_or_else(|| std::path::PathBuf::from("data")),
    };
    models::CAUSAL_FLAG.store(cli.causal_flag, std::sync::atomic::Ordering::Relaxed);
    let monitor_port = cli.monitor;
    let seed = cli.seed;
    // Same gate as --train-tokens: a metric choice a model cannot honor must
    // not be recorded as if it had been.
    let olmo_eval = match cli.olmo_eval.as_str() {
        "out-of-domain" => models::OlmoEval::OutOfDomain,
        "in-domain" => {
            let target = cli.model.as_deref().unwrap_or("all");
            if !matches!(target, "olmo" | "olmo-graph") {
                return Err(flodl::tensor::TensorError::new(&format!(
                    "--olmo-eval in-domain selects a held-out slice of the token \
                     models' training shard and only they honor it (olmo, olmo-graph); \
                     --model {target} scores its own eval set and would silently ignore \
                     it. Pass --model olmo or --model olmo-graph.",
                )));
            }
            models::OlmoEval::InDomain
        }
        other => {
            return Err(flodl::tensor::TensorError::new(&format!(
                "--olmo-eval must be \"out-of-domain\" or \"in-domain\", got \"{other}\""
            )))
        }
    };

    let lr_scale = cli.lr_scale;
    let precision: flodl::nn::Precision = match cli.precision.parse() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: --precision: {e}");
            std::process::exit(2);
        }
    };
    let list = cli.list;

    // --report: None=training mode (no report); Some("-")=report to stdout;
    // Some(path)=report to file. Bare `--report` yields Some("runs/report.md")
    // via the declared default.
    let (do_report, report_file) = match cli.report.as_deref() {
        None => (false, None),
        Some("-") => (true, None),
        Some(path) => (true, Some(path.to_string())),
    };

    if list {
        // Styled through `flodl_cli::style` so `--list` looks like the rest
        // of the CLI. It auto-detects (stderr TTY, NO_COLOR, FORCE_COLOR), so
        // a piped `--list` stays plain with no flag of its own -- and the
        // detection happens in whichever container the run lands in, which is
        // the only place that can answer it.
        use flodl_cli::style;
        eprintln!("{}:", style::yellow("Models"));
        for name in models::model_names() {
            if let Some(m) = models::find_model(name) {
                eprintln!("  {}  {}", style::green(&format!("{:<16}", m.name)), m.description);
            }
        }
        eprintln!();
        eprintln!("{}:", style::yellow("Modes"));
        for name in DdpMode::all_names() {
            eprintln!("  {}", style::green(name));
        }
        eprintln!(
            "  {}  one device through the trainer; not part of \"all\"",
            style::green(config::SOLO_TRAINER)
        );
        eprintln!();
        eprintln!(
            "Pass either to {} / {}, or \"all\".",
            style::dim("--model"),
            style::dim("--mode")
        );
        return Ok(());
    }

    // Report mode: analyze saved timeline data from runs/
    if do_report {
        let runs = analyze::discover_runs(&output);

        // Apply filters
        let filtered: Vec<(String, String)> = runs
            .into_iter()
            .filter(|(m, _)| model_filter.as_ref().is_none_or(|f| f == "all" || f == m))
            .filter(|(_, mode)| mode_filter.as_ref().is_none_or(|f| f == "all" || f == mode))
            .collect();

        if filtered.is_empty() {
            eprintln!("no runs found in {output}/");
            return Ok(());
        }

        eprintln!("analyzing {} runs from {output}/", filtered.len());

        // Load and analyze
        let mut analyses: Vec<analyze::RunAnalysis> = Vec::new();
        let mut gpu_info: Vec<String> = Vec::new();
        // Chart inputs retained for the focus model only (`--charts`):
        // the per-epoch log detail and raw timeline that RunAnalysis
        // deliberately reduces away.
        let charts_model = cli.charts.clone();
        let mut charts_data: Vec<report::charts::ChartRun> = Vec::new();
        for (model, mode) in &filtered {
            let run_dir = std::path::Path::new(&output).join(model).join(mode);
            let log_path = run_dir.join("training.log");
            let tl_path = run_dir.join("timeline.json");

            // Parse training log (required -- source of truth for loss/eval).
            let log = match analyze::parse_training_log(&log_path) {
                Ok(log) => log,
                Err(e) => {
                    eprintln!("  skip {model}/{mode}: {e}");
                    continue;
                }
            };

            // Hardware section = union across every run's header (dedup
            // exact lines). First-log-wins hid every GPU the first run's
            // host couldn't see (solo/cluster logs written on different
            // hosts describe different hardware).
            for g in &log.gpu_info {
                if !gpu_info.contains(g) {
                    gpu_info.push(g.clone());
                }
            }
            // Cohort-format lines (`gpu rN [host:cudaD]: ...`, from
            // `launcher::cohort_inventory`) describe the whole rig with
            // host context; legacy `gpuN:` header lines duplicate them
            // with less information (and per-host device numbering that
            // collides across hosts). Prefer the cohort set when present.
            if gpu_info.iter().any(|g| g.starts_with("gpu r")) {
                gpu_info.retain(|g| g.starts_with("gpu r"));
            }

            // Timeline is optional (provides GPU utilization, idle, sync data).
            let tl = analyze::load_timeline(&tl_path).ok();
            let mut a = if let Some(ref tl) = tl {
                analyze::analyze(model, mode, tl)
            } else {
                analyze::empty_analysis(model, mode)
            };

            // Apply training log data (overrides timeline-derived loss/epochs).
            analyze::apply_training_log(&mut a, &log);

            if charts_model.as_deref() == Some(model.as_str()) {
                charts_data.push(report::charts::ChartRun {
                    mode: mode.clone(),
                    log,
                    timeline: tl,
                });
            }
            analyses.push(a);
        }

        // Group by model
        let mut groups: Vec<(String, Vec<analyze::RunAnalysis>)> = Vec::new();
        for a in analyses {
            if let Some(g) = groups.iter_mut().find(|(m, _)| *m == a.model) {
                g.1.push(a);
            } else {
                let model = a.model.clone();
                groups.push((model, vec![a]));
            }
        }

        // Collect all known mode names for missing-run detection.
        let all_modes: Vec<String> = config::DdpMode::all_names()
            .iter().map(|s| s.to_string()).collect();

        let refs: std::collections::HashMap<String, report::ModelRef> =
            models::model_references().into_iter()
                .map(|(k, note, eval, hib)| (k.to_string(), report::ModelRef {
                    note: note.to_string(),
                    published_eval: eval,
                    higher_is_better: hib,
                }))
                .collect();
        // Charts for the focus model: SVGs land in `<output>/charts/`,
        // the report embeds them by relative path (so they resolve when
        // the report lives in the output dir — its normal home).
        let mut chart_links: Vec<(String, String)> = Vec::new();
        if let Some(ref cm) = charts_model {
            if charts_data.is_empty() {
                eprintln!("--charts {cm}: no runs found for that model; skipping charts");
            } else {
                let model_analyses: Vec<&analyze::RunAnalysis> = groups
                    .iter()
                    .find(|(m, _)| m == cm)
                    .map(|(_, runs)| runs.iter().collect())
                    .unwrap_or_default();
                chart_links = report::charts::write_charts(
                    std::path::Path::new(&output),
                    cm,
                    &charts_data,
                    &model_analyses,
                )
                .map_err(|e| {
                    flodl::tensor::TensorError::new(&format!("chart generation failed: {e}"))
                })?;
                eprintln!("charts: {} SVGs in {output}/charts/", chart_links.len());
            }
        }

        let charts_arg = charts_model
            .as_deref()
            .filter(|_| !chart_links.is_empty())
            .map(|m| (m, chart_links.as_slice()));
        let md = report::generate_report(&groups, &refs, &gpu_info, &all_modes, charts_arg);
        if let Some(ref path) = report_file {
            std::fs::write(path, &md)
                .map_err(|e| flodl::tensor::TensorError::new(&format!("cannot write {path}: {e}")))?;
            eprintln!("report saved to {path}");
        } else {
            print!("{md}");
        }
        return Ok(());
    }

    // Resolve models
    let model_defs: Vec<models::ModelDef> = if let Some(ref name) = model_filter {
        if name == "all" {
            models::all_models()
        } else {
            vec![models::find_model(name).ok_or_else(|| {
                flodl::tensor::TensorError::new(&format!("unknown model: {name}"))
            })?]
        }
    } else {
        models::all_models()
    };

    // Resolve modes
    let modes: Vec<DdpMode> = if let Some(ref name) = mode_filter {
        if name == "all" {
            DdpMode::all_names()
                .iter()
                .filter_map(|n| DdpMode::parse(n))
                .collect()
        } else {
            vec![DdpMode::parse(name)
                .ok_or_else(|| flodl::tensor::TensorError::new(&format!("unknown mode: {name}")))?]
        }
    } else {
        DdpMode::all_names()
            .iter()
            .filter_map(|n| DdpMode::parse(n))
            .collect()
    };

    // CUDA-FREE GPU detection (uses `nvidia-smi`, no libtorch init).
    // Critical for cluster mode: the launcher process must not touch
    // libtorch's CUDA context before the launcher trampoline fans out;
    // touching CUDA in the launcher corrupts the spawned children's
    // context on heterogeneous-GPU rigs. See `flodl::sys::detect_gpus`
    // docs + the "no CUDA before Trainer::run" invariant in
    // `flodl::Trainer::run`.
    let detected_gpus = flodl::sys::detect_gpus();
    let gpu_count = detected_gpus.len();

    eprintln!(
        "ddp-bench: {} models x {} modes, {} GPUs available",
        model_defs.len(),
        modes.len(),
        gpu_count
    );
    for g in &detected_gpus {
        eprintln!(
            "  gpu{}: {} ({}GB, {})",
            g.index,
            g.short_name(),
            g.vram_bytes() / (1024 * 1024 * 1024),
            g.arch_label(),
        );
    }

    // A sweep trains each cell in a process of its own (see `cell`). The
    // model-signature probe is the exception: it constructs a model and
    // exits before any training, so it stays in this process.
    let cells = model_defs.len() * modes.len();
    let sweep = cells > 1 && !flodl::distributed::launcher::model_sig_probe_requested();
    if sweep && std::env::var_os("FLODL_INTERNAL_CLUSTER_JSON").is_some() {
        return Err(flodl::tensor::TensorError::new(&format!(
            "this cluster rank was started with a sweep of {cells} cells, and a rank \
             trains exactly one: its launcher must name one --model and one --mode",
        )));
    }
    if sweep && cell::cluster_has_join_window() {
        return Err(flodl::tensor::TensorError::new(&format!(
            "a sweep of {cells} cells cannot run on a cluster that forms through a \
             join window: every cell is a training session of its own and would \
             open a new window for the fleet to dial into. Run one cell per \
             invocation, with one --model and one --mode.",
        )));
    }

    // A cell that failed must reach the exit code. Reporting it only on
    // stderr made `ddp-bench` exit 0 after training nothing, which reads
    // as success to everything upstream — `fdl join`'s model-sig probe
    // concluded the binary was too old to carry the contract when it had
    // in fact failed on a read-only output directory.
    let mut failed_cells = 0usize;
    // Cells that reached the harness, and the reasons the others did not.
    // A sweep skips what the box cannot run, which is fine as long as
    // something ran: an invocation where every cell was skipped trained
    // nothing and must not exit 0.
    let mut attempted_cells = 0usize;
    let mut skipped: Vec<String> = Vec::new();

    for model_def in &model_defs {
        let defaults = &model_def.defaults;

        for mode in &modes {
            // Skip multi-GPU modes when only 1 GPU is visible AND
            // we're not in a cluster (either as a rank child or as the
            // launcher process about to fan out). In PPR mode each
            // rank child sees only one GPU via `CUDA_VISIBLE_DEVICES`
            // scoping; the cluster as a whole has the multi-GPU world.
            // - `FLODL_INTERNAL_CLUSTER_JSON` (slim) = rank child
            // - `FLODL_INTERNAL_FULL_CLUSTER_JSON` (full) = launcher process
            //   (will SSH/fork ranks before training begins)
            // Either one means "don't bail on the local GPU count". So
            // does `fdl join`'s model-signature probe: it asks what the
            // model is, from a box that is one member of a world not
            // formed yet, and a bail here answers nothing.
            let in_cluster = std::env::var_os("FLODL_INTERNAL_CLUSTER_JSON").is_some()
                || std::env::var_os("FLODL_INTERNAL_FULL_CLUSTER_JSON").is_some()
                || flodl::distributed::launcher::model_sig_probe_requested();
            if mode.requires_multi_gpu() && gpu_count < 2 && !in_cluster {
                let why = format!("{mode} (requires 2+ GPUs, have {gpu_count})");
                eprintln!("  skipping {why}");
                skipped.push(why);
                continue;
            }
            // solo-trainer is the trainer on ONE device. With two visible
            // the trainer fans out into a cluster, and under a cluster
            // overlay it already is one: either way the cell would be a
            // DDP run recorded under a solo name.
            if matches!(mode, DdpMode::SoloTrainer) && (gpu_count >= 2 || in_cluster) {
                let why = if in_cluster {
                    format!("{mode} (runs one device, not a cluster)")
                } else {
                    format!("{mode} (runs one device, have {gpu_count}: pick one with --gpus N)")
                };
                eprintln!("  skipping {why}");
                skipped.push(why);
                continue;
            }
            // Skip solo-N when GPU index N is out of range (e.g. solo-2
            // on a 2-GPU rig). Renumbering via --gpus also folds in here.
            if let DdpMode::Solo(idx) = mode
                && *idx >= gpu_count
            {
                let why = format!("{mode} (GPU index {idx} not available, have {gpu_count})");
                eprintln!("  skipping {why}");
                skipped.push(why);
                continue;
            }

            if sweep {
                attempted_cells += 1;
                if let Err(e) = cell::run(model_def.name, &mode.to_string()) {
                    eprintln!("  FAILED: {} / {}: {}", model_def.name, mode, e);
                    failed_cells += 1;
                }
                continue;
            }

            // Explicit flags win over the quick profile, which wins over
            // the model's default run.
            let quick = if cli.quick { defaults.quick } else { None };
            let run_epochs = epochs
                .or(quick.map(|q| q.epochs))
                .unwrap_or(defaults.epochs);
            let run_train_tokens = train_tokens.or(quick.and_then(|q| q.train_tokens));

            let effective_lr = crate::config::effective_lr(
                defaults.lr,
                defaults.epochs,
                run_epochs,
                model_def.scheduler.is_some(),
                lr_scale,
            );
            if lr_scale.is_none() && effective_lr != defaults.lr && !in_cluster {
                eprintln!(
                    "  {}: lr {:.1e} instead of the default {:.1e}, since {run_epochs} \
                     epochs exceed its default {} and it trains at a constant rate \
                     (--lr-scale 1 holds the default)",
                    model_def.name, effective_lr, defaults.lr, defaults.epochs,
                );
            }

            let run_config = RunConfig {
                epochs: run_epochs,
                batches_per_epoch: batches.unwrap_or(defaults.batches_per_epoch),
                batch_size: batch_size.unwrap_or(defaults.batch_size),
                lr: effective_lr,
                seed,
                output_dir: output.clone(),
                data_dir: data_dir.clone(),
                data_source,
                monitor_port,
                partition_ratios: partition_ratios.clone(),
                elche_relax_up: cli.elche_relax_up,
                meta_controller: cli.meta_controller,
                max_anchor: cli.max_anchor,
                min_anchor: cli.min_anchor,
                easgd_alpha: cli.easgd_alpha,
                max_overshoot: cli.max_overshoot,
                per_epoch_eval: cli.per_epoch_eval,
                guard: guard_choice.clone(),
                epoch_callback_policy,
                save_path: cli.save_path.clone(),
                resume_from: cli.resume_from.clone(),
                checkpoint_at_epoch: cli.checkpoint_at_epoch,
                max_failure: cli.max_failure,
                outer_optimizer: outer_opt_choice.clone(),
                gamma: cli.gamma.unwrap_or(1.0),
                bf16_wire: cli.bf16_wire,
                precision,
                precision_fallback: cli.precision_fallback,
                augment: cli.augment.unwrap_or(1).max(1),
                augment_noise: cli.augment_noise.unwrap_or(0.0),
                epoch_splits: epoch_splits.unwrap_or(1).max(1),
                train_tokens: run_train_tokens,
                olmo_eval,
                vram_max_usage: cli.vram_max_usage,
                ram_max_usage: cli.ram_max_usage,
                sample_cache: cli.sample_cache,
                disk_stage_gb: cli.disk_stage,
                reports_per_epoch: cli.reports_per_epoch,
                record_log_dir: cli.record_log.clone(),
                save_dashboard: cli.save_dashboard,
                dashboard_theme: cli.dashboard_theme.clone(),
                no_profile_graph: cli.no_profile_graph,
                tier,
            };

            attempted_cells += 1;
            if let Err(e) = harness::run_combo(model_def, mode, &run_config) {
                eprintln!("  FAILED: {} / {}: {}", model_def.name, mode, e);
                failed_cells += 1;
            }
        }
    }

    if failed_cells > 0 {
        eprintln!(
            "\nddp-bench: {failed_cells} cell(s) failed (see FAILED above)"
        );
        std::process::exit(1);
    }
    if attempted_cells == 0 && !skipped.is_empty() {
        eprintln!(
            "\nddp-bench: nothing ran, every requested cell was skipped: {}",
            skipped.join("; "),
        );
        if gpu_count == 0 {
            eprintln!(
                "  no GPU is visible to this build. `fdl probe` shows what the box has \
                 and why a card may not be usable."
            );
        }
        std::process::exit(1);
    }

    Ok(())
}

