use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

use crate::autograd::Variable;
use crate::nn::{LoopStep, Module};
use crate::tensor::{Result, Tensor};

use super::FlowBuilder;
use super::node::*;

/// Read a module condition's answer for one check: true when its output is
/// positive.
///
/// The loop advances a single state tensor for the whole batch, so the
/// decision is batch-level and the condition must resolve to one number. A
/// per-sample condition output is rejected loudly rather than silently letting
/// row 0 decide the iteration count for every sample.
fn module_truth(halt: &Variable, iteration: usize) -> Result<bool> {
    let data = halt.data();
    if data.numel() != 1 {
        return Err(crate::tensor::TensorError::new(&format!(
            "loop condition at iteration {}: condition returned {} values (shape \
             {:?}) but the loop decides for the whole batch, reduce the condition to \
             a single scalar (e.g. mean over the batch)",
            iteration,
            data.numel(),
            halt.shape()
        )));
    }
    let value = data.item().map_err(|e| {
        crate::tensor::TensorError::new(&format!("loop condition at iteration {iteration}: {e}"))
    })?;
    Ok(value > 0.0)
}

/// A closure condition: one boolean for the whole batch, from the loop's
/// state and the pass it is asked about.
type CondFn = Rc<dyn Fn(&Variable, &LoopStep<'_>) -> Result<bool>>;

/// A mask condition: one entry per row of the state's dimension 0, read
/// on the device.
type MaskFn = Rc<dyn Fn(&Variable, &LoopStep<'_>) -> Result<Tensor>>;

/// What decides whether a conditional loop goes on.
#[derive(Clone)]
enum Cond {
    /// A closure returning a mask with one entry per row: each row
    /// decides for itself, and a row that is done keeps its state.
    Mask(MaskFn),
    /// A closure returning the boolean itself.
    Closure(CondFn),
    /// A module whose single output is true when positive. Its parameters
    /// are the loop's, so a learned condition trains.
    Module(Rc<dyn Module>),
}

impl Cond {
    fn check(
        &self,
        state: &Variable,
        refs: &HashMap<String, Variable>,
        latest: &HashMap<String, Variable>,
        index: usize,
    ) -> Result<bool> {
        match self {
            Cond::Mask(_) => unreachable!("a mask condition runs through run_masked"),
            Cond::Closure(f) => f(state, &LoopStep::for_cond(index, refs, latest)),
            Cond::Module(m) => {
                let out = match m.as_named_input() {
                    Some(named) if !refs.is_empty() => named.forward_named(state, refs)?,
                    _ => m.forward(state)?,
                };
                module_truth(&out, index)
            }
        }
    }
}

/// When a loop consults its condition, and which answer ends it.
#[derive(Clone, Copy)]
enum Check {
    /// `for_n`: no condition, the budget is the count.
    Never,
    /// `while`: before each pass, false ends the loop.
    Before,
    /// `do_while` (`ends_on: false`) and `until` (`ends_on: true`): after
    /// each pass.
    After { ends_on: bool },
}

/// A loop's iteration budget and the passes its last forward ran, shared
/// between the node's run function and the graph's accessors.
#[derive(Clone)]
pub(crate) struct LoopCtl {
    /// `for_n` runs exactly this many passes, a conditional loop at most.
    pub budget: Rc<Cell<usize>>,
    pub steps: Rc<Cell<usize>>,
    /// Passes each row ran in the last forward, for a mask condition.
    pub row_steps: Rc<RefCell<Option<RowSteps>>>,
}

/// Builder for loop constructs. Created by [`FlowBuilder::loop_body`].
///
/// One method finishes the loop and says when it ends:
///
/// | method | condition checked | a true condition |
/// |---|---|---|
/// | [`for_n`](LoopBuilder::for_n) | never | |
/// | [`while_cond`](LoopBuilder::while_cond) | before each pass | runs the next pass |
/// | [`do_while_cond`](LoopBuilder::do_while_cond) | after each pass | runs the next pass |
/// | [`until_cond`](LoopBuilder::until_cond) | after each pass | ends the loop |
///
/// The `_cond` methods take a closure returning a `bool`; the `_module`
/// ones take a [`Module`] whose single output is true when positive, for a
/// condition with parameters to train. Whatever the method, the number it
/// takes is an iteration budget that
/// [`crate::graph::Graph::set_loop_iterations`] can change later, and a
/// [`crate::nn::LoopBody`] can leave early with [`crate::nn::LoopStep::stop`].
///
/// Every decision is for the whole batch: a loop advances one state tensor
/// for all samples together. A condition read from a tensor costs one host
/// readback per check.
pub struct LoopBuilder {
    fb: FlowBuilder,
    body: Box<dyn Module>,
    compact: bool,
}

impl LoopBuilder {
    pub(super) fn new(fb: FlowBuilder, body: Box<dyn Module>) -> Self {
        LoopBuilder {
            fb,
            body,
            compact: false,
        }
    }

    /// Run each pass of a mask loop on the rows that are not done yet,
    /// instead of running every row and discarding the finished ones.
    ///
    /// ```ignore
    /// # flow
    /// .loop_body(refine)
    /// .compact()
    /// .until_mask(|x, _| x.data().max_dim(-1, false)?.gt_scalar(25.0), 20)
    /// ```
    ///
    /// The results are the same as without it. What changes is the work:
    /// a pass costs what its active rows cost, plus a gather and a scatter.
    /// That pays on a body heavy enough for rows to matter (tens of
    /// percent when a third of the rows finish early) and loses on a small
    /// one, where the two extra kernels outweigh the rows saved. Measure.
    ///
    /// The body and the mask closure see the active rows only:
    ///
    /// - the state they receive has one row per active row, and the mask
    ///   returns one entry per active row;
    /// - a tagged value wired in with `.using()` is narrowed to the same
    ///   rows when its first dimension is the batch;
    /// - a published value has one row per active row of its pass;
    /// - anything else per row, such as a tensor the closure captured, is
    ///   narrowed by hand with
    ///   [`LoopStep::active_rows`](crate::nn::LoopStep::active_rows);
    /// - a body that mixes rows (batch statistics) mixes the active ones.
    ///
    /// It applies to a mask condition only, and cannot be recorded in a
    /// captured CUDA graph, whose shapes are fixed: both are errors.
    pub fn compact(mut self) -> Self {
        self.compact = true;
        self
    }

    /// Fixed iteration count: repeat body N times.
    pub fn for_n(self, n: usize) -> FlowBuilder {
        self.finish(Check::Never, None, n, "loop requires at least 1 iteration")
    }

    /// Repeat while the condition is true, checked before each pass: the
    /// body may never run. At most `max_iter` passes.
    ///
    /// ```ignore
    /// # flow
    /// .loop_body(body)
    /// .while_cond(|x, it| Ok(x.max()?.item()? < it.tagged("limit")?.item()?), 20)
    /// .using(&["limit"])
    /// ```
    pub fn while_cond<F>(self, cond: F, max_iter: usize) -> FlowBuilder
    where
        F: Fn(&Variable, &LoopStep<'_>) -> Result<bool> + 'static,
    {
        self.conditional(Check::Before, Cond::Closure(Rc::new(cond)), max_iter)
    }

    /// Repeat while the condition is true, checked after each pass: the
    /// body runs at least once. At most `max_iter` passes.
    pub fn do_while_cond<F>(self, cond: F, max_iter: usize) -> FlowBuilder
    where
        F: Fn(&Variable, &LoopStep<'_>) -> Result<bool> + 'static,
    {
        let check = Check::After { ends_on: false };
        self.conditional(check, Cond::Closure(Rc::new(cond)), max_iter)
    }

    /// Repeat until the condition is true, checked after each pass: the
    /// body runs at least once. At most `max_iter` passes.
    pub fn until_cond<F>(self, cond: F, max_iter: usize) -> FlowBuilder
    where
        F: Fn(&Variable, &LoopStep<'_>) -> Result<bool> + 'static,
    {
        let check = Check::After { ends_on: true };
        self.conditional(check, Cond::Closure(Rc::new(cond)), max_iter)
    }

    /// [`while_cond`](LoopBuilder::while_cond) with a module as the
    /// condition: a positive output runs the next pass.
    pub fn while_module(self, cond: impl Module + 'static, max_iter: usize) -> FlowBuilder {
        self.conditional(Check::Before, Cond::Module(Rc::new(cond)), max_iter)
    }

    /// [`do_while_cond`](LoopBuilder::do_while_cond) with a module as the
    /// condition: a positive output runs the next pass.
    pub fn do_while_module(self, cond: impl Module + 'static, max_iter: usize) -> FlowBuilder {
        let check = Check::After { ends_on: false };
        self.conditional(check, Cond::Module(Rc::new(cond)), max_iter)
    }

    /// [`until_cond`](LoopBuilder::until_cond) with a module as the
    /// condition: a positive output ends the loop. This is where a halt
    /// module such as [`crate::graph::LearnedHalt`] goes.
    pub fn until_module(self, cond: impl Module + 'static, max_iter: usize) -> FlowBuilder {
        let check = Check::After { ends_on: true };
        self.conditional(check, Cond::Module(Rc::new(cond)), max_iter)
    }

    /// Repeat while each row's mask entry is true, checked before each
    /// pass, for at most `max_iter` passes. See
    /// [`until_mask`](LoopBuilder::until_mask) for how mask conditions work.
    pub fn while_mask<F>(self, cond: F, max_iter: usize) -> FlowBuilder
    where
        F: Fn(&Variable, &LoopStep<'_>) -> Result<Tensor> + 'static,
    {
        self.conditional(Check::Before, Cond::Mask(Rc::new(cond)), max_iter)
    }

    /// Repeat while each row's mask entry is true, checked after each
    /// pass: every row runs at least once. At most `max_iter` passes. See
    /// [`until_mask`](LoopBuilder::until_mask) for how mask conditions work.
    pub fn do_while_mask<F>(self, cond: F, max_iter: usize) -> FlowBuilder
    where
        F: Fn(&Variable, &LoopStep<'_>) -> Result<Tensor> + 'static,
    {
        let check = Check::After { ends_on: false };
        self.conditional(check, Cond::Mask(Rc::new(cond)), max_iter)
    }

    /// Repeat until each row's mask entry is true, checked after each
    /// pass: every row runs at least once. At most `max_iter` passes.
    ///
    /// A mask condition lets every sample of a batch stop on its own pass.
    /// The closure returns a tensor with one entry per row of the state's
    /// dimension 0 (non-zero is true), built with tensor comparisons and
    /// never read back to the host:
    ///
    /// ```ignore
    /// # flow
    /// .loop_body(refine)
    /// .until_mask(|x, _| x.data().max_dim(-1, false)?.gt_scalar(25.0), 20)
    /// ```
    ///
    /// - A row that is done stays done, and keeps the state it had: later
    ///   passes do not change it, and gradients reach it only through the
    ///   passes it ran.
    /// - The loop ends when every row is done, or at the budget.
    ///   [`Graph::loop_steps_per_sample`](crate::graph::Graph::loop_steps_per_sample)
    ///   reports the passes each row ran.
    /// - Finished rows still go through the body while others run: their
    ///   result is discarded, not their compute. A body that mixes rows
    ///   (batch statistics) sees them.
    /// - A value published per pass is published for every row on every
    ///   pass that ran.
    /// - It can be recorded in a captured CUDA graph, where a `bool`
    ///   condition cannot: the replay runs the full budget and gives the
    ///   same values, because finished rows are frozen.
    ///
    /// - It costs a few small kernels and one host read per pass (about
    ///   25 µs forward on a recent GPU), which is nothing against a body of
    ///   a millisecond and most of the time against one of ten
    ///   microseconds. What it buys is the passes it does not run.
    ///
    /// A learned per-row halt is a body that publishes its halting score
    /// and a mask that reads it: `|_, it| it.published("halt")...gt_scalar(0.0)`.
    /// The mask is a hard decision with no gradient: the halting head
    /// learns from a loss on the published score.
    pub fn until_mask<F>(self, cond: F, max_iter: usize) -> FlowBuilder
    where
        F: Fn(&Variable, &LoopStep<'_>) -> Result<Tensor> + 'static,
    {
        let check = Check::After { ends_on: true };
        self.conditional(check, Cond::Mask(Rc::new(cond)), max_iter)
    }

    fn conditional(self, check: Check, cond: Cond, max_iter: usize) -> FlowBuilder {
        self.finish(check, Some(cond), max_iter, "loop requires max_iter >= 1")
    }

    fn finish(self, check: Check, cond: Option<Cond>, budget: usize, too_few: &str) -> FlowBuilder {
        let mut fb = self.fb;
        if fb.err.is_some() {
            return fb;
        }
        if fb.current.len() != 1 {
            fb.fail("loop requires single stream");
            return fb;
        }
        if budget < 1 {
            fb.fail(too_few);
            return fb;
        }
        if self.compact && !matches!(cond, Some(Cond::Mask(_))) {
            fb.fail(
                "compact() applies to a mask condition (until_mask, while_mask, do_while_mask)",
            );
            return fb;
        }

        let body: Rc<dyn Module> = Rc::from(self.body);
        let parts = LoopParts {
            trace_buf: Rc::new(RefCell::new(Vec::new())),
            named_buf: Rc::new(RefCell::new(HashMap::new())),
            ports: Rc::new(RefCell::new(vec![DEFAULT_INPUT.into()])),
            ctl: LoopCtl {
                budget: Rc::new(Cell::new(budget)),
                steps: Rc::new(Cell::new(0)),
                row_steps: Rc::new(RefCell::new(None)),
            },
        };
        let cond_module = match &cond {
            Some(Cond::Module(m)) => Some(m.clone()),
            _ => None,
        };
        // A closure reads tags through `LoopStep::tagged`, a module through
        // `NamedInputModule`.
        let cond_takes_refs = match &cond {
            Some(Cond::Closure(_) | Cond::Mask(_)) => true,
            Some(Cond::Module(m)) => m.as_named_input().is_some(),
            None => false,
        };
        let run = make_loop_func(LoopRun {
            body: body.clone(),
            check,
            cond,
            compact: self.compact,
            parts: parts.clone(),
        });
        let composite: Rc<dyn Module> = Rc::new(LoopComposite {
            body,
            cond: cond_module,
        });
        wire_loop(fb, composite, run, parts, cond_takes_refs)
    }
}

/// Wire a loop node into the graph and return the updated FlowBuilder.
fn wire_loop(
    mut fb: FlowBuilder,
    composite: Rc<dyn Module>,
    run: NodeFn,
    parts: LoopParts,
    cond_takes_refs: bool,
) -> FlowBuilder {
    let cur = fb.current[0].clone();
    let id = fb.next_id("loop");

    // `.using()` can be chained after the loop when something in it reads
    // refs: a `LoopBody` through `step`, any other body through
    // `NamedInputModule`, or the condition. The loop's own run function is
    // what executes; this entry marks the node as accepting refs.
    let body = composite.sub_modules().into_iter().next();
    let body_takes_refs = body
        .as_ref()
        .is_some_and(|b| b.as_loop_body().is_some() || b.as_named_input().is_some());
    let ref_forward = match body {
        Some(body) if body_takes_refs || cond_takes_refs => {
            let rf: RefForwardFn = Rc::new(move |input, refs| {
                if let Some(lb) = body.as_loop_body() {
                    return lb.step(input, refs, &mut LoopStep::discard());
                }
                match body.as_named_input() {
                    Some(named) => named.forward_named(input, refs),
                    None => body.forward(input),
                }
            });
            Some(rf)
        }
        _ => None,
    };

    fb.nodes.insert(
        id.clone(),
        Node {
            id: id.clone(),
            input_ports: vec![DEFAULT_INPUT.into()],
            output_ports: vec![DEFAULT_OUTPUT.into()],
            run,
            module: Some(composite),
            ref_forward,
            trace_buf: Some(parts.trace_buf),
            named_trace_buf: Some(parts.named_buf),
            loop_ports: Some(parts.ports),
            loop_ctl: Some(parts.ctl),
        },
    );

    fb.edges.push(Edge {
        from_node: cur.node_id,
        from_port: cur.port,
        to_node: id.clone(),
        to_port: DEFAULT_INPUT.into(),
    });

    let node_ref = NodeRef {
        node_id: id,
        port: DEFAULT_OUTPUT.into(),
    };
    fb.current = vec![node_ref.clone()];
    fb.on_target = Some(node_ref);
    fb
}

/// Execute body step: use forward_named if refs are available, plain forward otherwise.
fn body_step(
    body: &Rc<dyn Module>,
    state: &Variable,
    refs: &HashMap<String, Variable>,
) -> Result<Variable> {
    if !refs.is_empty()
        && let Some(named) = body.as_named_input()
    {
        return named.forward_named(state, refs);
    }
    body.forward(state)
}

/// Run one iteration through either the LoopBody publisher path (if the body
/// implements [`crate::nn::LoopBody`]) or the legacy `forward + trace()` path.
/// Drains per-step named emits into the shared store and pushes the legacy
/// trace if present. The flag says whether the body asked to stop.
fn dispatch_iteration(
    run: &LoopRun,
    state: &Variable,
    refs: &HashMap<String, Variable>,
    latest: &mut HashMap<String, Variable>,
    index: usize,
    rows: Option<&Tensor>,
) -> Result<(Variable, bool)> {
    if let Some(lb) = run.body.as_loop_body() {
        let mut step_named: HashMap<String, Variable> = HashMap::new();
        let mut it = LoopStep::for_body(index, refs, latest, &mut step_named).on_rows(rows);
        let next = lb.step(state, refs, &mut it)?;
        let stopped = it.stopped();
        // Drain per-step emits into the shared loop-level store
        if !step_named.is_empty() {
            let mut store = run.parts.named_buf.borrow_mut();
            for (k, v) in step_named {
                latest.insert(k.clone(), v.clone());
                store.entry(k).or_default().push(v);
            }
        }
        Ok((next, stopped))
    } else {
        let next = if refs.is_empty() {
            run.body.forward(state)?
        } else {
            body_step(&run.body, state, refs)?
        };
        if let Some(t) = run.body.trace() {
            run.parts.trace_buf.borrow_mut().push(t);
        }
        Ok((next, false))
    }
}

/// Everything one loop node's run function owns.
struct LoopRun {
    body: Rc<dyn Module>,
    check: Check,
    cond: Option<Cond>,
    /// A mask loop that runs its body on the active rows only.
    compact: bool,
    parts: LoopParts,
}

/// The cells a loop node shares between its run function, the builder
/// (`.using()` rewrites the ports) and the graph's accessors.
#[derive(Clone)]
struct LoopParts {
    trace_buf: Rc<RefCell<Vec<Variable>>>,
    named_buf: NamedTraceStore,
    ports: Rc<RefCell<Vec<String>>>,
    ctl: LoopCtl,
}

/// The one loop every builder method produces: up to `budget` passes, a
/// condition consulted before or after each, and a body that may stop.
fn make_loop_func(run: LoopRun) -> NodeFn {
    // Ports are mutated after build (by .using()), so ref detection must
    // happen at call time, not build time. The budget is read per call too:
    // `Graph::set_loop_iterations` changes it between forwards.
    Box::new(move |inputs: &[Variable]| {
        // A replayed CUDA graph runs the recorded kernels and no host code.
        // A condition is host code deciding each pass, so it cannot be
        // recorded; a fixed count can, and the capture notes it so a
        // replay is refused once the budget differs.
        use crate::nn::cuda_graph::{CapturePhase, capture_phase, note_host_value};
        if capture_phase() != CapturePhase::Outside {
            if run.compact {
                return Err(crate::tensor::TensorError::new(
                    "a compacting mask loop cannot be captured in a CUDA graph: the rows it \
                     runs change from pass to pass, and a captured graph has fixed shapes. \
                     Drop .compact() inside the capture",
                ));
            }
            if matches!(run.cond, Some(Cond::Closure(_) | Cond::Module(_))) {
                return Err(crate::tensor::TensorError::new(
                    "a conditional loop cannot be captured in a CUDA graph: its condition is \
                     read on the host at every pass, and a replay runs no host code. Use \
                     for_n inside the capture, or a mask condition (until_mask), which \
                     decides on the device",
                ));
            }
            note_host_value("a loop's iteration budget", &run.parts.ctl.budget);
        }
        if let Some(Cond::Mask(mask)) = &run.cond {
            return if run.compact {
                run_compact(&run, mask, inputs)
            } else {
                run_masked(&run, mask, inputs)
            };
        }
        let mut state = inputs[0].clone();
        let refs = extract_refs(&run.parts.ports.borrow(), inputs);
        run.parts.trace_buf.borrow_mut().clear();
        run.parts.named_buf.borrow_mut().clear();
        run.body.reset();
        // The latest value published under each name, for conditions and
        // for `LoopStep::published`.
        let mut latest: HashMap<String, Variable> = HashMap::new();
        let budget = run.parts.ctl.budget.get();
        let mut ran = 0;
        for i in 0..budget {
            if let (Check::Before, Some(cond)) = (run.check, &run.cond)
                && !cond.check(&state, &refs, &latest, i)?
            {
                break;
            }
            let (next, stopped) = dispatch_iteration(&run, &state, &refs, &mut latest, i, None)
                .map_err(|e| {
                    crate::tensor::TensorError::new(&format!("loop iteration {}: {}", i, e))
                })?;
            state = next;
            ran += 1;
            if stopped {
                break;
            }
            // The check after the last pass could not change anything.
            if let (Check::After { ends_on }, Some(cond)) = (run.check, &run.cond)
                && i + 1 < budget
                && cond.check(&state, &refs, &latest, i)? == ends_on
            {
                break;
            }
        }
        run.parts.ctl.steps.set(ran);
        Ok(vec![state])
    })
}

/// A loop whose condition is a per-row mask. Each row is done on its own
/// pass and keeps its state from then on, so running further passes
/// changes nothing for it: the loop may stop as soon as every row is done,
/// and gives the same values when it cannot (a captured CUDA graph runs the
/// full budget).
fn run_masked(run: &LoopRun, mask: &MaskFn, inputs: &[Variable]) -> Result<Vec<Variable>> {
    use crate::nn::cuda_graph::{CapturePhase, capture_phase};
    let mut state = inputs[0].clone();
    let refs = extract_refs(&run.parts.ports.borrow(), inputs);
    run.parts.trace_buf.borrow_mut().clear();
    run.parts.named_buf.borrow_mut().clear();
    run.body.reset();
    let mut latest: HashMap<String, Variable> = HashMap::new();
    let budget = run.parts.ctl.budget.get();
    let shape = state.shape();
    let Some(&rows) = shape.first() else {
        return Err(crate::tensor::TensorError::new(
            "a mask condition needs a state with a batch dimension: one mask entry per row \
             of dimension 0",
        ));
    };
    // Reading "all rows done" back is the one host decision, and a capture
    // forbids it: there the loop runs its budget.
    let may_exit = capture_phase() != CapturePhase::Capturing;
    let before = matches!(run.check, Check::Before);
    let ends_on = matches!(run.check, Check::After { ends_on: true });

    // Rows that are done, and the mask each pass ran under: a row's pass
    // count is read from those on demand, at no cost per pass.
    let mut done: Option<Tensor> = None;
    let mut applied: Vec<Tensor> = Vec::new();
    let mut ran = 0;
    let mut broadcast = vec![1i64; shape.len()];
    broadcast[0] = rows;
    let decide = |state: &Variable,
                  latest: &HashMap<String, Variable>,
                  done: &mut Option<Tensor>,
                  i: usize|
     -> Result<bool> {
        let m = mask(state, &LoopStep::for_cond(i, &refs, latest))?;
        if m.numel() != rows {
            return Err(crate::tensor::TensorError::new(&format!(
                "loop mask condition at iteration {}: returned shape {:?}, expected one \
                 entry per row of the state's dimension 0 ({} rows, state shape {:?})",
                i,
                m.shape(),
                rows,
                state.shape()
            )));
        }
        let (d, all) = Tensor::loop_rows_done(&m, done.as_ref(), rows, ends_on, may_exit)?;
        *done = Some(d);
        Ok(all)
    };

    for i in 0..budget {
        if before && decide(&state, &latest, &mut done, i)? {
            break;
        }
        let (next, stopped) = dispatch_iteration(run, &state, &refs, &mut latest, i, None)
            .map_err(|e| {
                crate::tensor::TensorError::new(&format!("loop iteration {}: {}", i, e))
            })?;
        state = match &done {
            Some(d) => {
                applied.push(d.clone());
                Variable::where_cond(&d.reshape(&broadcast)?, &state, &next)?
            }
            None => next,
        };
        ran += 1;
        if stopped {
            break;
        }
        // The check after the last pass could not change anything.
        if !before && i + 1 < budget && decide(&state, &latest, &mut done, i)? {
            break;
        }
    }
    run.parts.ctl.steps.set(ran);
    *run.parts.ctl.row_steps.borrow_mut() = Some(RowSteps {
        ran,
        rows,
        device: state.device(),
        passes: RowPasses::Frozen(applied),
    });
    Ok(vec![state])
}

/// A mask loop that runs its body on the rows not done yet. Same results
/// as [`run_masked`]; a pass costs what its active rows cost, plus a gather
/// and a scatter.
fn run_compact(run: &LoopRun, mask: &MaskFn, inputs: &[Variable]) -> Result<Vec<Variable>> {
    let mut state = inputs[0].clone();
    let refs = extract_refs(&run.parts.ports.borrow(), inputs);
    run.parts.trace_buf.borrow_mut().clear();
    run.parts.named_buf.borrow_mut().clear();
    run.body.reset();
    let mut latest: HashMap<String, Variable> = HashMap::new();
    let budget = run.parts.ctl.budget.get();
    let Some(&rows) = state.shape().first() else {
        return Err(crate::tensor::TensorError::new(
            "a mask condition needs a state with a batch dimension: one mask entry per row \
             of dimension 0",
        ));
    };
    let before = matches!(run.check, Check::Before);
    // The mask value that keeps a row going: true for while and do_while,
    // false for until.
    let keep_on = !matches!(run.check, Check::After { ends_on: true });

    // The batch rows still running (`None`: all of them), and the rows
    // each pass ran on, from which a row's pass count is read on demand.
    let mut idx: Option<Tensor> = None;
    let mut passes: Vec<Option<Tensor>> = Vec::new();
    let mut ran = 0;
    // The state and the batch-first tagged values, narrowed to `idx`.
    let narrow = |v: &Variable, idx: &Option<Tensor>| -> Result<Variable> {
        match idx {
            Some(ix) => v.index_select(0, ix),
            None => Ok(v.clone()),
        }
    };
    let narrow_refs = |idx: &Option<Tensor>| -> Result<HashMap<String, Variable>> {
        if idx.is_none() {
            return Ok(refs.clone());
        }
        refs.iter()
            .map(|(name, v)| {
                let batch_first = v.shape().first() == Some(&rows);
                let v = if batch_first {
                    narrow(v, idx)?
                } else {
                    v.clone()
                };
                Ok((name.clone(), v))
            })
            .collect()
    };
    // Ask the mask about `sub`, the active rows' state, and drop the rows
    // that are done. False once no row is left.
    let decide = |sub: &Variable,
                  sub_refs: &HashMap<String, Variable>,
                  latest: &HashMap<String, Variable>,
                  idx: &mut Option<Tensor>,
                  i: usize|
     -> Result<bool> {
        let active = idx.as_ref().map_or(rows, |ix| ix.numel());
        let m = mask(
            sub,
            &LoopStep::for_cond(i, sub_refs, latest).on_rows(idx.as_ref()),
        )?;
        if m.numel() != active {
            return Err(crate::tensor::TensorError::new(&format!(
                "loop mask condition at iteration {}: returned shape {:?}, expected one \
                 entry per active row ({} of {} rows, state shape {:?}). In a compact loop \
                 the mask sees the active rows only: narrow a per-row tensor of your own \
                 with it.active_rows()",
                i,
                m.shape(),
                active,
                rows,
                sub.shape()
            )));
        }
        let (next, count) = Tensor::loop_active_rows(&m, idx.as_ref(), active, keep_on)?;
        if next.is_some() {
            *idx = next;
        }
        Ok(count > 0)
    };

    for i in 0..budget {
        if before {
            let sub = narrow(&state, &idx)?;
            if !decide(&sub, &narrow_refs(&idx)?, &latest, &mut idx, i)? {
                break;
            }
        }
        let sub = narrow(&state, &idx)?;
        let sub_refs = narrow_refs(&idx)?;
        let (next, stopped) =
            dispatch_iteration(run, &sub, &sub_refs, &mut latest, i, idx.as_ref()).map_err(
                |e| crate::tensor::TensorError::new(&format!("loop iteration {}: {}", i, e)),
            )?;
        state = match &idx {
            Some(ix) => state.index_copy(0, ix, &next)?,
            None => next.clone(),
        };
        passes.push(idx.clone());
        ran += 1;
        if stopped {
            break;
        }
        // The check after the last pass could not change anything.
        if !before && i + 1 < budget && !decide(&next, &sub_refs, &latest, &mut idx, i)? {
            break;
        }
    }
    run.parts.ctl.steps.set(ran);
    *run.parts.ctl.row_steps.borrow_mut() = Some(RowSteps {
        ran,
        rows,
        device: state.device(),
        passes: RowPasses::Compact(passes),
    });
    Ok(vec![state])
}

/// What a masked loop's last forward left behind to count each row's
/// passes from: the passes run, and the done mask each one ran under.
pub(crate) struct RowSteps {
    ran: usize,
    rows: i64,
    device: crate::tensor::Device,
    passes: RowPasses,
}

/// What each pass of a masked loop ran on.
enum RowPasses {
    /// Every row, under this done mask (no entry before the first mask).
    Frozen(Vec<Tensor>),
    /// These batch rows only (`None`: every row).
    Compact(Vec<Option<Tensor>>),
}

impl RowSteps {
    /// Passes each row ran.
    pub(crate) fn per_row(&self) -> Result<Tensor> {
        let opts = crate::tensor::TensorOptions {
            dtype: crate::tensor::DType::Float32,
            device: self.device,
        };
        match &self.passes {
            // The passes run, less those the row sat out.
            RowPasses::Frozen(applied) => {
                let total = Tensor::full(&[self.rows], self.ran as f64, opts)?;
                if applied.is_empty() {
                    return Ok(total);
                }
                total.sub(&Tensor::loop_rows_idle(applied)?)
            }
            // One for each pass the row was among the active ones.
            RowPasses::Compact(passes) => {
                let whole = passes.iter().filter(|p| p.is_none()).count();
                let mut count = Tensor::full(&[self.rows], whole as f64, opts)?;
                for ix in passes.iter().flatten() {
                    let ones = Tensor::full(&[ix.numel()], 1.0, opts)?;
                    count = count.index_add(0, ix, &ones)?;
                }
                Ok(count)
            }
        }
    }
}

/// A loop body made of a closure and the modules it uses, built by
/// [`FlowBuilder::loop_with`].
pub(super) struct LoopFn<S, F> {
    shared: S,
    modules: Vec<Rc<dyn Module>>,
    step: F,
    guard: Cell<Guard>,
}

/// Where the check for a module the closure did not declare stands. It
/// covers every pass of the first forward that tracks gradients: a closure
/// may reach a different module on each pass.
#[derive(Clone, Copy, PartialEq)]
enum Guard {
    Pending,
    Checking,
    Done,
}

impl<S, F> LoopFn<S, F>
where
    F: Fn(&S, &Variable, &mut LoopStep<'_>) -> Result<Variable>,
{
    pub(super) fn new<M: crate::nn::ModuleSet<Shared = S>>(modules: M, step: F) -> Self {
        let shared = modules.into_shared();
        let mut list = Vec::new();
        M::collect_modules(&shared, &mut list);
        LoopFn {
            shared,
            modules: list,
            step,
            guard: Cell::new(Guard::Pending),
        }
    }

    /// Refuse a trainable tensor this pass used that no module of the set
    /// owns: the graph would run it and never train it.
    fn check_declared(&self, input: &Variable, out: &Variable, it: &LoopStep<'_>) -> Result<()> {
        let mut roots = vec![out.data()];
        roots.extend(it.published_now().iter().map(|v| v.data()));
        if !roots.iter().any(|t| t.requires_grad()) {
            // No autograd graph (eval, no_grad): nothing to read, and
            // nothing trains either. The check waits for a tracked forward.
            return Ok(());
        }
        self.guard.set(Guard::Checking);
        let mut stops = vec![input.data()];
        stops.extend(it.all_tagged().iter().map(|v| v.data()));
        let known: Vec<_> = Module::parameters(self)
            .iter()
            .map(|p| p.variable.data())
            .collect();
        let (roots, stops, known): (Vec<_>, Vec<_>, Vec<_>) = (
            roots.iter().collect(),
            stops.iter().collect(),
            known.iter().collect(),
        );
        let (count, shape) =
            crate::tensor::Tensor::unknown_trainable_leaves(&roots, &stops, &known)?;
        if count == 0 {
            return Ok(());
        }
        Err(crate::tensor::TensorError::new(&format!(
            "loop_with: on pass {} the closure used {} trainable tensor(s) that no module of \
             its set owns (the first has shape {:?}). A module the closure only captures runs \
             but is unknown to the graph, so it never trains: pass it in loop_with's first \
             argument and use it from the closure's first parameter. A tensor trained outside \
             the graph on purpose is wired in with .tag() and .using()",
            it.index(),
            count,
            shape
        )))
    }
}

impl<S, F> crate::nn::LoopBody for LoopFn<S, F>
where
    F: Fn(&S, &Variable, &mut LoopStep<'_>) -> Result<Variable>,
{
    fn step(
        &self,
        input: &Variable,
        _refs: &HashMap<String, Variable>,
        it: &mut LoopStep<'_>,
    ) -> Result<Variable> {
        let out = (self.step)(&self.shared, input, it)?;
        if self.guard.get() != Guard::Done {
            self.check_declared(input, &out, it)?;
        }
        Ok(out)
    }
}

// Parameters, buffers and device moves come from the trait defaults, which
// walk `sub_modules`.
impl<S, F> Module for LoopFn<S, F>
where
    F: Fn(&S, &Variable, &mut LoopStep<'_>) -> Result<Variable>,
{
    fn forward(&self, input: &Variable) -> Result<Variable> {
        crate::nn::forward_via_step(self, input)
    }

    fn name(&self) -> &str {
        "loop_fn"
    }

    fn as_loop_body(&self) -> Option<&dyn crate::nn::LoopBody> {
        Some(self)
    }

    fn sub_modules(&self) -> Vec<Rc<dyn Module>> {
        self.modules.clone()
    }

    fn set_training(&self, training: bool) {
        for m in &self.modules {
            m.set_training(training);
        }
    }

    // The loop calls this before its first pass, which is what ends the
    // check after one tracked forward.
    fn reset(&self) {
        if self.guard.get() == Guard::Checking {
            self.guard.set(Guard::Done);
        }
        for m in &self.modules {
            m.reset();
        }
    }

    fn detach_state(&self) {
        for m in &self.modules {
            m.detach_state();
        }
    }
}

/// Bundles body + optional condition for parameter collection.
struct LoopComposite {
    body: Rc<dyn Module>,
    cond: Option<Rc<dyn Module>>,
}

impl Module for LoopComposite {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        self.body.forward(input)
    }

    fn sub_modules(&self) -> Vec<Rc<dyn Module>> {
        let mut subs = vec![self.body.clone()];
        if let Some(ref cond) = self.cond {
            subs.push(cond.clone());
        }
        subs
    }

    fn move_to_device(&self, device: crate::tensor::Device) {
        self.body.move_to_device(device);
        if let Some(ref cond) = self.cond {
            cond.move_to_device(device);
        }
    }

    fn set_training(&self, training: bool) {
        self.body.set_training(training);
        if let Some(ref cond) = self.cond {
            cond.set_training(training);
        }
    }

    fn reset(&self) {
        self.body.reset();
    }

    fn detach_state(&self) {
        self.body.detach_state();
    }
}
