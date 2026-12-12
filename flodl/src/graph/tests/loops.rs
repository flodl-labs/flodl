//! Loop tests: `loop_for` / `loop_while` / `loop_until` / `loop_in_chain` /
//! `loop_using_backward`, plus loop trace + loop-body emit tests.

use super::*;

#[test]
fn test_loop_for() {
    // Doubler × 3 iterations: [1, 2] → [8, 16]
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Doubler)
        .for_n(3)
        .build()
        .unwrap();

    // Set linear to identity
    let params = graph.parameters();
    params[0]
        .variable
        .set_data(from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]));
    params[1].variable.set_data(from_f32(&[0.0, 0.0], &[2]));

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();

    assert!((data[0] - 8.0).abs() < 1e-5, "1*2^3=8, got {}", data[0]);
    assert!((data[1] - 16.0).abs() < 1e-5, "2*2^3=16, got {}", data[1]);
}

#[test]
fn test_loop_for_backward() {
    // Loop with a learnable bias — gradient should accumulate across iterations
    let bias_step = BiasStep::new(2).unwrap();
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(bias_step)
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), true);
    let y = graph.forward(&x).unwrap();
    let loss = y.sum().unwrap();
    loss.backward().unwrap();

    // All parameters should have gradients
    for p in graph.parameters() {
        assert!(
            p.variable.grad().is_some(),
            "{} should have gradient",
            p.name
        );
    }

    // The bias gradient should be 3 (accumulated from 3 iterations)
    // dL/db = 1 per iteration, 3 iterations → grad = [3, 3]
    // (because sum reduces to scalar, dL/d_each_element = 1, and bias contributes at each step)
    let all_params = graph.parameters();
    // Find the loop_bias parameter (from BiasStep, not Linear's "bias")
    let bias_param = all_params.iter().find(|p| p.name == "loop_bias").unwrap();
    let grad = bias_param.variable.grad().unwrap().to_f32_vec().unwrap();
    assert!(
        (grad[0] - 3.0).abs() < 1e-5,
        "bias grad should be 3, got {}",
        grad[0]
    );
}

#[test]
fn test_loop_while() {
    // While max < 10: double. Input [1, 2] → double until max >= 10
    // Iter 0: check [1,2] max=2 < 10 → double → [2,4]
    // Iter 1: check [2,4] max=4 < 10 → double → [4,8]
    // Iter 2: check [4,8] max=8 < 10 → double → [8,16]
    // Iter 3: check [8,16] max=16 >= 10 → halt
    // Result: [8, 16]
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Doubler)
        .while_cond(|x, _| Ok(x.max()?.item()? <= 10.0), 20)
        .build()
        .unwrap();

    let params = graph.parameters();
    params[0]
        .variable
        .set_data(from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]));
    params[1].variable.set_data(from_f32(&[0.0, 0.0], &[2]));

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();

    assert!((data[0] - 8.0).abs() < 1e-5, "got {}", data[0]);
    assert!((data[1] - 16.0).abs() < 1e-5, "got {}", data[1]);
}

#[test]
fn test_loop_while_immediate_halt() {
    // Threshold 0.5 — input [1, 2] max=2 > 0.5, halt immediately
    // While checks before body, so body never runs
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Doubler)
        .while_cond(|x, _| Ok(x.max()?.item()? <= 0.5), 20)
        .build()
        .unwrap();

    let params = graph.parameters();
    params[0]
        .variable
        .set_data(from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]));
    params[1].variable.set_data(from_f32(&[0.0, 0.0], &[2]));

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();

    // Body never ran — output = input
    assert!((data[0] - 1.0).abs() < 1e-5);
    assert!((data[1] - 2.0).abs() < 1e-5);
}

#[test]
fn test_loop_until() {
    // Until max > 10: double. Body runs at least once.
    // Input [1, 2]
    // Iter 0: double → [2, 4], check max=4 <= 10 → continue
    // Iter 1: double → [4, 8], check max=8 <= 10 → continue
    // Iter 2: double → [8, 16], check max=16 > 10 → halt
    // Result: [8, 16]
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Doubler)
        .until_module(ThresholdHalt::new(10.0), 20)
        .build()
        .unwrap();

    let params = graph.parameters();
    params[0]
        .variable
        .set_data(from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]));
    params[1].variable.set_data(from_f32(&[0.0, 0.0], &[2]));

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();

    assert!((data[0] - 8.0).abs() < 1e-5, "got {}", data[0]);
    assert!((data[1] - 16.0).abs() < 1e-5, "got {}", data[1]);
}

#[test]
fn test_loop_until_at_least_once() {
    // Until with threshold 0.5 — input [1, 2] would halt immediately in While,
    // but Until always runs body at least once
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Doubler)
        .until_module(ThresholdHalt::new(0.5), 20)
        .build()
        .unwrap();

    let params = graph.parameters();
    params[0]
        .variable
        .set_data(from_f32(&[1.0, 0.0, 0.0, 1.0], &[2, 2]));
    params[1].variable.set_data(from_f32(&[0.0, 0.0], &[2]));

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();

    // Body ran once: [2, 4]
    assert!((data[0] - 2.0).abs() < 1e-5, "got {}", data[0]);
    assert!((data[1] - 4.0).abs() < 1e-5, "got {}", data[1]);
}

#[test]
fn test_loop_parameters() {
    // Loop with learnable body — parameters should include body params
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .for_n(3)
        .build()
        .unwrap();

    let params = graph.parameters();
    // From module: weight + bias = 2, loop body Linear: weight + bias = 2
    assert_eq!(params.len(), 4);
}

#[test]
fn test_loop_while_parameters() {
    // While loop with body + condition — both contribute parameters
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .loop_body(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .while_module(
            Linear::on_device(2, 1, crate::tensor::test_device()).unwrap(),
            10,
        )
        .build()
        .unwrap();

    let params = graph.parameters();
    // From module: 2, loop body: 2, condition: 2 = 6
    assert_eq!(params.len(), 6);
}

#[test]
fn test_loop_in_chain() {
    // Linear → Loop(ReLU) × 3 → Linear
    let graph = FlowBuilder::from(Linear::on_device(3, 4, crate::tensor::test_device()).unwrap())
        .loop_body(ReLU::new())
        .for_n(3)
        .through(Linear::on_device(4, 2, crate::tensor::test_device()).unwrap())
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0, 3.0], &[1, 3]), false);
    let y = graph.forward(&x).unwrap();
    assert_eq!(y.shape(), vec![1, 2]);
}

#[test]
fn test_loop_using_backward_ref() {
    // Tag a tensor, then use it inside a loop body via .using()
    // Graph: identity → tag("ctx") → loop_body(AddRefModule).for_n(3).using("ctx")
    // Each iteration: state = state + ctx
    // So after 3 iterations: state = x + 3*x = 4*x
    let graph = FlowBuilder::from(Identity)
        .tag("ctx")
        .loop_body(AddRefModule)
        .for_n(3)
        .using(&["ctx"])
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[2.0, 3.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();

    // x = [2, 3], after 3 iterations of (state + ctx): [8, 12]
    assert!((data[0] - 8.0).abs() < 1e-5, "got {}", data[0]);
    assert!((data[1] - 12.0).abs() < 1e-5, "got {}", data[1]);
}

#[test]
fn test_loop_using_backward_gradients() {
    // Ensure gradients flow through loop+using
    let graph = FlowBuilder::from(Linear::on_device(2, 2, crate::tensor::test_device()).unwrap())
        .tag("ctx")
        .loop_body(AddRefModule)
        .for_n(2)
        .using(&["ctx"])
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), true);
    let y = graph.forward(&x).unwrap();
    let loss = y.sum().unwrap();
    loss.backward().unwrap();

    assert!(x.grad().is_some(), "input should have gradient");
    for p in graph.parameters() {
        assert!(
            p.variable.grad().is_some(),
            "{} should have gradient",
            p.name
        );
    }
}

// --- Forward reference tests ---

/// Nil-safe add: skips nil inputs, adds rest. For forward ref state accumulation.

#[test]
fn test_loop_traces() {
    // Loop(TracingDoubler) × 3: [1,2] → [2,4] → [4,8] → [8,16]
    // traces should capture [2,4], [4,8], [8,16]
    let graph = FlowBuilder::from(Identity)
        .loop_body(TracingDoubler::new())
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();
    assert!((data[0] - 8.0).abs() < 1e-5);

    // Get traces — should find them on the loop node
    let traces = graph.traces("any").unwrap();
    assert_eq!(traces.len(), 3, "3 iterations = 3 traces");

    let t0 = traces[0].data().to_f32_vec().unwrap();
    assert!((t0[0] - 2.0).abs() < 1e-5, "iter0: [2,4], got {}", t0[0]);

    let t1 = traces[1].data().to_f32_vec().unwrap();
    assert!((t1[0] - 4.0).abs() < 1e-5, "iter1: [4,8], got {}", t1[0]);

    let t2 = traces[2].data().to_f32_vec().unwrap();
    assert!((t2[0] - 8.0).abs() < 1e-5, "iter2: [8,16], got {}", t2[0]);
}

#[test]
fn test_loop_traces_cleared_each_forward() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(TracingDoubler::new())
        .for_n(2)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0], &[1, 1]), false);
    graph.forward(&x).unwrap();
    let traces1 = graph.traces("any").unwrap();
    assert_eq!(traces1.len(), 2);

    // Second forward should clear and re-populate
    graph.forward(&x).unwrap();
    let traces2 = graph.traces("any").unwrap();
    assert_eq!(traces2.len(), 2);
}

#[test]
fn test_loop_no_traces_without_trace_impl() {
    // Doubler doesn't implement trace() (returns None by default)
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0], &[1, 1]), false);
    graph.forward(&x).unwrap();

    // No traces since Doubler's trace() returns None
    assert!(graph.traces("any").is_none());
}

// --- LoopBody / LoopStep tests ---

/// LoopBody that publishes two named per-iteration traces.
/// Returns 2*x as the next state, emits "double" = 2*x and "quad" = 4*x.
struct EmittingDoubler;
impl Module for EmittingDoubler {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        forward_via_step(self, input)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        Some(self)
    }
}
impl LoopBody for EmittingDoubler {
    fn step(
        &self,
        input: &Variable,
        _refs: &HashMap<String, Variable>,
        it: &mut LoopStep<'_>,
    ) -> Result<Variable> {
        let two_x = input.add(input)?;
        let four_x = two_x.add(&two_x)?;
        it.publish("double", two_x.clone());
        it.publish("quad", four_x);
        Ok(two_x)
    }
}

/// LoopBody that emits "always" each iter and "odd_only" on iters 0, 2.
/// Used to verify sparse emits — vec length matches publish count, not n_iter.
struct SparseEmitter {
    step_count: RefCell<usize>,
}
impl SparseEmitter {
    fn new() -> Self {
        SparseEmitter {
            step_count: RefCell::new(0),
        }
    }
}
impl Module for SparseEmitter {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        forward_via_step(self, input)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        Some(self)
    }
    fn reset(&self) {
        *self.step_count.borrow_mut() = 0;
    }
}
impl LoopBody for SparseEmitter {
    fn step(
        &self,
        input: &Variable,
        _refs: &HashMap<String, Variable>,
        it: &mut LoopStep<'_>,
    ) -> Result<Variable> {
        let i = *self.step_count.borrow();
        *self.step_count.borrow_mut() += 1;
        let out = input.add(input)?;
        it.publish("always", out.clone());
        if i.is_multiple_of(2) {
            it.publish("even_only", out.clone());
        }
        Ok(out)
    }
}

/// LoopBody that publishes the same name twice per step — must panic.
struct DupEmitter;
impl Module for DupEmitter {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        forward_via_step(self, input)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        Some(self)
    }
}
impl LoopBody for DupEmitter {
    fn step(
        &self,
        input: &Variable,
        _refs: &HashMap<String, Variable>,
        it: &mut LoopStep<'_>,
    ) -> Result<Variable> {
        let two_x = input.add(input)?;
        it.publish("dup", two_x.clone());
        it.publish("dup", two_x.clone());
        Ok(two_x)
    }
}

/// LoopBody that adds the "ctx" ref to its state, and nothing else: no
/// `NamedInputModule`.
struct AddCtxStep;
impl Module for AddCtxStep {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        forward_via_step(self, input)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        Some(self)
    }
}
impl LoopBody for AddCtxStep {
    fn step(
        &self,
        input: &Variable,
        refs: &HashMap<String, Variable>,
        _it: &mut LoopStep<'_>,
    ) -> Result<Variable> {
        match refs.get("ctx") {
            Some(ctx) => input.add(ctx),
            None => Ok(input.clone()),
        }
    }
}

#[test]
fn a_loop_body_takes_using_refs_through_step_alone() {
    // state = state + ctx, three times: x + 3x.
    let graph = FlowBuilder::from(Identity)
        .tag("ctx")
        .loop_body(AddCtxStep)
        .for_n(3)
        .using(&["ctx"])
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[2.0, 3.0], &[1, 2]), false);
    let data = graph.forward(&x).unwrap().data().to_f32_vec().unwrap();
    assert_eq!(data, vec![8.0, 12.0]);
}

#[test]
fn using_after_a_loop_names_both_ways_to_take_refs() {
    let err = match FlowBuilder::from(Identity)
        .tag("ctx")
        .loop_body(Doubler)
        .for_n(2)
        .using(&["ctx"])
        .build()
    {
        Ok(_) => panic!("a body that takes no refs must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(
        err.contains("LoopBody") && err.contains("NamedInputModule"),
        "{err}"
    );
}

#[test]
fn test_loop_body_emits_two_named_traces() {
    // Loop(EmittingDoubler) × 3: x=[1,2] → 2x=[2,4] → 4x=[4,8] → 8x=[8,16]
    // Each iter emits "double" = 2*current and "quad" = 4*current.
    let graph = FlowBuilder::from(Identity)
        .loop_body(EmittingDoubler)
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    let data = y.data().to_f32_vec().unwrap();
    assert!(
        (data[0] - 8.0).abs() < 1e-5,
        "final 8x = [8,16], got {}",
        data[0]
    );

    let doubles = graph.traces("double").expect("double stream");
    assert_eq!(doubles.len(), 3, "3 iterations = 3 emits of 'double'");

    let quads = graph.traces("quad").expect("quad stream");
    assert_eq!(quads.len(), 3, "3 iterations = 3 emits of 'quad'");

    // double[i] = 2 * input_i, where input_0 = [1,2], input_1 = [2,4], input_2 = [4,8]
    let d0 = doubles[0].data().to_f32_vec().unwrap();
    assert!((d0[0] - 2.0).abs() < 1e-5);
    let q0 = quads[0].data().to_f32_vec().unwrap();
    assert!((q0[0] - 4.0).abs() < 1e-5);

    let d2 = doubles[2].data().to_f32_vec().unwrap();
    assert!((d2[0] - 8.0).abs() < 1e-5);
    let q2 = quads[2].data().to_f32_vec().unwrap();
    assert!((q2[0] - 16.0).abs() < 1e-5);

    // traces_named (named-only lookup) returns the same data
    assert_eq!(graph.traces_named("double").unwrap().len(), 3);
    assert_eq!(graph.traces_named("quad").unwrap().len(), 3);
    assert!(graph.traces_named("nonexistent").is_none());
}

#[test]
fn test_loop_body_emit_cleared_each_forward() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(EmittingDoubler)
        .for_n(2)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0], &[1, 1]), false);
    graph.forward(&x).unwrap();
    assert_eq!(graph.traces("double").unwrap().len(), 2);

    // Second forward should clear and re-populate — not append
    graph.forward(&x).unwrap();
    assert_eq!(graph.traces("double").unwrap().len(), 2);
    assert_eq!(graph.traces("quad").unwrap().len(), 2);
}

#[test]
fn test_loop_body_emit_sparse() {
    // 4 iters: "always" emits all 4 times, "even_only" emits on i=0,2 (2 times)
    let graph = FlowBuilder::from(Identity)
        .loop_body(SparseEmitter::new())
        .for_n(4)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0], &[1, 1]), false);
    graph.forward(&x).unwrap();

    assert_eq!(graph.traces("always").unwrap().len(), 4);
    assert_eq!(graph.traces("even_only").unwrap().len(), 2);
}

#[should_panic(expected = "already published this step")]
#[test]
fn test_loop_body_emit_dup_panics() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(DupEmitter)
        .for_n(1)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0], &[1, 1]), false);
    // Must panic on the second it.publish("dup", ...) within the same step.
    let _ = graph.forward(&x);
}

// --- Router tests ---

// --- Batched loop control ---
//
// Loop tests ran almost entirely at batch size 1, the same blind spot that hid
// issue #32. A loop advances one state tensor for every row together, so what
// these pin is that rows stay independent through the iterations and that the
// gradient reaches all of them.

#[test]
fn test_loop_for_batched() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]), false);
    let y = graph.forward(&x).unwrap();
    assert_eq!(y.shape(), vec![2, 2]);

    let d = y.data().to_f32_vec().unwrap();
    for (i, base) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        let want = base * 8.0; // doubled three times
        assert!(
            (d[i] - want).abs() < 1e-5,
            "elem {i}: want {want}, got {}",
            d[i]
        );
    }
}

#[test]
fn test_loop_for_backward_batched() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]), true);
    graph
        .forward(&x)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();

    let g = x
        .grad()
        .expect("input must receive gradient")
        .to_f32_vec()
        .unwrap();
    for (i, v) in g.iter().enumerate() {
        assert!((v - 8.0).abs() < 1e-5, "elem {i} grad: want 8, got {v}");
    }
}

#[test]
fn test_loop_traces_batched_keep_full_batch() {
    // Regression guard, not a bug hunt: traces hold one Variable per iteration,
    // and a future memory optimization that narrowed or reduced them (keeping
    // one row, or a summary) would still satisfy every batch-1 trace test. The
    // shape assertion is what pins the whole batch; the row-distinct values pin
    // that iterations do not mix rows.
    let graph = FlowBuilder::from(Identity)
        .loop_body(TracingDoubler::new())
        .for_n(3)
        .build()
        .unwrap();

    let x = Variable::new(from_f32(&[1.0, 2.0, 10.0, 20.0], &[2, 2]), false);
    let y = graph.forward(&x).unwrap();
    assert_eq!(y.shape(), vec![2, 2]);

    let traces = graph.traces("any").unwrap();
    assert_eq!(traces.len(), 3, "3 iterations = 3 traces");

    // Doubling row-wise each iteration: 2x, 4x, 8x of the original rows.
    for (iter, trace) in traces.iter().enumerate() {
        assert_eq!(
            trace.shape(),
            vec![2, 2],
            "trace {iter} must keep the whole batch"
        );
        let factor = 2.0f32.powi(iter as i32 + 1);
        let d = trace.data().to_f32_vec().unwrap();
        for (i, base) in [1.0f32, 2.0, 10.0, 20.0].iter().enumerate() {
            let want = base * factor;
            assert!(
                (d[i] - want).abs() < 1e-4,
                "trace {iter} elem {i}: want {want}, got {}",
                d[i]
            );
        }
    }
}

// --- Iteration budget, stop, and the conditional loops ---

/// Doubles the state and stops on the pass given, counted from 0.
struct StopAt(usize);
impl Module for StopAt {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        forward_via_step(self, input)
    }
    fn as_loop_body(&self) -> Option<&dyn LoopBody> {
        Some(self)
    }
}
impl LoopBody for StopAt {
    fn step(
        &self,
        input: &Variable,
        _refs: &HashMap<String, Variable>,
        it: &mut LoopStep<'_>,
    ) -> Result<Variable> {
        let h = input.add(input)?;
        if it.index() == self.0 {
            return it.stop(h);
        }
        Ok(h)
    }
}

/// A condition module reading a tag: positive while the state's maximum is
/// below the tagged value's.
struct BelowTag;
impl Module for BelowTag {
    fn forward(&self, _input: &Variable) -> Result<Variable> {
        Err(crate::tensor::TensorError::new("BelowTag needs its tag"))
    }
    fn as_named_input(&self) -> Option<&dyn NamedInputModule> {
        Some(self)
    }
}
impl NamedInputModule for BelowTag {
    fn forward_named(
        &self,
        input: &Variable,
        refs: &HashMap<String, Variable>,
    ) -> Result<Variable> {
        refs["limit"].max()?.sub(&input.max()?)
    }
}

fn run_loop(graph: &Graph, input: &[f32]) -> Vec<f32> {
    let x = Variable::new(from_f32(input, &[1, input.len() as i64]), false);
    graph.forward(&x).unwrap().data().to_f32_vec().unwrap()
}

#[test]
fn a_loop_budget_is_read_and_changed_by_tag() {
    let graph = FlowBuilder::from(Identity)
        .tag("in")
        .loop_body(Doubler)
        .for_n(3)
        .tag("refine")
        .build()
        .unwrap();

    assert_eq!(graph.loop_iterations("refine").unwrap(), 3);
    assert_eq!(graph.loop_steps("refine").unwrap(), 0, "no forward yet");
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![8.0, 16.0]);
    assert_eq!(graph.loop_steps("refine").unwrap(), 3);

    graph.set_loop_iterations("refine", 5).unwrap();
    assert_eq!(graph.loop_iterations("refine").unwrap(), 5);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![32.0, 64.0]);
    assert_eq!(graph.loop_steps("refine").unwrap(), 5);

    // The path form reaches the same loop.
    graph.set_loop_iterations_at("refine", 1).unwrap();
    assert_eq!(graph.loop_iterations_at("refine").unwrap(), 1);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![2.0, 4.0]);
    assert_eq!(graph.loop_steps_at("refine").unwrap(), 1);

    let zero = graph
        .set_loop_iterations("refine", 0)
        .unwrap_err()
        .to_string();
    assert!(zero.contains("at least 1 iteration"), "{zero}");
    assert_eq!(
        graph.loop_iterations("refine").unwrap(),
        1,
        "a refused budget changes nothing"
    );

    let not_a_loop = graph.set_loop_iterations("in", 2).unwrap_err().to_string();
    assert!(not_a_loop.contains("is not a loop"), "{not_a_loop}");
    assert!(
        not_a_loop.contains("refine"),
        "names the loops: {not_a_loop}"
    );
    let unknown = graph.loop_steps("refin").unwrap_err().to_string();
    assert!(unknown.contains("is not a tag"), "{unknown}");
    assert!(unknown.contains("refine"), "names the loops: {unknown}");
}

#[test]
fn a_conditional_loop_budget_is_a_cap() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .while_cond(|x, _| Ok(x.max()?.item()? < 1000.0), 2)
        .tag("grow")
        .build()
        .unwrap();
    assert_eq!(run_loop(&graph, &[1.0]), vec![4.0], "capped at 2 passes");
    graph.set_loop_iterations("grow", 20).unwrap();
    assert_eq!(
        run_loop(&graph, &[1.0]),
        vec![1024.0],
        "the condition ends it"
    );
    assert_eq!(graph.loop_steps("grow").unwrap(), 10);
}

#[test]
fn a_body_stops_the_loop_with_its_state() {
    for (stop_at, want, steps) in [(0, 2.0, 1), (2, 8.0, 3), (99, 32.0, 5)] {
        let graph = FlowBuilder::from(Identity)
            .loop_body(StopAt(stop_at))
            .for_n(5)
            .tag("l")
            .build()
            .unwrap();
        assert_eq!(run_loop(&graph, &[1.0]), vec![want], "stop at {stop_at}");
        assert_eq!(graph.loop_steps("l").unwrap(), steps, "stop at {stop_at}");
    }
    // A stop also ends a conditional loop whose condition would go on.
    let graph = FlowBuilder::from(Identity)
        .loop_body(StopAt(1))
        .do_while_cond(|_, _| Ok(true), 9)
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(run_loop(&graph, &[1.0]), vec![4.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 2);
}

#[test]
fn while_runs_while_true_and_checks_before() {
    let build = |limit: f64| {
        FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .while_cond(move |x, _| Ok(x.max()?.item()? < limit), 20)
            .tag("l")
            .build()
            .unwrap()
    };
    let graph = build(10.0);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![8.0, 16.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 3);

    // False on the first check: the body never runs.
    let graph = build(0.5);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![1.0, 2.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 0);
}

#[test]
fn do_while_runs_while_true_and_checks_after() {
    let build = |limit: f64| {
        FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .do_while_cond(move |x, _| Ok(x.max()?.item()? < limit), 20)
            .tag("l")
            .build()
            .unwrap()
    };
    let graph = build(10.0);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![8.0, 16.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 3);

    // False from the start: the body still runs once.
    let graph = build(0.5);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![2.0, 4.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 1);
}

#[test]
fn until_runs_until_true_and_checks_after() {
    let build = |limit: f64| {
        FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .until_cond(move |x, _| Ok(x.max()?.item()? > limit), 20)
            .tag("l")
            .build()
            .unwrap()
    };
    let graph = build(10.0);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![8.0, 16.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 3);

    // True from the start: the body still runs once.
    let graph = build(0.5);
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![2.0, 4.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 1);
}

#[test]
fn a_condition_reads_the_index_a_tag_and_what_the_body_published() {
    // Until the body's published "double" exceeds four times the tagged
    // input: [2,4], [4,8], [8,16] against a limit of 8.
    let graph = FlowBuilder::from(Identity)
        .tag("limit")
        .loop_body(EmittingDoubler)
        .until_cond(
            |_, it| {
                let double = it.published("double").expect("the body published it");
                Ok(double.max()?.item()? > 4.0 * it.tagged("limit")?.max()?.item()?)
            },
            20,
        )
        .using(&["limit"])
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(run_loop(&graph, &[1.0, 2.0]), vec![8.0, 16.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 3);

    // A `while` check before the first pass finds nothing published yet,
    // and the index it sees is the pass it is deciding about.
    let graph = FlowBuilder::from(Identity)
        .loop_body(EmittingDoubler)
        .while_cond(
            |_, it| Ok(it.published("double").is_none() || it.index() < 2),
            9,
        )
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(run_loop(&graph, &[1.0]), vec![4.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 2);

    // A tag that was not wired is an error naming it.
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .while_cond(|_, it| Ok(it.tagged("limit")?.item()? > 0.0), 3)
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0], &[1, 1]), false);
    let err = graph.forward(&x).unwrap_err().to_string();
    assert!(err.contains("limit") && err.contains(".using"), "{err}");
}

#[test]
fn a_condition_can_take_tags_with_a_plain_body() {
    // The body reads no refs; `.using()` is accepted for the condition.
    let graph = FlowBuilder::from(Identity)
        .tag("limit")
        .through(ScaleBy(0.125))
        .loop_body(Doubler)
        .while_module(BelowTag, 20)
        .using(&["limit"])
        .tag("l")
        .build()
        .unwrap();
    // State starts at 1 against a limit of 8: 1, 2, 4 run, 8 does not.
    assert_eq!(run_loop(&graph, &[8.0]), vec![8.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 3);
}

#[test]
fn a_module_condition_is_true_when_positive() {
    // ThresholdHalt is positive once the maximum exceeds its threshold.
    let state = |graph: Graph| run_loop(&graph, &[1.0, 2.0]);
    let from = || FlowBuilder::from(Identity).loop_body(Doubler);
    // until: positive ends the loop.
    assert_eq!(
        state(
            from()
                .until_module(ThresholdHalt::new(10.0), 20)
                .build()
                .unwrap()
        ),
        vec![8.0, 16.0]
    );
    // while: positive runs the next pass, so "not exceeded yet" runs none.
    assert_eq!(
        state(
            from()
                .while_module(ThresholdHalt::new(10.0), 20)
                .build()
                .unwrap()
        ),
        vec![1.0, 2.0]
    );
    // do_while: one pass, then the same answer ends it.
    assert_eq!(
        state(
            from()
                .do_while_module(ThresholdHalt::new(10.0), 20)
                .build()
                .unwrap()
        ),
        vec![2.0, 4.0]
    );
    // Exceeded from the start: while and do_while run to the budget.
    assert_eq!(
        state(
            from()
                .while_module(ThresholdHalt::new(0.5), 3)
                .build()
                .unwrap()
        ),
        vec![8.0, 16.0]
    );
    assert_eq!(
        state(
            from()
                .do_while_module(ThresholdHalt::new(0.5), 3)
                .build()
                .unwrap()
        ),
        vec![8.0, 16.0]
    );
}

/// Multiplies the state by a constant.
pub(super) struct ScaleBy(pub f64);
impl Module for ScaleBy {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        input.mul_scalar(self.0)
    }
}

// --- Closure bodies: loop_with ---

fn linear(i: i64, o: i64) -> Linear {
    Linear::on_device(i, o, crate::tensor::test_device()).unwrap()
}

/// Records the mode it was last put in.
struct ModeProbe(std::rc::Rc<std::cell::Cell<Option<bool>>>);
impl Module for ModeProbe {
    fn forward(&self, input: &Variable) -> Result<Variable> {
        Ok(input.clone())
    }
    fn set_training(&self, training: bool) {
        self.0.set(Some(training));
    }
}

#[test]
fn a_closure_body_registers_and_trains_its_modules() {
    // Entry linear (2 params) + three in the closure's set (6 params).
    let graph = FlowBuilder::from(linear(2, 2))
        .loop_with(
            (linear(2, 2), linear(2, 2), linear(2, 1)),
            |(block, norm, head), x, it| {
                let h = block.forward(x)?;
                it.publish("logits", head.forward(&norm.forward(&h)?)?);
                Ok(h)
            },
        )
        .for_n(3)
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(graph.parameters().len(), 8);

    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let y = graph.forward(&x).unwrap();
    assert_eq!(graph.loop_steps("l").unwrap(), 3);
    let logits = graph.traces("logits").unwrap();
    assert_eq!(logits.len(), 3, "one publish per pass");

    // A loss on the state and on every published pass reaches all of them.
    let mut loss = y.sum().unwrap();
    for l in &logits {
        loss = loss.add(&l.sum().unwrap()).unwrap();
    }
    loss.backward().unwrap();
    for p in graph.parameters() {
        assert!(p.variable.grad().is_some(), "{} has no gradient", p.name);
    }
}

#[test]
fn a_closure_body_has_the_whole_loop_step() {
    // Captured plain data, the pass index, a tag and stop, in one closure.
    let gain = 3.0;
    let graph = FlowBuilder::from(Identity)
        .tag("x0")
        .loop_with(Doubler, move |double, x, it| {
            let h = double.forward(x)?.add(it.tagged("x0")?)?;
            if it.index() == 2 {
                return it.stop(h.mul_scalar(gain)?);
            }
            Ok(h)
        })
        .for_n(9)
        .using(&["x0"])
        .tag("l")
        .build()
        .unwrap();
    // 1 -> 3 -> 7 -> (15 * 3), stopped on the third pass.
    assert_eq!(run_loop(&graph, &[1.0]), vec![45.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 3);

    // The conditional forms and the budget apply to a closure body too.
    let graph = FlowBuilder::from(Identity)
        .loop_with(Doubler, |double, x, _| double.forward(x))
        .while_cond(|x, _| Ok(x.max()?.item()? < 10.0), 20)
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(run_loop(&graph, &[1.0]), vec![16.0]);
    graph.set_loop_iterations("l", 2).unwrap();
    assert_eq!(run_loop(&graph, &[1.0]), vec![4.0]);
}

#[test]
fn a_module_set_nests_vecs_tuples_and_graphs() {
    let inner = FlowBuilder::from(linear(2, 2))
        .through(ReLU::new())
        .build()
        .unwrap();
    let graph = FlowBuilder::from(Identity)
        .loop_with(
            (
                inner,
                vec![linear(2, 2), linear(2, 2)],
                (linear(2, 2), Doubler),
            ),
            |(graph, blocks, (last, double)), x, it| {
                let h = blocks[it.index() % blocks.len()].forward(&graph.forward(x)?)?;
                double.forward(&last.forward(&h)?)
            },
        )
        .for_n(4)
        .build()
        .unwrap();
    // graph 2 + two blocks 4 + last 2; Doubler has none.
    assert_eq!(graph.parameters().len(), 8);
    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), true);
    graph
        .forward(&x)
        .unwrap()
        .sum()
        .unwrap()
        .backward()
        .unwrap();
    for p in graph.parameters() {
        assert!(p.variable.grad().is_some(), "{} has no gradient", p.name);
    }
}

#[test]
fn an_rc_in_a_module_set_shares_one_module_between_graphs() {
    let shared = std::rc::Rc::new(linear(2, 2));
    let build = |n: usize| {
        FlowBuilder::from(Identity)
            .loop_with(shared.clone(), |block, x, _| block.forward(x))
            .for_n(n)
            .build()
            .unwrap()
    };
    let (a, b) = (build(1), build(3));
    let ids = |g: &Graph| {
        g.parameters()
            .iter()
            .map(|p| p.variable.id())
            .collect::<Vec<_>>()
    };
    assert_eq!(ids(&a), ids(&b), "the same parameters, not copies");

    // A write through one graph is what the other computes with.
    for p in a.parameters() {
        let zeros = Tensor::zeros_like(&p.variable.data()).unwrap();
        p.variable.set_data(zeros);
    }
    assert_eq!(run_loop(&b, &[1.0, 2.0]), vec![0.0, 0.0]);
}

#[test]
fn a_closure_body_passes_mode_changes_to_its_modules() {
    let mode = std::rc::Rc::new(std::cell::Cell::new(None));
    let graph = FlowBuilder::from(Identity)
        .loop_with(
            (ModeProbe(mode.clone()), Doubler),
            |(probe, double), x, _| double.forward(&probe.forward(x)?),
        )
        .for_n(1)
        .build()
        .unwrap();
    graph.eval();
    assert_eq!(mode.get(), Some(false));
    graph.train();
    assert_eq!(mode.get(), Some(true));
}

#[test]
fn a_closure_that_captured_a_module_behind_an_rc_is_refused() {
    // The compiler refuses a module moved into the closure; behind an Rc
    // it compiles, and the first tracked forward catches it.
    let stray = std::rc::Rc::new(linear(2, 2));
    let graph = FlowBuilder::from(Identity)
        .loop_with(linear(2, 2), move |block, x, _| {
            stray.forward(&block.forward(x)?)
        })
        .for_n(2)
        .build()
        .unwrap();
    assert_eq!(graph.parameters().len(), 2, "the stray layer is unknown");
    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let err = graph.forward(&x).unwrap_err().to_string();
    assert!(err.contains("no module of its set owns"), "{err}");
    assert!(err.contains("2 trainable"), "weight and bias: {err}");
    assert!(err.contains("first argument"), "{err}");
}

#[test]
fn the_undeclared_module_check_covers_every_pass_and_published_values() {
    // Used on the last pass only, and only in what the body publishes.
    let stray = std::rc::Rc::new(linear(2, 1));
    let graph = FlowBuilder::from(Identity)
        .loop_with(linear(2, 2), move |block, x, it| {
            let h = block.forward(x)?;
            if it.index() == 2 {
                it.publish("readout", stray.forward(&h)?);
            }
            Ok(h)
        })
        .for_n(3)
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    let err = graph.forward(&x).unwrap_err().to_string();
    assert!(err.contains("on pass 2"), "{err}");
}

#[test]
fn the_undeclared_module_check_accepts_what_is_legitimate() {
    // An input that requires grad, a tagged value computed upstream by a
    // registered layer, and an outside tensor wired in through a tag: none
    // is a module the closure hid.
    let graph = FlowBuilder::from(linear(2, 2))
        .tag("ctx")
        .loop_with(linear(2, 2), |block, x, it| {
            block.forward(x)?.add(it.tagged("ctx")?)
        })
        .for_n(3)
        .using(&["ctx"])
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), true);
    for _ in 0..3 {
        graph
            .forward(&x)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
    }

    // Under no_grad there is no graph to read: the forward runs, and the
    // check still fires on the first tracked one.
    let stray = std::rc::Rc::new(linear(2, 2));
    let graph = FlowBuilder::from(Identity)
        .loop_with(linear(2, 2), move |block, x, _| {
            stray.forward(&block.forward(x)?)
        })
        .for_n(1)
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 2.0], &[1, 2]), false);
    {
        let _no_grad = crate::autograd::NoGradGuard::new();
        graph.forward(&x).unwrap();
    }
    assert!(graph.forward(&x).is_err());
}

// --- Mask conditions: every row decides for itself ---

fn rows(graph: &Graph, input: &[f32], cols: i64) -> Vec<f32> {
    let n = input.len() as i64 / cols;
    let x = Variable::new(from_f32(input, &[n, cols]), false);
    graph.forward(&x).unwrap().data().to_f32_vec().unwrap()
}

fn row_max_over(limit: f64) -> impl Fn(&Variable, &LoopStep<'_>) -> Result<Tensor> + 'static {
    move |x, _| x.data().max_dim(-1, false)?.gt_scalar(limit)
}

#[test]
fn until_mask_stops_each_row_on_its_own_pass() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .until_mask(row_max_over(10.0), 20)
        .tag("l")
        .build()
        .unwrap();
    // Rows start at 1, 4 and 100: they cross 10 after 4, 2 and 1 passes.
    assert_eq!(
        rows(&graph, &[1.0, 1.0, 4.0, 2.0, 100.0, 0.0], 2),
        vec![16.0, 16.0, 16.0, 8.0, 200.0, 0.0]
    );
    assert_eq!(graph.loop_steps("l").unwrap(), 4, "the slowest row");
    let per_row = graph.loop_steps_per_sample("l").unwrap();
    assert_eq!(per_row.to_f32_vec().unwrap(), vec![4.0, 2.0, 1.0]);
}

#[test]
fn while_and_do_while_masks_follow_their_verbs() {
    let below = |limit: f64| {
        move |x: &Variable, _: &LoopStep<'_>| x.data().max_dim(-1, false)?.lt_scalar(limit)
    };
    // while: checked before, so the row already over the limit never runs.
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .while_mask(below(10.0), 20)
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(rows(&graph, &[1.0, 4.0, 100.0], 1), vec![16.0, 16.0, 100.0]);
    let steps = graph.loop_steps_per_sample("l").unwrap();
    assert_eq!(steps.to_f32_vec().unwrap(), vec![4.0, 2.0, 0.0]);

    // No row to run: zero passes, the state untouched.
    assert_eq!(rows(&graph, &[50.0, 60.0], 1), vec![50.0, 60.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 0);

    // do_while: checked after, so every row runs once.
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .do_while_mask(below(10.0), 20)
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(rows(&graph, &[1.0, 4.0, 100.0], 1), vec![16.0, 16.0, 200.0]);
    let steps = graph.loop_steps_per_sample("l").unwrap();
    assert_eq!(steps.to_f32_vec().unwrap(), vec![4.0, 2.0, 1.0]);
}

#[test]
fn a_mask_loop_gives_each_row_what_it_would_get_alone() {
    // The property that matters: batching does not change a sample's result.
    let build = || {
        FlowBuilder::from(Identity)
            .loop_body(Doubler)
            .until_mask(row_max_over(10.0), 20)
            .build()
            .unwrap()
    };
    let batch = [1.0f32, 3.0, 4.0, 0.5, 100.0, 0.0, 9.0, 9.0];
    let together = rows(&build(), &batch, 2);
    for (r, pair) in batch.chunks(2).enumerate() {
        let alone = rows(&build(), pair, 2);
        assert_eq!(alone, together[r * 2..r * 2 + 2], "row {r}");
    }
}

#[test]
fn a_mask_loop_ends_at_its_budget_and_follows_a_new_one() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .until_mask(row_max_over(1000.0), 3)
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(rows(&graph, &[1.0, 400.0], 1), vec![8.0, 1600.0]);
    let steps = graph.loop_steps_per_sample("l").unwrap();
    assert_eq!(steps.to_f32_vec().unwrap(), vec![3.0, 2.0]);
    graph.set_loop_iterations("l", 20).unwrap();
    assert_eq!(rows(&graph, &[1.0, 400.0], 1), vec![1024.0, 1600.0]);
}

#[test]
fn a_mask_loop_trains_through_the_passes_each_row_ran() {
    // y = w^k * x with k passes per row; d(sum y)/dw = sum k * w^(k-1) * x.
    let scale = Linear::no_bias_on_device(1, 1, crate::tensor::test_device()).unwrap();
    let graph = FlowBuilder::from(Identity)
        .loop_body(scale)
        .until_mask(row_max_over(10.0), 20)
        .tag("l")
        .build()
        .unwrap();
    let w = graph.parameters().remove(0);
    w.variable.set_data(from_f32(&[2.0], &[1, 1]));
    let x = Variable::new(from_f32(&[1.0, 4.0], &[2, 1]), false);
    let y = graph.forward(&x).unwrap();
    assert_eq!(y.data().to_f32_vec().unwrap(), vec![16.0, 16.0]);
    y.sum().unwrap().backward().unwrap();
    // Row 0 ran 4 passes: 4 * 2^3 * 1 = 32. Row 1 ran 2: 2 * 2^1 * 4 = 16.
    let grad = w.variable.grad().unwrap().to_f32_vec().unwrap();
    assert!((grad[0] - 48.0).abs() < 1e-4, "got {}", grad[0]);
}

#[test]
fn a_mask_reads_what_the_body_published_and_a_body_can_still_stop() {
    let graph = FlowBuilder::from(Identity)
        .loop_with(Doubler, |double, x, it| {
            let h = double.forward(x)?;
            it.publish("size", h.clone());
            if it.index() == 5 {
                return it.stop(h);
            }
            Ok(h)
        })
        .until_mask(
            |_, it| {
                let size = it.published("size").expect("the body published it");
                size.data().max_dim(-1, false)?.gt_scalar(10.0)
            },
            20,
        )
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(rows(&graph, &[1.0, 4.0], 1), vec![16.0, 16.0]);
    // A row that never satisfies the mask is ended by the body's stop.
    assert_eq!(rows(&graph, &[0.0, 4.0], 1), vec![0.0, 16.0]);
    assert_eq!(graph.loop_steps("l").unwrap(), 6);
}

#[test]
fn a_mask_of_the_wrong_shape_is_refused() {
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .until_mask(|x, _| x.data().gt_scalar(10.0), 5)
        .tag("l")
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]), false);
    let err = graph.forward(&x).unwrap_err().to_string();
    assert!(err.contains("one entry per row"), "{err}");
    assert!(err.contains("2 rows"), "{err}");

    // A per-row count exists only for a mask loop that has run.
    let plain = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .for_n(2)
        .tag("l")
        .build()
        .unwrap();
    rows(&plain, &[1.0], 1);
    let err = plain.loop_steps_per_sample("l").unwrap_err().to_string();
    assert!(err.contains("mask condition"), "{err}");
}

// --- Compacting mask loops: the body runs on the rows not done yet ---

#[test]
fn a_compact_loop_gives_what_the_frozen_one_gives() {
    let below = |limit: f64| {
        move |x: &Variable, _: &LoopStep<'_>| x.data().max_dim(-1, false)?.lt_scalar(limit)
    };
    let batch = [1.0f32, 3.0, 4.0, 0.5, 100.0, 0.0, 9.0, 9.0, 0.1, 0.2];
    for verb in ["until", "while", "do_while"] {
        let build = |compact: bool| {
            let lb = FlowBuilder::from(Identity).loop_body(Doubler);
            let lb = if compact { lb.compact() } else { lb };
            let fb = match verb {
                "until" => lb.until_mask(row_max_over(10.0), 6),
                "while" => lb.while_mask(below(10.0), 6),
                _ => lb.do_while_mask(below(10.0), 6),
            };
            fb.tag("l").build().unwrap()
        };
        let (frozen, compact) = (build(false), build(true));
        assert_eq!(
            rows(&compact, &batch, 2),
            rows(&frozen, &batch, 2),
            "{verb}"
        );
        assert_eq!(
            compact.loop_steps("l").unwrap(),
            frozen.loop_steps("l").unwrap(),
            "{verb}"
        );
        assert_eq!(
            compact
                .loop_steps_per_sample("l")
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            frozen
                .loop_steps_per_sample("l")
                .unwrap()
                .to_f32_vec()
                .unwrap(),
            "{verb}"
        );
    }
}

#[test]
fn a_compact_loop_trains_like_the_frozen_one() {
    let grads = |compact: bool| {
        let scale = Linear::no_bias_on_device(1, 1, crate::tensor::test_device()).unwrap();
        let lb = FlowBuilder::from(Identity).loop_body(scale);
        let lb = if compact { lb.compact() } else { lb };
        let graph = lb.until_mask(row_max_over(10.0), 20).build().unwrap();
        let w = graph.parameters().remove(0);
        w.variable.set_data(from_f32(&[2.0], &[1, 1]));
        let x = Variable::new(from_f32(&[1.0, 4.0, 0.3], &[3, 1]), true);
        graph
            .forward(&x)
            .unwrap()
            .sum()
            .unwrap()
            .backward()
            .unwrap();
        (
            w.variable.grad().unwrap().to_f32_vec().unwrap(),
            x.grad().unwrap().to_f32_vec().unwrap(),
        )
    };
    let (frozen, compact) = (grads(false), grads(true));
    for (a, b) in frozen.0.iter().zip(&compact.0) {
        assert!((a - b).abs() < 1e-3, "weight gradient: {a} against {b}");
    }
    assert_eq!(frozen.1, compact.1, "input gradient");
}

#[test]
fn a_compact_loop_shows_the_body_and_the_mask_the_active_rows_only() {
    // The body records how many rows it was given on each pass; the tagged
    // input is narrowed with the state; a tensor the mask captured is
    // narrowed by hand with active_rows().
    let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
    let log = seen.clone();
    let target = from_f32(&[3.0, 1.0, 2.0, 3.0], &[4]);
    let graph = FlowBuilder::from(Identity)
        .tag("x0")
        .loop_with(Doubler, move |double, x, it| {
            let x0 = it.tagged("x0")?;
            assert_eq!(x0.shape(), x.shape(), "the tag is narrowed with the state");
            log.borrow_mut().push(x.shape()[0]);
            it.publish("rows", x.clone());
            double.forward(x)?.add(&x0.mul_scalar(0.0)?)
        })
        .compact()
        .until_mask(
            move |_, it| {
                let mine = match it.active_rows() {
                    Some(ix) => target.index_select(0, ix)?,
                    None => target.clone(),
                };
                mine.le_scalar((it.index() + 1) as f64)
            },
            9,
        )
        .using(&["x0"])
        .tag("l")
        .build()
        .unwrap();
    assert_eq!(
        rows(&graph, &[1.0, 1.0, 1.0, 1.0], 1),
        vec![8.0, 2.0, 4.0, 8.0]
    );
    assert_eq!(
        *seen.borrow(),
        vec![4, 3, 2],
        "rows the body ran on, per pass"
    );
    let published: Vec<i64> = graph
        .traces("rows")
        .unwrap()
        .iter()
        .map(|t| t.shape()[0])
        .collect();
    assert_eq!(
        published,
        vec![4, 3, 2],
        "a published value has the active rows"
    );
    let steps = graph.loop_steps_per_sample("l").unwrap();
    assert_eq!(steps.to_f32_vec().unwrap(), vec![3.0, 1.0, 2.0, 3.0]);
}

#[test]
fn compact_is_refused_where_it_cannot_apply() {
    let err = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .compact()
        .for_n(3)
        .build()
        .err()
        .expect("compact needs a mask")
        .to_string();
    assert!(
        err.contains("compact() applies to a mask condition"),
        "{err}"
    );

    // A mask sized for the whole batch once rows have dropped out.
    let whole = from_f32(&[1.0, 5.0], &[2]);
    let graph = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .compact()
        .until_mask(move |_, it| whole.le_scalar((it.index() + 1) as f64), 9)
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 1.0], &[2, 1]), false);
    let err = graph.forward(&x).unwrap_err().to_string();
    assert!(err.contains("one entry per active row"), "{err}");
    assert!(err.contains("active_rows()"), "{err}");
}
