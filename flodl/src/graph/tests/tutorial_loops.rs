//! The loop snippets of `docs/tutorials/06-advanced-graphs.md`, compiled
//! and run. A snippet changed there is changed here, so the tutorial
//! cannot drift into code that does not build or does not do what it says.

use super::loops::ScaleBy;
use super::*;

fn lin(i: i64, o: i64) -> Linear {
    Linear::on_device(i, o, crate::tensor::test_device()).unwrap()
}

fn input(rows: i64, cols: i64) -> Variable {
    let data: Vec<f32> = (0..rows * cols).map(|i| 0.1 * (i as f32 + 1.0)).collect();
    Variable::new(from_f32(&data, &[rows, cols]), false)
}

#[test]
fn a_closure_as_the_body() {
    let (embed, block, norm, head) = (lin(4, 4), lin(4, 4), lin(4, 4), lin(4, 2));
    let g = FlowBuilder::from(embed)
        .tag("x0")
        .loop_with((block, norm, head), |(block, norm, head), x, it| {
            let h = block.forward(&x.add(it.tagged("x0")?)?)?;
            it.publish("logits", head.forward(&norm.forward(&h)?)?);
            Ok(h)
        })
        .for_n(6)
        .using(&["x0"])
        .build()
        .unwrap();
    g.forward(&input(3, 4)).unwrap();
    assert_eq!(g.traces("logits").unwrap().len(), 6);
    assert_eq!(g.parameters().len(), 8);
}

#[test]
fn conditional_loops() {
    let refine = || FlowBuilder::from(Identity).loop_body(Doubler);
    let g = refine()
        .while_cond(|x, _| Ok(x.max()?.item()? < 100.0), 20)
        .tag("l")
        .build()
        .unwrap();
    g.forward(&input(2, 2)).unwrap();
    assert_eq!(g.loop_steps("l").unwrap(), 8, "0.4 doubles past 100 in 8");

    let g = refine()
        .until_cond(|_, it| Ok(it.index() >= 3), 20)
        .tag("l")
        .build()
        .unwrap();
    g.forward(&input(2, 2)).unwrap();
    assert_eq!(g.loop_steps("l").unwrap(), 4);
}

#[test]
fn while_this_is_less_than_that() {
    // The body publishes "err"; the loop goes on while it exceeds the
    // tagged limit.
    let g = FlowBuilder::from(Identity)
        .tag("limit")
        .through(ScaleBy(64.0))
        .loop_with(ScaleBy(0.5), |halve, x, it| {
            let h = halve.forward(x)?;
            it.publish("err", h.clone());
            Ok(h)
        })
        .do_while_cond(
            |_, it| {
                let err = it.published("err").expect("the body publishes it");
                Ok(err.item()? > it.tagged("limit")?.item()?)
            },
            20,
        )
        .using(&["limit"])
        .tag("l")
        .build()
        .unwrap();
    // 64 * limit halves down to the limit in 6 passes.
    let x = Variable::new(from_f32(&[3.0], &[1, 1]), false);
    assert_eq!(g.forward(&x).unwrap().item().unwrap(), 3.0);
    assert_eq!(g.loop_steps("l").unwrap(), 6);
}

#[test]
fn mask_conditions() {
    let g = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .until_mask(|x, _| x.data().max_dim(-1, false)?.gt_scalar(25.0), 20)
        .tag("refine")
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 1.0, 20.0, 2.0], &[2, 2]), false);
    let y = g.forward(&x).unwrap().data().to_f32_vec().unwrap();
    assert_eq!(y, vec![32.0, 32.0, 40.0, 4.0]);
    let steps = g.loop_steps_per_sample("refine").unwrap();
    assert_eq!(steps.to_f32_vec().unwrap(), vec![5.0, 1.0]);
    assert_eq!(g.loop_steps("refine").unwrap(), 5);
}

#[test]
fn a_learned_per_row_halt() {
    let (block, halt) = (lin(4, 4), lin(4, 1));
    let g = FlowBuilder::from(Identity)
        .loop_with((block, halt), |(block, halt), x, it| {
            let h = block.forward(x)?;
            it.publish("halt", halt.forward(&h)?);
            Ok(h)
        })
        .until_mask(
            |_, it| {
                it.published("halt")
                    .unwrap()
                    .data()
                    .squeeze(-1)?
                    .gt_scalar(0.0)
            },
            20,
        )
        .tag("l")
        .build()
        .unwrap();
    let y = g.forward(&input(3, 4)).unwrap();
    assert_eq!(y.shape(), vec![3, 4]);
    // The halting head learns from a loss on the published score.
    let halts = g.traces("halt").unwrap();
    let mut loss = y.sum().unwrap();
    for h in &halts {
        loss = loss.add(&h.sum().unwrap()).unwrap();
    }
    loss.backward().unwrap();
    for p in g.parameters() {
        assert!(p.variable.grad().is_some(), "{} has no gradient", p.name);
    }
}

#[test]
fn changing_a_loops_depth() {
    let g = FlowBuilder::from(lin(4, 4))
        .loop_body(lin(4, 4))
        .for_n(6)
        .tag("refine")
        .build()
        .unwrap();
    g.set_loop_iterations("refine", 8).unwrap();
    assert_eq!(g.loop_iterations("refine").unwrap(), 8);
    g.forward(&input(2, 4)).unwrap();
    assert_eq!(g.loop_steps("refine").unwrap(), 8);
}

#[test]
fn compacting() {
    let target = from_f32(&[2.0, 4.0, 1.0], &[3]);
    let g = FlowBuilder::from(Identity)
        .loop_body(Doubler)
        .compact()
        .until_mask(
            move |_, it| {
                let mine = match it.active_rows() {
                    Some(rows) => target.index_select(0, rows)?,
                    None => target.clone(),
                };
                mine.le_scalar((it.index() + 1) as f64)
            },
            20,
        )
        .tag("l")
        .build()
        .unwrap();
    let x = Variable::new(from_f32(&[1.0, 1.0, 1.0], &[3, 1]), false);
    let y = g.forward(&x).unwrap().data().to_f32_vec().unwrap();
    assert_eq!(y, vec![4.0, 16.0, 2.0]);
    let steps = g.loop_steps_per_sample("l").unwrap();
    assert_eq!(steps.to_f32_vec().unwrap(), vec![2.0, 4.0, 1.0]);
}
