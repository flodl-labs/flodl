//! End-to-end rows: one epoch of CIFAR-10 through ResNet-20, with the data
//! pipeline inside the timed step.
//!
//! Every other row trains on batches generated once and left on the device,
//! so none of them measures loading, augmentation or transfer. These three
//! do, on the standard recipe: batch 128, random crop with 4 pixels of
//! padding, random horizontal flip, each drawn per sample.
//!
//! - `cifar_static`: the reference. The same augmented batches every
//!   epoch, already on the device: no data work at all.
//! - `cifar_resident`: the default `DataLoader`. CIFAR-10 fits in VRAM, so
//!   the loader keeps it there and the augmentation runs on the device.
//! - `cifar_streaming`: the same loader with `.streaming()`, the path for a
//!   dataset that does not fit: a background worker gathers each batch on
//!   the host and uploads it through pinned memory.
//!
//! The three `cifar_light_*` rows repeat them behind a model the GPU
//! finishes in well under a millisecond, where the pipeline, not the
//! model, sets the step time.
//!
//! `loader_resident` and `loader_streaming` run the two loaders with no
//! model behind them: the rate at which augmented batches reach the
//! device, which is what a faster model would be limited by.
//!
//! The data is the CIFAR-10 binary distribution, read from
//! `$FLODL_BENCH_CIFAR` or `ddp-bench/data/cifar10` (any
//! `fdl ddp-bench --model resnet` run stages it there).

use std::cell::Cell;
use std::path::PathBuf;

use flodl::data::datasets::Cifar10;
use flodl::data::PickKey;
use flodl::*;

use crate::harness::{BenchConfig, BenchResult, run_benchmark};
use crate::tier1::resnet20::resnet20;

const BATCH: usize = 128;
const TRAIN_BATCH_FILES: [&str; 5] = [
    "data_batch_1.bin",
    "data_batch_2.bin",
    "data_batch_3.bin",
    "data_batch_4.bin",
    "data_batch_5.bin",
];
const MEAN: [f32; 3] = [0.4914, 0.4822, 0.4465];
const STD: [f32; 3] = [0.2470, 0.2435, 0.2616];

fn data_dir() -> PathBuf {
    match std::env::var_os("FLODL_BENCH_CIFAR") {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/../ddp-bench/data/cifar10")),
    }
}

fn load() -> Result<Cifar10> {
    let dir = data_dir();
    let files: Vec<Vec<u8>> = TRAIN_BATCH_FILES
        .iter()
        .map(|name| {
            std::fs::read(dir.join(name)).map_err(|e| {
                TensorError::new(&format!(
                    "CIFAR-10 not found at {}: {e}. Stage it with any \
                     `fdl ddp-bench --model resnet` run, or set FLODL_BENCH_CIFAR.",
                    dir.display()
                ))
            })
        })
        .collect::<Result<_>>()?;
    Cifar10::parse(&files.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

/// Normalize, pad by 4, then one random 32x32 crop and one coin-flip
/// mirror per sample, drawn from each sample's own key. The crop and the
/// mirror are two gathers on the device: row indices, then column indices,
/// reversed where the sample is mirrored.
fn augment(rows: Vec<Tensor>, keys: &[PickKey]) -> Result<Vec<Tensor>> {
    let images = &rows[0];
    let device = images.device();
    let b = keys.len() as i64;
    let mean = Tensor::from_f32(&MEAN, &[1, 3, 1, 1], device)?;
    let std = Tensor::from_f32(&STD, &[1, 3, 1, 1], device)?;
    let padded = images.sub(&mean)?.div(&std)?.pad(&[4, 4, 4, 4], 0.0)?;

    let mut iy = Vec::with_capacity(keys.len() * 32);
    let mut ix = Vec::with_capacity(keys.len() * 32);
    for key in keys {
        let mut rng = key.rng();
        let (dy, dx) = (rng.usize(9) as i64, rng.usize(9) as i64);
        let mirrored = rng.bernoulli(0.5);
        for j in 0..32 {
            iy.push(dy + j);
            ix.push(dx + if mirrored { 31 - j } else { j });
        }
    }
    let iy = Tensor::from_i64(&iy, &[b, 1, 32, 1], device)?.expand(&[b, 3, 32, 40])?;
    let ix = Tensor::from_i64(&ix, &[b, 1, 1, 32], device)?.expand(&[b, 3, 32, 32])?;
    let out = padded.gather(2, &iy)?.gather(3, &ix)?;
    Ok(vec![out, rows[1].clone()])
}

/// A model the GPU finishes in well under a millisecond: two strided
/// convolutions and a linear layer. Behind it the data pipeline is what
/// sets the step time.
fn light(device: Device) -> Result<Graph> {
    let conv = |in_ch, out_ch| {
        Conv2d::configure(in_ch, out_ch, 3)
            .with_stride(2)
            .with_padding(1)
            .on_device(device)
            .done()
    };
    FlowBuilder::from(conv(3, 16)?)
        .through(ReLU)
        .through(conv(16, 32)?)
        .through(ReLU)
        .through(AdaptiveAvgPool2d::new([1, 1]))
        .through(Flatten::default())
        .through(Linear::on_device(32, 10, device)?)
        .build()
}

type Model = fn(Device) -> Result<Graph>;

fn config(name: &str, samples: usize) -> BenchConfig {
    BenchConfig {
        name: name.into(),
        batch_size: BATCH,
        batches_per_epoch: samples / BATCH,
        // An epoch is 390 steps: a few of them are a stable measurement.
        warmup_epochs: 1,
        measured_epochs: 5,
        ..Default::default()
    }
}

fn step(model: &Graph, optimizer: &mut SGD, images: &Tensor, labels: &Tensor) -> Result<f64> {
    let input = Variable::new(images.clone(), false);
    let target = Variable::new(labels.clone(), false);
    let loss = cross_entropy_loss(&model.forward(&input)?, &target)?;
    optimizer.zero_grad();
    loss.backward()?;
    optimizer.step()?;
    crate::harness::timed_item(&loss)
}

/// The reference: augmented once, on the device, the same every epoch.
pub fn run_static(device: Device) -> Result<BenchResult> {
    static_row("cifar_static", resnet20, device)
}

pub fn run_light_static(device: Device) -> Result<BenchResult> {
    static_row("cifar_light_static", light, device)
}

fn static_row(name: &str, model: Model, device: Device) -> Result<BenchResult> {
    let data = load()?;
    let config = config(name, data.len());
    let batches: Vec<(Tensor, Tensor)> = (0..config.batches_per_epoch)
        .map(|k| {
            let indices: Vec<usize> = (k * BATCH..(k + 1) * BATCH).collect();
            let keys: Vec<PickKey> = indices
                .iter()
                .map(|&sample| PickKey { sample, repeat: 0, epoch: 0, seed: 42 })
                .collect();
            let rows = data.get_batch(&indices)?;
            let rows = rows.iter().map(|t| t.to_device(device)).collect::<Result<_>>()?;
            let mut out = augment(rows, &keys)?;
            let labels = out.pop().unwrap();
            Ok((out.pop().unwrap(), labels))
        })
        .collect::<Result<_>>()?;

    let model = model(device)?;
    let params = model.parameters();
    let mut optimizer = SGD::new(&params, 0.1, 0.9).weight_decay(1e-4);
    model.train();
    run_benchmark(&config, &params, |_epoch, _warmup| {
        let mut total = 0.0;
        for (x, y) in &batches {
            total += step(&model, &mut optimizer, x, y)?;
        }
        Ok(total / batches.len() as f64)
    })
}

pub fn run_resident(device: Device) -> Result<BenchResult> {
    run_loader("cifar_resident", device, false, Some(resnet20))
}

pub fn run_streaming(device: Device) -> Result<BenchResult> {
    run_loader("cifar_streaming", device, true, Some(resnet20))
}

pub fn run_light_resident(device: Device) -> Result<BenchResult> {
    run_loader("cifar_light_resident", device, false, Some(light))
}

pub fn run_light_streaming(device: Device) -> Result<BenchResult> {
    run_loader("cifar_light_streaming", device, true, Some(light))
}

/// The loader alone, no model: how fast augmented batches reach the device.
pub fn run_resident_alone(device: Device) -> Result<BenchResult> {
    run_loader("loader_resident", device, false, None)
}

pub fn run_streaming_alone(device: Device) -> Result<BenchResult> {
    run_loader("loader_streaming", device, true, None)
}

fn run_loader(
    name: &str,
    device: Device,
    streaming: bool,
    model: Option<Model>,
) -> Result<BenchResult> {
    let train = model.is_some();
    let data = load()?;
    let config = config(name, data.len());
    let builder = DataLoader::from_batch_dataset(data)
        .batch_size(BATCH)
        .device(device)
        .transform(augment);
    let mut loader = if streaming { builder.streaming() } else { builder }.build()?;
    eprintln!(
        "    loader mode: {}",
        if loader.is_resident() { "resident (dataset on the device)" } else { "streaming" }
    );

    let model = model.unwrap_or(light)(device)?;
    let params = model.parameters();
    let mut optimizer = SGD::new(&params, 0.1, 0.9).weight_decay(1e-4);
    model.train();
    // Every call is a new epoch: a new shuffle and new crops.
    let epoch = Cell::new(0usize);
    run_benchmark(&config, &params, |_epoch, _warmup| {
        let (mut total, mut steps) = (0.0, 0);
        for batch in loader.epoch(epoch.get()) {
            let batch = batch?;
            total += if train {
                step(&model, &mut optimizer, &batch[0], &batch[1])?
            } else {
                // One value read back per batch, so the batch is known to
                // be complete on the device before the next is counted.
                batch[0].sum()?.item()?
            };
            steps += 1;
        }
        epoch.set(epoch.get() + 1);
        Ok(total / steps as f64)
    })
}
