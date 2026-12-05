//! Standard dataset parsers (MNIST, CIFAR-10, Shakespeare, token shards).
//!
//! Pure parsers: accept raw bytes, return tensors. No download logic.
//! Implement [`super::BatchDataSet`] for direct use with [`super::DataLoader`].
//!
//! Disk-backed readers ([`Cifar10Disk`], [`TokenShards`]) read the raw
//! files per sample instead of parsing everything into RAM — the
//! larger-than-RAM path. They implement [`super::DataSet`], so the
//! sample-keyed tiers (RAM cache, disk stage, reservation staging)
//! compose above them automatically.

pub mod cifar10;
pub mod mnist;
pub mod shakespeare;
pub mod token_shards;

pub use cifar10::{Cifar10, Cifar10Disk};
pub use mnist::Mnist;
pub use shakespeare::Shakespeare;
pub use token_shards::{TokenDtype, TokenShards};

/// A dataset's sample indices as an `index_select` index, or an error
/// naming the first one past the end.
///
/// An index outside `0..len` is a caller's bug, and the usual one is a
/// schedule sized for a different dataset than the one it reads. Wrapping
/// it would repeat samples silently, so it is refused.
pub(crate) fn checked_indices(
    dataset: &str,
    indices: &[usize],
    len: usize,
) -> crate::tensor::Result<Vec<i64>> {
    match indices.iter().find(|&&i| i >= len) {
        Some(&i) => Err(out_of_range(dataset, i, len)),
        None => Ok(indices.iter().map(|&i| i as i64).collect()),
    }
}

pub(crate) fn out_of_range(dataset: &str, index: usize, len: usize) -> crate::tensor::TensorError {
    crate::tensor::TensorError::new(&format!(
        "{dataset}: sample index {index} is out of range, the dataset holds {len} samples \
         (valid indices are 0..{len})"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_index_past_the_end_is_refused_by_name() {
        assert_eq!(
            checked_indices("Mnist", &[0, 4, 2], 5).unwrap(),
            vec![0, 4, 2]
        );
        let err = checked_indices("Mnist", &[0, 5, 9], 5)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("Mnist") && err.contains("index 5") && err.contains("holds 5"),
            "{err}"
        );
        // An empty dataset has no valid index at all.
        assert!(checked_indices("Mnist", &[0], 0).is_err());
        assert!(checked_indices("Mnist", &[], 0).unwrap().is_empty());
    }
}
