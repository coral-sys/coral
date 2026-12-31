//! A tensor of the tiny model cut into several, for a row that names a list: the row, and the
//! numbers of each part.
use coral_plan_ir::model::{CheckpointTensorData, WeightSourceData};

/// Cuts the one tensor of the row `name` into `n` of equal size along its first dimension, under
/// the names `name.0`, `name.1` and so on. The row lists them in their order, so its leaf stays the
/// same.
///
/// # Panics
/// No row names the tensor, or its first dimension is no multiple of `n`.
pub fn cut(rows: &mut [WeightSourceData], name: &str, n: u64) {
    let row = rows
        .iter_mut()
        .find(|r| r.tensors.len() == 1 && r.tensors[0].name == name)
        .expect("the row of the tensor");
    let mut shape = row.tensors[0].shape.clone();
    assert_eq!(shape[0] % n, 0, "{name} in {n} parts");
    shape[0] /= n;
    row.tensors = (0..n)
        .map(|p| CheckpointTensorData {
            name: format!("{name}.{p}"),
            shape: shape.clone(),
        })
        .collect();
}

/// The numbers of the tensor `name`, which `whole` gives, or, for part `p` of `n` that [`cut`]
/// made, of that part.
pub fn cut_values(whole: impl Fn(&str) -> Option<Vec<f32>>, name: &str, n: usize) -> Vec<f32> {
    whole(name).unwrap_or_else(|| {
        let (of, p) = name.rsplit_once('.').expect("a part's name");
        let (all, p) = (
            whole(of).expect("a weight"),
            p.parse::<usize>().expect("a part's number"),
        );
        all[p * (all.len() / n)..][..all.len() / n].to_vec()
    })
}
