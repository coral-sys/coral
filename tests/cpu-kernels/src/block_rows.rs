//! One operator of `coral-operator-values` for each row, in f32. A word says which one.
use super::words::{cell, floats, number, store, Slots};
use crate::device::{DeviceMem, KernelArg, OutOfRange};
use coral_operator_values::{value, Rows};

/// Arguments: the inputs, rows of results; how many inputs there are, for each how it lies (0: a row of its numbers a row, 1: the same for all, 2: a row of
/// 64-bit numbers, 3: of 32-bit ones) and its length, the length of a result, the operator (as `block_need.rs` numbers them), and the operator's words. Grid: rows.
pub fn run(
    grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let inputs = args
        .iter()
        .take_while(|a| a.kind == crate::device::ArgKind::Ptr)
        .count()
        .checked_sub(1)
        .ok_or(OutOfRange)?;
    let a = Slots(args);
    if a.count(inputs + 1)? != inputs {
        return Err(OutOfRange);
    }
    let sizes = (0..inputs)
        .map(|i| {
            Ok((
                a.ptr(i)?,
                a.scalar(inputs + 2 + 2 * i)?,
                a.count(inputs + 3 + 2 * i)?,
            ))
        })
        .collect::<Result<Vec<_>, OutOfRange>>()?;
    let at = 3 * inputs + 2;
    let (out, len, which) = (a.ptr(inputs)?, a.count(at)?, a.scalar(at + 1)?);
    let id = IDS.get(which as usize).ok_or(OutOfRange)?;
    let words = (at + 2..args.len())
        .map(|i| a.scalar(i))
        .collect::<Result<Vec<_>, _>>()?;
    let shared = sizes
        .iter()
        .map(|(p, kind, n)| {
            if *kind == 1 {
                floats(mem, *p, *n)
            } else {
                Ok(vec![])
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    for t in 0..grid[0] as usize {
        let own = |(p, kind, n): &(u64, u64, usize)| match kind {
            0 => floats(mem, cell(*p, t * n)?, *n),
            1 => Ok(vec![]),
            2 => Ok(vec![number(mem, *p, t, 8)? as f64]),
            3 => Ok(vec![number(mem, *p, t, 4)? as f64]),
            _ => Err(OutOfRange),
        };
        let rows = sizes.iter().map(own).collect::<Result<Vec<_>, _>>()?;
        let ins: Vec<Rows> = sizes
            .iter()
            .zip(&rows)
            .zip(&shared)
            .map(|((s, r), w)| vec![if s.1 == 1 { &w[..] } else { &r[..] }])
            .collect();
        let row = value(id, &words, &ins)
            .filter(|r| r.len() == len)
            .ok_or(OutOfRange)?;
        store(mem, cell(out, t * len)?, &row)?;
    }
    Ok(())
}

/// The operators, by their numbers.
const IDS: [&str; 21] = [
    "coral/hyper-weights",
    "coral/hyper-last",
    "coral/hyper-in",
    "coral/hyper-out",
    "coral/rms-scale",
    "coral/quant-mx",
    "coral/mx-codes",
    "coral/mx-scales",
    "coral/hadamard",
    "coral/unrotate-pairs",
    "coral/grouped-matmul",
    "coral/cut-gated-silu",
    "coral/rounded-experts-and-product",
    "coral/routed-weights",
    "coral/lookup-back",
    "coral/lookup-in-block",
    "coral/routed-choice",
    "coral/add",
    "coral/choice-of-parts",
    "coral/concat",
    "coral/choice-by-scores",
];
