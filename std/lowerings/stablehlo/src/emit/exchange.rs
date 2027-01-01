//! **What the chips exchange of a picture**: a part of its rows, one a chip, that all chips get,
//! and the first chip's rows for all. Nothing is proved of the functions here.
//!
//! **What the chips get is not always the parts bit for bit**: a number below the smallest normal
//! one comes back as 0, and a NaN may come back as another. That all chips get the same bits, and
//! those of the parts but for that, is believed (`xla-equal-copies` in `xla-program-contract`). The
//! first chip's rows go as whole numbers, and bit for bit.
//!
//! A long row goes over the chips as a table. Of one very long row the compiler for v6e makes a sum
//! over all chips, which costs more than the attention behind it.
use super::bits_of_the_first_chip;
use crate::builder::ModuleBuilder;
use crate::ir::Val;
use crate::layout::Cut;
use crate::why::EmitError;

/// From so many numbers a chip on, a part of a row goes over the chips as a table.
const LONG: u64 = 1 << 17;

fn refuse<T>(why: &'static str) -> Result<T, EmitError> {
    Err(EmitError::Shape {
        at: "exchange",
        why,
    })
}

/// The width of the table as which `n` numbers of a row go over the chips: the most up to 1,152
/// that divides them. `None`: the row goes as it is.
fn as_a_table(n: u64) -> Option<u64> {
    let width = (2..=1_152u64).rev().find(|w| n.is_multiple_of(*w));
    width.filter(|_| n >= LONG)
}

/// Whether the rows `x` go as a table.
pub fn is_long(b: &ModuleBuilder, x: Val) -> bool {
    matches!(b.shape(x), [_, own] if as_a_table(*own).is_some())
}

/// All chips' parts of the rows `x`, one behind the other.
///
/// # Errors
/// `x` does not lie in rows.
pub fn all_of(b: &mut ModuleBuilder, x: Val, parts: u64) -> Result<Val, EmitError> {
    let &[rows, own] = b.shape(x) else {
        return refuse("a value that does not lie in rows");
    };
    let cut = Cut { axis: 1, parts };
    let Some(width) = as_a_table(own) else {
        return b.all_gather(x, cut);
    };
    let lines = b.reshape(x, &[rows, own / width, width])?;
    let all = b.all_gather(lines, cut)?;
    b.reshape(all, &[rows, own * parts])
}

/// The rows `x` of chip 0 on every chip, bit for bit.
///
/// # Errors
/// `x` does not lie in rows.
pub fn first_chips(b: &mut ModuleBuilder, x: Val) -> Result<Val, EmitError> {
    let &[rows, own] = b.shape(x) else {
        return refuse("a value that does not lie in rows");
    };
    let Some(width) = as_a_table(own) else {
        return bits_of_the_first_chip(b, x);
    };
    let lines = b.reshape(x, &[rows, own / width, width])?;
    let first = bits_of_the_first_chip(b, lines)?;
    b.reshape(first, &[rows, own])
}

/// The chip's own run of the rows `x`, which every chip has whole: one of `parts` equal ones.
///
/// # Errors
/// `x` does not lie in rows, or has no equal parts.
pub fn own_run(b: &mut ModuleBuilder, x: Val, parts: u64) -> Result<Val, EmitError> {
    let &[rows, all] = b.shape(x) else {
        return refuse("a value that does not lie in rows");
    };
    if parts == 0 || !all.is_multiple_of(parts) {
        return refuse("no equal parts");
    }
    let split = b.reshape(x, &[rows, parts, all / parts])?;
    let by_part = b.transpose(split, &[1, 0, 2])?;
    let own = b.part_index(parts)?;
    b.take_rows(by_part, own)
}
