//! A weight that lies as codes of 8 bits with one scale for each block of them
//! (`coral/fp8-e4m3-blk`): number `(o, i)` is the code there times the scale of its block, by exact
//! numbers. A port says it in one view of two cells, the code and then its scale, each in an array
//! of its own. Here such a port is read; [`crate::emit::dense::scaled_weight`] makes the weight of
//! it.
//!
//! There is one form, the only one that a plan has: codes as numbers of an 8-bit float, and each
//! scale as an f32.
use super::view::{guards_form, linear, linear_form, number, sum, sum_form, zeros, Not};
use crate::ir::Element;
use coral_plan_schema::data::{AffineWire, LinearWire, RegisteredSpecWire, VarWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::program::ProgramArrayWire;

/// How a weight lies in its two arrays: `blocks[0] * block[0]` outputs of `blocks[1] * block[1]`
/// inputs, and one scale for `block[0]` outputs by `block[1]` inputs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Blocks {
    /// How many blocks each way.
    pub blocks: [u64; 2],
    /// How many numbers a block has each way.
    pub block: [u64; 2],
}

/// A weight's codes and their scales.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Scaled {
    /// The codes, `[outputs, inputs]`.
    pub codes: BufferIxWire,
    /// The scales, `[blocks of outputs, blocks of inputs]`.
    pub scales: BufferIxWire,
    /// Which scale is whose.
    pub lies: Blocks,
}

/// Whether numbers of this codec have a scale beside them.
pub(super) fn has_scales(codec: &RegisteredSpecWire) -> bool {
    codec.id == "coral/fp8-e4m3-blk"
}

/// What a view says, in the one form: its box, its conditions and where each cell lies.
type Form = (Vec<LinearWire>, Vec<AffineWire>, Vec<(AffineWire, u64)>);

fn form(v: &ViewWire) -> Result<Form, Not> {
    let zero = zeros(v);
    let bounds = v.bounds.iter().map(|b| linear_form(b, &[]));
    let cells = v.cells.iter();
    let cells = cells.map(|c| Ok((sum_form(&c.offset, &zero)?, c.width)));
    Ok((
        bounds.collect::<Result<_, _>>()?,
        guards_form(&v.guards, &zero)?,
        cells.collect::<Result<_, Not>>()?,
    ))
}

/// The box and the conditions of a weight that lies as `l` says and that each of `items` reads
/// whole, with the places of a number's code and of its scale: number `e` is number `w` of output
/// `o`, output `o` is in block `a` of outputs and input `w` in block `s` of inputs.
fn shown(l: &Blocks, items: &LinearWire, scale: u64) -> Option<Form> {
    let small = |n: u64| i64::try_from(n).ok();
    let ([a, s], [rows, group]) = (l.blocks, l.block);
    let (outputs, inputs) = (a.checked_mul(rows)?, s.checked_mul(group)?);
    let all = small(outputs.checked_mul(inputs)?)?;
    let (a, s, rows, group) = (small(a)?, small(s)?, small(rows)?, small(group)?);
    let (outputs, inputs, scale_bytes) = (small(outputs)?, small(inputs)?, small(scale)?);
    let mut bounds = vec![items.clone()];
    let sizes = [1, all, outputs, inputs, a, rows, s, group];
    bounds.extend(sizes.map(|n| linear(n, &[])));
    // `x == by * p + (p + 1)`, coordinate by coordinate.
    let split = |x: u64, by: i64, p: u64| {
        let one = |sign: i64| {
            let terms = [
                (sign, VarWire::Dim(x)),
                (-sign * by, VarWire::Dim(p)),
                (-sign, VarWire::Dim(p + 1)),
            ];
            sum(0, &terms, &[])
        };
        [one(1), one(-1)]
    };
    let guards = [split(2, inputs, 3), split(3, rows, 5), split(4, group, 7)].concat();
    let code = sum(0, &[(1, VarWire::Dim(2))], &[]);
    let of_scale = [
        (scale_bytes * s, VarWire::Dim(5)),
        (scale_bytes, VarWire::Dim(7)),
    ];
    let view = ViewWire {
        rank: bounds.len() as u64,
        bounds,
        guards,
        cells: vec![],
        write_units: vec![],
        codec: 0,
        lane: linear(0, &[]),
    };
    let zero = zeros(&view);
    Some((
        view.bounds
            .iter()
            .map(|b| linear_form(b, &[]))
            .collect::<Result<_, _>>()
            .ok()?,
        guards_form(&view.guards, &zero).ok()?,
        vec![
            (sum_form(&code, &zero).ok()?, 1),
            (sum_form(&sum(0, &of_scale, &[]), &zero).ok()?, scale),
        ],
    ))
}

/// How the weight that `v` shows lies, `v` of numbers of `codec` over these two arrays; each item
/// reads all of it.
pub(super) fn reads(
    v: &ViewWire,
    items: &LinearWire,
    codec: &RegisteredSpecWire,
    (codes, scales): (&ProgramArrayWire, &ProgramArrayWire),
) -> Result<Blocks, Not> {
    // The codec's word for a scale as an f32.
    if codec.attributes[..] != [0] {
        return Err("codes with scales of a format that no array has");
    }
    if codes.element != Element::F8E4M3Fn || scales.element != Element::F32 {
        return Err("the array's elements are of another format");
    }
    let ([outputs, inputs], [a, s]) = (&codes.shape[..], &scales.shape[..]) else {
        return Err("codes or scales that are no matrix");
    };
    if *a == 0 || *s == 0 || !outputs.is_multiple_of(*a) || !inputs.is_multiple_of(*s) {
        return Err("a scale for a part of a block");
    }
    let lies = Blocks {
        blocks: [*a, *s],
        block: [outputs / a, inputs / s],
    };
    let one = v.write_units.is_empty() && number(&v.lane) == Some(0);
    let wanted = shown(&lies, items, Element::F32.bytes());
    if one && v.rank == v.bounds.len() as u64 && wanted == Some(form(v)?) {
        Ok(lies)
    } else {
        Err("a weight of codes that not every item reads whole, or with another scale for a code")
    }
}
