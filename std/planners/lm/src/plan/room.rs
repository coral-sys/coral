//! **Whether a kernel holds as many rows as a plan invocation of its class may have**, by what it
//! says of its buffers. A kernel is built for a number of rows, and one that was built for too few
//! is found here, by its name, while the plan is made. **Nothing rests on this**: it helps whoever
//! writes a catalog, and a kernel that it passes over is no worse off. The plan verifier checks the
//! outputs of every contract against what its launches write (`check_outputs`).
use coral_plan_schema::data::{CellWire, LinearWire, VarWire, ViewWire};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::BuiltWire;

/// A buffer that holds too few rows: its role, the rows that it holds, and the most rows that a
/// plan invocation has.
pub(super) struct TooFew {
    pub(super) role: String,
    pub(super) holds: u64,
    pub(super) most: u64,
}

/// The live count that bounds the rows of `v`, if nothing else does.
fn count(v: &ViewWire) -> Option<ParamIxWire> {
    match v.bounds.first()? {
        LinearWire {
            constant: 0,
            terms,
            stride_terms,
        } if stride_terms.is_empty() => match terms[..] {
            [(1, VarWire::Param(p))] => Some(p),
            _ => None,
        },
        _ => None,
    }
}

/// How many rows of cell `c` have their first number within `bytes` bytes. `None`, which passes the
/// cell over: a word of memory gives the row's place, the rows have no plain stride, or a term has
/// a negative factor.
fn rows(c: &CellWire, bytes: u64) -> Option<u64> {
    let at = &c.offset.linear;
    if !c.offset.words.is_empty()
        || !at.stride_terms.is_empty()
        || at.terms.iter().any(|(k, _)| *k < 0)
    {
        return None;
    }
    let stride = at
        .terms
        .iter()
        .filter(|(_, v)| *v == VarWire::Dim(0))
        .map(|(k, _)| k.unsigned_abs())
        .sum::<u64>();
    let first = u64::try_from(at.constant).ok()?.checked_add(c.width)?;
    let behind = bytes
        .checked_sub(first)
        .map_or(Some(0), |left| left.checked_div(stride)?.checked_add(1));
    behind.filter(|_| stride > 0)
}

/// The first buffer of `k` that is too short for an input or an output. `most` lists the live
/// counts, each with the largest value that it has in a plan invocation of the class. The size of a
/// buffer is the one that the kernel states, before the frame extends it to its longest use.
pub(super) fn too_few(k: &BuiltWire, most: &[(ParamIxWire, u64)]) -> Option<TooFew> {
    let views = k
        .contract
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(k.contract.outputs.iter().map(|o| &o.view));
    views
        .filter_map(|v| Some((v, most.iter().find(|(p, _)| Some(*p) == count(v))?.1)))
        .find_map(|(v, most)| {
            v.cells.iter().find_map(|c| {
                let role = k.buffers.iter().find(|b| b.buffer == c.buffer)?;
                let holds = rows(c, role.bytes?).filter(|n| *n < most)?;
                Some(TooFew {
                    role: role.role.clone(),
                    holds,
                    most,
                })
            })
        })
}
