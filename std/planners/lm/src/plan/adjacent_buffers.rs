//! Places a value whose numbers have several cells, each in a buffer of its own. A kernel may, for
//! example, take a value's codes in one buffer and the scales of its blocks in another. In a plan
//! the value has one home, and its buffers lie there one right after the other, in the order of the
//! cells.
use super::frame::Home;
use super::visit;
use coral_plan_schema::data::ContractWire;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BufferRoleWire;
use std::collections::BTreeMap;

/// The contract's buffers that hold the earlier cells of the numbers whose later cell is in buffer
/// `b`, in the order of the cells. If several views name `b`, the one with the most earlier buffers
/// counts. Empty for a buffer of first cells.
pub(super) fn held_before(c: &ContractWire, b: BufferIxWire) -> Vec<BufferIxWire> {
    let views = c
        .inputs
        .iter()
        .map(|p| &p.view)
        .chain(c.outputs.iter().map(|o| &o.view));
    let before = views.filter_map(|v| {
        let of = visit::view_cells(v);
        let at = of.iter().position(|x| *x == b)?;
        Some(of[..at].to_vec())
    });
    before.max_by_key(Vec::len).unwrap_or_default()
}

/// The byte of `home` in the frame right after the buffers `before`. `all` lists the contract's
/// buffers, and `placed` has the places found so far. `None` if there is no such place: `home` is
/// not a [`Home::Value`], `before` is empty, the place of the first buffer in it is unknown, or the
/// size of one of them is.
pub(super) fn byte_after(
    before: &[BufferIxWire],
    all: &[BufferRoleWire],
    home: &Home,
    placed: &BTreeMap<u64, (BufferIxWire, u64)>,
) -> Option<u64> {
    let (_, first) = placed
        .get(&before.first()?.0)
        .filter(|_| matches!(home, Home::Value(..)))?;
    before.iter().try_fold(*first, |at, b| {
        let role = all.iter().find(|r| r.buffer == *b)?;
        at.checked_add(role.bytes?)
    })
}
