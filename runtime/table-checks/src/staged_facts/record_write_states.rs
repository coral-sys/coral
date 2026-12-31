//! **Where each store's words about the batched requests go in a record's inbox block**
//! (`StateWritePlan`). For every request of the plan's class these are the unit and the cell that
//! it reads, whether there is anything to read, and the units that it writes; and where each
//! request's steps start, if the plan has such a table. Where each table goes is proved at verified
//! startup (`states_for`), and `kept_block::units` writes them.
use super::record_check::InboxPart;
use super::record_states::StoreTables;
#[cfg(verus_keep_ghost)]
use super::record_writer::placed;
use super::record_writer::{place, WriterFault};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// Where the words of one store go. Each `_at` is a byte of the block.
#[derive(Clone, Copy)]
pub struct StateWritePlan {
    /// The store, by its place in the list of stores.
    pub store: usize,
    /// The first byte of the `rows` units that are read.
    pub from_at: usize,
    /// The first byte of the units that are written, `keeps` for each request. A plan with states
    /// on the way has them in two parts (`record_states::word_place`).
    pub to_at: usize,
    /// The first byte of the `rows` cells that are read, if the plan has that table.
    pub cell_at: Option<usize>,
    /// The kind of the words of these three tables.
    pub kind: WordKindData,
    /// The first byte of the `rows` words that say whether there is anything to read.
    pub has_at: usize,
    /// Their kind.
    pub has_kind: WordKindData,
    /// The first byte of the `rows + 1` starts and their kind, if the plan has that table.
    pub starts_at: Option<(usize, WordKindData)>,
    /// The first byte of the `rows + 1` words that name the batch tokens before which the requests
    /// leave a state on the way, and their kind, if the plan has that table.
    pub cut_at: Option<(usize, WordKindData)>,
    /// The batched requests of the class.
    pub requests: u32,
    /// How many units each request writes.
    pub keeps: u32,
}

/// A store whose requests write the unit that they read, both given by one table of the block: its
/// kernels work in place.
// verus-lint: allow(no-new-open-spec): two comparisons
pub open spec fn one_table(w: StateWritePlan) -> bool {
    w.keeps == 1 && w.from_at == w.to_at
}

impl StateWritePlan {
    /// Whether `one_table` holds.
    pub fn in_one_table(&self) -> (r: bool)
        ensures
            r == one_table(*self),
    {
        self.keeps == 1 && self.from_at == self.to_at
    }
}

/// `w` writes the words of the store's tables `t` where they lie, with their kinds and sizes.
#[verifier::opaque]
pub(super) open(super) spec fn state_for(
    w: StateWritePlan,
    t: StoreTables,
    parts: Seq<InboxPart>,
) -> bool {
    let (x, n) = (t.inbox, t.inbox.requests as int);
    &&& w.kind == x.kind && w.has_kind == x.has_kind && w.requests == x.requests && w.keeps
        == x.keeps
    &&& placed(parts, x.from, x.kind, n, w.from_at as int) && placed(
        parts,
        x.has,
        x.has_kind,
        n,
        w.has_at as int,
    )
    &&& placed(parts, x.to, x.kind, n * x.keeps, w.to_at as int)
    &&& word_for(w.cell_at, x.cell, (x.kind, n), parts)
    &&& starts_for(w.starts_at, t.starts, n + 1, parts) && starts_for(w.cut_at, x.cut, n + 1, parts)
}

/// A table that a store may lack, of `x.1` words of kind `x.0`: if the plan has it, the writer has
/// it at the same place, and otherwise the writer has none.
pub(super) open(super) spec fn word_for(
    w: Option<usize>,
    t: Option<TableAt>,
    x: (WordKindData, int),
    parts: Seq<InboxPart>,
) -> bool {
    match (w, t) {
        (None, None) => true,
        (Some(at), Some(t)) => placed(parts, t, x.0, x.1, at as int),
        _ => false,
    }
}

/// The same for a table of `n` words that has a kind of its own: the starts, or the words of the
/// states on the way.
pub(super) open(super) spec fn starts_for(
    w: Option<(usize, WordKindData)>,
    t: Option<(TableAt, WordKindData)>,
    n: int,
    parts: Seq<InboxPart>,
) -> bool {
    match (w, t) {
        (None, None) => true,
        (Some(w), Some(t)) => w.1 == t.1 && placed(parts, t.0, t.1, n, w.0 as int),
        _ => false,
    }
}

/// Some writer of `ws` is of store `g`.
#[verifier::opaque]
pub(super) open(super) spec fn has_state_plan_for(ws: Seq<StateWritePlan>, g: int) -> bool {
    exists|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).store == g
}

/// The writers `ws` are those of the first `n` stores: each belongs to a store that the plan has
/// and writes where that store's tables lie, and each such store has a writer.
#[verifier::opaque]
pub(super) open(super) spec fn states_for(
    ws: Seq<StateWritePlan>,
    at: Seq<Option<StoreTables>>,
    parts: Seq<InboxPart>,
    n: int,
) -> bool {
    &&& forall|i: int|
        0 <= i < ws.len() ==> (#[trigger] ws[i]).store < n && at[ws[i].store as int] is Some
            && state_for(ws[i], at[ws[i].store as int]->Some_0, parts)
    &&& forall|g: int| 0 <= g < n && #[trigger] at[g] is Some ==> has_state_plan_for(ws, g)
}

/// Adds one writer, that of store `n`.
proof fn lemma_one_state(
    ws: Seq<StateWritePlan>,
    w: StateWritePlan,
    at: Seq<Option<StoreTables>>,
    parts: Seq<InboxPart>,
    n: int,
)
    requires
        states_for(ws, at, parts, n),
        w.store == n && 0 <= n < at.len() && at[n] is Some && state_for(w, at[n]->Some_0, parts),
    ensures
        states_for(ws.push(w), at, parts, n + 1),
{
    reveal(states_for);
    reveal(has_state_plan_for);
    let all = ws.push(w);
    assert(all[ws.len() as int] == w);
    assert forall|g: int| 0 <= g < n + 1 && #[trigger] at[g] is Some implies has_state_plan_for(
        all,
        g,
    ) by {
        if g < n {
            assert(has_state_plan_for(ws, g));
            let i = choose|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).store == g;
            assert(all[i].store == g);
        }
    }
}

/// Makes the writers of the stores that the plan has. Refused by name: a table that does not lie
/// inside a part of the block.
pub(super) fn open_states_plan(parts: &[InboxPart], recurrent_states: &[Option<StoreTables>]) -> (r:
    Result<Vec<StateWritePlan>, WriterFault>)
    ensures
        r matches Ok(ws) ==> states_for(
            ws@,
            recurrent_states@,
            parts@,
            recurrent_states@.len() as int,
        ),
{
    let mut plans: Vec<StateWritePlan> = Vec::new();
    let mut store: usize = 0;
    proof {
        reveal(states_for);
    }
    while store < recurrent_states.len()
        invariant
            store <= recurrent_states@.len(),
            states_for(plans@, recurrent_states@, parts@, store as int),
        decreases recurrent_states@.len() - store,
    {
        if let Some(t) = &recurrent_states[store] {
            let (x, n) = (&t.inbox, t.inbox.requests as u64);
            let starts_at = match &t.starts {
                Some(s) => Some((place(parts, s.0, s.1, n + 1)?, s.1)),
                None => None,
            };
            let cut_at = match &x.cut {
                Some(s) => Some((place(parts, s.0, s.1, n + 1)?, s.1)),
                None => None,
            };
            // No part of the block has room for so many words.
            let Some(units) = n.checked_mul(x.keeps as u64) else {
                return Err(WriterFault::Outside { buffer: BufferIx(x.to.buf) });
            };
            let cell_at = match x.cell {
                Some(c) => Some(place(parts, c, x.kind, n)?),
                None => None,
            };
            let w = StateWritePlan {
                store,
                from_at: place(parts, x.from, x.kind, n)?,
                to_at: place(parts, x.to, x.kind, units)?,
                cell_at,
                kind: x.kind,
                has_at: place(parts, x.has, x.has_kind, n)?,
                has_kind: x.has_kind,
                starts_at,
                cut_at,
                requests: x.requests,
                keeps: x.keeps,
            };
            proof {
                assert(state_for(w, recurrent_states@[store as int]->Some_0, parts@)) by {
                    reveal(state_for);
                }
                lemma_one_state(plans@, w, recurrent_states@, parts@, store as int);
            }
            plans.push(w);
        } else {
            proof {
                reveal(states_for);
            }
        }
        store += 1;
    }
    Ok(plans)
}

} // verus!
