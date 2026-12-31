//! **A port that reads every position of its request before the batch token's own**
//! (`PortReach::Earlier`): its members are the steps of the request's chain ahead of the batch
//! token's, first to last. A batch token at the chain's first position has none.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::exact::{lemma_end_member, lemma_members_exact_at};
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{chain_window, lemma_window_chain};

verus! {

/// The steps that window `w` takes before position `k` of the chain `c`: all of them, in order.
proof fn lemma_earlier_window(d: StepGraph, c: Seq<StepId>, k: int, w: DepWindow)
    requires
        0 <= k < c.len() && is_chain_to(d, c.last(), w.edge, c),
        w.lo == 1 && w.hi is None && w.pick is Each,
    ensures
        window_steps(d, c[k], w) == c.take(k),
{
    let c1 = c.take(k + 1);
    lemma_chain_take(d, c.last(), w.edge, c, k);
    assert(c1.last() == c[k]);
    lemma_window_chain(d, c[k], w, c1);
    assert(chain_window(c1, w) =~= c.take(k));
}

/// The port has at item `i`, at position `at.1` of the chain of batched request `at.0`, exactly the
/// members of such a window.
pub(super) proof fn lemma_earlier_exact(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    i: int,
    p: int,
    at: (int, int),
    gi: Input,
)
    requires
        is_var(x.binding.inputs[p].group, Var::Dim(DimId(3))) && block_end(
            x.binding.inputs[p].index,
            1,
        ) && before_own(x.contract.inputs[p].members),
        x.binding.inputs[p].pin.get() is Some,
        rows_named(x.names, b),
        0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].chain.len(),
        b[at.0].wf(),
        pin_at(x, p, i, at.0, at.1 + 1),
        gi.window.lo == 1 && gi.window.hi is None && gi.window.pick is Each,
        is_chain_to(x.world.step_graph, b[at.0].chain.last(), gi.window.edge, b[at.0].chain),
        gi.source == x.binding.inputs[p].node,
    ensures
        exact_at(x, i, p, b[at.0].chain[at.1], gi),
{
    let c = b[at.0].chain;
    let ws = c.take(at.1);
    lemma_earlier_window(x.world.step_graph, c, at.1, gi.window);
    assert(!by_blocks(x.binding.inputs[p].index) && !of_piece(x, p));
    assert forall|j: int| 0 <= j < ws.len() implies #[trigger] member_of(x, p, i, j) == Some(
        ValueId { step: ws[j], node: x.binding.inputs[p].node },
    ) by {
        assert(closing_place(1, j) == j);
        lemma_end_member(x, b, p, 1, (i, j), at.0, at.1 + 1);
    }
    reveal(members_are);
    lemma_members_exact_at(x, i, p, c[at.1], gi, ws);
}

/// The key of member `ipj.2` of such a port `ipj.1`: that position of the item's request.
pub(super) proof fn lemma_earlier_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    ipj: (int, int, int),
    at: (int, int),
) -> (k: ItemKey)
    requires
        of_tokens(rec.kind) && rec.kind->Tokens_0.wf() && rows_named(
            x.names,
            rec.kind->Tokens_0.den(),
        ),
        0 <= ipj.2 < count_of(x, ipj.1, ipj.0),
        keyed(x, n, ipj.1, PortReach::Earlier),
        0 <= at.0 < rec.kind->Tokens_0.den().len() && 0 <= at.1
            < rec.kind->Tokens_0.den()[at.0].chain.len(),
        rec.kind->Tokens_0.den()[at.0].wf() && pin_at(x, ipj.1, ipj.0, at.0, at.1 + 1),
    ensures
        member_key(x, ipj.1, ipj.0, ipj.2, k),
        k.group >= 0,
        older_key(x, rec.kind, k),
{
    let (b, (i, p, j)) = (rec.kind->Tokens_0.den(), ipj);
    assert(!by_blocks(x.binding.inputs[p].index) && !of_piece(x, p));
    assert(j < at.1 && closing_place(1, j) == j);
    lemma_position_names_step(b, StepId(0), at.0, j);
    lemma_rows_named(x.names, b, ItemKey { group: at.0, index: j });
    lemma_pinned_member(x, p, 1, (i, j), at.0, at.1 + 1);
    ItemKey { group: at.0, index: j }
}

} // verus!
