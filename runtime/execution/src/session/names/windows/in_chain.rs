//! **Members that are in a request's chain**: parts of two proofs of [`super`], each a lemma of its
//! own so that its cost does not depend on the proof around it. For `lemma_kept_use`: the batched
//! request of an item whose port reads kept values, and the key of a member for each of the two
//! ways to read them. For `lemma_chain_exact`, where steps end a block each: the steps of the
//! graph's window, and the port's members.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        reason = "a proof-only file: plain cargo erases what reads them"
    )
)]
use super::*;

verus! {

/// The batched request of item `i`, and which step of the request's chain it runs, if port `p`
/// reads kept values.
pub(super) proof fn lemma_kept_row(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    i: int,
    p: int,
    r: PortReach,
) -> (at: (int, int))
    requires
        given(x, rec, n),
        of_tokens(rec.kind),
        0 <= i < x.items() && 0 <= p < x.contract.inputs.len(),
        r is Chain || r is Window || r is Earlier,
        keyed(x, n, p, r),
    ensures
        ({
            let b = rec.kind->Tokens_0.den();
            &&& 0 <= at.0 < b.len() && 0 <= at.1 < b[at.0].chain.len() && b[at.0].wf()
            &&& x.step(i) == Some(b[at.0].chain[at.1]) && pin_at(x, p, i, at.0, at.1 + 1)
                && !of_piece(x, p)
            &&& rec.kind->Tokens_0.wf() && rows_named(x.names, b)
        }),
{
    assert(x.step(i) is Some);
    let own = lemma_item_key(x, i);
    lemma_tokens_named(rec.sub, rec.record, rec.kind->Tokens_0, rec.prev);
    lemma_range_key(x.binding.item_group, x.binding.item_index);
    let at = lemma_batch_token_of_item(x, rec.kind, i, own);
    assert(pin_at(x, p, i, at.0, at.1 + 1) && !of_piece(x, p)) by {
        assert(x.binding.inputs[p] == x.binding.inputs[p]);
    }
    rec.kind->Tokens_0.lemma_batch();
    assert(rec.kind->Tokens_0.den()[at.0].wf());
    at
}

/// The key of member `ipj.2` of a port `ipj.1` that reads the last steps up to its item's: it
/// counts from the first of them.
pub(super) proof fn lemma_window_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    ipj: (int, int, int),
    r: PortReach,
    at: (int, int),
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        of_tokens(rec.kind) && rec.kind->Tokens_0.wf() && rows_named(
            x.names,
            rec.kind->Tokens_0.den(),
        ),
        0 <= ipj.0 < x.items() && 0 <= ipj.1 < x.contract.inputs.len() && 0 <= ipj.2 < count_of(
            x,
            ipj.1,
            ipj.0,
        ),
        r is Window,
        keyed(x, n, ipj.1, r),
        0 <= at.0 < rec.kind->Tokens_0.den().len() && 0 <= at.1
            < rec.kind->Tokens_0.den()[at.0].chain.len(),
        rec.kind->Tokens_0.den()[at.0].wf() && pin_at(x, ipj.1, ipj.0, at.0, at.1 + 1) && !of_piece(
            x,
            ipj.1,
        ),
    ensures
        member_key(x, ipj.1, ipj.0, ipj.2, k),
        k.group >= 0,
{
    let (b, (i, p, j)) = (rec.kind->Tokens_0.den(), ipj);
    assert(last_members(x.memory, x.args, x.contract.inputs[p], x.binding.inputs[p], i));
    let first = lemma_last_from(x, p, i, at, r->Window_window as int);
    lemma_position_names_step(b, StepId(0), at.0, first + j);
    lemma_rows_named(x.names, b, ItemKey { group: at.0, index: first + j });
    lemma_last_member(x, p, (i, j), at.0, first);
    ItemKey { group: at.0, index: first + j }
}

/// The key of member `ipj.2` of a port `ipj.1` that reads one step of each block: the last step of
/// the member's block.
pub(super) proof fn lemma_block_use(
    x: NamedUnit,
    rec: InvocationWithGraph,
    n: KeyParts,
    ipj: (int, int, int),
    r: PortReach,
    at: (int, int),
) -> (k: ItemKey)
    requires
        given(x, rec, n),
        of_tokens(rec.kind) && rec.kind->Tokens_0.wf() && rows_named(
            x.names,
            rec.kind->Tokens_0.den(),
        ),
        0 <= ipj.0 < x.items() && 0 <= ipj.1 < x.contract.inputs.len() && 0 <= ipj.2 < count_of(
            x,
            ipj.1,
            ipj.0,
        ),
        r is Chain,
        keyed(x, n, ipj.1, r),
        0 <= at.0 < rec.kind->Tokens_0.den().len() && 0 <= at.1
            < rec.kind->Tokens_0.den()[at.0].chain.len(),
        rec.kind->Tokens_0.den()[at.0].wf() && pin_at(x, ipj.1, ipj.0, at.0, at.1 + 1) && !of_piece(
            x,
            ipj.1,
        ),
    ensures
        member_key(x, ipj.1, ipj.0, ipj.2, k),
        k.group >= 0,
{
    let (b, (i, p, j)) = (rec.kind->Tokens_0.den(), ipj);
    let block = r->Chain_block as int;
    lemma_members_end(x.binding.inputs[p].index, block, at.1 + 1);
    let y = closing_place(block, j);
    lemma_position_names_step(b, StepId(0), at.0, y);
    lemma_rows_named(x.names, b, ItemKey { group: at.0, index: y });
    lemma_pinned_member(x, p, block, (i, j), at.0, at.1 + 1);
    ItemKey { group: at.0, index: y }
}

/// The steps that window `w` takes up to position `k` of the chain `c`: those that each end a block
/// of `block`.
pub(in crate::session::names) proof fn lemma_ends_window(
    d: StepGraph,
    c: Seq<StepId>,
    k: int,
    w: DepWindow,
    block: u64,
)
    requires
        0 <= k < c.len() && is_chain_to(d, c.last(), w.edge, c),
        w.lo == 0 && w.hi is None && takes_ends(w.pick, block),
    ensures
        block >= 1,
        window_steps(d, c[k], w).len() == (k + 1) / (block as int),
        forall|j: int|
            0 <= j < (k + 1) / (block as int) ==> #[trigger] window_steps(d, c[k], w)[j]
                == c[closing_place(block as int, j)],
{
    let (c1, n) = (c.take(k + 1), block as int);
    lemma_chain_take(d, c.last(), w.edge, c, k);
    assert(c1.last() == c[k]);
    lemma_taken_ends(d, c1, w, block);
    assert forall|j: int| 0 <= j < (k + 1) / n implies #[trigger] window_steps(d, c[k], w)[j]
        == c[closing_place(n, j)] by {
        lemma_closed_below(n, k + 1, j);
        vstd::arithmetic::mul::lemma_mul_nonnegative(n, j);
        assert(window_steps(d, c[k], w)[j] == c1[closing_place(n, j)]);
    }
}

/// The members of port `at.1` at item `at.0`, pinned to batched request `s.0` up to position `s.1`
/// of its chain, if each member names the end of a block: the steps `c` at these positions.
pub(super) proof fn lemma_ends_members(
    x: NamedUnit,
    b: Seq<BatchedRequest>,
    at: (int, int),
    s: (int, int),
    block: int,
    c: Seq<StepId>,
)
    requires
        is_var(x.binding.inputs[at.1].group, Var::Dim(DimId(3))) && block_end(
            x.binding.inputs[at.1].index,
            block,
        ) && block >= 1,
        x.binding.inputs[at.1].pin.get() is Some,
        rows_named(x.names, b),
        0 <= s.0 < b.len() && 0 <= s.1 < b[s.0].chain.len(),
        b[s.0].wf(),
        pin_at(x, at.1, at.0, s.0, s.1 + 1),
        c.len() == (s.1 + 1) / block,
        forall|j: int|
            0 <= j < (s.1 + 1) / block ==> #[trigger] c[j] == b[s.0].chain[closing_place(block, j)],
    ensures
        members_are(x, at.0, at.1, c),
{
    let (i, p) = at;
    assert forall|j: int| 0 <= j < c.len() implies #[trigger] member_of(x, p, i, j) == Some(
        ValueId { step: c[j], node: x.binding.inputs[p].node },
    ) by {
        lemma_closed_below(block, s.1 + 1, j);
        vstd::arithmetic::mul::lemma_mul_nonnegative(block, j);
        lemma_end_member(x, b, p, block, (i, j), s.0, s.1 + 1);
    }
    reveal(members_are);
}

} // verus!
