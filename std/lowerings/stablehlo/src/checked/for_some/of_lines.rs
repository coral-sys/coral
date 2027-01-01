//! **A value for some items that is made of rows which the text reads** ([`RunOfLines`]): the
//! node's operands are lists, of each item the last rows of its request, and the text reads them
//! for the rows that the list names alone.
//!
//! The note says that the text's row `k` is the operator of the lists that the read has for item
//! `which[k]` ([`super::super::of_lines`]). So the value is gathered from the operator's own value
//! for every item, if the read goes by the same list (`check_read_one`). And the node is that
//! value, if each operand of the contract's is the list of its item (`check_read_node`), which
//! [`super::super::read_lines`] asks of the port, of the store and of the tables.
use super::super::asked::No;
use super::super::held::{NodesAsked, PortAsked};
#[cfg(verus_keep_ghost)]
use super::super::held::*;
use super::super::last_rows::LastRowsNote;
use super::super::note::{LoweringNote, ModuleValues};
#[cfg(verus_keep_ghost)]
use super::super::note::all_hold;
#[cfg(verus_keep_ghost)]
use super::super::noted::*;
use super::super::of_lines::OfLinesNote;
#[cfg(verus_keep_ghost)]
use super::super::of_lines::{asked_runs, item_runs};
use super::super::read_lines::check_lines;
#[cfg(verus_keep_ghost)]
use super::super::kept_lines::operand_shown;
#[cfg(verus_keep_ghost)]
use super::super::unit::{is_listed_value, SeenAs};
use super::*;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{ops::*, wire::*};
#[cfg(verus_keep_ghost)]
use crate::meaning::RunStart;
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, for_some::*, last_rows::*, operators::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::ShapedOp;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::entry::BlockEntry;

verus! {

/// Whether the two notes are one.
fn same_read(a: &LastRowsNote, b: &LastRowsNote) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    let which = match (a.which, b.which) {
        (Some(x), Some(y)) => x.0 == y.0,
        (None, None) => true,
        _ => false,
    };
    which && a.rows == b.rows && a.asked == b.asked && a.requests == b.requests && a.listed
        == b.listed && a.page == b.page && a.lines == b.lines && a.wide == b.wide && a.places
        == b.places && a.starts.0 == b.starts.0 && a.lens.0 == b.lens.0 && a.lists.0 == b.lists.0
        && a.array.0 == b.array.0 && a.each_request.0 == b.each_request.0 && a.each_own.0
        == b.each_own.0 && a.request.0 == b.request.0 && a.own.0 == b.own.0 && a.line.0 == b.line.0
        && a.there.0 == b.there.0 && a.seen.0 == b.seen.0
}

/// The walk's value is made of the note's runs, and of nothing else.
pub(crate) open spec fn is_of_runs(s: ForSome, n: OfLinesNote) -> bool {
    &&& s.of is BlockEntry && n.of == s.of && n.words@ == s.words@
    &&& s.operands@.len() == n.runs@.len() && forall|a: int|
        0 <= a < n.runs@.len() ==> #[trigger] s.operands@[a] == SomeOperand::Read(
            RunOfLines { read: n.read, run: n.runs@[a] },
        )
}

/// Whether it is.
fn check_of_runs(s: &ForSome, n: &OfLinesNote) -> (r: Result<(), No>)
    ensures
        r is Ok ==> is_of_runs(*s, *n),
{
    let other = "a value whose note has other rows than the walk says";
    if !matches!(s.of, ProvedOperator::BlockEntry) || !matches!(n.of, ProvedOperator::BlockEntry)
        || !crate::builder::same_shape(&n.words, &s.words) || s.operands.len() != n.runs.len() {
        return Err(other);
    }
    let mut a: usize = 0;
    while a < s.operands.len()
        invariant
            a <= s.operands@.len() && s.operands@.len() == n.runs@.len(),
            forall|j: int|
                0 <= j < a ==> #[trigger] s.operands@[j] == SomeOperand::Read(
                    RunOfLines { read: n.read, run: n.runs@[j] },
                ),
        decreases s.operands@.len() - a,
    {
        let SomeOperand::Read(own) = &s.operands[a] else {
            return Err(other);
        };
        if !same_read(&own.read, &n.read) || own.run.0 != n.runs[a].0 || own.run.1 != n.runs[a].1 {
            return Err(other);
        }
        a += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- The value
/// **The text's lists are the items' by the list of the rows**: row `k` has what item `which[k]`
/// reads.
proof fn lemma_runs_gathered(
    n: LastRowsNote,
    f: ModuleValues,
    runs: Seq<(u64, u64)>,
    which: Val,
    items: int,
)
    requires
        n.which == Some(which),
    ensures
        all_gathered(
            asked_runs(n, f, runs),
            item_runs(n, f, runs),
            (f.m)(which),
            (n.asked as int, items),
        ),
{
    reveal(tensors_at);
    let (xs, all, list) = (asked_runs(n, f, runs), item_runs(n, f, runs), (f.m)(which));
    let of = (n.asked as int, items);
    assert forall|a: int| 0 <= a < xs.len() implies operand_gathered(
        #[trigger] xs[a],
        all[a],
        list,
        of,
    ) by {
        reveal(operand_gathered);
        reveal(entry_is);
        assert forall|w: RunStart, c: int, k: int, i: int|
            w.exact && 0 <= c < w.chips && 0 <= k < of.0 && 0 <= i < of.1 && #[trigger] entry_is(
                list,
                w,
                c,
                (k, i),
            ) && tensors_at(all[a], w, c, i) is Some implies tensors_at(xs[a], w, c, k)
            == tensors_at(all[a], w, c, i) by {
            assert(index_at(list(w), c, k) == (list(w).at)(c, seq![k]));
            assert(n.row_for(f, (w, c, k)) == i);
        }
    }
    reveal(all_gathered);
}

/// What such a value is made of, to every item.
proof fn lemma_runs_full(some: Seq<ForSome>, f: ModuleValues, n: int, own: OfLinesNote)
    requires
        0 <= n < some.len() && is_of_runs(some[n], own),
    ensures
        goes_back(some, n) && all_full(some, f, n) == item_runs(own.read, f, own.runs@),
        joins_of(some[n]) is None,
{
    let (all, runs) = (all_full(some, f, n), item_runs(own.read, f, own.runs@));
    assert forall|a: int| 0 <= a < all.len() implies all[a] == runs[a] by {
        assert(some[n].operands@[a] == SomeOperand::Read(
            RunOfLines { read: own.read, run: own.runs@[a] },
        ));
    }
    assert(all =~= runs);
    assert(joins_of(some[n]) is None) by {
        if some[n].operands@.len() == 1 {
            assert(some[n].operands@[0] is Read);
        }
    }
    assert forall|a: int| 0 <= a < some[n].operands@.len() implies (
    #[trigger] some[n].operands@[a] matches SomeOperand::Same(j) ==> j < n) by {
        assert(some[n].operands@[a] is Read);
    }
}

/// **Whether value `n` of the walk's list is what it says**, by a note of read rows.
pub(crate) fn check_read_one(
    f: Ghost<ModuleValues>,
    some: &[ForSome],
    n: usize,
    (own, listed): (&OfLinesNote, Option<u64>),
) -> (r: Result<(), No>)
    requires
        n < some@.len() && own.holds(f@),
        listed matches Some(k) ==> f@.has(some@[n as int].which) && f@.ty(
            some@[n as int].which,
        ).shape == seq![k],
    ensures
        r is Ok ==> super::rows::some_right(some@, f@, n as int),
{
    let s = &some[n];
    if own.value.0 != s.value.0 {
        return Err("a note of another value");
    }
    check_of_runs(s, own)?;
    match long_of(s.of, &s.words) {
        Some(long) if long == s.long => {},
        _ => return Err("a value for some items of another length"),
    }
    let other = "rows that are read by another list than the value's";
    match own.read.which {
        Some(which) if which.0 == s.which.0 => {},
        _ => return Err(other),
    }
    match listed {
        Some(k) if k == own.read.asked => {},
        _ => return Err(other),
    }
    proof {
        let (g, w, rows) = (f@, attr_words(s.words@), own.read.asked as int);
        reveal(OfLinesNote::holds);
        lemma_runs_full(some@, g, n as int, *own);
        lemma_runs_gathered(own.read, g, own.runs@, s.which, s.items as int);
        lemma_full_is(some@, g, n as int);
        let (xs, all) = (asked_runs(own.read, g, own.runs@), item_runs(own.read, g, own.runs@));
        assert(lowers::<ShapedOp<BlockEntry>>(w, rows, xs, (g.m)(s.value)));
        lemma_made_for_some::<ShapedOp<BlockEntry>>(
            w,
            (xs, all),
            (g.m)(s.which),
            (rows, s.items),
            s.long as nat,
            (g.m)(s.value),
        );
        reveal(super::rows::some_right);
    }
    Ok(())
}

// ---------------------------------------------------------------- The node
/// **A node whose operands are these lists is the operator's value for every item.**
proof fn lemma_read_node(x: NodesAsked<'_>, asks: Seq<PortAsked>, b: int, n: SomeSeen)
    requires
        x.right() && 0 <= b < x.who.nodes@.len() && x.who.nodes@[b].at.of == SeenAs::ForSome(n),
        x.who.nodes@[b].note >= x.f.noted().len() && is_listed_value(*x.who, n),
        ({
            let (s, f) = (x.who.some@[n.by as int], x.f.values());
            let (w, all) = (attr_words(s.words@), all_full(x.who.some@, f, n.by as int));
            &&& goes_back(x.who.some@, n.by as int) && s.of is BlockEntry && 0 < n.long
            &&& joins_of(s) is None
            &&& head_right(x.held(), b, s.of, s.words@, n.items)
            &&& has_length(s.of, w, n.long as nat)
            &&& all.len() == x.asked.contract.body@[b].args@.len()
            &&& forall|a: int|
                0 <= a < all.len() ==> operand_shown(x.held(), b, a, #[trigger] all[a])
        }),
    ensures
        node_right(x.held(), asks, b),
{
    reveal(ProvedOperator::stands);
    let (h, f, s) = (x.held(), x.f.values(), x.who.some@[n.by as int]);
    let (w, all) = (attr_words(s.words@), all_full(x.who.some@, f, n.by as int));
    let to = rows_of(n.items, n.long as nat);
    reveal(node_right);
    lemma_full_is(x.who.some@, f, n.by as int);
    lemma_exact_lowers::<ShapedOp<BlockEntry>>(w, all, n.items, n.long as nat);
    assert forall|u: Lowered| #[trigger] h.given(u, asks, b) implies u.node_owed(b) && gives_on(
        h,
        u,
        b,
    ) by {
        assert(h.is_unit(u)) by {
            reveal(HeldAgainst::given);
        }
        lemma_unit(h, u);
        reveal(head_right);
        assert(u.k.body[b] == read_body_node(h.c.body@[b]));
        assert(u.nodes[b].m == exact_rows::<ShapedOp<BlockEntry>>(w, all, to));
        assert forall|a: int| 0 <= a < all.len() implies #[trigger] u.operand_is(b, a, all[a]) by {
            assert(operand_shown(h, b, a, all[a]));
            reveal(operand_shown);
        }
        assert(stands_for::<ShapedOp<BlockEntry>>(u.sem.policy, u.k.body[b].op, w));
        lemma_is_operator::<ShapedOp<BlockEntry>>(u.sem, u.k.body[b].op, w);
        lemma_has_shape(u, b, n.items as int, to);
        lemma_node::<ShapedOp<BlockEntry>>(u, b, w, n.items as int, all);
    }
}

/// **Whether node `b` is the operator of what each item reads**, as the walk's list says: each
/// operand of the contract's is the list of the note's run ([`check_lines`]).
pub(crate) fn check_read_node(
    x: NodesAsked<'_>,
    b: usize,
    n: SomeSeen,
    asks: Ghost<Seq<PortAsked>>,
) -> (r: Result<(), No>)
    requires
        x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].at.of == SeenAs::ForSome(n),
        x.who.nodes@[b as int].note >= x.f.noted().len() && is_listed_value(*x.who, n),
        x.who.nodes@[b as int].chip < x.f.it().chips && 0 < n.long,
        ({
            let s = x.who.some@[n.by as int];
            &&& head_right(x.held(), b as int, s.of, s.words@, n.items)
            &&& has_length(s.of, attr_words(s.words@), n.long as nat)
            &&& s.operands@.len() == x.asked.contract.body@[b as int].args@.len()
        }),
    ensures
        r is Ok ==> node_right(x.held(), asks@, b as int),
{
    let s = &x.who.some[n.by];
    let notes = x.f.notes();
    let other = "a value of read rows without a note of them";
    if s.note >= notes.len() {
        return Err(other);
    }
    let LoweringNote::OfLines(own) = &notes[s.note] else {
        return Err(other);
    };
    check_of_runs(s, own)?;
    let ghost f = x.f.values();
    let ghost all = item_runs(own.read, f, own.runs@);
    proof {
        reveal(all_hold);
        assert(notes@[s.note as int].holds(f));
        reveal(LoweringNote::holds);
        reveal(OfLinesNote::holds);
        lemma_runs_full(x.who.some@, f, n.by as int, *own);
    }
    let mut a: usize = 0;
    while a < own.runs.len()
        invariant
            x.right() && b < x.who.nodes@.len() && x.who.nodes@[b as int].chip < x.f.it().chips,
            a <= own.runs@.len() && own.runs@.len() == x.asked.contract.body@[b as int].args@.len(),
            f == x.f.values() && own.read.holds(f) && all == item_runs(own.read, f, own.runs@),
            forall|k: int| 0 <= k < a ==> operand_shown(x.held(), b as int, k, #[trigger] all[k]),
        decreases own.runs@.len() - a,
    {
        check_lines(x, (b, a), &own.read, own.runs[a])?;
        assert(operand_shown(x.held(), b as int, a as int, all[a as int]));
        a += 1;
    }
    proof {
        lemma_read_node(x, asks@, b as int, n);
    }
    Ok(())
}

} // verus!
