//! **Which entries of a table are surely truth values.** A choice is written out only if the value
//! that it is made by is one. Each entry is asked once, however many choices read it.
#[cfg(verus_keep_ghost)]
use crate::leaves::lemma_parts_before_it;
use crate::kept::is_among;
use crate::lines::*;
#[cfg(verus_keep_ghost)]
use crate::number::*;
#[cfg(verus_keep_ghost)]
use crate::number_laws::*;
#[cfg(verus_keep_ghost)]
use crate::steps::*;
#[cfg(verus_keep_ghost)]
use crate::table::*;
#[cfg(verus_keep_ghost)]
use crate::value::*;
use crate::walk::*;
use crate::written::*;
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// **Entry `n` is surely a whole number**, and no float's bits, so that a choice by it is known.
/// Every operation gives one but an addition and a cast of bits; a choice does if both of its sides
/// do. Of a leaf nothing is known.
pub(crate) open(crate) spec fn is_truth(all: Seq<TableEntry>, n: int) -> bool
    decreases n,
{
    &&& 0 <= n < all.len() && all[n].element is Bool
    &&& match all[n].what {
        EntryOp::Select(_, y, z) => y < n && z < n && is_truth(all, y as int) && is_truth(
            all,
            z as int,
        ),
        EntryOp::Binary(op, _, _) => !(op is Add),
        EntryOp::Compare(..)
        | EntryOp::IsFinite(_)
        | EntryOp::Constant(_)
        | EntryOp::Count(_)
        | EntryOp::Chip
        | EntryOp::Convert(_)
        | EntryOp::Unary(..) => true,
        _ => false,
    }
}

/// Then it is one in every run.
pub(crate) proof fn lemma_truth(w: WalkContext, n: int, s: RunInputs, at: Seq<int>)
    requires
        w.ok() && is_truth(w.b.entries@, n),
    ensures
        w.parts(s)(n, at) is Int,
    decreases n,
{
    reveal(entry_worth);
    reveal(exact_of);
    reveal(full);
    lemma_asked_runs(w);
    let (all, named, ls) = (w.b.entries@, w.b.named@, own_leaves(w.t, s));
    let (e, f) = (all[n], parts_before(all, named, s, ls, n));
    lemma_worth(all, named, s, ls, n, at);
    lemma_types();
    reveal(said);
    reveal(crate::number::is_of_type);
    reveal(truth);
    match e.what {
        EntryOp::Select(_, y, z) => {
            lemma_truth(w, y as int, s, at);
            lemma_truth(w, z as int, s, at);
            lemma_part(all, named, s, ls, n, y as int, at);
            lemma_part(all, named, s, ls, n, z as int, at);
            reveal(chosen);
        },
        EntryOp::Binary(..) => {
            reveal(two);
            reveal(two_wholes);
            reveal(two_reals);
            reveal(bits_and_whole);
            reveal(whole);
        },
        EntryOp::Unary(..) => {
            reveal(one);
            reveal(whole);
            reveal(logarithm);
        },
        EntryOp::Convert(_) | EntryOp::Count(_) => {
            reveal(converted);
        },
        EntryOp::Constant(_) => {
            reveal(constant);
            reveal(whole);
        },
        _ => {
            reveal(compared);
        },
    }
}

/// Each of these entries is surely a truth value.
spec fn all_truths(all: Seq<TableEntry>, known: Seq<usize>) -> bool {
    forall|k: int| 0 <= k < known.len() ==> is_truth(all, #[trigger] known[k] as int)
}

/// One more is one of them.
proof fn lemma_one_more_truth(all: Seq<TableEntry>, known: Seq<usize>, n: usize)
    requires
        all_truths(all, known) && is_truth(all, n as int),
    ensures
        all_truths(all, known.push(n)),
{
    let more = known.push(n);
    assert forall|k: int| 0 <= k < more.len() implies is_truth(all, #[trigger] more[k] as int) by {
        if k < known.len() {
            assert(more[k] == known[k]);
        }
    }
}

/// Whether entry `n` is surely a truth value (`is_truth`), asked of the table.
pub(crate) fn is_sure(table: &EntryTable, n: usize) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
    ensures
        r ==> is_truth(table.entries@, n as int),
{
    let mut known: Vec<usize> = Vec::new();
    sure_once(table, n, &mut known)
}

/// The same, where each entry is asked once: those that are surely truth values stand in `known`,
/// and the first one that is not ends it all.
fn sure_once(table: &EntryTable, n: usize, known: &mut Vec<usize>) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
        all_truths(table.entries@, old(known)@),
    ensures
        r ==> is_truth(table.entries@, n as int),
        all_truths(table.entries@, final(known)@),
    decreases n, 1int,
{
    if is_among(known, n) {
        return true;
    }
    let sure = sure_new(table, n, known);
    if sure {
        proof {
            lemma_one_more_truth(table.entries@, known@, n);
        }
        known.push(n);
    }
    sure
}

/// The same of an entry that is not in the list.
fn sure_new(table: &EntryTable, n: usize, known: &mut Vec<usize>) -> (r: bool)
    requires
        in_order(table.entries@, table.named@) && n < table.entries@.len(),
        all_truths(table.entries@, old(known)@),
    ensures
        r ==> is_truth(table.entries@, n as int),
        all_truths(table.entries@, final(known)@),
    decreases n, 0int,
{
    reveal(parts_stand);
    proof {
        lemma_parts_before_it(*table, n as int);
    }
    let e = &table.entries[n];
    if e.element != Element::Bool {
        return false;
    }
    match &e.what {
        EntryOp::Select(_, y, z) => sure_once(table, *y, known) && sure_once(table, *z, known),
        EntryOp::Binary(op, _, _) => !matches!(op, BinaryOp::Add),
        EntryOp::Compare(..)
        | EntryOp::IsFinite(_)
        | EntryOp::Constant(_)
        | EntryOp::Count(_)
        | EntryOp::Chip
        | EntryOp::Convert(_)
        | EntryOp::Unary(..) => true,
        _ => false,
    }
}

} // verus!
