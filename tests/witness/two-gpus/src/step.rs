//! The in-place all-reduce reads no index word, so its writes move no key and no count
//! (`lemma_reduce_words`).
use crate::model::*;
use crate::plain::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Index words
/// A term with no word reads no index word.
proof fn lemma_no_words(args: Args, pt: Point, l: Linear)
    ensures
        affine_reads(args, pt, aff(l, seq![])) == ISet::<Addr>::empty(),
{
    assert(affine_reads(args, pt, aff(l, seq![])) =~= ISet::empty());
}

/// A row view and an item key read no index word.
proof fn lemma_row_words(args: Args, r: nat, codec: CodecId, n: GraphNodeId)
    ensures
        view_words(args, row_view(r, codec), item_target(n)) == ISet::<Addr>::empty(),
{
    let (v, t) = (row_view(r, codec), item_target(n));
    lemma_row_view(r, codec);
    lemma_item_target(n);
    assert forall|x: Addr| !(#[trigger] view_words(args, v, t).contains(x)) by {
        assert forall|pt: Point|
            !(#[trigger] target_reads(args, pt, t).contains(x)) && !cells_reads(
                args,
                pt,
                v.cells,
            ).contains(x) && !cells_reads(args, pt, v.write_units).contains(x) && !guards_reads(
                args,
                pt,
                v.guards,
            ).contains(x) by {
            lemma_no_words(args, pt, row_offset());
        }
    }
    assert(view_words(args, v, t) =~= ISet::empty());
}

/// The contract's counts, keys and lengths read no index word.
proof fn lemma_reduce_count_words(m: Mem, args: Args, codec: CodecId)
    ensures
        unit_index_words(m, args, reduce_contract(codec), reduce_binding()) == ISet::<
            Addr,
        >::empty(),
{
    lemma_no_pin();
    lemma_reduce_contract(codec);
    lemma_reduce_bound();
    lemma_item_target(n_sum());
    lemma_counts_no_index_words(m, args, reduce_contract(codec), reduce_binding());
}

/// The all-reduce reads no index word, so writing in place moves no key and no count.
// verus-lint: allow(spinoff-prover-cap): rlimit 768k -> 202k with the spinoff; without its hides it costs 1364k
#[verifier::spinoff_prover]
pub proof fn lemma_reduce_words(codec: CodecId, ev: UnitEvent)
    ensures
        words_stable(reduce_contract(codec), reduce_binding(), ev),
{
    hide(view_words);
    hide(unit_index_words);
    hide(views_write_bytes);
    lemma_reduce_contract(codec);
    lemma_reduce_bound();
    lemma_row_words(ev.args, 0, codec, n_part(0));
    lemma_row_words(ev.args, 1, codec, n_part(1));
    lemma_row_words(ev.args, 0, codec, n_sum());
    lemma_row_words(ev.args, 1, codec, n_sum());
    lemma_reduce_count_words(entry(ev), ev.args, codec);
}

} // verus!
