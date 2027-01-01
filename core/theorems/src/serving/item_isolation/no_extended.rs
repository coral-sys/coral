//! **For a contract without an extended operand, item isolation says what it said when an item's
//! chain was a run of items**: those from the first that the item goes on from, one after the
//! other, up to the item itself.
//!
//! The premise speaks of the chain (`in_item_chain`) in four places: what an item reads
//! (`own_cells`), the words that say what it is (`own_index_words`), what the others hold
//! (`others_cells`) and which values are the item's (`item_vals`). Below stands each of the four
//! with a run of items in the chain's place, and `lemma_needs_without_extended` and
//! `lemma_values_without_extended` say that they are equal. So for such a contract, which is every
//! one whose operands are ports, body nodes and carry operands, the premise is neither weaker nor
//! stronger by one item.
//!
//! `gave_at` itself changed with the commit that wrote this paragraph, on main and here alike: it
//! asks what a kernel gave only of an item whose whole chain is whole (`item_chain_whole`),
//! whatever its operands are. That is no part of the word: it speaks of the chain, which is the
//! same by `lemma_needs_without_extended`, and `chain` says why it is asked so.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::{
    all_ports, in_item_chain, item_index_words_all, item_takes_from, item_vals, others_cells,
    own_cells, own_index_words, port_cells,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{Operand, carry_eval, entry, item_count};
use coral_spec::execution::kernel_contract::{KernelContract, UnitEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::affine_reads;
use coral_spec::execution::memory::{Addr, Args, Mem};
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Item `i` takes a value that the item before it computed.
#[verifier::opaque]
spec fn item_continues_previous(c: KernelContract, args: Args, m: Mem, i: int) -> bool {
    exists|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len()
            && match #[trigger] c.body[b].args[a] {
            Operand::Carry { init, cont, .. } => carry_eval(m, args, c, init, cont, i) matches Some(
                v,
            ) && v >= 0,
            Operand::Input(_) | Operand::Body(_) | Operand::Extended { .. } => false,
        }
}

/// The first of the items that item `i` goes on from, one after the other; `i` itself if it goes on
/// from none.
spec fn first_item_of_chain(c: KernelContract, args: Args, m: Mem, i: int) -> int
    decreases i,
{
    if i > 0 && item_continues_previous(c, args, m, i) {
        first_item_of_chain(c, args, m, i - 1)
    } else {
        i
    }
}

/// Item `j` is `i` or one that `i` goes on from.
spec fn in_run_of_items(c: KernelContract, args: Args, m: Mem, i: int, j: int) -> bool {
    first_item_of_chain(c, args, m, i) <= j <= i
}

/// `own_cells`, over the run of items.
#[verifier::opaque]
spec fn own_cells_of_run(c: KernelContract, args: Args, m: Mem, i: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|j: int|
                in_run_of_items(c, args, m, i, j) && #[trigger] port_cells(
                    c,
                    args,
                    m,
                    all_ports(c),
                    j,
                ).contains(x),
    )
}

/// `own_index_words`, over the run of items.
#[verifier::opaque]
spec fn own_index_words_of_run(c: KernelContract, args: Args, m: Mem, i: int) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            affine_reads(args, Seq::empty(), c.items).contains(x) || exists|j: int|
                in_run_of_items(c, args, m, i, j) && #[trigger] item_index_words_all(
                    c,
                    args,
                    j,
                ).contains(x),
    )
}

/// `others_cells`, over the run of items.
#[verifier::opaque]
spec fn others_cells_of_run(
    c: KernelContract,
    args: Args,
    m: Mem,
    places: ISet<int>,
    i: int,
) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|j: int|
                0 <= j < item_count(m, args, c) && !in_run_of_items(c, args, m, i, j)
                    && #[trigger] port_cells(
                    c,
                    args,
                    m,
                    all_ports(c).difference(places),
                    j,
                ).contains(x),
    )
}

/// `item_vals`, over the run of items.
#[verifier::opaque]
spec fn item_vals_of_run(c: KernelContract, ev: UnitEvent, i: int) -> IMap<(int, int), Tensor> {
    IMap::new(
        |k: (int, int)|
            in_run_of_items(c, ev.args, entry(ev), i, k.0) && 0 <= k.1 < c.body.len()
                && ev.body_values.contains_key(k),
        |k: (int, int)| ev.body_values[k],
    )
}

/// Every operand is a port, a body node or a carry operand.
#[verifier::opaque]
spec fn without_extended(c: KernelContract) -> bool {
    forall|b: int, a: int|
        0 <= b < c.body.len() && 0 <= a < c.body[b].args.len() ==> !(
        #[trigger] c.body[b].args[a] is Extended)
}

/// The one item that such an item can take a value from is the one before it.
proof fn lemma_takes_from_previous(c: KernelContract, args: Args, m: Mem, i: int, h: int)
    requires
        without_extended(c),
    ensures
        item_takes_from(c, args, m, i, h) == (0 <= h && h == i - 1 && item_continues_previous(
            c,
            args,
            m,
            i,
        )),
{
    reveal(without_extended);
    reveal(item_takes_from);
    reveal(item_continues_previous);
}

/// The chain of one item.
proof fn lemma_chain_of_item(c: KernelContract, args: Args, m: Mem, i: int)
    requires
        without_extended(c),
    ensures
        first_item_of_chain(c, args, m, i) <= i,
        forall|j: int| #[trigger]
            in_item_chain(c, args, m, i, j) == in_run_of_items(c, args, m, i, j),
    decreases i,
{
    reveal(in_item_chain);
    assert forall|h: int| #[trigger]
        item_takes_from(c, args, m, i, h) == (0 <= h && h == i - 1 && item_continues_previous(
            c,
            args,
            m,
            i,
        )) by {
        lemma_takes_from_previous(c, args, m, i, h);
    }
    let goes_on = i > 0 && item_continues_previous(c, args, m, i);
    if goes_on {
        lemma_chain_of_item(c, args, m, i - 1);
        assert(item_takes_from(c, args, m, i, i - 1));
    }
    assert forall|j: int| #[trigger]
        in_item_chain(c, args, m, i, j) == in_run_of_items(c, args, m, i, j) by {
        if goes_on {
            // The chain of the item before, by name: the unfolded one is no term that the lemma's
            // own statement is found by.
            assert(in_item_chain(c, args, m, i - 1, j) == in_run_of_items(c, args, m, i - 1, j));
        }
    }
}

/// **What an item needs and what the others hold are what they were with the run of items**, for
/// every item, every memory and all ports that place items.
proof fn lemma_needs_without_extended(
    c: KernelContract,
    args: Args,
    m: Mem,
    places: ISet<int>,
    i: int,
)
    requires
        without_extended(c),
    ensures
        forall|j: int| #[trigger]
            in_item_chain(c, args, m, i, j) == in_run_of_items(c, args, m, i, j),
        own_cells(c, args, m, i) == own_cells_of_run(c, args, m, i),
        own_index_words(c, args, m, i) == own_index_words_of_run(c, args, m, i),
        others_cells(c, args, m, places, i) == others_cells_of_run(c, args, m, places, i),
{
    reveal(in_item_chain);
    lemma_chain_of_item(c, args, m, i);
    assert(own_cells(c, args, m, i) =~= own_cells_of_run(c, args, m, i)) by {
        reveal(own_cells);
        reveal(own_cells_of_run);
    }
    assert(own_index_words(c, args, m, i) =~= own_index_words_of_run(c, args, m, i)) by {
        reveal(own_index_words);
        reveal(own_index_words_of_run);
    }
    assert(others_cells(c, args, m, places, i) =~= others_cells_of_run(c, args, m, places, i)) by {
        reveal(others_cells);
        reveal(others_cells_of_run);
    }
}

/// **The values that count as an item's are what they were with the run of items**, for every item
/// of every call.
proof fn lemma_values_without_extended(c: KernelContract, ev: UnitEvent, i: int)
    requires
        without_extended(c),
    ensures
        item_vals(c, ev, i) == item_vals_of_run(c, ev, i),
{
    lemma_chain_of_item(c, ev.args, entry(ev), i);
    reveal(item_vals_of_run);
    assert(item_vals(c, ev, i) =~= item_vals_of_run(c, ev, i));
}

} // verus!
