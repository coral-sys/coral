//! **What `plans::event_right` asks of an event, in five parts**: its call, the facts it states
//! before and after, its bytes, and its buffers (`copies::buffers_right`); and what makes an event
//! one of the run's copies (`copies_as`). One text for each example whose copies say something of
//! the words that they leave.
#[cfg(verus_keep_ghost)]
use {
    super::copies::{buffers_right, copy_bytes},
    super::copy_forms::copy_shape,
    super::deploy::*,
    super::fits::copy_posts,
    super::plans::*,
    super::run::*,
    super::stated::*,
    super::world::*,
    crate::fed::feed::stating,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;

verus! {

/// `e` is one launch, whose call is the one that event `j` made. It waits for no event of its unit.
#[verifier::opaque]
pub open spec fn call_right(e: AtomicEvent, j: nat) -> bool {
    e.launches.len() == 1 && calls_as(e.launches[0], j) && e.preds.len() == 0
}

/// The integer facts that it states of what it leaves hold of the record's arguments, at any memory
/// with that (`leaves_there`).
#[verifier::opaque]
pub open spec fn posts_right(e: AtomicEvent, j: nat) -> bool {
    forall|m: Mem|
        leaves_there(j, m) ==> #[trigger] ints_hold(e.int_post, m, run_args(record_of(j)))
}

/// Its integer facts before it hold of the record's arguments, at any memory with what it decides
/// by (`decides_by`).
#[verifier::opaque]
pub open spec fn ints_right(e: AtomicEvent, j: nat) -> bool {
    &&& forall|m: Mem|
        decides_by(j, m) ==> #[trigger] ints_hold(e.int_pre, m, run_args(record_of(j)))
    &&& forall|i: int| 0 <= i < e.int_pre.len() ==> !((#[trigger] e.int_pre[i]) is Apart)
}

/// It writes the slots that the run says, at any memory, and reads them at any with what it decides
/// by.
#[verifier::opaque]
pub open spec fn bytes_right(e: AtomicEvent, j: nat) -> bool {
    &&& forall|m: Mem|
        decides_by(j, m) ==> #[trigger] views_footprint(m, run_args(record_of(j)), e.reads)
            == stated_reads(j)
    &&& forall|m: Mem| #[trigger]
        views_write_bytes(m, run_args(record_of(j)), e.writes) == stores_of(j)
}

/// An event that states nothing after it.
pub(crate) proof fn lemma_no_posts(e: AtomicEvent, j: nat)
    requires
        e.int_post.len() == 0,
    ensures
        posts_right(e, j),
{
    reveal(posts_right);
}

/// An event with the five parts is the run's.
pub(crate) proof fn lemma_event_of_parts(d: Deployment, e: AtomicEvent, j: nat)
    requires
        event_in(d, j) == e && contract_of(d, plan_of(record_of(j)), unit_of(j) as int).events.len()
            == 1,
        d.contracts.contains_key(plan_unit(d, plan_of(record_of(j)), unit_of(j) as int).contract),
        call_right(e, j) && ints_right(e, j) && posts_right(e, j) && bytes_right(e, j)
            && buffers_right(e, j),
    ensures
        event_right(d, j),
{
    reveal(call_right);
    reveal(ints_right);
    reveal(posts_right);
    reveal(bytes_right);
    reveal(buffers_right);
    reveal(event_right);
}

/// `e` is a copy of one block as event `j` makes it, with its own launch.
pub open spec fn copies_as(e: AtomicEvent, j: nat) -> bool {
    let x = copy_shape(j);
    let l = e.launches[0];
    &&& e == stating(
        copy_of_block(
            l,
            block_view(x.0, x.2, x.3, x.4, false),
            block_view(x.1, x.2, x.3, x.4, true),
        ),
        copy_posts(j),
    )
    &&& e.launches.len() == 1 && l.slots == copy_slots(x.0, x.1, copy_bytes(j))
    &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None
    &&& l.digest == sent_of(j).code && l.grid.len() == 0 && l.block.len() == 0
}

/// A copy of the blocks that `copy_shape` says, by a launch of its own, is one as event `j` makes
/// it.
pub(crate) proof fn lemma_copies_as(l: Launch, j: nat)
    requires
        ({
            let x = copy_shape(j);
            &&& l.slots == copy_slots(x.0, x.1, copy_bytes(j))
            &&& l.device == row_of(j) && l.peer == peer_of(j) && l.comm is None
            &&& l.digest == sent_of(j).code && l.grid.len() == 0 && l.block.len() == 0
        }),
    ensures
        ({
            let x = copy_shape(j);
            copies_as(
                stating(
                    copy_of_block(
                        l,
                        block_view(x.0, x.2, x.3, x.4, false),
                        block_view(x.1, x.2, x.3, x.4, true),
                    ),
                    copy_posts(j),
                ),
                j,
            )
        }),
{
    let x = copy_shape(j);
    let e = stating(
        copy_of_block(
            l,
            block_view(x.0, x.2, x.3, x.4, false),
            block_view(x.1, x.2, x.3, x.4, true),
        ),
        copy_posts(j),
    );
    assert(e.launches.len() == 1 && e.launches[0] == l);
}

} // verus!
