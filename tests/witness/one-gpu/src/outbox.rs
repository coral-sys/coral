//! **Which outbox a record of the real session has** (`lemma_outbox_at`): the one that the
//! example's record has. No call tells it. But a program can look at the free outboxes right after
//! the submission (`sent_seen`): the record has the other one. The session keeps what is in use
//! apart from what is free, each a whole home of its list, and only two homes of the reading host's
//! row are as long as an outbox.
//!
//! What the record's call names there is its outbox buffer (`back_item::lemma_back_item`), so the
//! look says that argument of it.
#[cfg(verus_keep_ghost)]
use {
    super::{
        deploy::*, fit::rows_like, back_item::lemma_back_item, fits::lemma_runs_on,
        is_run::OneParts, plans::*, run::*, world::*,
    },
    coral_runtime_execution::session::control::{planned::works_planned, PageReusePolicy},
    coral_runtime_session::execution_state::{
        built_of::{
            lemma_parts_of, outbox_seen::lemma_last_outbox, parts_of, state_seen::lemma_grew_seen,
        },
        ExecutionState,
    },
    coral_runtime_execution::session::homes::is_source,
    coral_runtime_execution::session::path::{
        for_reader::lemma_state_for_reader, outbox_held::apart_from_free, view::PathView,
    },
    coral_runtime_runner::runner::record::{listed::listed, Doing},
    coral_kernel_host::fill::FillKernel,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    vstd::view::View as _,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
use super::linked::{OneLinked, OneRule};
use super::run::OUTBOXES;
use super::size::ROWS;
use coral_runtime_execution::session::homes::AllocationRange;
use coral_runtime_plugin::plugin::backend::Backend;
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a program sees
/// Of the homes on the reading host's row, those as long as an outbox are the two outboxes. A
/// staging slot on the other host's row may have that length too.
pub open spec fn boxes_here(hs: Seq<AllocationRange>) -> bool {
    forall|e: int|
        0 <= e < hs.len() && (#[trigger] hs[e]).size == 8 * ROWS && hs[e].device == 2
            ==> hs[e].first == OUTBOXES.0 || hs[e].first == OUTBOXES.1
}

/// Whether they are.
pub fn boxes_match(hs: &[AllocationRange]) -> (b: bool)
    ensures
        b ==> boxes_here(hs@),
{
    let mut i: usize = 0;
    while i < hs.len()
        invariant
            i <= hs@.len(),
            forall|e: int|
                0 <= e < i && (#[trigger] hs@[e]).size == 8 * ROWS && hs@[e].device == 2
                    ==> hs@[e].first == OUTBOXES.0 || hs@[e].first == OUTBOXES.1,
        decreases hs@.len() - i,
    {
        let h = hs[i];
        if h.size == 8 * ROWS as u64 && h.device == 2 && h.first != OUTBOXES.0 && h.first
            != OUTBOXES.1 {
            return false;
        }
        i += 1;
    }
    true
}

/// **What is seen right after record `k` went out**: it is the last one and on its way, and one
/// outbox is free: the one that it does not have.
pub open spec fn sent_seen<P: PageReusePolicy, B: Backend, W>(
    x: OneParts<P, B, W>,
    k: nat,
) -> bool {
    let free = x.path.free[0].reads@;
    &&& !x.stopped && x.path.next == k + 1 && x.path.in_flight.len() > 0
    &&& x.path.free.len() == 1 && free.len() == 1
    &&& B::slot(&free[0].slot).range.base() == slot_addr(other_outbox(k)).offset
    &&& boxes_here(x.path.homes.homes())
}

// ---------------------------------------------------------------- Where it is
/// State `d` is `a` after three calls: verified startup is the same, and `a`'s records are the
/// first of `d`'s.
pub proof fn lemma_sent_later<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    a: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    b: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    c: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    d: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
)
    requires
        b.grew(&a) && c.grew(&b) && d.grew(&c),
    ensures
        d.startup() == a.startup() && parts_of(a).path.lists.0.is_prefix_of(
            parts_of(d).path.lists.0,
        ),
{
    lemma_later(a, b);
    lemma_later(b, c);
    lemma_later(c, d);
}

/// The same of one call.
pub proof fn lemma_later<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    a: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    b: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
)
    requires
        b.grew(&a),
    ensures
        b.startup() == a.startup() && parts_of(a).path.lists.0.is_prefix_of(
            parts_of(b).path.lists.0,
        ),
{
    b.lemma_grew(&a);
    lemma_grew_seen(b, a);
}

/// **Record `k` of the last state has the example's outbox**: `sent` is the state right after the
/// record went out. Its outbox buffer is on the reading host's row (`args::lemma_outbox_row`).
pub proof fn lemma_outbox_at<'a, P: PageReusePolicy, F: CheckpointFormat, B: Backend, W>(
    sent: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    last: ExecutionState<'a, P, OneLinked, OneRule, F, B, FillKernel, W>,
    k: nat,
)
    requires
        has_read(k),
        sent.holds() && sent_seen(parts_of(sent), k) && parts_of(sent).startup.d == one_d(),
        last.holds() && !parts_of(last).stopped && parts_of(last).startup.d == one_d(),
        parts_of(sent).path.lists.0.is_prefix_of(parts_of(last).path.lists.0),
        rows_like(parts_of(last).path.sides),
        k < parts_of(last).path.lists.2.len() && parts_of(last).path.lists.2[k as int].plan
            == plan_of(k),
        parts_of(last).path.lists.2[k as int].args.base[BufferId(outbox_buffer())].device
            == DeviceId(2),
    ensures
        parts_of(last).path.lists.2[k as int].args.base.contains_key(BufferId(outbox_buffer())),
        parts_of(last).path.lists.2[k as int].args.base[BufferId(outbox_buffer())] == slot_addr(
            outbox_of(k),
        ),
{
    hide(one_d);
    let (x, y) = (parts_of(sent), parts_of(last));
    let (p, q) = (x.path, y.path);
    lemma_parts_of(last);
    lemma_parts_of(sent);
    y.lemma_holds();
    y.lemma_state_seen();
    x.lemma_state_seen();
    lemma_state_for_reader(q, one_d());
    y.lemma_read_lens();
    let w = choose|w: Served| #[trigger] y.is_run(w);
    y.lemma_run_says(w);
    x.lemma_next_all();
    let i = lemma_back_item(q, w.r, k);
    assert(p.lists.0[k as int] == q.lists.0[k as int]);
    let r = p.lists.0[k as int].ws[i].work->Read_dst;
    // It is the last record: one at a time is on its way.
    assert(p.next - 1 == k);
    let e = lemma_last_outbox(sent, i);
    reveal(apart_from_free);
    lemma_runs_on();
    let h = p.homes.homes()[e];
    assert(r.addr().device == DeviceId(2) && h.size == 8 * ROWS && h.device == 2);
    let f = B::slot(&p.free[0].reads@[0].slot).range;
    assert(h.first != f.base());
}

} // verus!
