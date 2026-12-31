//! **What was sent to one client**, from the first item on, for the owner of the gate to compare
//! with what it let out. It only grows, it is the client's chunks of the log followed by its end,
//! and its book can be borrowed.
use super::Emitter;
#[cfg(verus_keep_ghost)]
use crate::handoff::as_map;
#[cfg(verus_keep_ghost)]
use crate::stream::{
    all_chunks, chunk_views, lemma_all_chunks_at, lemma_all_chunks_start, lemma_chunk_views_push,
    lemma_items_empty,
};
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::response_item;
use coral_runtime_plugin::plugin::step_rule::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{done_in, log_of, sent};
use coral_runtime_plugin::plugin::StreamItem;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ItemV;
use coral_spec::serving::request::ReqId;
use vstd::prelude::*;
use vstd::resource::map::GhostMapAuth;

verus! {

/// In a list of chunks, each view stands at its chunk's place.
proof fn lemma_items_views(items: Seq<StreamItem>)
    requires
        all_chunks(items),
    ensures
        chunk_views(items).len() == items.len(),
        forall|i: int|
            0 <= i < items.len() ==> response_item(#[trigger] items[i]) == ItemV::Chunk(
                chunk_views(items)[i],
            ),
    decreases items.len(),
{
    lemma_items_empty();
    if items.len() > 0 {
        let (d, x) = (items.drop_last(), items.last());
        assert(items =~= d.push(x));
        assert forall|i: int| 0 <= i < items.len() implies #[trigger] items[i] is Chunk by {
            lemma_all_chunks_at(items, i);
        }
        lemma_all_chunks_start(items);
        lemma_items_views(d);
        lemma_chunk_views_push(d, x);
        assert forall|i: int| 0 <= i < items.len() implies response_item(#[trigger] items[i])
            == ItemV::Chunk(chunk_views(items)[i]) by {
            if i < d.len() {
                assert(items[i] == d[i]);
            }
        }
    } else {
        assert(items =~= Seq::empty());
    }
}

impl<S, W> Emitter<S, W> {
    /// A later emitter has the same names for the released items of the requests that the earlier
    /// one had admitted.
    pub proof fn lemma_released_items_ids_kept(a: &Self, b: &Self)
        requires
            b.extends(a),
        ensures
            forall|q: ReqId| #[trigger]
                a.admitted().contains_key(q) ==> b.released_items_id(q) == a.released_items_id(q),
    {
        reveal(Emitter::extends);
    }

    /// Whether any item waits to be let out to a client.
    pub fn has_pending_items(&self) -> (b: bool) {
        self.out.has_pending()
    }

    /// What was sent to a client is never taken back.
    pub proof fn lemma_sent_grows(a: &Self, b: &Self, q: ReqId)
        requires
            b.extends(a),
            a.admitted().contains_key(q),
        ensures
            a.sent_to(q).is_prefix_of(b.sent_to(q)),
    {
        reveal(Emitter::extends);
        assert forall|i: int| 0 <= i < a.items@[q].len() implies a.items@[q][i]
            == b.items@[q][i] by {}
    }

    /// **What was sent to `q` is its chunks of the log, then its end once it has one**, `done`
    /// exactly when the rule ended it.
    pub proof fn lemma_sent_to<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: ReqId)
        requires
            self.inv(rule),
            self.admitted().contains_key(q),
        ensures
            ({
                let (log, x) = (log_of(sent(self.history()), q), self.sent_to(q));
                &&& log.len() <= x.len() <= log.len() + 1
                &&& forall|i: int| 0 <= i < log.len() ==> #[trigger] x[i] == ItemV::Chunk(log[i])
                &&& x.len() == log.len() + 1 ==> x.last() == (ItemV::End {
                    done: done_in(self.history(), q),
                })
            }),
    {
        reveal(Emitter::inv);
        reveal(Emitter::book_ok);
        assert(self.book_ok(q));
        let (items, x) = (self.items@[q], self.sent_to(q));
        assert forall|i: int| 0 <= i < items.len() implies x[i] == response_item(
            #[trigger] items[i],
        ) by {}
        if self.live_requests@.contains_key(q.0) {
            lemma_items_views(items);
            assert forall|i: int| 0 <= i < items.len() implies #[trigger] x[i] == ItemV::Chunk(
                chunk_views(items)[i],
            ) by {
                assert(x[i] == response_item(items[i]));
            }
        } else {
            let d = items.drop_last();
            lemma_items_views(d);
            assert forall|i: int| 0 <= i < d.len() implies #[trigger] x[i] == ItemV::Chunk(
                chunk_views(d)[i],
            ) by {
                assert(x[i] == response_item(items[i]) && items[i] == d[i]);
            }
            assert(x.last() == response_item(items.last()));
        }
    }

    /// Request `q`'s book, for a caller that compares a reader's record with it. No runtime effect.
    pub fn book_of<O: OpList, R: StepRule<O, ReqState = S>>(&self, rule: &R, q: Ghost<ReqId>) -> (r:
        (Tracked<&GhostMapAuth<nat, StreamItem>>, Ghost<Seq<StreamItem>>))
        requires
            self.inv(rule),
            self.admitted().contains_key(q@),
        ensures
            r.0@.id() == self.book_id_of(q@) && r.0@@ == as_map(r.1@),
            r.1@.map_values(|i: StreamItem| response_item(i)) == self.sent_to(q@),
    {
        proof {
            reveal(Emitter::inv);
            reveal(Emitter::book_ok);
            assert(self.book_ok(q@));
        }
        (Tracked(self.books.borrow().tracked_borrow(q@)), Ghost(self.items@[q@]))
    }
}

} // verus!
