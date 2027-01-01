//! **The words of the library's own stores where an op of the record starts**
//! (`lemma_words_on_past`). If an upload before the op fills a GPU's copy, then on the op's own
//! past that copy has the words that the store gave for the record's batched requests.
//!
//! The copy's part arrives by the record's own copy (`past::lemma_part_channel`) and lands in the
//! op's past (`log_there::lemma_on_past`), as the batch's page tables do
//! (`past::lemma_cells_on_past`). The record check judged the block's words, and a buffer that
//! holds the part has them (`record_open_stores::lemma_units_copied`). Nothing here asks that the
//! record ended, or that no two calls race.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use super::past::{
    chain_before, chains_on, lemma_part_channel, lemma_part_read, reads_log, tables_logged,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_fit::log_there::lemma_on_past;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::StagedRegion;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload_staged::checked_for;
use super::past::Reader;
use crate::execution_state::proved::records_upload_staged::Checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::inbox_given::inbox_given, names::concurrent_state_copies::upload_event_index,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_check::{block_units_say, parts_cover},
    record_open::{part_copy, part_of, part_opened, places_opened, stands_before},
    record_open_stores::{
        copies_opened, copy_opened, lemma_units_copied, store_opened, stores_opened,
    },
    record_states::{
        intermediate_states_match_table, lives_counted, no_store, room, starts_copy,
        store_words_at, units_say,
    },
    written::{placed_words::state_place, states::store_words_of},
};
use coral_runtime_table_checks::staged_facts::record_states::{StoreCopy, StoreTables};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_mem;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **Copy `gy.1` of store `gy.0` has the store's words where the op starts**, if its upload comes
/// before the op: they say what the inbox's say (`units_say`), of the batch's live batched
/// requests.
pub(in crate::execution_state) proof fn lemma_words_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    gy: (int, int),
)
    requires
        reads_log(p, d, r, u) && chains_on(p, r, u) && tables_logged(
            p,
            d,
            r,
            r.trace.ops[u.i].step as int,
            x,
        ),
        stores_opened(x.raw, x.plan, x.uploads_and_places.1) && x.block_and_made.1.recurrent_states
            == x.uploads_and_places.1.recurrent_states@,
        0 <= gy.0 < x.uploads_and_places.1.recurrent_states@.len()
            && x.uploads_and_places.1.recurrent_states@[gy.0] is Some && 0 <= gy.1
            < x.uploads_and_places.1.copies@[gy.0].len(),
        stands_before(
            upload_event_index(x.uploads_and_places.1.copies@[gy.0][gy.1]),
            r.trace.ops[u.i].unit as int,
            r.trace.ops[u.i].local as int,
        ),
    ensures
        ({
            let (m, t, y, args) = (
                x.block_and_made.1,
                x.uploads_and_places.1.recurrent_states@[gy.0]->0,
                x.uploads_and_places.1.copies@[gy.0][gy.1],
                r.invocations[r.trace.ops[u.i].step as int].args,
            );
            &&& m.batch is Some && gy.0 < m.words.len() && m.words[gy.0].reads.len()
                == m.batch->0.den().len() && intermediate_states_match_table(
                t.inbox.cut is Some,
                m.batch->0.den(),
            )
            &&& units_say(
                store_words_at(past_mem(d, r, u.i), args, y.at, starts_copy(t, y)),
                m.words[gy.0],
                m.batch->0.den(),
                room(y.at),
            )
            &&& args.ints.contains_key(ParamId(t.live as nat)) && args.ints[ParamId(t.live as nat)]
                == m.words[gy.0].reads.len()
        }),
{
    let (g, k) = (gy.0, r.trace.ops[u.i].step as int);
    let (args, m, block, made) = (
        r.invocations[k].args,
        past_mem(d, r, u.i),
        x.block_and_made.0,
        x.block_and_made.1,
    );
    let (t, y) = (
        x.uploads_and_places.1.recurrent_states@[g]->0,
        x.uploads_and_places.1.copies@[g][gy.1],
    );
    assert(checked_for(x, args) && x.plan == r.invocations[k].plan && x.raw == p.opened.1.raw
        && places_opened(x.raw, x.plan, x.uploads_and_places.1) && inbox_given(
        p.lists.0[k].frame,
        p.lists.0[k].ws,
        x.uploads_and_places.1.parts@,
        block,
    )) by {
        reveal(tables_logged);
    }
    assert(copy_opened(x.raw, x.plan, x.uploads_and_places.1, t, y)) by {
        reveal(stores_opened);
        assert(copies_opened(x.raw, x.plan, x.uploads_and_places.1, g));
        reveal(copies_opened);
    }
    reveal(copy_opened);
    let c = choose|c: StagedCopy| store_opened(x.raw, x.plan, x.uploads_and_places.1, t, y, c);
    reveal(store_opened);
    assert(part_copy(x.raw, x.plan, c) && upload_event_index(y) == (c.upload, 0usize));
    assert(chain_before(p, r, u, c));
    // The part of the block that the chain sends, which the inbox was given.
    assert(part_of(x.uploads_and_places.1.parts@, c.inbox.0));
    reveal(part_of);
    let i = choose|i: int|
        0 <= i < x.uploads_and_places.1.parts@.len() && (
        #[trigger] x.uploads_and_places.1.parts@[i]).buffer.0 == c.inbox.0;
    let part = x.uploads_and_places.1.parts@[i];
    assert(part_opened(x.raw, x.plan, part)) by {
        reveal(places_opened);
    }
    assert(x.uploads_and_places.1.parts@.contains(part));
    let ps = lemma_part_channel(p, d, r, u, c, (x.uploads_and_places.1.parts@, part, block));
    let gr = StagedRegion { gpu: u.g, at: args.base[BufferId(c.dst.0 as nat)], len: c.len as nat };
    lemma_on_past(d, r, (u.ran, u.side), (u.i, u.n), (u.g, u.m), gr, ps);
    lemma_part_read(m, args, c.dst, part, block);
    assert(block_checked(block, made) && made.parts == x.uploads_and_places.1.parts@ && args.ints
        == ints_den(made.params)) by {
        reveal(checked_for);
    }
    // The block's words of the store, which the check judged, are in the GPU's copy.
    let at = made.recurrent_states;
    assert(made.parts[i] == part && part.buffer == c.inbox && parts_apart(made.parts)
        && parts_cover(made.parts, block.len() as int) && made.batch is Some && block_units_say(
        block,
        made.parts,
        at,
        made.words,
        made.batch->0.den(),
    )) by {
        reveal(block_checked);
        if made.batch is None {
            reveal(no_store);
            assert(at[g] is None);
        }
    }
    assert(at[g] == Some(t));
    assert(state_place(made.parts, t) is Some && units_say(
        Some(store_words_of(block, state_place(made.parts, t)->0)),
        made.words[g],
        made.batch->0.den(),
        room(t.inbox),
    ) && g < made.words.len() && made.words[g].reads.len() == made.batch->0.den().len()
        && intermediate_states_match_table(t.inbox.cut is Some, made.batch->0.den())) by {
        reveal(block_units_say);
    }
    lemma_units_copied(m, args, made.parts, block, (t, y), c, part);
    // The parameter that says how many batched requests run in the store counts the batch: the
    // record check compared the two.
    assert(args.ints.contains_key(ParamId(t.live as nat)) && args.ints[ParamId(t.live as nat)]
        == made.words[g].reads.len()) by {
        reveal(block_checked);
        reveal(lives_counted);
        assert(made.recurrent_states[g] is Some);
        made.batch->0.lemma_batch();
    }
}

} // verus!
