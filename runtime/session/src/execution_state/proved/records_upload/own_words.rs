//! **The words of the library's own stores where an op of the record starts**
//! (`lemma_words_on_past`). If an upload before the op fills a GPU's copy, then on the op's own
//! past that copy has the words that the store gave for the record's batched requests.
//!
//! The batch's page tables are there by the same argument (`past::lemma_cells_on_past`): the copy
//! has the bytes of the block, and the record check judged the block's words in every memory that
//! has it. Nothing here asks that the record ended, or that no two calls race.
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
use super::past::{at_dev, chain_before, chains_on, lemma_block_on_past, reads_log, tables_logged};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload_staged::checked_for;
use super::past::Reader;
use crate::execution_state::proved::records_upload_staged::Checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::inbox_given::{inbox_given, part_taken},
    names::concurrent_state_copies::upload_event_index,
    stores_there::lemma_store_of_block,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    record_open::{chain_ok, part_of, part_opened, places_opened, stands_before},
    record_open_stores::{
        copies_opened, copy_opened, store_opened, store_sent, stores_opened, table_sent,
        tables_sent,
    },
    record_states::{
        cuts_there, lives_counted, part_word_in_memory, state_read_written, unit_at, units_there,
        intermediate_states_match_table, state_read_at, words_there,
    },
};
use coral_runtime_table_checks::staged_facts::record_states::{StoreTableSet, SpecUnitWords};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_mem;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **The words follow the buffer.** If a memory's device block reads word by word as another
/// memory's inbox, it has the store's words there, where the chain sends the tables whole.
proof fn lemma_states_moved(
    x: (Mem, Args),
    y: (Mem, Args),
    t: (StoreTableSet, StoreTableSet),
    c: UploadChain,
    w: SpecUnitWords,
)
    requires
        words_there(x.0, x.1, t.0, w) && tables_sent(t.0, t.1, c),
        forall|kind: WordKindData, i: int| #[trigger]
            buffer_word(y.0, y.1, c.dev, kind, i) == buffer_word(x.0, x.1, c.inbox, kind, i),
    ensures
        words_there(y.0, y.1, t.1, w),
{
    let (a, b) = t;
    reveal(tables_sent);
    reveal(table_sent);
    reveal(words_there);
    assert forall|s: int| 0 <= s < b.requests implies #[trigger] state_read_written(
        y.0,
        y.1,
        b,
        state_read_at(w.reads, s),
        s,
    ) by {
        assert(state_read_written(x.0, x.1, a, state_read_at(w.reads, s), s));
        reveal(state_read_written);
    }
    assert(units_there(y.0, y.1, b, w.writes)) by {
        reveal(units_there);
        if b.cut is Some {
            assert forall|s: int, j: int|
                0 <= s < b.requests && 0 <= j < b.keeps implies #[trigger] part_word_in_memory(
                y.0,
                y.1,
                b,
                w.writes,
                s,
                j,
            ) by {
                assert(part_word_in_memory(x.0, x.1, a, w.writes, s, j));
            }
        } else {
            assert forall|i: int| 0 <= i < b.requests * b.keeps implies #[trigger] table_word(
                y.0,
                y.1,
                b.to,
                b.kind,
                i,
            ) == Some(unit_at(w.writes, i)) by {
                assert(table_word(x.0, x.1, a.to, a.kind, i) == Some(unit_at(w.writes, i)));
            }
        }
    }
    assert(cuts_there(y.0, y.1, b, w.cuts)) by {
        reveal(cuts_there);
        if let Some(e) = b.cut {
            assert forall|s: int| 0 <= s <= b.requests implies #[trigger] table_word(
                y.0,
                y.1,
                e.0,
                e.1,
                s,
            ) == Some(w.cuts[s] as int) by {
                assert(table_word(x.0, x.1, (a.cut->0).0, (a.cut->0).1, s) == Some(
                    w.cuts[s] as int,
                ));
            }
        }
    }
}

/// **Copy `gy.1` of store `gy.0` has the store's words where the op starts**, if its upload comes
/// before the op. The live batched requests are the batch's, and the copy's tables have the form of
/// the inbox's.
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
            &&& words_there(past_mem(d, r, u.i), args, y.at, m.words[gy.0])
            &&& y.at.keeps == t.inbox.keeps && (y.at.cut is Some) == (t.inbox.cut is Some)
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
    let c = choose|c: UploadChain| store_opened(x.raw, x.plan, x.uploads_and_places.1, t, y, c);
    reveal(store_opened);
    assert(chain_ok(x.raw, x.plan, c) && upload_event_index(y) == c.by);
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
    assert(part_taken(p.lists.0[k].frame, p.lists.0[k].ws, part, block)) by {
        reveal(inbox_given);
    }
    lemma_block_on_past(p, d, r, u, c, part, block);
    // Some memory has the whole block, and there the check judged the store's words.
    let up = at_dev(c, part);
    assert(block_in(m, args, upload_ends(up), block)) by {
        reveal(block_in);
        assert(upload_ends(up)[0] == InboxPart { buffer: c.dev, ..part } && upload_ends(up)[1]
            == InboxPart { buffer: c.dev, ..part });
    }
    assert(block_checked(block, made) && made.parts == x.uploads_and_places.1.parts@ && args.ints
        == ints_den(made.params)) by {
        reveal(checked_for);
    }
    let a = args.base[BufferId(c.dev.0 as nat)];
    let (m2, args2) = (
        beside(m, a, made.parts, block),
        beside_args(args, a, BufferId(c.inbox.0 as nat)),
    );
    assert(made.parts.contains(part) && parts_apart(made.parts)) by {
        reveal(block_checked);
        assert(made.parts[i] == part);
    }
    lemma_block_somewhere(m, args, up, made.parts, block);
    lemma_store_of_block(m2, args2, made, block, g);
    assert(args.base.contains_key(BufferId(c.dev.0 as nat))) by {
        reveal(part_in_memory);
    }
    assert forall|kind: WordKindData, n: int| #[trigger]
        buffer_word(m, args, c.dev, kind, n) == buffer_word(m2, args2, c.inbox, kind, n) by {
        lemma_word_moved((m2, m), (args2, args), (c.inbox, c.dev), kind, n);
    }
    assert(tables_sent(t.inbox, y.at, c)) by {
        reveal(store_sent);
    }
    lemma_states_moved((m2, args2), (m, args), (t.inbox, y.at), c, made.words[g]);
    assert(y.at.keeps == t.inbox.keeps && (y.at.cut is Some) == (t.inbox.cut is Some)) by {
        reveal(tables_sent);
    }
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
