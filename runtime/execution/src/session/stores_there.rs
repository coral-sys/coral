//! **The kernels of a finished record read the words that each store gave for its batch.** The
//! record check validated them in the block (`block_checked`). Here they are shown to be in memory
//! during the run:
//!
//! - `lemma_words_in_run`: in the host's inbox, from the record's entry to its exit, together with
//!   the table of row starts.
//!
//! - `lemma_words_from_upload`: in each GPU's copy, from the copy's own upload on, together with
//!   the row starts. Before that the copy has the words of an earlier record, so nothing is said
//!   about it.
//!
//! This rests on three facts: the block stays in the inbox (`block_stays`), the copy has the
//! inbox's part (`cache_slots::lemma_part_copied`), and the store's tables are those of the plan
//! (`stores_opened`).
#[cfg(verus_keep_ghost)]
use {
    super::block_stays::{block_all_along, copy_in, lemma_copy_equal},
    super::cache_slots::{block_everywhere, blocks_sent, lemma_part_copied},
    coral_runtime_table_checks::staged_facts::record_check::{
        block_checked, block_in, part_in_memory, InboxPart, InvocationCheckInputs, InvocationPlaces,
    },
    coral_runtime_table_checks::staged_facts::record_open::{
        chain_ok, places_opened, stands_before, UploadChain,
    },
    coral_runtime_table_checks::staged_facts::record_open_stores::{
        copies_opened, copy_opened, lemma_starts_copied, lemma_store_copied, store_opened,
        store_sent, stores_opened,
    },
    coral_runtime_table_checks::staged_facts::record_states::{
        from_event, no_store, starts_copy, starts_from_upload, starts_in_run, starts_there,
        each_store_in_tables, intermediate_states_match_table, StoreCopy, words_from_upload,
        words_in_run, words_there,
    },
    coral_plan_ir::data::DeploymentData,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// If every event of a finished record starts with the block in place, and the block is there at
/// the record's exit, it is there during the whole record.
pub proof fn lemma_everywhere_along(
    d: Deployment,
    r: Run,
    kn: (nat, int),
    parts: Seq<InboxPart>,
    block: Seq<u8>,
)
    requires
        unfinished_physical(d, r, kn.0),
        0 <= kn.1 <= kn.0,
        block_everywhere(r, kn.1, parts, block),
        block_in(invocation_exit(r.invocations[kn.1]), r.invocations[kn.1].args, parts, block),
    ensures
        block_all_along(r.invocations[kn.1], parts, block),
{
    let st = r.invocations[kn.1];
    lemma_unfinished(d, r, kn.0);
    lemma_finished_invocations(d, r, kn.0);
    assert(invocation_shape_ok(d, st)) by {
        assert(invocation_physical(d, r.invocations[kn.1]));
        reveal(invocation_physical);
    }
    assert(event_chain_ok(st.units[0]));
    reveal(block_everywhere);
    assert(block_in(st.units[0].events[0].m0, st.args, parts, block));
    assert forall|u: int, e: int|
        #![trigger st.units[u].events[e]]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() implies block_in(
        st.units[u].events[e].m0,
        st.args,
        parts,
        block,
    ) && block_in(st.units[u].events[e].m1, st.args, parts, block) by {
        lemma_next_memory(d, r, kn, u, e);
        if e + 1 < st.units[u].events.len() {
            assert(block_in(st.units[u].events[e + 1].m0, st.args, parts, block));
        } else if u + 1 < st.units.len() {
            assert(block_in(st.units[u + 1].events[0].m0, st.args, parts, block));
        }
    }
    reveal(block_all_along);
}

/// In a memory that has the block, the tables of store `g` have its words, and the row starts are
/// those of the batch.
pub proof fn lemma_store_of_block(
    m: Mem,
    args: Args,
    made: InvocationCheckInputs,
    block: Seq<u8>,
    g: int,
)
    requires
        block_checked(block, made),
        0 <= g < made.recurrent_states.len(),
        made.recurrent_states[g] is Some,
        block_in(m, args, made.parts, block),
    ensures
        made.batch is Some && g < made.words.len() && made.words[g].reads.len()
            == made.batch->Some_0.den().len(),
        words_there(m, args, made.recurrent_states[g]->Some_0.inbox, made.words[g]),
        starts_there(
            m,
            args,
            made.recurrent_states[g]->Some_0.starts,
            made.recurrent_states[g]->Some_0.inbox.requests,
            made.batch->Some_0.den(),
        ),
        intermediate_states_match_table(
            made.recurrent_states[g]->Some_0.inbox.cut is Some,
            made.batch->Some_0.den(),
        ),
{
    reveal(block_checked);
    if made.batch is None {
        reveal(no_store);
        assert(made.recurrent_states[g] is None);
    }
    assert(each_store_in_tables(
        m,
        args,
        made.recurrent_states,
        made.words,
        made.batch->Some_0.den(),
    ));
    reveal(each_store_in_tables);
}

/// **The inbox has the words of store `g` and the row starts of the batch during the whole
/// record.**
pub proof fn lemma_words_in_run(
    st: PlanInvocation,
    made: InvocationCheckInputs,
    block: Seq<u8>,
    g: int,
)
    requires
        block_checked(block, made),
        block_all_along(st, made.parts, block),
        0 <= g < made.recurrent_states.len(),
        made.recurrent_states[g] is Some,
    ensures
        made.batch is Some && g < made.words.len() && made.words[g].reads.len()
            == made.batch->Some_0.den().len(),
        words_in_run(st, made.recurrent_states[g]->Some_0.inbox, made.words[g]),
        starts_in_run(
            st,
            made.recurrent_states[g]->Some_0.starts,
            made.recurrent_states[g]->Some_0.inbox.requests,
            made.batch->Some_0.den(),
        ),
        intermediate_states_match_table(
            made.recurrent_states[g]->Some_0.inbox.cut is Some,
            made.batch->Some_0.den(),
        ),
{
    reveal(block_all_along);
    let t = made.recurrent_states[g]->Some_0;
    lemma_store_of_block(invocation_entry(st), st.args, made, block, g);
    lemma_store_of_block(invocation_exit(st), st.args, made, block, g);
    let batch = made.batch->Some_0.den();
    assert forall|u: int, e: int|
        #![trigger st.units[u].events[e]]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() implies {
        let ev = st.units[u].events[e];
        &&& words_there(ev.m0, st.args, t.inbox, made.words[g]) && words_there(
            ev.m1,
            st.args,
            t.inbox,
            made.words[g],
        )
        &&& starts_there(ev.m0, st.args, t.starts, t.inbox.requests, batch) && starts_there(
            ev.m1,
            st.args,
            t.starts,
            t.inbox.requests,
            batch,
        )
    } by {
        lemma_store_of_block(st.units[u].events[e].m0, st.args, made, block, g);
        lemma_store_of_block(st.units[u].events[e].m1, st.args, made, block, g);
    }
    reveal(words_in_run);
    reveal(starts_in_run);
}

/// If a memory has the block in the inbox and the inbox's part in a GPU's copy, that copy has the
/// words of store `g` and the row starts of the batch.
proof fn lemma_copy_words(
    m: Mem,
    args: Args,
    made: InvocationCheckInputs,
    block: Seq<u8>,
    g: int,
    p: InboxPart,
    on: (StoreCopy, UploadChain),
)
    requires
        block_checked(block, made),
        0 <= g < made.recurrent_states.len(),
        made.recurrent_states[g] is Some,
        block_in(m, args, made.parts, block),
        made.parts.contains(p) && p.buffer == on.1.inbox && p.end - p.start == on.1.len && p.start
            <= p.end <= block.len(),
        copy_in(m, args, p, on.1.dev, block),
        store_sent(made.recurrent_states[g]->Some_0, on.0, on.1),
        4 * on.1.up <= on.1.len,
    ensures
        words_there(m, args, on.0.at, made.words[g]),
        starts_there(
            m,
            args,
            starts_copy(made.recurrent_states[g]->Some_0, on.0),
            made.recurrent_states[g]->Some_0.inbox.requests,
            made.batch->Some_0.den(),
        ),
{
    let (y, c) = on;
    let t = made.recurrent_states[g]->Some_0;
    lemma_store_of_block(m, args, made, block, g);
    assert(part_in_memory(m, args, p, block)) by {
        reveal(block_in);
        let x = choose|x: int| 0 <= x < made.parts.len() && made.parts[x] == p;
        assert(made.parts[x] == p);
    }
    lemma_copy_equal(m, args, p, c.dev, block);
    assert(coral_runtime_table_checks::staged_facts::record_open_stores::tables_sent(
        t.inbox,
        y.at,
        c,
    )) by {
        reveal(store_sent);
    }
    lemma_store_copied(m, args, t.inbox, y.at, c, made.words[g]);
    lemma_starts_copied(m, args, t, y, c, made.batch->Some_0.den());
}

/// **Copy `gy.1` of store `gy.0` has the store's words and the row starts of the batch, from its
/// own upload to the record's end.** `kn`: `kn.0` is the record that the run has reached, and
/// `kn.1` is the record in question. The lemma says nothing about the other copies, and needs
/// nothing about them.
pub proof fn lemma_words_from_upload(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    po: InvocationPlaces,
    made: InvocationCheckInputs,
    block: Seq<u8>,
    gy: (int, int),
)
    requires
        unfinished_physical(dx.den(), r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= r.invocations[kn.1].plan < dx.plans@.len(),
        args_ok(dx.den(), r.invocations[kn.1].plan, r.invocations[kn.1].args),
        places_opened(dx, r.invocations[kn.1].plan as int, po) && stores_opened(
            dx,
            r.invocations[kn.1].plan as int,
            po,
        ),
        made.parts == po.parts@ && made.recurrent_states == po.recurrent_states@,
        blocks_sent(dx, r, kn.1, po.parts@, block),
        block_checked(block, made),
        block_all_along(r.invocations[kn.1], made.parts, block),
        0 <= gy.0 < made.recurrent_states.len(),
        made.recurrent_states[gy.0] is Some,
        0 <= gy.1 < po.copies@[gy.0].len(),
    ensures
        gy.0 < made.words.len(),
        ({
            let (t, y) = (made.recurrent_states[gy.0]->Some_0, po.copies@[gy.0][gy.1]);
            &&& words_from_upload(r.invocations[kn.1], y.by(), y.at, made.words[gy.0])
            &&& starts_from_upload(
                r.invocations[kn.1],
                y.by(),
                starts_copy(t, y),
                t.inbox.requests,
                made.batch->Some_0.den(),
            )
        }),
{
    let g = gy.0;
    let (st, q, t, y) = (
        r.invocations[kn.1],
        r.invocations[kn.1].plan as int,
        made.recurrent_states[g]->Some_0,
        po.copies@[g][gy.1],
    );
    let (by, batch) = (y.by(), made.batch->Some_0.den());
    assert(copy_opened(dx, q, po, t, y)) by {
        reveal(stores_opened);
        assert(copies_opened(dx, q, po, g));
        reveal(copies_opened);
    }
    reveal(copy_opened);
    let c = choose|c: UploadChain| store_opened(dx, q, po, t, y, c);
    reveal(store_opened);
    assert(4 * c.up <= c.len) by {
        reveal(chain_ok);
    }
    let p = lemma_part_copied(dx, r, kn, (po, block), c);
    reveal(block_all_along);
    lemma_store_of_block(invocation_exit(st), st.args, made, block, g);
    lemma_copy_words(invocation_exit(st), st.args, made, block, g, p, (y, c));
    assert forall|u: int, e: int|
        #![trigger st.units[u].events[e]]
        0 <= u < st.units.len() && 0 <= e < st.units[u].events.len() && from_event(
            by,
            u,
            e,
        ) implies words_there(st.units[u].events[e].m1, st.args, y.at, made.words[g]) && ((u, e)
        != by ==> words_there(st.units[u].events[e].m0, st.args, y.at, made.words[g]))
        && starts_there(
        st.units[u].events[e].m1,
        st.args,
        starts_copy(t, y),
        t.inbox.requests,
        batch,
    ) && ((u, e) != by ==> starts_there(
        st.units[u].events[e].m0,
        st.args,
        starts_copy(t, y),
        t.inbox.requests,
        batch,
    )) by {
        let ev = st.units[u].events[e];
        if (u, e) != by {
            assert(stands_before(c.by, u, e));
            lemma_copy_words(ev.m0, st.args, made, block, g, p, (y, c));
        }
        lemma_next_memory(dx.den(), r, kn, u, e);
        assert(copy_in(ev.m1, st.args, p, c.dev, block)) by {
            if e + 1 < st.units[u].events.len() {
                assert(stands_before(c.by, u, e + 1));
                assert(copy_in(st.units[u].events[e + 1].m0, st.args, p, c.dev, block));
            } else if u + 1 < st.units.len() {
                assert(stands_before(c.by, u + 1, 0));
                assert(copy_in(st.units[u + 1].events[0].m0, st.args, p, c.dev, block));
            }
        }
        lemma_copy_words(ev.m1, st.args, made, block, g, p, (y, c));
    }
    reveal(words_from_upload);
    reveal(starts_from_upload);
}

/// The memory after an event is the memory before the next one, or the one at the record's exit.
proof fn lemma_next_memory(d: Deployment, r: Run, kn: (nat, int), u: int, e: int)
    requires
        unfinished_physical(d, r, kn.0),
        0 <= kn.1 <= kn.0,
        0 <= u < r.invocations[kn.1].units.len(),
        0 <= e < r.invocations[kn.1].units[u].events.len(),
    ensures
        ({
            let st = r.invocations[kn.1];
            let m = st.units[u].events[e].m1;
            &&& e + 1 < st.units[u].events.len() ==> m == st.units[u].events[e + 1].m0
            &&& e + 1 == st.units[u].events.len() && u + 1 < st.units.len() ==> st.units[u
                + 1].events.len() > 0 && m == st.units[u + 1].events[0].m0
            &&& e + 1 == st.units[u].events.len() && u + 1 == st.units.len() ==> m
                == invocation_exit(st)
        }),
{
    lemma_unfinished(d, r, kn.0);
    lemma_finished_invocations(d, r, kn.0);
    let st = r.invocations[kn.1];
    assert(invocation_shape_ok(d, st)) by {
        assert(invocation_physical(d, r.invocations[kn.1]));
        reveal(invocation_physical);
    }
    assert(event_chain_ok(st.units[u]));
    if u + 1 < st.units.len() {
        assert(event_chain_ok(st.units[u + 1]));
        assert(exit(st.units[u]) == entry(st.units[u + 1]));
    }
}

} // verus!
