//! **A step names a unit of the library's own stores only if its history says that it read or left
//! the unit, or a batched request of it names the unit as the one that it reads**
//! (`lemma_step_own`). It stores only into units that it left. This is stated at one op, for one
//! byte of a unit, on the op's own past.
//!
//! Three things meet here. Verified startup found that every such place of the plan is named by a
//! word of the record's own tables (`states_named_by_record`). Those words are the store's where
//! the op starts, on its own past (`records_upload::own_words`). And the record names every unit
//! that they say: a unit that a batched request writes stands in the store's history
//! (`RequestStores::lemma_units_listed`), and one that a batched request reads stands in the words
//! that the record keeps (`named_to_read`), whether or not the request has a state there.
//!
//! **A record without tables of such a store names nothing there**: verified startup found this of
//! its plan, and no word is asked for. So this file also covers the load, the updates and a record
//! of one request.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    copy_ground::lemma_word_no_param,
    copy_session::lemma_ground_ready,
    records_upload::{
        own_words::lemma_words_on_past,
        past::{chains_on, reads_log, Reader},
    },
};
use super::*;
#[cfg(verus_keep_ghost)]
use crate::execution_state::{
    restored_by_record::left_there,
    pages_named::{
        is_copying, own_bytes, own_store, own_unit, said_from, state_of, named_to_read, unit_has,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::concurrent_state_copies::{
        buffer_allows_concurrent_copies, event_of_plan, lemma_event_named, lemma_named_said,
        names_by, upload_event_index, unit_of, word_names,
    },
    opened_plans::{
        kept_apart::{buffer_in, by_word},
        states_named_by_record::{state_buffer, state_read, states_named_by_record},
        tables_opened,
    },
};
use coral_runtime_execution::session::names::concurrent_state_copies::StateBuffer;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    served_list::{units_per_request_by_store, units_per_request_in_tables, PlacedList},
    staged_facts::{
        record_open::stands_before,
        record_open_stores::stores_opened,
        record_states::{no_store, room, starts_copy, store_words_at, units_say, SpecUnitWords},
    },
    store_driver::{
        leaves_in, part_of, batch_named, tells, cells_of_actions, units_per_request, units_listed,
        RequestStores, SaidWords, StoreDrivers,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::parts::lemma_gpu_part_logged;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::CellStep;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{pool_reads::UnitRead, stores::StoreList};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::{accesses_in_frame::contracts_safe, verify::readout_facts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::buffer_bytes;

#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::told::told_batch;

verus! {

// ---------------------------------------------------------------- What the session's history says
/// **The history of record `k` has each unit that its words tell a batched request to write.** `g`:
/// the store; `batch`: the record's batched requests; `w`: the words that its block was checked
/// with.
proof fn lemma_history_lists<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, k: int, g: int, batch: Batch, w: Seq<SpecUnitWords>)
    requires
        s.state_holds() && 0 <= k < s.kinds@.len() && s.kinds@[k] == SubmittedAs::Tokens(batch)
            && s.own.gave(k, w),
        ({
            let p = s.path.view();
            let q = p.lists.2[k].plan as int;
            let st = p.opened.0.spec_plans()[q].spec_table_places().recurrent_states@;
            q < p.opened.0.spec_plans().len() && 0 <= g < st.len() && st[g] is Some && g
                < s.own.drivers().units().len()
        }),
    ensures
        g < w.len() && units_listed(left_there(s.copied(), k, g), w[g]),
{
    let (p, own) = (s.path.view(), s.own);
    let (raw, n, q) = (p.opened.1.raw, p.opened.1.keys.parts, p.lists.2[k].plan as int);
    let opened = p.opened.0.spec_plans();
    assert(own.right() && own_stores_match_records(
        own,
        s.kinds@,
        p.lists.2,
        telling(s.handle.steps()),
    ) && own_opened::<L::Kinds, K::Unit>(raw, n, own.drivers().units(), own.plans(), opened)) by {
        s.lemma_own_right();
        s.lemma_own_stores_match_records();
        s.lemma_own_opened();
    }
    let st = opened[q].spec_table_places().recurrent_states@;
    assert(own.plans()@[q] == units_per_request_by_store(st) && q < own.plans()@.len()) by {
        reveal(own_opened);
        reveal(tables_opened);
        assert(opened[q] == opened[q]);
    }
    lemma_keeps(own);
    let keeps = own.keeps(q);
    assert(keeps[g] == units_per_request_in_tables(st[g]) && keeps.len() == st.len());
    assert(said_as(own, k, s.kinds@[k], q, telling(s.handle.steps())) && k
        < own.recorded_actions().len()) by {
        reveal(own_stores_match_records);
    }
    let actions = own.recorded_actions()[k]->0;
    assert(w == <DriverListOf<L> as RequestStores>::words_of(actions));
    reveal(batch_named);
    let asked = told_batch(telling(s.handle.steps()), batch.den());
    assert(part_of(asked, keeps, (0 + g) as nat) == asked && units_per_request(
        keeps,
        (0 + g) as nat,
    ) == st[g]->0.inbox.keeps);
    <DriverListOf<L> as RequestStores>::lemma_units_listed(actions, asked, keeps, 0, g);
    own.lemma_found();
    super::super::copies_read::lemma_stores_len(s);
    assert(own.records()[g].records[k] == <DriverListOf<L> as StoreDrivers>::lists(actions)[g] && k
        < own.records()[g].records.len()) by {
        reveal(tells);
        assert(own.records()[g].records[k] == cells_of_actions::<DriverListOf<L>>(
            own.recorded_actions()[k],
            g,
        ));
    }
}

/// **A unit that the store's words name is one that the record names.** The history has every unit
/// that a batched request is told to write. The words themselves have the one that a batched
/// request is told to read, whether or not the request has a state there. `words`: what each store
/// said of the record.
proof fn lemma_said_noted(
    z: CopiesKept,
    k0: int,
    g: int,
    words: Seq<SpecUnitWords>,
    v: int,
    write: bool,
)
    requires
        0 <= g < z.histories.len() && 0 < v && g < words.len() && units_listed(
            left_there(z, k0, g),
            words[g],
        ),
        z.words.are(k0, words) && !is_copying(z, k0),
        (exists|n: int| 0 <= n < words[g].writes.len() && #[trigger] words[g].writes[n] == v)
            || !write && exists|n: int|
            0 <= n < words[g].reads.len() && (#[trigger] words[g].reads[n]).from == v,
    ensures
        own_unit(z, k0, (own_store(g), v), write),
{
    reveal(SaidWords::are);
    let (rec, said, u) = (left_there(z, k0, g), words[g], (own_store(g), v));
    if exists|n: int| 0 <= n < said.writes.len() && #[trigger] said.writes[n] == v {
        let n = choose|n: int| 0 <= n < said.writes.len() && #[trigger] said.writes[n] == v;
        assert(leaves_in(rec, said.writes[n] as int)) by {
            reveal(units_listed);
        }
        reveal(leaves_in);
        let p = choose|p: CellStep| p.0.unit == v && #[trigger] rec.leaves(p);
        assert(u == (own_store(g), p.0.unit));
    } else {
        let n = choose|n: int| 0 <= n < said.reads.len() && (#[trigger] said.reads[n]).from == v;
        assert(z.words.get(k0, g) == Some(said));
        assert(said_from(z.words, k0, g, n) == Some(u.1));
        assert(named_to_read(z, k0, u));
    }
}

// ---------------------------------------------------------------- The buffer of the unit
/// **The buffer that the unit's byte lies in**, at the record's own arguments: that of an entry
/// fact which reads such a state, and whose places in the plan are given by words. `k`: the record.
proof fn lemma_own_buffer<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    on: (nat, Checkpoint<F>),
    k: int,
    x: Addr,
    u: PageAt,
) -> (y: (int, int))
    requires
        read_with_copy_stream(s, w, on.0, on.1) && lines_hold(s, w) && (session_pages(s, w).bytes)(
            x.device,
            u,
        ).contains(x) && u.0 < 0,
        0 <= k < w.r.invocations.len() && w.r.invocations[k].plan
            < s.path.view().opened.1.raw.plans@.len(),
        args_ok(w.d, w.r.invocations[k].plan, w.r.invocations[k].args) && w.d
            == s.path.view().opened.1.raw.den(),
    ensures
        ({
            let (raw, args, z) = (s.path.view().opened.1.raw, w.r.invocations[k].args, s.copied());
            let a = raw.plans@[y.0].entry@[y.1];
            let b = state_buffer::<L::Kinds>(a);
            &&& state_read(raw, y) && b.store < z.histories.len() && b.store < z.units.len() && u.0
                == own_store(b.store as int) && 0 < u.1
            &&& unit_of(args, b, u.1).contains(x) && buffer_bytes(
                args,
                w.d.plans[w.r.invocations[k].plan as int].frame,
                BufferId(b.buf.0 as nat),
            ).contains(x)
            &&& states_named_by_record::<L::Kinds, K::Unit>(
                raw,
                s.path.view().opened.0.spec_plans(),
            )
        }),
{
    let (p, z, d, r, g0) = (s.path.view(), s.copied(), w.d, w.r, ground_of(s, w));
    let (raw, args0, args, q) = (
        p.opened.1.raw,
        r.invocations[0].args,
        r.invocations[k].args,
        r.invocations[k].plan as int,
    );
    lemma_ground_ready(s, w, on.0, on.1);
    s.path.lemma_view_opened();
    assert(path_state(p, d)) by {
        reveal(lines_hold);
    }
    lemma_state(p, d);
    assert(states_named_by_record::<L::Kinds, K::Unit>(raw, p.opened.0.spec_plans())) by {
        reveal(startup_facts);
    }
    let own = own_bytes(z, args0);
    assert(own(x.device, u).contains(x));
    let (g, y) = choose|g: int, y: (int, int)|
        0 <= g < z.units.len() && u.0 == own_store(g) && 0 < u.1 < z.units[g]
            && #[trigger] state_of(z, y, g) && unit_has(
            args0,
            z.raw.plans@[y.0].entry@[y.1],
            u.1,
            x,
        );
    let a = raw.plans@[y.0].entry@[y.1];
    assert(z.raw == raw && z.units.len() == z.histories.len() && (z.store_about)(a)
        == <L::Kinds as PlacedList>::store_about(a)) by {
        reveal(CopyGround::stores);
    }
    assert(state_read(raw, y) && by_word(raw, y));
    let b = state_buffer::<L::Kinds>(a);
    assert(b.store as int == g) by {
        reveal(states_named_by_record);
    }
    g0.lemma_place::<L::Kinds>(y, k);
    let id = BufferId(buffer_in(a) as nat);
    assert(args.base[id] == args0.base[id]);
    lemma_word_no_param(a);
    assert(<L::Kinds as StoreList>::all_kept(raw, g0.n) && <L::Kinds as PlacedList>::fits(
        raw,
        g0.n,
        z.units,
    ) && <L::Kinds as PlacedList>::cells(raw, g0.n).len() == z.units.len()) by {
        reveal(CopyGround::planned);
        reveal(CopyGround::stores);
    }
    <L::Kinds as PlacedList>::lemma_unit_inside(raw, g0.n, z.units, g, y, (q, args), u.1);
    y
}

// ---------------------------------------------------------------- One op
/// **What an op of a token record consults of a unit is named by a word that the unit's store
/// gave**, and the record names it too, however many units each of its batched requests writes.
/// `of`: the buffer, the unit, and whether it is among the units that the batched requests write.
proof fn lemma_word_noted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    on: (nat, Checkpoint<F>),
    at: (int, int),
    x: Addr,
    of: (StateBuffer, int, bool),
)
    requires
        read_with_copy_stream(s, w, on.0, on.1) && lines_hold(s, w) && op_stands(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
        ),
        0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1) && !is_host(
            w.d.devices,
            x.device,
        ) && parts(w.d, w.r, op_ref(w.r.trace.ops[at.0])).contains(x.device),
        of.0.store < s.copied().histories.len() && of.0.store < s.copied().units.len() && 0 < of.1,
        ({
            let (p, o) = (s.path.view(), w.r.trace.ops[at.0]);
            let st = w.r.invocations[o.step as int];
            word_names(
                p.opened.0.spec_plans()[st.plan as int].spec_table_places(),
                (o.unit as int, o.local as int),
                of.0,
                (past_mem(w.d, w.r, at.0), st.args),
                of.2,
                of.1,
            )
        }),
    ensures
        own_unit(
            s.copied(),
            w.r.trace.ops[at.0].step as int,
            (own_store(of.0.store as int), of.1),
            of.2,
        ),
{
    let (b, v, write) = of;
    let (p, z, d, r) = (s.path.view(), s.copied(), w.d, w.r);
    let (raw, o) = (p.opened.1.raw, r.trace.ops[at.0]);
    let k0 = o.step as int;
    let st = r.invocations[k0];
    let (q, g) = (st.plan as int, b.store as int);
    let po = p.opened.0.spec_plans()[q];
    // Its plan has tables of the store, so its records are token records.
    lemma_named_store(
        po.spec_table_places(),
        (o.unit as int, o.local as int),
        b,
        (past_mem(d, r, at.0), st.args),
        write,
        v,
    );
    assert(k0 < r.invocations.len() && q < raw.plans@.len()) by {
        reveal(op_stands);
    }
    lemma_store_records(s, w, k0, g);
    let batch = s.kinds@[k0]->Tokens_0;
    // Its tables are noted, and its entry stands on the steps' queue.
    let (ch, u0) = lemma_noted_runs(s, w, on, at, x);
    let made = ch.block_and_made.1;
    reveal(no_store);
    assert(made.recurrent_states == po.spec_table_places().recurrent_states@ && made.batch == Some(
        batch,
    ) && s.own.gave(k0, made.words));
    lemma_noted_said(p, d, r, u0, ch, of);
    lemma_history_lists(s, k0, g, batch, made.words);
    s.own.lemma_words(k0);
    assert(z.words.are(k0, made.words));
    lemma_said_noted(z, k0, g, made.words, v, write);
}

/// A word that names a unit of buffer `b` comes from a table of the buffer's store.
proof fn lemma_named_store(
    po: InvocationPlaces,
    at: (int, int),
    b: StateBuffer,
    mem: (Mem, Args),
    write: bool,
    v: int,
)
    requires
        word_names(po, at, b, mem, write, v),
    ensures
        b.store < po.recurrent_states@.len() && po.recurrent_states@[b.store as int] is Some,
{
    reveal(word_names);
    let o = choose|o: (int, UnitRead, int)| #[trigger] names_by(po, at, b, mem, write, v, o);
    reveal(names_by);
}

/// **The op's record was checked, and the op reads its words on its own past.** `at` and `x`: as
/// in `lemma_word_noted`.
proof fn lemma_noted_runs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    on: (nat, Checkpoint<F>),
    at: (int, int),
    x: Addr,
) -> (out: (Checked, Reader))
    requires
        read_with_copy_stream(s, w, on.0, on.1) && lines_hold(s, w) && op_stands(
            s.path.view().opened.1.raw,
            w.r,
            at.0,
        ),
        0 <= at.0 <= at.1 < w.r.trace.ops.len() && pre_and_apart(w.d, w.r, at.1) && !is_host(
            w.d.devices,
            x.device,
        ) && parts(w.d, w.r, op_ref(w.r.trace.ops[at.0])).contains(x.device),
        ({
            let (p, k0) = (s.path.view(), w.r.trace.ops[at.0].step as int);
            let q = w.r.invocations[k0].plan as int;
            &&& q < p.opened.0.spec_plans().len() && p.lists.2[k0].plan == q && p.lists.2.len()
                == w.r.invocations.len() && s.kinds@.len() == w.r.invocations.len()
            &&& p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Tokens
                && s.kinds@[k0] is Tokens
        }),
    ensures
        ({
            let (p, r) = (s.path.view(), w.r);
            let k0 = r.trace.ops[at.0].step as int;
            let q = r.invocations[k0].plan as int;
            &&& out.1.i == at.0 && reads_log(p, w.d, r, out.1) && chains_on(p, r, out.1)
            &&& tables_logged(p, w.d, r, k0, out.0) && record_made(
                s.written(),
                k0,
                out.0.block_and_made.1,
                out.0.block_and_made.0,
            )
            &&& out.0.raw == p.opened.1.raw && out.0.plan == q && out.0.uploads_and_places.1
                == p.opened.0.spec_plans()[q].spec_table_places()
        }),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let (raw, o) = (p.opened.1.raw, r.trace.ops[at.0]);
    reveal(op_stands);
    assert(device_ran_logged_calls(d, r) && submission_prefix_rules(d, r) && invocations_args_ok(
        d,
        r,
    ) && seal_physical(d) && raw.den() == d) by {
        reveal(lines_hold);
    }
    let m = lemma_gpu_part_logged(d, r, at.0, x.device);
    lemma_on_steps(s, w, (x.device, m), op_ref(o));
    lemma_part_listed(raw, r, at.0, x.device);
    let ch = lemma_runs(s, w, on, at, (x.device, m));
    let u0 = reader_of(s, at, (x.device, m));
    assert(reads_log(p, d, r, u0) && chains_on(p, r, u0)) by {
        reveal(runs_by);
    }
    assert(ch.raw == raw && ch.plan == r.invocations[o.step as int].plan as int
        && ch.uploads_and_places.1 == p.opened.0.spec_plans()[ch.plan as int].spec_table_places())
        by {
        reveal(tables_logged);
    }
    (ch, u0)
}

/// **The word that names unit `of.1` is one that the store's tables say**: one of its written
/// units, or, for a read, the unit that a batched request reads from. `x`: the op's checked record;
/// `of`: as in `lemma_word_noted`.
proof fn lemma_noted_said<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    of: (StateBuffer, int, bool),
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
        word_names(
            x.uploads_and_places.1,
            (r.trace.ops[u.i].unit as int, r.trace.ops[u.i].local as int),
            of.0,
            (past_mem(d, r, u.i), r.invocations[r.trace.ops[u.i].step as int].args),
            of.2,
            of.1,
        ),
    ensures
        of.0.store < x.block_and_made.1.words.len(),
        ({
            let said = x.block_and_made.1.words[of.0.store as int];
            (exists|n: int| 0 <= n < said.writes.len() && #[trigger] said.writes[n] == of.1)
                || !of.2 && exists|n: int|
                0 <= n < said.reads.len() && (#[trigger] said.reads[n]).from == of.1
        }),
{
    let (b, v, write) = of;
    let (po, g, o) = (x.uploads_and_places.1, b.store as int, r.trace.ops[u.i]);
    let (e, mem) = (
        (o.unit as int, o.local as int),
        (past_mem(d, r, u.i), r.invocations[o.step as int].args),
    );
    reveal(word_names);
    let (y, by, row) = choose|y: int, by: UnitRead, row: int| #[trigger]
        names_by(po, e, b, mem, write, v, (y, by, row));
    reveal(names_by);
    let m = x.block_and_made.1;
    assert forall|y2: int|
        0 <= y2 < po.copies@[g].len() && stands_before(
            upload_event_index(#[trigger] po.copies@[g][y2]),
            e.0,
            e.1,
        ) implies units_say(
        store_words_at(
            mem.0,
            mem.1,
            po.copies@[g][y2].at,
            starts_copy(po.recurrent_states@[g]->0, po.copies@[g][y2]),
        ),
        m.words[g],
        m.batch->0.den(),
        room(po.copies@[g][y2].at),
    ) by {
        lemma_words_on_past(p, d, r, u, x, (g, y2));
    }
    lemma_words_on_past(p, d, r, u, x, (g, y));
    lemma_named_said(po, e, b, mem, (m.words[g], m.batch->0.den()), write, v);
}

/// **A record whose plan has tables of store `g` is a token record**, and its tables are the ones
/// that verified startup found.
proof fn lemma_store_records<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: int, g: int)
    requires
        s.holds() && s.is_run(w) && lines_hold(s, w) && 0 <= k < w.r.invocations.len(),
        ({
            let p = s.path.view();
            let q = w.r.invocations[k].plan as int;
            let st = p.opened.0.spec_plans()[q].spec_table_places().recurrent_states@;
            q < p.opened.1.raw.plans@.len() && 0 <= g < st.len() && st[g] is Some
        }),
    ensures
        ({
            let p = s.path.view();
            let q = w.r.invocations[k].plan as int;
            &&& q < p.opened.0.spec_plans().len() && p.lists.2[k].plan == q && p.lists.2.len()
                == w.r.invocations.len() && s.kinds@.len() == w.r.invocations.len()
            &&& p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Tokens
                && s.kinds@[k] is Tokens && stores_opened(
                p.opened.1.raw,
                q,
                p.opened.0.spec_plans()[q].spec_table_places(),
            )
        }),
{
    let (p, r) = (s.path.view(), w.r);
    let q = r.invocations[k].plan as int;
    assert(path_holds(p, w.d, r) && p.lists.2.len() == r.invocations.len() && s.kinds@.len()
        == r.invocations.len() && q < p.opened.0.spec_plans().len()) by {
        reveal(lines_hold);
        reveal(opened_ok);
    }
    lemma_path(p, w.d, r);
    lemma_records_are(p.lists.2, r);
    assert(tables_opened::<L::Kinds, K::Unit>(
        p.opened.1.raw,
        p.opened.1.keys.parts,
        p.opened.0.spec_plans()[q],
        q,
    )) by {
        s.lemma_own_opened();
        reveal(own_opened);
    }
    reveal(tables_opened);
    reveal(no_store);
    lemma_tokens_noted(s, w, k);
}

/// A record whose plan is of kind `Tokens` is noted as a token record.
proof fn lemma_tokens_noted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: int)
    requires
        s.holds() && s.is_run(w) && lines_hold(s, w) && 0 <= k < w.r.invocations.len(),
        s.path.view().opened.0.spec_plans()[w.r.invocations[k].plan as int].spec_plan_invocation_kind() is Tokens,
    ensures
        s.kinds@[k] is Tokens,
{
    let (h, p) = (s.session(), s.path.view());
    reveal(lines_hold);
    lemma_path(p, w.d, w.r);
    lemma_records_are(p.lists.2, w.r);
    assert(s.run_holds(w));
    assert(names_right(h, w, h.lists.2.len())) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_names_right_at(h, w, h.lists.2.len(), k as nat);
    lemma_kinds_lines(h, k as nat);
    assert(record_kind(s.kinds@[k])
        == p.opened.0.spec_plans()[p.lists.2[k].plan as int].spec_plan_invocation_kind());
}

/// **An op of a record that does not copy names no unit of the library's own stores but one that
/// its record is noted to name, and stores into none but one that it is noted to write.** `at`: the
/// op, and the one up to which every op met its facts and no two race; `x`: a byte that it
/// consults, of unit `u`.
pub(in crate::execution_state::proved) proof fn lemma_step_own<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    on: (nat, Checkpoint<F>),
    at: (int, int),
    x: Addr,
    u: PageAt,
)
    requires
        read_with_copy_stream(s, w, on.0, on.1) && op_asked(s, w, at, x, u) && u.0 < 0,
    ensures
        noted_so(s, w, at.0, x, u),
{
    let ((k, ck), (i, n)) = (on, at);
    let (p, z, r) = (s.path.view(), s.copied(), w.r);
    let o = r.trace.ops[i];
    let k0 = o.step as int;
    let st = r.invocations[k0];
    lemma_lines(s, w, k, ck);
    let b = lemma_own_word(s, w, on, at, x, u);
    let write = word_names(
        p.opened.0.spec_plans()[st.plan as int].spec_table_places(),
        (o.unit as int, o.local as int),
        b,
        (past_mem(w.d, r, i), st.args),
        true,
        u.1,
    );
    lemma_word_noted(s, w, (k, ck), (i, n), x, (b, u.1, write));
    if write {
        assert(own_unit(z, k0, u, false)) by {
            let (g, c) = choose|g: int, c: CellStep|
                0 <= g < z.histories.len() && u == (own_store(g), c.0.unit)
                    && #[trigger] left_there(z, k0, g).leaves(c);
            assert(left_there(z, k0, g).leaves(c));
        }
    }
}

/// **The byte that the op consults is of a unit of buffer `b` of one of the library's own stores,
/// and a word of the store's tables names that unit**, one that the unit's writers are given if
/// the op may store the byte. `at`, `x` and `u`: as in `lemma_step_own`.
proof fn lemma_own_word<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    on: (nat, Checkpoint<F>),
    at: (int, int),
    x: Addr,
    u: PageAt,
) -> (b: StateBuffer)
    requires
        read_with_copy_stream(s, w, on.0, on.1) && lines_hold(s, w) && op_asked(s, w, at, x, u)
            && u.0 < 0,
    ensures
        ({
            let (p, z, r) = (s.path.view(), s.copied(), w.r);
            let o = r.trace.ops[at.0];
            let st = r.invocations[o.step as int];
            let (po, e) = (
                p.opened.0.spec_plans()[st.plan as int].spec_table_places(),
                (o.unit as int, o.local as int),
            );
            let mem = (past_mem(w.d, r, at.0), st.args);
            &&& op_stands(p.opened.1.raw, r, at.0) && o.step < r.invocations.len() && s.kinds@.len()
                == r.invocations.len() && p.lists.2.len() == r.invocations.len()
            &&& u == (own_store(b.store as int), u.1) && 0 < u.1 && b.store < z.histories.len()
                && b.store < z.units.len()
            &&& word_names(po, e, b, mem, false, u.1) || word_names(po, e, b, mem, true, u.1)
            &&& contract_writes(w.d, past_run(w.d, r), at.0).contains(x) ==> word_names(
                po,
                e,
                b,
                mem,
                true,
                u.1,
            )
        }),
{
    let ((k, ck), (i, n)) = (on, at);
    let (p, z, d, r) = (s.path.view(), s.copied(), w.d, w.r);
    let (raw, o) = (p.opened.1.raw, r.trace.ops[i]);
    let k0 = o.step as int;
    assert(raw.den() == d && input_bounds_ok(raw) && opened_ok::<B, K>(
        p.opened.0,
        p.opened.1,
        p.host.0,
    ) && p.lists.2.len() == r.invocations.len() && s.kinds@.len() == r.invocations.len()) by {
        reveal(lines_hold);
    }
    assert(op_stands(raw, r, i)) by {
        reveal(lines_hold);
        lemma_op_stands(raw, r, i, n);
    }
    let st = r.invocations[k0];
    let q = st.plan as int;
    let (args, po, e) = (st.args, p.opened.0.spec_plans()[q], (o.unit as int, o.local as int));
    assert(k0 < r.invocations.len() && q < raw.plans@.len() && q < p.opened.0.spec_plans().len()
        && args_ok(d, st.plan, args)) by {
        reveal(op_stands);
        reveal(opened_ok);
    }
    let y = lemma_own_buffer(s, w, (k, ck), k0, x, u);
    let b = state_buffer::<L::Kinds>(raw.plans@[y.0].entry@[y.1]);
    assert(p.lists.2[k0].plan == q) by {
        reveal(lines_hold);
        lemma_path(p, d, r);
        lemma_records_are(p.lists.2, r);
    }
    lemma_noted_kind(s, w, k0);
    assert(!(po.spec_plan_invocation_kind() is Copies));
    assert(buffer_allows_concurrent_copies(raw, q, po.spec_table_places(), b)) by {
        reveal(states_named_by_record);
        assert(p.opened.0.spec_plans()[q] == po && state_read(raw, y));
    }
    assert(contracts_safe(d)) by {
        super::super::slots::lemma_plan_facts(s, w);
        reveal(readout_facts);
    }
    let m1 = lemma_op_reads(raw, r, i);
    let m0 = past_mem(d, r, i);
    reveal(op_stands);
    assert(event_of_plan(raw, q, e) == event_data(raw, r, i));
    lemma_event_named(raw, q, po.spec_table_places(), e, b, (m0, m1, args), (u.1, x));
    b
}

} // verus!
