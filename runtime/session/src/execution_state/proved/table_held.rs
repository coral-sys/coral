//! **The page table on each GPU holds the words of the last noted update** (`lemma_table_held`),
//! for `serving_pages`.
//!
//! The table is a buffer of words on each GPU. It says which page of the cache holds each request's
//! cached positions. A step first sends the records of an update, each a run of whole table rows,
//! and then the token record that reads the table. The path notes each update with its words before
//! and after (`PathView::tables`). So when a token record starts, where each of its units starts,
//! and when it ends, the table holds the words after the last noted update.
//!
//! The proof is by induction over the notes. The first update sends the whole table and counts on
//! nothing that a GPU holds. Each later one starts from the words of the one before
//! (`tables_chain`): the records between the two write no table, since no update goes out without a
//! note (`updates_noted`) and only an update plan and the load write one (`table_opened`). The
//! records of one update each upload their run to its own rows (`table_sent::lemma_run_range`) and
//! write no other byte of the table, so after the last of them the table holds the new words
//! (`device_table::lemma_update_done`).
//!
//! **The caller shows two things.** The fill of each copy of an update plan states that it copies
//! (`fills_copy`), which verified startup checks. And an integer entry fact of some plan reads the
//! table's buffer, so every plan has the buffer, alike, in one home.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
use super::super::*;
use super::serving_names::Uploaded;
#[cfg(verus_keep_ghost)]
use super::serving_names::{
    event_at, lemma_fill_equal, lemma_fill_says, lemma_one_given, lemma_plan_upload,
    lemma_range_len, lemma_session_ground, lemma_uploaded, own_filled, serving_at, uploaded,
};
#[cfg(verus_keep_ghost)]
use super::table_plans::{
    id_of, lemma_copy_of, lemma_no_update_leaves, lemma_other_leaves, lemma_plans_apart,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::block_stays::{in_records, lemma_block_stays, lemma_staged_op};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::part_taken;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::kept::entry_word_buffer;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_args::lemma_entry_word_kept;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kinds_opened_to, lemma_kinds_lines, names_recorded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_note_run, lemma_notes_kept, taken_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    lemma_path, lemma_state, lemma_state_table, path_state,
};
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_written_subs, plans_accepted};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::{lemma_records_are, records_are};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::table_sent::lemma_run_range;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::says_no_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::byte_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::{
    copied_words_below, holds_words, in_run, in_runs, lemma_table_rests, lemma_update_begins,
    lemma_update_done, lemma_copied_words_unchanged, buffer_holds_words, run_right,
    table_words_unchanged, update_of, copied_word_below,
};
use coral_runtime_table_checks::staged_facts::device_table::{GpuTable, TableRun, TableUpdate};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::{buffer_word, lemma_word_of_bytes};
use coral_runtime_table_checks::staged_facts::record_check::InboxPart;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{block_in, part_in_memory};
use coral_runtime_table_checks::staged_facts::record_group::StepTableUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{const_len, fill_states, lemma_const_bytes};
use coral_runtime_table_checks::staged_facts::table_open::UpdatePlan;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{
    contract_at, copy_opened, rows_of, run_ints, update_opened,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::is_table;
use coral_runtime_table_checks::staged_facts::table_words::SpecTableShape;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{copies_ok, upload_in};
use coral_plan_ir::data::{DeploymentData, PlanData};
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::entry_words_off_host;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::only_upload::never_written;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, staged_mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{holds_at, host_entries_own};
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::{
    invocations_replay_through, invocations_ok_through, unfinished_physical,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_finished_invocations, lemma_unfinished};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// **Named premise: the fill of each copy of an update plan states that it copies**, so the slot
/// has the words of the inbox. Giver: verified startup's check of the update plans.
#[verifier::opaque]
pub(super) open spec fn fills_copy(
    d: DeploymentData,
    us: Seq<UpdatePlan>,
    t: SpecTableShape,
) -> bool {
    forall|x: int, c: int|
        0 <= x < us.len() && 0 <= c < us[x].copies@.len() ==> fill_states(
            d,
            us[x].plan as int,
            (#[trigger] us[x].copies@[c]).fill as int,
            us[x].copies@[c].slot,
            us[x].copies@[c].inbox,
            t.width * us[x].rows,
        )
}

// ---------------------------------------------------------------- 1. The words of the table in
// memory
/// Two moments whose memories agree on the table's bytes, at one address, hold the same words.
proof fn lemma_rests(x: GpuTable, y: GpuTable, n: int)
    requires
        y.buf == x.buf,
        x.args.base.contains_key(id_of(x.buf)) && y.args.base.contains_key(id_of(x.buf)),
        y.args.base[id_of(x.buf)] == x.args.base[id_of(x.buf)],
        0 <= n,
        agree_on(x.mem, y.mem, byte_range(x.args.base[id_of(x.buf)], (4 * n) as nat)),
    ensures
        table_words_unchanged(x, y, n),
{
    reveal(table_words_unchanged);
    let base = x.args.base[id_of(x.buf)];
    assert forall|i: int| 0 <= i < n implies #[trigger] buffer_word(
        y.mem,
        y.args,
        y.buf,
        WordKindData::I32,
        i,
    ) == buffer_word(x.mem, x.args, x.buf, WordKindData::I32, i) by {
        lemma_word_of_bytes(x.mem, x.args, x.buf, WordKindData::I32, i);
        lemma_word_of_bytes(y.mem, y.args, y.buf, WordKindData::I32, i);
        let a = addr_plus(base, 4 * i);
        assert forall|t: int| 0 <= t < 4 implies #[trigger] byte_range(
            base,
            (4 * n) as nat,
        ).contains(addr_plus(a, t)) by {
            assert(addr_plus(a, t) == addr_plus(base, 4 * i + t));
        }
        lemma_reads_agree(x.mem, y.mem, a, byte_range(base, (4 * n) as nat));
    }
}

/// Memories that agree on four bytes read the same there.
proof fn lemma_reads_agree(m0: Mem, m1: Mem, a: Addr, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        forall|t: int| 0 <= t < 4 ==> #[trigger] s.contains(addr_plus(a, t)),
    ensures
        read_bytes(m1, a, 4) == read_bytes(m0, a, 4),
{
    assert forall|t: int| 0 <= t < 4 implies #[trigger] m1.bytes.contains_key(addr_plus(a, t))
        == m0.bytes.contains_key(addr_plus(a, t)) && (m0.bytes.contains_key(addr_plus(a, t))
        ==> m1.bytes[addr_plus(a, t)] == m0.bytes[addr_plus(a, t)]) by {
        assert(s.contains(addr_plus(a, t)));
    }
    if read_bytes(m0, a, 4) is Some {
        assert forall|t: int| 0 <= t < 4 implies #[trigger] m1.bytes.contains_key(
            addr_plus(a, t),
        ) by {
            assert(m0.bytes.contains_key(addr_plus(a, t)));
        }
        assert forall|t: int| 0 <= t < 4 implies read_bytes(m1, a, 4)->0[t] == read_bytes(
            m0,
            a,
            4,
        )->0[t] by {
            assert(s.contains(addr_plus(a, t)) && m0.bytes.contains_key(addr_plus(a, t)));
        }
        assert(read_bytes(m1, a, 4)->0 =~= read_bytes(m0, a, 4)->0);
    } else if read_bytes(m1, a, 4) is Some {
        assert forall|t: int| 0 <= t < 4 implies #[trigger] m0.bytes.contains_key(
            addr_plus(a, t),
        ) by {
            assert(m1.bytes.contains_key(addr_plus(a, t)));
        }
    }
}

/// `m1` is `m0` but for the bytes `bytes` at `at`, which it holds.
// verus-lint: allow(bytes): the bytes that one write leaves
#[verifier::opaque]
spec fn put_at(m0: Mem, m1: Mem, at: Addr, bytes: Seq<u8>) -> bool {
    &&& agree_on(m0, m1, byte_range(at, bytes.len()).complement())
    &&& forall|t: int| 0 <= t < bytes.len() ==> byte_in(m1, addr_plus(at, t), #[trigger] bytes[t])
}

/// Where run `run` lies in a table whose rows have `width` words.
spec fn run_place(args: Args, b: BufferIx, width: int, run: TableRun) -> Addr {
    addr_plus(args.base[id_of(b)], 4 * (width * run.spec_first_row()))
}

/// Bytes that lie from word `first` on: word `first + k` reads bytes `4 * k` to `4 * k + 4` of
/// them.
proof fn lemma_read_put(m: Mem, base: Addr, first: int, bytes: Seq<u8>, k: int)
    requires
        forall|t: int|
            0 <= t < bytes.len() ==> byte_in(
                m,
                addr_plus(addr_plus(base, 4 * first), t),
                #[trigger] bytes[t],
            ),
        0 <= k && 4 * k + 4 <= bytes.len(),
    ensures
        read_bytes(m, addr_plus(base, 4 * (first + k)), 4) == Some(
            bytes.subrange(4 * k, 4 * k + 4),
        ),
{
    let a = addr_plus(base, 4 * (first + k));
    assert forall|t: int| 0 <= t < 4 implies #[trigger] m.bytes.contains_key(addr_plus(a, t))
        && m.bytes[addr_plus(a, t)] == bytes[4 * k + t] by {
        assert(byte_in(m, addr_plus(addr_plus(base, 4 * first), 4 * k + t), bytes[4 * k + t]));
        assert(addr_plus(addr_plus(base, 4 * first), 4 * k + t) == addr_plus(a, t));
    }
    assert(read_bytes(m, a, 4)->0 =~= bytes.subrange(4 * k, 4 * k + 4));
}

/// A word of the run that was put is the update's new word.
proof fn lemma_word_put(m0: Mem, m1: Mem, args: Args, b: BufferIx, u: TableUpdate, j: int, i: int)
    requires
        0 <= j < u.sent.len(),
        run_right(u.sent[j], u.width, u.after),
        args.base.contains_key(id_of(b)),
        put_at(m0, m1, run_place(args, b, u.width, u.sent[j]), u.sent[j].spec_bytes()),
        in_run(u.sent[j], u.width, i),
    ensures
        buffer_word(m1, args, b, WordKindData::I32, i) == Some(u.after[i] as int),
{
    let (first, bytes) = (u.width * u.sent[j].spec_first_row(), u.sent[j].spec_bytes());
    let k = i - first;
    lemma_word_of_bytes(m1, args, b, WordKindData::I32, i);
    assert(0 <= k && 4 * k + 4 <= bytes.len() && decode_word(
        WordKind::I32,
        bytes.subrange(4 * k, 4 * k + 4),
    ) == u.after[first + k]) by {
        reveal(holds_words);
    }
    assert(read_bytes(m1, addr_plus(args.base[id_of(b)], 4 * (first + k)), 4) == Some(
        bytes.subrange(4 * k, 4 * k + 4),
    )) by {
        reveal(put_at);
        lemma_read_put(m1, args.base[id_of(b)], first, bytes, k);
    }
}

/// A word outside the run is the one that was there.
proof fn lemma_word_stays(m0: Mem, m1: Mem, args: Args, b: BufferIx, u: TableUpdate, j: int, i: int)
    requires
        0 <= j < u.sent.len(),
        run_right(u.sent[j], u.width, u.after),
        put_at(m0, m1, run_place(args, b, u.width, u.sent[j]), u.sent[j].spec_bytes()),
        !in_run(u.sent[j], u.width, i),
    ensures
        buffer_word(m1, args, b, WordKindData::I32, i) == buffer_word(
            m0,
            args,
            b,
            WordKindData::I32,
            i,
        ),
{
    let at = run_place(args, b, u.width, u.sent[j]);
    let (n, a) = (u.sent[j].spec_bytes().len(), addr_plus(args.base[id_of(b)], 4 * i));
    lemma_word_of_bytes(m0, args, b, WordKindData::I32, i);
    lemma_word_of_bytes(m1, args, b, WordKindData::I32, i);
    assert(n == 4 * (u.width * u.sent[j].spec_row_count())) by {
        reveal(holds_words);
    }
    reveal(put_at);
    let s = byte_range(at, n).complement();
    assert forall|t: int| 0 <= t < 4 implies #[trigger] s.contains(addr_plus(a, t)) by {}
    lemma_reads_agree(m0, m1, a, s);
}

/// **A record that puts its run takes the table one run further.**
proof fn lemma_run_lands(m0: Mem, m1: Mem, args: Args, b: BufferIx, u: TableUpdate, j: int)
    requires
        update_of(u),
        0 <= j < u.sent.len(),
        args.base.contains_key(id_of(b)),
        put_at(m0, m1, run_place(args, b, u.width, u.sent[j]), u.sent[j].spec_bytes()),
        copied_words_below(m0, args, b, u, j),
    ensures
        copied_words_below(m1, args, b, u, j + 1),
{
    assert(run_right(u.sent[j], u.width, u.after)) by {
        reveal(update_of);
    }
    reveal(copied_words_below);
    assert forall|i: int|
        0 <= i < u.after.len() && copied_word_below(
            u,
            j + 1,
            i,
        ) is Some implies #[trigger] buffer_word(m1, args, b, WordKindData::I32, i)
        == copied_word_below(u, j + 1, i) by {
        if in_run(u.sent[j], u.width, i) {
            assert(in_runs(u.sent, u.width, j + 1, i)) by {
                reveal(in_runs);
            }
            lemma_word_put(m0, m1, args, b, u, j, i);
        } else {
            assert(in_runs(u.sent, u.width, j + 1, i) == in_runs(u.sent, u.width, j, i)) by {
                reveal(in_runs);
            }
            lemma_word_stays(m0, m1, args, b, u, j, i);
            assert(buffer_word(m0, args, b, WordKindData::I32, i) == copied_word_below(u, j, i));
        }
    }
}

// ---------------------------------------------------------------- 2. One record, unit by unit
/// Memory where unit `u` of a record starts, or, after its last unit, where the record ends.
spec fn mem_at(st: PlanInvocation, u: int) -> Mem {
    if u < st.units.len() {
        entry(st.units[u])
    } else {
        invocation_exit(st)
    }
}

/// No event of unit `u` of the record writes a byte of buffer `b`.
#[verifier::opaque]
spec fn unit_misses(d: Deployment, st: PlanInvocation, u: int, b: BufferId) -> bool {
    forall|j: int|
        0 <= j < st.units[u].events.len() ==> views_write_bytes(
            (#[trigger] st.units[u].events[j]).m0,
            st.args,
            contract_of(d, st.plan, u).events[j].writes,
        ).disjoint(buffer_bytes(st.args, d.plans[st.plan as int].frame, b))
}

/// A unit that writes no byte of buffer `b` (`unit_misses`) leaves it as it was.
proof fn lemma_unit_rests(d: Deployment, st: PlanInvocation, u: int, b: BufferId, j: int)
    requires
        invocation_physical(d, st),
        0 <= u < st.units.len() && 0 <= j < st.units[u].events.len(),
        unit_misses(d, st, u, b),
    ensures
        agree_on(
            entry(st.units[u]),
            st.units[u].events[j].m1,
            buffer_bytes(st.args, d.plans[st.plan as int].frame, b),
        ),
    decreases j,
{
    let s = buffer_bytes(st.args, d.plans[st.plan as int].frame, b);
    let ev = st.units[u].events[j];
    let ce = contract_of(d, st.plan, u).events[j];
    assert(event_ok(ce, st.args, ev) && ints_hold(ce.int_pre, ev.m0, st.args) && event_chain_ok(
        st.units[u],
    )) by {
        reveal(invocation_physical);
    }
    assert(views_write_bytes(ev.m0, st.args, ce.writes).disjoint(s)) by {
        reveal(unit_misses);
    }
    assert(agree_on(ev.m0, ev.m1, s)) by {
        assert forall|x: Addr| #[trigger] s.contains(x) implies ev.stores.complement().contains(
            x,
        ) by {}
    }
    if j > 0 {
        lemma_unit_rests(d, st, u, b, j - 1);
        assert(st.units[u].events[j - 1].m1 == st.units[u].events[j - 1 + 1].m0);
    }
}

/// Units `u0` to `u1` of a record, none of which writes the buffer, leave it as it was.
proof fn lemma_units_rest(d: Deployment, st: PlanInvocation, u0: int, u1: int, b: BufferId)
    requires
        invocation_physical(d, st),
        0 <= u0 <= u1 <= st.units.len(),
        forall|u: int| u0 <= u < u1 ==> #[trigger] unit_misses(d, st, u, b),
    ensures
        agree_on(
            mem_at(st, u0),
            mem_at(st, u1),
            buffer_bytes(st.args, d.plans[st.plan as int].frame, b),
        ),
    decreases u1 - u0,
{
    if u0 < u1 {
        let u = u1 - 1;
        lemma_units_rest(d, st, u0, u, b);
        assert(invocation_shape_ok(d, st)) by {
            reveal(invocation_physical);
        }
        assert(st.units[u].args == st.args && event_chain_ok(st.units[u]));
        assert(unit_misses(d, st, u, b));
        lemma_unit_rests(d, st, u, b, st.units[u].events.len() - 1);
        assert(exit(st.units[u]) == mem_at(st, u1));
    }
}

/// An event of the plan that is not the one upload of the buffer misses it.
proof fn lemma_others_miss(d: Deployment, st: PlanInvocation, u0: int, b: BufferId, u: int)
    requires
        invocation_physical(d, st),
        only_upload_writes(d, st.plan, u0, 0, b) && u != u0 || never_written(d, st.plan, b),
        0 <= u < st.units.len(),
    ensures
        unit_misses(d, st, u, b),
{
    reveal(invocation_physical);
    reveal(unit_misses);
    assert forall|j: int| 0 <= j < st.units[u].events.len() implies views_write_bytes(
        (#[trigger] st.units[u].events[j]).m0,
        st.args,
        contract_of(d, st.plan, u).events[j].writes,
    ).disjoint(buffer_bytes(st.args, d.plans[st.plan as int].frame, b)) by {
        let ev = st.units[u].events[j];
        assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
        assert(plan_event(d, st.plan, u, j) && args_ok(d, st.plan, st.args));
        assert(ints_hold(contract_of(d, st.plan, u).events[j].int_pre, ev.m0, st.args));
        reveal(only_upload_writes);
        reveal(never_written);
    }
}

// ---------------------------------------------------------------- 3. The records of a run
/// What the walk reads: the plans, the shape of the table (rows, words a row), the notes, and the
/// table's buffer.
ghost struct Notes {
    /// The rows of the table and the words of a row.
    shape: (int, int),
    /// The updates, the token record that each went before, and its first record.
    tables: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    /// The table's buffer.
    b: BufferIx,
}

impl Notes {
    /// Update `i`.
    spec fn up(self, i: int) -> TableUpdate {
        self.tables.0[i].update
    }

    /// The record of run `j` of update `i`; the one after its last run, at the end.
    spec fn at(self, i: int, j: int) -> int {
        self.tables.2[i] + j
    }

    /// The table's words.
    spec fn words(self) -> int {
        self.shape.1 * self.shape.0
    }
}

/// The table on the GPU when record `q` starts, or when it ends.
spec fn table_at(r: Run, q: int, b: BufferIx, ended: bool) -> GpuTable {
    let st = r.invocations[q];
    GpuTable {
        mem: if ended {
            invocation_exit(st)
        } else {
            invocation_entry(st)
        },
        args: st.args,
        buf: b,
    }
}

/// The table on the GPU where unit `u` of record `q` starts.
spec fn table_in(r: Run, q: int, b: BufferIx, u: int) -> GpuTable {
    GpuTable { mem: entry(r.invocations[q].units[u]), args: r.invocations[q].args, buf: b }
}

/// **The table holds `words` where each unit of record `st` starts.**
#[verifier::opaque]
pub(super) open spec fn units_find(st: PlanInvocation, b: BufferIx, words: Seq<u32>) -> bool {
    forall|u: int|
        0 <= u < st.units.len() ==> buffer_holds_words(
            entry(#[trigger] st.units[u]),
            st.args,
            b,
            words,
        )
}

/// Record `q` puts run `run` at its place, by one unit of one event, and no other unit of it writes
/// the table.
#[verifier::opaque]
spec fn run_there(d: Deployment, r: Run, q: int, b: BufferIx, width: int, run: TableRun) -> bool {
    let st = r.invocations[q];
    exists|u: int|
        {
            &&& #[trigger] only_upload_writes(d, st.plan, u, 0, id_of(b)) && 0 <= u < st.units.len()
            &&& put_at(
                entry(st.units[u]),
                exit(st.units[u]),
                run_place(st.args, b, width, run),
                run.spec_bytes(),
            )
        }
}

/// The table has one address in records 0 to `k`, and lies whole in its buffer.
#[verifier::opaque]
spec fn placed_alike(d: Deployment, r: Run, k: nat, h: Notes) -> bool {
    forall|q: int|
        0 <= q <= k ==> {
            let (st, b) = (#[trigger] r.invocations[q], id_of(h.b));
            &&& st.args.base.contains_key(b) && st.args.base[b] == r.invocations[0].args.base[b]
            &&& buffer_bytes(st.args, d.plans[st.plan as int].frame, b) == byte_range(
                st.args.base[b],
                (4 * h.words()) as nat,
            )
        }
}

/// The records one after another: each finished one met its contracts, and starts where the one
/// before ended.
#[verifier::opaque]
spec fn records_chained(d: Deployment, r: Run, k: nat) -> bool {
    &&& k < r.invocations.len()
    &&& forall|q: int| 0 <= q <= k ==> invocation_physical(d, #[trigger] r.invocations[q])
    &&& forall|q: int|
        0 <= q < k ==> invocation_exit(#[trigger] r.invocations[q]) == invocation_entry(
            r.invocations[q + 1],
        )
}

/// The notes in order (`path::calls::given::lemma_notes_kept`), up to record `n`.
#[verifier::opaque]
spec fn notes_chained(h: Notes) -> bool {
    &&& h.tables.0.len() == h.tables.1.len() && h.tables.0.len() == h.tables.2.len() && 0
        <= h.words()
    &&& forall|i: int|
        #![trigger h.tables.0[i]]
        0 <= i < h.tables.0.len() ==> {
            let (u, n) = (h.tables.0[i].update, h.tables.1[i]);
            &&& update_of(u) && (u.held <==> i > 0) && 0 < h.tables.2[i] && h.tables.2[i]
                + u.sent.len() <= n && u.width == h.shape.1 && u.after.len() == h.words()
            &&& i > 0 ==> u.before == h.tables.0[i - 1].update.after && h.tables.1[i - 1]
                < h.tables.2[i]
        }
    &&& forall|i: int, j: int|
        0 <= i < j < h.tables.1.len() ==> #[trigger] h.tables.1[i] < #[trigger] h.tables.1[j]
}

/// **What each record up to `n` does to the table**: the runs of the notes put their rows, and each
/// other record but the load writes none of it.
#[verifier::opaque]
spec fn table_writes_of_records(d: Deployment, r: Run, n: int, h: Notes) -> bool {
    let first_only = false;
    &&& forall|i: int, j: int|
        0 <= i < h.tables.0.len() && h.tables.1[i] <= n && 0 <= j < h.tables.0[i].update.sent.len()
            && !(first_only && 0 < j) ==> run_there(
            d,
            r,
            h.at(i, j),
            h.b,
            h.shape.1,
            #[trigger] h.tables.0[i].update.sent[j],
        )
    &&& forall|q: int|
        0 < q <= n ==> never_written(d, (#[trigger] r.invocations[q]).plan, id_of(h.b)) || exists|
            i: int,
        | #[trigger]
            run_of_note(h.tables, i, q, n)
}

/// All that the walk over the records needs of the run and the notes.
spec fn walk(d: Deployment, r: Run, k: nat, n: int, h: Notes) -> bool {
    0 <= n <= k && records_chained(d, r, k) && placed_alike(d, r, k, h) && notes_chained(h)
        && table_writes_of_records(d, r, n, h)
}

/// A record from an update's last run on, up to its token record, or one between the token record
/// of an update and the first run of the next, is a run of no note. With one table there is none
/// between the last run and the token record.
proof fn lemma_between(h: Notes, i: int, q: int, n: int, z: int)
    requires
        notes_chained(h),
        0 <= i < h.tables.0.len(),
        h.at(i, h.up(i).sent.len() as int) <= q <= h.tables.1[i] || 0 < i && h.tables.1[i - 1] < q
            < h.at(i, 0),
    ensures
        0 < q <= h.tables.1[i],
        !run_of_note(h.tables, z, q, n),
{
    reveal(notes_chained);
    assert(h.tables.2[i] + h.tables.0[i].update.sent.len() <= h.tables.1[i] && h.tables.0[i].update
        == h.up(i));
    if i > 0 {
        assert(h.tables.1[i - 1] < h.tables.2[i]);
    }
    if run_of_note(h.tables, z, q, n) {
        assert(h.tables.0[z].update == h.up(z) && h.tables.2[z] + h.up(z).sent.len()
            <= h.tables.1[z]);
        if z < i {
            assert(h.tables.1[z] < h.tables.1[i]);
            assert(z < i - 1 ==> h.tables.1[z] < h.tables.1[i - 1]);
        } else if i < z {
            assert(h.tables.1[z - 1] < h.at(z, 0));
            assert(i < z - 1 ==> h.tables.1[i] < h.tables.1[z - 1]);
        }
    }
}

/// A record that is a run of no note (`lemma_between`) writes none of the table.
proof fn lemma_no_run(d: Deployment, r: Run, k: nat, n: int, h: Notes, i: int, q: int)
    requires
        walk(d, r, k, n, h),
        0 <= i < h.tables.0.len() && h.tables.1[i] <= n,
        h.at(i, h.up(i).sent.len() as int) <= q <= h.tables.1[i] || 0 < i && h.tables.1[i - 1] < q
            < h.at(i, 0),
    ensures
        0 < q <= n && never_written(d, r.invocations[q].plan, id_of(h.b)),
{
    lemma_between(h, i, q, n, 0);
    if exists|z: int| #[trigger] run_of_note(h.tables, z, q, n) {
        let z = choose|z: int| #[trigger] run_of_note(h.tables, z, q, n);
        lemma_between(h, i, q, n, z);
    }
    reveal(table_writes_of_records);
    let st = r.invocations[q];
}

/// A record that writes none of the table leaves its words, for each of its units too.
proof fn lemma_quiet_record(d: Deployment, r: Run, k: nat, h: Notes, q: int)
    requires
        records_chained(d, r, k) && placed_alike(d, r, k, h),
        0 <= q <= k && 0 <= h.words(),
        never_written(d, r.invocations[q].plan, id_of(h.b)),
    ensures
        table_words_unchanged(table_at(r, q, h.b, false), table_at(r, q, h.b, true), h.words()),
        forall|u: int|
            0 <= u < r.invocations[q].units.len() ==> table_words_unchanged(
                table_at(r, q, h.b, false),
                #[trigger] table_in(r, q, h.b, u),
                h.words(),
            ),
{
    let (st, b) = (r.invocations[q], id_of(h.b));
    reveal(records_chained);
    reveal(placed_alike);
    assert(invocation_shape_ok(d, st)) by {
        reveal(invocation_physical);
    }
    assert forall|u: int| 0 <= u < st.units.len() implies #[trigger] unit_misses(d, st, u, b) by {
        lemma_others_miss(d, st, -1, b, u);
    }
    lemma_units_rest(d, st, 0, st.units.len() as int, b);
    lemma_rests(table_at(r, q, h.b, false), table_at(r, q, h.b, true), h.words());
    assert forall|u: int| 0 <= u < st.units.len() implies table_words_unchanged(
        table_at(r, q, h.b, false),
        #[trigger] table_in(r, q, h.b, u),
        h.words(),
    ) by {
        lemma_units_rest(d, st, 0, u, b);
        lemma_rests(table_at(r, q, h.b, false), table_in(r, q, h.b, u), h.words());
    }
}

/// From the end of one record to the start of the next nothing moves.
proof fn lemma_next_record(d: Deployment, r: Run, k: nat, h: Notes, q: int)
    requires
        records_chained(d, r, k) && placed_alike(d, r, k, h),
        0 <= q < k && 0 <= h.words(),
    ensures
        table_words_unchanged(table_at(r, q, h.b, true), table_at(r, q + 1, h.b, false), h.words()),
{
    reveal(records_chained);
    reveal(placed_alike);
    let (s0, s1) = (r.invocations[q], r.invocations[q + 1]);
    lemma_rests(table_at(r, q, h.b, true), table_at(r, q + 1, h.b, false), h.words());
}

/// Records after `q0` that write none of the table hand its words on to the start of `q1`.
proof fn lemma_quiet_records(
    d: Deployment,
    r: Run,
    k: nat,
    h: Notes,
    q0: int,
    q1: int,
    words: Seq<u32>,
)
    requires
        records_chained(d, r, k) && placed_alike(d, r, k, h),
        0 <= q0 < q1 <= k && words.len() == h.words(),
        forall|q: int|
            q0 < q < q1 ==> never_written(d, (#[trigger] r.invocations[q]).plan, id_of(h.b)),
        buffer_holds_words(invocation_exit(r.invocations[q0]), r.invocations[q0].args, h.b, words),
    ensures
        buffer_holds_words(invocation_entry(r.invocations[q1]), r.invocations[q1].args, h.b, words),
    decreases q1 - q0,
{
    let q = q1 - 1;
    if q0 < q {
        lemma_quiet_records(d, r, k, h, q0, q, words);
        assert(never_written(d, r.invocations[q].plan, id_of(h.b)));
        lemma_quiet_record(d, r, k, h, q);
        lemma_table_rests(table_at(r, q, h.b, false), table_at(r, q, h.b, true), words);
    }
    lemma_next_record(d, r, k, h, q);
    lemma_table_rests(table_at(r, q, h.b, true), table_at(r, q1, h.b, false), words);
}

/// Units `us.0` to `us.1` of record `q`, none of which writes the table, keep what it holds after
/// the first `up.1` runs of update `up.0`.
proof fn lemma_units_keep(
    d: Deployment,
    r: Run,
    k: nat,
    h: Notes,
    q: int,
    us: (int, int),
    up: (TableUpdate, int),
)
    requires
        records_chained(d, r, k) && placed_alike(d, r, k, h),
        0 <= q <= k && 0 <= us.0 <= us.1 <= r.invocations[q].units.len() && up.0.after.len()
            == h.words(),
        forall|v: int|
            us.0 <= v < us.1 ==> #[trigger] unit_misses(d, r.invocations[q], v, id_of(h.b)),
        copied_words_below(mem_at(r.invocations[q], us.0), r.invocations[q].args, h.b, up.0, up.1),
    ensures
        copied_words_below(mem_at(r.invocations[q], us.1), r.invocations[q].args, h.b, up.0, up.1),
{
    let st = r.invocations[q];
    assert(invocation_physical(d, st)) by {
        reveal(records_chained);
    }
    assert(st.args.base.contains_key(id_of(h.b)) && buffer_bytes(
        st.args,
        d.plans[st.plan as int].frame,
        id_of(h.b),
    ) == byte_range(st.args.base[id_of(h.b)], (4 * h.words()) as nat)) by {
        reveal(placed_alike);
    }
    lemma_units_rest(d, st, us.0, us.1, id_of(h.b));
    let at = |m: Mem| GpuTable { mem: m, args: st.args, buf: h.b };
    lemma_rests(at(mem_at(st, us.0)), at(mem_at(st, us.1)), h.words());
    lemma_copied_words_unchanged(at(mem_at(st, us.0)), at(mem_at(st, us.1)), up.0, up.1);
}

/// **A record that puts run `j` of an update takes the table one run further**, from its start to
/// its end.
proof fn lemma_run_record(d: Deployment, r: Run, k: nat, h: Notes, q: int, u: TableUpdate, j: int)
    requires
        records_chained(d, r, k) && placed_alike(d, r, k, h),
        0 <= q <= k,
        update_of(u) && 0 <= j < u.sent.len() && u.width == h.shape.1 && u.after.len() == h.words(),
        run_there(d, r, q, h.b, h.shape.1, u.sent[j]),
        copied_words_below(invocation_entry(r.invocations[q]), r.invocations[q].args, h.b, u, j),
    ensures
        copied_words_below(invocation_exit(r.invocations[q]), r.invocations[q].args, h.b, u, j + 1),
{
    let (st, b) = (r.invocations[q], id_of(h.b));
    reveal(run_there);
    let u0 = choose|u0: int|
        {
            &&& #[trigger] only_upload_writes(d, st.plan, u0, 0, b) && 0 <= u0 < st.units.len()
            &&& put_at(
                entry(st.units[u0]),
                exit(st.units[u0]),
                run_place(st.args, h.b, h.shape.1, u.sent[j]),
                u.sent[j].spec_bytes(),
            )
        };
    assert(invocation_physical(d, st) && invocation_shape_ok(d, st)) by {
        reveal(records_chained);
        reveal(invocation_physical);
    }
    assert(st.args.base.contains_key(b)) by {
        reveal(placed_alike);
    }
    assert forall|v: int| 0 <= v < st.units.len() && v != u0 implies #[trigger] unit_misses(
        d,
        st,
        v,
        b,
    ) by {
        lemma_others_miss(d, st, u0, b, v);
    }
    lemma_units_keep(d, r, k, h, q, (0, u0), (u, j));
    lemma_run_lands(entry(st.units[u0]), exit(st.units[u0]), st.args, h.b, u, j);
    assert(exit(st.units[u0]) == mem_at(st, u0 + 1));
    lemma_units_keep(d, r, k, h, q, (u0 + 1, st.units.len() as int), (u, j + 1));
}

/// **What the table holds after the first `j` runs of update `i`**, where the next record starts.
proof fn lemma_copied_words_below(d: Deployment, r: Run, k: nat, n: int, h: Notes, i: int, j: int)
    requires
        walk(d, r, k, n, h),
        0 <= i < h.tables.0.len() && h.tables.1[i] <= n,
        0 <= j <= h.up(i).sent.len(),
    ensures
        copied_words_below(
            invocation_entry(r.invocations[h.at(i, j)]),
            r.invocations[h.at(i, j)].args,
            h.b,
            h.up(i),
            j,
        ),
    decreases i, 0nat, j,
{
    let (u, q) = (h.up(i), h.at(i, j));
    assert(update_of(u) && (u.held <==> i > 0) && 0 < h.at(i, 0) && h.at(i, 0) + u.sent.len()
        <= h.tables.1[i] && u.width == h.shape.1 && u.after.len() == h.words() && 0 <= h.words()
        && (i > 0 ==> u.before == h.up(i - 1).after && h.tables.1[i - 1] < h.at(i, 0) && h.up(
        i - 1,
    ).after.len() == h.words())) by {
        reveal(notes_chained);
        assert(h.tables.0[i].update == u);
        if i > 0 {
            assert(h.tables.0[i - 1].update == h.up(i - 1));
        }
    }
    if j > 0 {
        lemma_copied_words_below(d, r, k, n, h, i, j - 1);
        assert(run_there(d, r, h.at(i, j - 1), h.b, h.shape.1, h.tables.0[i].update.sent[j - 1]))
            by {
            reveal(table_writes_of_records);
        }
        lemma_run_record(d, r, k, h, q - 1, u, j - 1);
        lemma_next_record(d, r, k, h, q - 1);
        lemma_copied_words_unchanged(
            table_at(r, q - 1, h.b, true),
            table_at(r, q, h.b, false),
            u,
            j,
        );
    } else {
        if i > 0 {
            let t = h.tables.1[i - 1] as int;
            lemma_after(d, r, k, n, h, i - 1);
            assert forall|m: int| t < m < q implies never_written(
                d,
                (#[trigger] r.invocations[m]).plan,
                id_of(h.b),
            ) by {
                lemma_no_run(d, r, k, n, h, i, m);
            }
            lemma_quiet_records(d, r, k, h, t, q, h.up(i - 1).after);
        }
        lemma_update_begins(invocation_entry(r.invocations[q]), r.invocations[q].args, h.b, u);
    }
}

/// **The table holds the words after update `i` when its token record starts, where each of its
/// units does, and when it ends.**
proof fn lemma_after(d: Deployment, r: Run, k: nat, n: int, h: Notes, i: int)
    requires
        walk(d, r, k, n, h),
        0 <= i < h.tables.0.len(),
        i + 1 < h.tables.1.len() && h.tables.1[i + 1] <= n || h.tables.1[i] <= n,
    ensures
        h.tables.1[i] <= n,
        buffer_holds_words(
            invocation_entry(r.invocations[h.tables.1[i] as int]),
            r.invocations[h.tables.1[i] as int].args,
            h.b,
            h.up(i).after,
        ),
        buffer_holds_words(
            invocation_exit(r.invocations[h.tables.1[i] as int]),
            r.invocations[h.tables.1[i] as int].args,
            h.b,
            h.up(i).after,
        ),
        units_find(r.invocations[h.tables.1[i] as int], h.b, h.up(i).after),
    decreases i, 1nat, 0int,
{
    let (u, t) = (h.up(i), h.tables.1[i] as int);
    let e = h.at(i, u.sent.len() as int);
    assert(0 < e <= t <= n && update_of(u) && u.after.len() == h.words() && 0 <= h.words()) by {
        reveal(notes_chained);
        assert(h.tables.0[i].update == u);
    }
    lemma_copied_words_below(d, r, k, n, h, i, u.sent.len() as int);
    lemma_update_done(invocation_entry(r.invocations[e]), r.invocations[e].args, h.b, u);
    if e < t {
        // The records between the last run and the token record send other tables.
        lemma_no_run(d, r, k, n, h, i, e);
        lemma_quiet_record(d, r, k, h, e);
        lemma_table_rests(table_at(r, e, h.b, false), table_at(r, e, h.b, true), u.after);
        assert forall|m: int| e < m < t implies never_written(
            d,
            (#[trigger] r.invocations[m]).plan,
            id_of(h.b),
        ) by {
            lemma_no_run(d, r, k, n, h, i, m);
        }
        lemma_quiet_records(d, r, k, h, e, t, u.after);
    }
    lemma_no_run(d, r, k, n, h, i, t);
    lemma_quiet_record(d, r, k, h, t);
    lemma_table_rests(table_at(r, t, h.b, false), table_at(r, t, h.b, true), u.after);
    assert(units_find(r.invocations[t], h.b, u.after)) by {
        reveal(units_find);
        assert forall|v: int| 0 <= v < r.invocations[t].units.len() implies buffer_holds_words(
            entry(#[trigger] r.invocations[t].units[v]),
            r.invocations[t].args,
            h.b,
            u.after,
        ) by {
            lemma_table_rests(table_at(r, t, h.b, false), table_in(r, t, h.b, v), u.after);
        }
    }
}

// ---------------------------------------------------------------- 4. One run, from the session
/// A staged op, replayed from any memory, ends with its bytes at the destination and changed
/// nothing else.
proof fn lemma_staged_lands(m0: Mem, o: DeviceOp, dst: DevRange, bytes: Seq<u8>)
    requires
        staged_ok(o),
        o.staged == Some(staged_mem(dst, bytes)) && bytes.len() == dst.len(),
    ensures
        put_at(m0, apply(m0, o.event), dst.addr(), bytes),
{
    reveal(staged_ok);
    reveal(put_at);
    let (b, m1) = (staged_mem(dst, bytes), apply(m0, o.event));
    assert forall|a: Addr| #[trigger]
        byte_range(dst.addr(), bytes.len()).complement().contains(
            a,
        ) implies !o.event.stores.contains(a) by {
        assert(!dst.addrs().contains(a));
    }
    assert forall|t: int| 0 <= t < bytes.len() implies byte_in(
        m1,
        addr_plus(dst.addr(), t),
        #[trigger] bytes[t],
    ) by {
        let a = addr_plus(dst.addr(), t);
        assert(dst.addrs().contains(a));
        assert(b.bytes.contains_key(a) && b.bytes[a] == bytes[t]);
    }
}

/// The event of a finished upload, as the record has it, ends with its bytes at the destination and
/// changed nothing else.
proof fn lemma_staged_put(d: Deployment, r: Run, k: nat, e: EventRef, x: Uploaded)
    requires
        unfinished_physical(d, r, k),
        e.step <= k,
        uploaded(d, r, e, x),
        is_event(d, r, e),
    ensures
        put_at(event_at(r, e).m0, event_at(r, e).m1, x.dst.addr(), x.bytes),
{
    reveal(uploaded);
    lemma_unfinished(d, r, k);
    let o = r.trace.ops[x.op];
    assert(finished(o)) by {
        reveal(invocations_complete);
    }
    lemma_staged_op(d, r, x.op);
    assert(event_at(r, e).m1 == apply(event_at(r, e).m0, o.event)) by {
        reveal(invocations_replay_through);
        assert(r.trace.ops[x.op] == o);
    }
    lemma_staged_lands(event_at(r, e).m0, o, x.dst, x.bytes);
}

/// A record that sends a run by one copy of an update plan: the record, the plan, the table's rows
/// and the words of a row, the run, the copy's place in the plan, and the inbox that has the run's
/// bytes.
ghost struct TableRunUpload {
    q: int,
    u: UpdatePlan,
    size: (int, int),
    run: TableRun,
    c: int,
    part: InboxPart,
}

/// The record ran the plan at the run's integers, the copy's fill states that it copies, and the
/// inbox has the run's bytes at every event of the record.
#[verifier::opaque]
spec fn run_sent_by(raw: DeploymentData, r: Run, x: TableRunUpload) -> bool {
    let (st, y, bytes) = (r.invocations[x.q], x.u.copies@[x.c], x.run.spec_bytes());
    &&& st.plan == x.u.plan && st.args.ints == ints_den(
        run_ints(x.u, x.size.1, x.run.spec_first_row()),
    ) && args_ok(raw.den(), st.plan, st.args)
    &&& update_opened(raw, x.u, x.size.0, x.size.1) && 0 <= x.c < x.u.copies@.len()
    &&& 0 <= x.run.spec_first_row() && x.run.spec_row_count() == x.u.rows && x.run.spec_first_row()
        + x.run.spec_row_count() <= x.size.0
    &&& bytes.len() == 4 * (x.size.1 * x.run.spec_row_count())
    &&& fill_states(raw, x.u.plan as int, y.fill as int, y.slot, y.inbox, x.size.1 * x.u.rows)
    &&& x.part.buffer == y.inbox && x.part.start == 0 && x.part.end == bytes.len()
    &&& forall|e: EventRef| #[trigger]
        in_records(r, e) && e.step == x.q ==> part_in_memory(
            event_at(r, e).m1,
            st.args,
            x.part,
            bytes,
        )
}

/// What the plan says of the copy: its slot and its table as long as they are, the upload, and the
/// one writer of each.
proof fn lemma_copy_plan(raw: DeploymentData, r: Run, x: TableRunUpload)
    requires
        run_sent_by(raw, r, x),
    ensures
        ({
            let (q, y, words) = (x.u.plan as int, x.u.copies@[x.c], x.size.1 * x.u.rows);
            let f = raw.plans@[q].frame;
            &&& q < raw.plans@.len() && 0 < words && x.run.spec_bytes().len() == 4 * words
            &&& const_len(f, y.table.0 as int, 4 * (x.size.1 * x.size.0)) && const_len(
                f,
                y.slot.0 as int,
                4 * words,
            )
            &&& const_len(f, y.inbox.0 as int, 4 * words)
            &&& y.upload < raw.plans@[q].units@.len() && upload_in(
                raw.devices@,
                f,
                contract_at(raw, q, y.upload as int),
            )
            &&& only_upload_writes(raw.den(), q as nat, y.upload as int, 0, id_of(y.table))
                && only_upload_writes(raw.den(), q as nat, y.fill as int, 0, id_of(y.slot))
        }),
{
    reveal(run_sent_by);
    let (y, words) = (x.u.copies@[x.c], x.size.1 * x.u.rows);
    assert(0 < x.size.1 && 0 < x.u.rows && copy_opened(
        raw,
        x.u.plan as int,
        y,
        x.u.first,
        words,
        x.size.1 * x.size.0,
    )) by {
        reveal(update_opened);
    }
    vstd::arithmetic::mul::lemma_mul_strictly_positive(x.size.1, x.u.rows as int);
    reveal(copy_opened);
}

/// **What the fill left in the slot are the run's bytes**: the fill's contract says that the slot
/// is then the inbox, which has them.
proof fn lemma_slot_has_run(
    raw: DeploymentData,
    r: Run,
    k: nat,
    x: TableRunUpload,
    e: EventRef,
    z: Uploaded,
)
    requires
        readout_facts(raw) && unfinished_physical(raw.den(), r, k),
        0 < x.q <= k && e.step == x.q,
        run_sent_by(raw, r, x),
        uploaded(raw.den(), r, e, z),
        z.slot.addr() == r.invocations[x.q].args.base[id_of(x.u.copies@[x.c].slot)] && z.slot.len()
            == x.run.spec_bytes().len(),
    ensures
        z.bytes == x.run.spec_bytes(),
{
    let (st, y, bytes, words) = (
        r.invocations[x.q],
        x.u.copies@[x.c],
        x.run.spec_bytes(),
        x.size.1 * x.u.rows,
    );
    let (slot, inbox, m) = (
        st.args.base[id_of(y.slot)],
        st.args.base[id_of(y.inbox)],
        event_at(r, z.fill).m1,
    );
    lemma_copy_plan(raw, r, x);
    assert(z.fill.step == e.step && is_event(raw.den(), r, z.fill) && event_at(r, z.fill).stores
        == z.slot.addrs() && holds_at(m, z.slot@, z.bytes) && z.bytes.len() == z.slot.len()) by {
        reveal(uploaded);
    }
    assert(fill_states(raw, x.u.plan as int, y.fill as int, y.slot, y.inbox, words) && st.plan
        == x.u.plan && part_in_memory(m, st.args, x.part, bytes) && x.part.start == 0 && x.part.end
        == bytes.len() && x.part.buffer == y.inbox) by {
        reveal(run_sent_by);
        assert(in_records(r, z.fill));
    }
    assert(z.slot.addrs().contains(slot));
    assert forall|t: int| 0 <= t < bytes.len() implies #[trigger] z.bytes[t] == bytes[t] by {
        lemma_fill_equal(raw, r, k, x.q, (y.fill as int, y.slot, y.inbox, words), z.fill, t);
        assert(m.bytes[addr_plus(slot, t)] == z.bytes[t]) by {
            reveal(holds_at);
            assert(z.slot.device() == z.slot@.device() && z.slot.base() == z.slot@.base());
            assert(addr_plus(slot, t) == Addr {
                device: z.slot.device(),
                offset: z.slot.base() + t,
            });
        }
        assert(m.bytes[addr_plus(inbox, t)] == bytes[t]) by {
            reveal(part_in_memory);
            assert(byte_in(m, addr_plus(inbox, t - x.part.start), bytes[t]));
        }
    }
    assert(z.bytes =~= bytes);
}

/// **A record that sends a run puts it at its rows**, on the GPU of the copy's table.
proof fn lemma_upload_put(
    raw: DeploymentData,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
    x: TableRunUpload,
)
    requires
        copies_ok(raw) && readout_facts(raw),
        unfinished_physical(raw.den(), r, k),
        host_works_did(raw.den(), r, ran) && host_entries_own(raw.den(), r),
        own_filled(raw, r, ran),
        0 < x.q <= k,
        run_sent_by(raw, r, x),
    ensures
        run_there(raw.den(), r, x.q, x.u.copies@[x.c].table, x.size.1, x.run),
{
    let (d, st, y, words) = (raw.den(), r.invocations[x.q], x.u.copies@[x.c], x.size.1 * x.u.rows);
    let e = EventRef { step: x.q as nat, unit: y.upload as nat, local: 0 };
    lemma_copy_plan(raw, r, x);
    assert(st.plan == x.u.plan && args_ok(d, st.plan, st.args)) by {
        reveal(run_sent_by);
    }
    lemma_const_bytes(raw, st.plan, st.args, y.table.0, 4 * (x.size.1 * x.size.0));
    lemma_const_bytes(raw, st.plan, st.args, y.slot.0, 4 * words);
    lemma_plan_upload(raw, r, k, x.q, y.upload as int);
    assert(!says_no_word(raw, st.plan as int)) by {
        reveal(run_sent_by);
        lemma_fill_says(raw, st.plan as int, y.fill as int, y.slot, y.inbox, words);
    }
    let z = lemma_uploaded(raw, r, ran, k, e);
    let (slot, at) = (st.args.base[id_of(y.slot)], run_place(st.args, y.table, x.size.1, x.run));
    assert(z.slot.addr() == slot && z.slot.len() == 4 * words && z.dst.addr() == at) by {
        assert(contract_of(d, x.u.plan as nat, y.upload as int).events.len() == 1
            && views_footprint(event_at(r, e).m0, st.args, event_of(d, r, e).reads) == byte_range(
            slot,
            (4 * words) as nat,
        ) && views_write_bytes(event_at(r, e).m0, st.args, event_of(d, r, e).writes) == byte_range(
            at,
            (4 * words) as nat,
        )) by {
            reveal(run_sent_by);
            lemma_run_range(
                raw,
                x.u,
                x.size,
                x.run.spec_first_row(),
                x.c,
                st.args,
                event_at(r, e).m0,
            );
        }
        reveal(uploaded);
        lemma_range_len(z.slot.addr(), slot, z.slot.len(), (4 * words) as nat);
        lemma_range_len(z.dst.addr(), at, z.dst.len(), (4 * words) as nat);
    }
    lemma_slot_has_run(raw, r, k, x, e, z);
    lemma_staged_put(d, r, k, e, z);
    lemma_one_event(raw, r, k, x);
    reveal(run_there);
}

/// The upload is a unit of the record, of one event.
proof fn lemma_one_event(raw: DeploymentData, r: Run, k: nat, x: TableRunUpload)
    requires
        copies_ok(raw) && readout_facts(raw) && unfinished_physical(raw.den(), r, k),
        0 < x.q <= k,
        run_sent_by(raw, r, x),
    ensures
        x.u.copies@[x.c].upload < r.invocations[x.q].units.len(),
        r.invocations[x.q].units[x.u.copies@[x.c].upload as int].events.len() == 1,
{
    let (d, st, y) = (raw.den(), r.invocations[x.q], x.u.copies@[x.c]);
    reveal(run_sent_by);
    lemma_copy_plan(raw, r, x);
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, r.invocations[x.q]));
    assert(invocation_shape_ok(d, st) && invocation_args_ok(d, st)) by {
        reveal(invocation_physical);
    }
    lemma_const_bytes(raw, x.u.plan as nat, st.args, y.table.0, 4 * (x.size.1 * x.size.0));
    lemma_const_bytes(raw, x.u.plan as nat, st.args, y.slot.0, 4 * (x.size.1 * x.u.rows));
    lemma_run_range(raw, x.u, x.size, x.run.spec_first_row(), x.c, st.args, invocation_entry(st));
    assert(d.plans[st.plan as int].units.len() == raw.plans@[st.plan as int].units@.len()) by {
        reveal(PlanData::den);
    }
}

/// **Run `j` of note `i` is put at its rows by its record**, on the GPU of the table's buffer `b`.
proof fn lemma_run_put<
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
    k: nat,
    ck: Checkpoint<F>,
    t: int,
    b: BufferIx,
    ij: (int, int),
)
    requires
        serving_at(s, w, k, ck),
        0 <= t < s.path.view().tables.len(),
        is_table(rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)), b),
        fills_copy(
            s.path.view().opened.1.raw,
            s.path.view().update@[t],
            rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)),
        ),
        0 <= ij.0 < s.path.view().tables[t].notes.0.len() && s.path.view().tables[t].notes.1[ij.0]
            <= k,
        0 <= ij.1 < s.path.view().tables[t].notes.0[ij.0].update.sent.len(),
    ensures
        ({
            let (p, u) = (s.path.view(), s.path.view().tables[t].notes.0[ij.0].update);
            run_there(w.d, w.r, p.tables[t].notes.2[ij.0] + ij.1, b, u.width, u.sent[ij.1])
        }),
{
    let (i, j) = ij;
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let (raw, ran) = (p.opened.1.raw, p.sides.ran());
    lemma_session_ground(s, w, k, ck);
    lemma_state(p, d);
    lemma_notes_kept(p, d, t);
    lemma_state_table(p, d, t);
    lemma_records_are(p.lists.2, r);
    let up = p.tables[t].notes.0[i].update;
    let (run, q) = (up.sent[j], p.tables[t].notes.2[i] + j);
    let x = lemma_note_run(p, d, t, (i, j));
    let size = p.tables[t].shape;
    let u = p.update@[t][x];
    let c = lemma_copy_of(raw, p.update@[t], p.opened.1.load_plan as usize, size, b, x);
    let y = u.copies@[c];
    assert(taken_whole(p.lists.0[q], u.copies@[c].inbox, run.spec_bytes()));
    let part = choose|t: InboxPart|
        t.buffer == y.inbox && t.start == 0 && t.end == run.spec_bytes().len()
            && #[trigger] part_taken(p.lists.0[q].frame, p.lists.0[q].ws, t, run.spec_bytes());
    let z = TableRunUpload { q, u, size, run, c, part };
    lemma_inbox_stays(s, w, k, ck, q, part, run.spec_bytes());
    lemma_args_are(p, d, r, q);
    lemma_unfinished(d, r, k);
    assert(invocation_args_ok(d, r.invocations[q]));
    assert(run_sent_by(raw, r, z)) by {
        reveal(run_sent_by);
        reveal(fills_copy);
        assert(p.update@[t][x].copies@[c] == y);
    }
    lemma_upload_put(raw, r, ran, k, z);
}

/// **An inbox that a host unit of a finished record was given holds its bytes at every event.**
proof fn lemma_inbox_stays<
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
    k: nat,
    ck: Checkpoint<F>,
    q: int,
    part: InboxPart,
    bytes: Seq<u8>,
)
    requires
        serving_at(s, w, k, ck),
        0 < q <= k,
        part_taken(s.path.view().lists.0[q].frame, s.path.view().lists.0[q].ws, part, bytes),
    ensures
        forall|e: EventRef| #[trigger]
            in_records(w.r, e) ==> part_in_memory(
                event_at(w.r, e).m1,
                w.r.invocations[q].args,
                part,
                bytes,
            ),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let parts = seq![part];
    lemma_session_ground(s, w, k, ck);
    lemma_unfinished(d, r, k);
    lemma_one_given(p, d, r, q, part, bytes);
    let bodies = lemma_written_subs(d, r, p.lists.2);
    lemma_block_stays(d, p.lists.2, bodies, r, p.sides.ran(), (k, q), (parts, bytes));
    assert forall|e: EventRef| #[trigger] in_records(r, e) implies part_in_memory(
        event_at(r, e).m1,
        r.invocations[q].args,
        part,
        bytes,
    ) by {
        reveal(block_in);
        assert(parts[0] == part);
    }
}

// ---------------------------------------------------------------- 5. The session's records
/// A listed record's arguments are its frame's.
proof fn lemma_args_are<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_state(p, d),
        records_are(p.lists.2, r),
        0 <= q < p.lists.2.len(),
    ensures
        r.invocations[q].args == frame_args(p.lists.0[q].frame),
{
    lemma_state(p, d);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_records_are(p.lists.2, r);
}

/// **A record that is no run of a note of table `t` writes none of it**, but for the load.
proof fn lemma_other_record_writes_none<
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
    k: nat,
    ck: Checkpoint<F>,
    t: int,
    nq: (int, int),
    b: BufferIx,
)
    requires
        serving_at(s, w, k, ck),
        0 <= t < s.path.view().tables.len(),
        0 < nq.1 <= nq.0 <= k && s.kinds@[nq.0] is Tokens,
        is_table(rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)), b),
    ensures
        never_written(w.d, w.r.invocations[nq.1].plan, id_of(b)) || exists|i: int| #[trigger]
            run_of_note(s.path.view().tables[t].notes, i, nq.1, nq.0),
{
    let (n, q) = nq;
    let (p, d, r, x) = (s.path.view(), w.d, w.r, s.written());
    let raw = p.opened.1.raw;
    lemma_session_ground(s, w, k, ck);
    lemma_state(p, d);
    lemma_path(p, d, r);
    lemma_notes_kept(p, d, t);
    lemma_state_table(p, d, t);
    lemma_records_are(p.lists.2, r);
    lemma_unfinished(d, r, k);
    let v = r.invocations[q].plan as int;
    if s.kinds@[q] is Update {
        assert(q < n);
        assert(x.kinds[q] is Update && x.kinds[n] is Tokens);
        assert(run_of_some(x.tables, q, n)) by {
            reveal(written_right);
            reveal(updates_noted);
        }
        reveal(run_of_some);
        let (t1, i1) = choose|t1: int, i1: int|
            0 <= t1 < x.tables.len() && #[trigger] run_of_note(x.tables[t1].notes, i1, q, n);
        if t1 != t {
            // A run of another table's update: its plan is one of that table's, and no plan is in
            // two lists.
            let y = lemma_note_run(p, d, t1, (i1, q - p.tables[t1].notes.2[i1]));
            assert forall|z: int| 0 <= z < p.update@[t].len() implies (
            #[trigger] p.update@[t][z]).plan != v by {
                lemma_plans_apart(p, d, (t, z), (t1, y));
            }
            lemma_other_leaves(p, d, r, t, b, q);
        }
    } else {
        assert(record_kind(s.kinds@[q]) == p.opened.0.spec_plans()[v].spec_plan_invocation_kind())
            by {
            reveal(names_right);
            assert(names_recorded(s.session(), r, k) && kinds_opened_to(s.session(), k));
            lemma_kinds_lines(s.session(), k);
        }
        lemma_no_update_leaves(p, d, r, t, b, q);
    }
}

/// The first note's record: in it the table fills its buffer, since its plan says how long that is.
proof fn lemma_first_run<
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
    k: nat,
    ck: Checkpoint<F>,
    t: int,
    h: Notes,
) -> (m: int)
    requires
        serving_at(s, w, k, ck),
        0 <= t < s.path.view().tables.len(),
        s.path.view().tables[t].notes.0.len() > 0 && s.path.view().tables[t].notes.1[0] <= k,
        h.shape == s.path.view().tables[t].shape,
        is_table(rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)), h.b),
    ensures
        0 <= m <= k,
        buffer_bytes(
            w.r.invocations[m].args,
            w.d.plans[w.r.invocations[m].plan as int].frame,
            id_of(h.b),
        ) == byte_range(w.r.invocations[m].args.base[id_of(h.b)], (4 * h.words()) as nat),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let raw = p.opened.1.raw;
    lemma_session_ground(s, w, k, ck);
    lemma_state(p, d);
    lemma_notes_kept(p, d, t);
    lemma_state_table(p, d, t);
    lemma_records_are(p.lists.2, r);
    lemma_unfinished(d, r, k);
    let up = p.tables[t].notes.0[0].update;
    assert(up.sent.len() == 1) by {
        reveal(update_of);
    }
    let m = p.tables[t].notes.2[0] as int;
    let x = lemma_note_run(p, d, t, (0, 0));
    let c = lemma_copy_of(raw, p.update@[t], p.opened.1.load_plan as usize, h.shape, h.b, x);
    let u = p.update@[t][x];
    assert(invocation_args_ok(d, r.invocations[m]));
    assert(u.plan < raw.plans@.len() && const_len(
        raw.plans@[u.plan as int].frame,
        h.b.0 as int,
        4 * (h.shape.1 * h.shape.0),
    )) by {
        reveal(update_opened);
        assert(copy_opened(
            raw,
            u.plan as int,
            u.copies@[c],
            u.first,
            h.shape.1 * u.rows,
            h.shape.1 * h.shape.0,
        ));
        reveal(copy_opened);
    }
    lemma_const_bytes(
        raw,
        r.invocations[m].plan,
        r.invocations[m].args,
        h.b.0,
        4 * (h.shape.1 * h.shape.0),
    );
    m
}

/// **The table lies at one address in every record, and is as long as its buffer.** `run`: a record
/// that sends a run, whose plan says how long.
proof fn lemma_placed_alike<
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
    k: nat,
    ck: Checkpoint<F>,
    t: int,
    h: Notes,
    of: (int, int),
)
    requires
        serving_at(s, w, k, ck),
        0 <= t < s.path.view().tables.len(),
        s.path.view().tables[t].notes.0.len() > 0 && s.path.view().tables[t].notes.1[0] <= k,
        h.shape == s.path.view().tables[t].shape,
        is_table(rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)), h.b),
        0 <= of.0 < s.path.view().opened.1.raw.plans@.len(),
        entry_word_buffer(s.path.view().opened.1.raw, of.0, of.1, h.b.0),
    ensures
        placed_alike(w.d, w.r, k, h),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let raw = p.opened.1.raw;
    let v = s.path.startup().served();
    lemma_session_ground(s, w, k, ck);
    lemma_state(p, d);
    lemma_path(p, d, r);
    lemma_unfinished(d, r, k);
    s.path.lemma_view_opened();
    assert(kept_stated(raw) && entry_words_off_host(raw.den())) by {
        reveal(startup_facts);
        reveal(plans_accepted);
    }
    p.homes.lemma_kept(raw);
    let m = lemma_first_run(s, w, k, ck, t, h);
    reveal(placed_alike);
    assert forall|q: int| 0 <= q <= k implies {
        let (st, b) = (#[trigger] r.invocations[q], id_of(h.b));
        &&& st.args.base.contains_key(b) && st.args.base[b] == r.invocations[0].args.base[b]
        &&& buffer_bytes(st.args, d.plans[st.plan as int].frame, b) == byte_range(
            st.args.base[b],
            (4 * h.words()) as nat,
        )
    } by {
        let (ats, made) = (p.homes.allocation_ranges_of_plans(), p.homes.at_open());
        lemma_entry_word_kept(raw, r, p.placed, ats, made, (of.0, of.1, h.b.0), (q, 0));
        lemma_entry_word_kept(raw, r, p.placed, ats, made, (of.0, of.1, h.b.0), (q, m));
    }
}

/// The notes in order, as the walk takes them.
proof fn lemma_notes_in_order<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    t: int,
    h: Notes,
)
    requires
        path_state(p, d),
        0 <= t < p.tables.len(),
        h.tables == p.tables[t].notes && h.shape == p.tables[t].shape && p.tables[t].notes.0.len()
            > 0,
    ensures
        notes_chained(h),
{
    lemma_notes_kept(p, d, t);
    lemma_state_table(p, d, t);
    assert(p.tables[t].notes.0[0].update.after.len() == h.words());
    reveal(notes_chained);
}

/// The finished records, one after another.
proof fn lemma_chained(d: Deployment, r: Run, k: nat)
    requires
        unfinished_physical(d, r, k),
    ensures
        records_chained(d, r, k),
{
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    reveal(invocations_ok_through);
    reveal(records_chained);
}

/// **What each record up to token record `n` does to the table.**
proof fn lemma_table_writes_of_records<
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
    k: nat,
    ck: Checkpoint<F>,
    t: int,
    n: int,
    h: Notes,
)
    requires
        serving_at(s, w, k, ck),
        0 <= t < s.path.view().tables.len(),
        0 <= n <= k && s.kinds@[n] is Tokens,
        h.tables == s.path.view().tables[t].notes && h.shape == s.path.view().tables[t].shape,
        is_table(rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)), h.b),
        fills_copy(
            s.path.view().opened.1.raw,
            s.path.view().update@[t],
            rows_of(s.path.view().update@[t], Some(s.path.view().tables[t].shape)),
        ),
    ensures
        table_writes_of_records(w.d, w.r, n, h),
{
    let (d, r) = (w.d, w.r);
    assert(path_state(s.path.view(), d)) by {
        lemma_session_ground(s, w, k, ck);
    }
    lemma_notes_kept(s.path.view(), d, t);
    reveal(table_writes_of_records);
    assert forall|i: int, j: int|
        0 <= i < h.tables.0.len() && h.tables.1[i] <= n && 0 <= j
            < h.tables.0[i].update.sent.len() implies run_there(
        d,
        r,
        h.at(i, j),
        h.b,
        h.shape.1,
        #[trigger] h.tables.0[i].update.sent[j],
    ) by {
        lemma_run_put(s, w, k, ck, t, h.b, (i, j));
    }
    assert forall|m: int| 0 < m <= n implies never_written(
        d,
        (#[trigger] r.invocations[m]).plan,
        id_of(h.b),
    ) || exists|i: int| #[trigger] run_of_note(h.tables, i, m, n) by {
        lemma_other_record_writes_none(s, w, k, ck, t, (n, m), h.b);
    }
}

/// **Table `t` on every GPU holds the words after its note of token record `n`**, note `i`, when
/// the record starts, where each of its units does, and when it ends. `b`: the table's buffer on
/// one GPU, which an integer entry fact of some plan reads.
pub(super) proof fn lemma_table_held<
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
    k: nat,
    ck: Checkpoint<F>,
    tb: (int, BufferIx),
    n: int,
    i: int,
)
    requires
        serving_at(s, w, k, ck),
        0 <= tb.0 < s.path.view().tables.len(),
        0 <= n <= k && s.kinds@[n] is Tokens,
        0 <= i < s.path.view().tables[tb.0].notes.0.len() && i
            < s.path.view().tables[tb.0].notes.1.len() && s.path.view().tables[tb.0].notes.1[i]
            == n,
        is_table(
            rows_of(s.path.view().update@[tb.0], Some(s.path.view().tables[tb.0].shape)),
            tb.1,
        ),
        fills_copy(
            s.path.view().opened.1.raw,
            s.path.view().update@[tb.0],
            rows_of(s.path.view().update@[tb.0], Some(s.path.view().tables[tb.0].shape)),
        ),
        exists|q: int, g: int|
            0 <= q < s.path.view().opened.1.raw.plans@.len() && #[trigger] entry_word_buffer(
                s.path.view().opened.1.raw,
                q,
                g,
                tb.1.0,
            ),
    ensures
        buffer_holds_words(
            invocation_entry(w.r.invocations[n]),
            w.r.invocations[n].args,
            tb.1,
            s.path.view().tables[tb.0].notes.0[i].update.after,
        ),
        buffer_holds_words(
            invocation_exit(w.r.invocations[n]),
            w.r.invocations[n].args,
            tb.1,
            s.path.view().tables[tb.0].notes.0[i].update.after,
        ),
        units_find(w.r.invocations[n], tb.1, s.path.view().tables[tb.0].notes.0[i].update.after),
{
    let (t, b) = tb;
    let p = s.path.view();
    let raw = p.opened.1.raw;
    assert(path_state(p, w.d)) by {
        lemma_session_ground(s, w, k, ck);
    }
    lemma_notes_kept(p, w.d, t);
    assert(p.tables[t].shape == (p.tables[t].notes.0[i].rows, p.tables[t].notes.0[i].update.width));
    assert(p.tables[t].notes.1[0] <= n) by {
        assert(i > 0 ==> p.tables[t].notes.1[0] < p.tables[t].notes.1[i]);
    }
    let h = Notes { shape: p.tables[t].shape, tables: p.tables[t].notes, b };
    let (q, g) = choose|q: int, g: int|
        0 <= q < raw.plans@.len() && #[trigger] entry_word_buffer(raw, q, g, b.0);
    lemma_placed_alike(s, w, k, ck, t, h, (q, g));
    lemma_chained(w.d, w.r, k);
    lemma_notes_in_order(p, w.d, t, h);
    lemma_table_writes_of_records(s, w, k, ck, t, n, h);
    lemma_after(w.d, w.r, k, n, h, i);
}

} // verus!
