//! **What the trust files believe of a kernel holds of the run that is written down**
//! (`lemma_kernels_ok`: `device_ok`): each unit that ran to its end kept to its bytes, left its
//! integer facts and copied exactly, at the memories that its invocation says.
//!
//! A read-back is a copy of the plan's, and the story has its bytes. So nothing is believed of it
//! here. Of a program it is what is believed of the declared ones: that it keeps to its event
//! (`program_right`, already in the history), and that what it hands on in whole numbers it hands
//! on exactly (`copies_right`). That none hands on floats is a fact of the plans' data
//! (`copies_checked`).
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::{
    calls::*,
    declared::*,
    exact::*,
    history::*,
    laid::*,
    program::*,
    story::*,
    told::{ends_mean, entries_before, follows, launches_received, lemma_launch_of, theorem_held},
    whole::written_down,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    bounds::input_bounds_ok,
    data::{ContractData, FrameData},
    facts::{lemma_event_den, lemma_launch_den},
};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    copy::{
        copies_ok, copy_form,
        meets::{
            form_names,
            named::lemma_copy_reads_named,
            plan::{lemma_copy_planned, lemma_plan_copy_meets},
            run::{copy_words, lemma_byte_copy_run, lemma_copy_footprint, CopyRun},
            same_byte, CopyMove,
        },
        ports_inside,
    },
    devices::lemma_contract_den,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::{
    kernel_contract::lemma_meets_split,
    run::{
        emissions_explained::loads_agree::recorded_event_of,
        lemma_hb_forward, lemma_ops_in_plan_by_logs, lemma_submission_prefix_rules,
        past_run::{contract_reads, lemma_contract_at_device_trace},
        written::{lemma_ops_once, lemma_written_replays, lemma_written_shape},
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    kernel_contract::*,
    memory::*,
    plan_verifier::*,
    run::{
        device_assumptions::{kernel_units_ok, unit_ops_agree},
        past_run::*,
        written::*,
        *,
    },
    session::calls_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::{
    copies::{lemma_call_words, read_source},
    reads::*,
    replayed::*,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::params_in;
// The types that a ghost struct is made of: plain cargo reads it too.
use coral_backend_compiled_model::{
    calls::{LaunchAt, LaunchNote, RanLists},
    history::History,
    laid::Laid,
    told::ToldDevice,
};
use coral_plan_ir::data::DeploymentData;
use coral_spec::execution::{
    kernel_contract::UnitEvent,
    run::{
        written::{BodyValues, SubmittedInvocation},
        Run,
    },
};
use vstd::prelude::*;

verus! {

/// **The history `h` of run `r` kept to its events, and the backend's story says what each call of
/// it was**: what the units' proof starts from. `file_ran`: what a file does. `l`, `b`: what was
/// submitted, and what the units' inner nodes were.
// verus-lint: allow(bytes): a file is named by its digest
#[verifier::opaque]
pub open spec fn units_ground(
    x: DeploymentData,
    t: ToldDevice,
    r: Run,
    h: History,
    l: Seq<SubmittedInvocation>,
    b: BodyValues,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
) -> bool {
    &&& written_down(x.den(), t, r, h) && tells(x.den(), r, h) && follows(t, h)
    &&& story_right(t.table, t.calls, t.dev, t.story) && ends_mean(t.calls, file_ran)
    &&& launches_received(t, h) && acts_keep_events(h) && !is_host(x.den().devices, t.dev)
    &&& written_over(x.den(), r, l, b) && calls_ok(x.den(), r)
    &&& copies_ok(x) && input_bounds_ok(x)
    &&& device_respects_waits(x.den(), r) && completion_reports_truthful(x.den(), r)
    &&& device_ran_logged_calls(x.den(), r)
    &&& forall|i: int|
        0 <= i < h.acts.len() && ended(#[trigger] h.acts[i]) && h.acts[i].work is Read
            ==> read_copied(x, h.acts[i], read_source(t, h, i))
}

/// What the units' proof starts from (`units_ground`), as one.
// verus-lint: allow(bytes): a file is named by its digest
pub ghost struct Ground {
    /// The plan.
    pub x: DeploymentData,
    /// What the device tells.
    pub t: ToldDevice,
    /// The run.
    pub r: Run,
    /// Its history.
    pub h: History,
    /// What was submitted.
    pub l: Seq<SubmittedInvocation>,
    /// The values of the units' inner nodes.
    pub b: BodyValues,
    /// What a file does.
    pub file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
}

impl Ground {
    /// `units_ground`, of these.
    // verus-lint: allow(no-new-open-spec): a caller gives `units_ground`, which is opaque
    pub open spec fn holds(self) -> bool {
        units_ground(self.x, self.t, self.r, self.h, self.l, self.b, self.file_ran)
    }
}

/// One run of a program's file: what it took and gave, the arrays that lay there, where the launch
/// pointed, its entry in the story, and the unit that it was.
ghost struct ProgramRan {
    ran: RanLists,
    laid: Seq<Laid>,
    on: LaunchAt,
    note: LaunchNote,
    ev: UnitEvent,
}

/// The conditions under which the trust file speaks of kernels.
spec fn asked(d: Deployment, r: Run) -> bool {
    let (p, n) = (past_run(d, r), r.trace.ops.len() as int);
    engine_duties(d, r) && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(d, p, n)
}

/// **The invocation's event of op `i` is what the op did, from a memory with the same bytes where
/// the contract looks**, and there it keeps to its event.
proof fn lemma_event_here(all: Ground, i: int)
    requires
        all.holds(),
        asked(all.x.den(), all.r),
        0 <= i < all.h.acts.len(),
        ended(all.h.acts[i]) && !is_engines(all.h.acts[i].work),
    ensures
        ({
            let (o, a) = (all.r.trace.ops[i], all.h.acts[i]);
            let ev = recorded_event_of(all.r, op_ref(o));
            &&& all.r.trace.ops.len() == all.h.acts.len() && o == op_of(all.h, i) && op_ref(o)
                == a.at
            &&& ev == (EventExecution { m0: ev.m0, m1: apply(ev.m0, o.event), ..o.event })
            &&& ints_hold(a.event.int_pre, ev.m0, a.args) && event_ok(a.event, a.args, ev)
            &&& agree_on(ev.m0, o.event.m0, contract_reads(a.event, a.args, o.event.m0, o.event.m1))
        }),
{
    let (x, t, r, h, l, b) = (all.x, all.t, all.r, all.h, all.l, all.b);
    reveal(units_ground);
    let d = x.den();
    let (p, n) = (past_run(d, r), r.trace.ops.len() as int);
    let a = h.acts[i];
    theorem_held(t, h);
    assert(r.trace == trace_of(h) && act_named(d, r, a)) by {
        reveal(tells);
    }
    let o = r.trace.ops[i];
    assert(o == op_of(h, i));
    assert(ev_of(d, r, i) == a.event && r.invocations[o.step as int].args == a.args) by {
        reveal(act_named);
    }
    lemma_submission_prefix_rules(d, r);
    theorem_trace_logged(d, r, h);
    lemma_ops_in_plan_by_logs(d, r);
    assert(ops_name_events(r) && plans_run(d, l) && r.invocations == written(d, l, r.trace, b)) by {
        reveal(written_over);
    }
    lemma_hb_forward(d, r);
    assert forall|k: int| 0 <= k < n implies #[trigger] op_writes(d, r, k).subset_of(
        contract_writes(d, p, k),
    ) by {
        assert(op_before(d, r, k, n));
        lemma_past_at(d, r, h, k, n);
    }
    assert forall|k: int, j: int| 0 <= j < k < n implies !#[trigger] hb(
        d,
        run_fences(r),
        r.trace,
        k,
        j,
    ) by {
        assert(op_before(d, r, k, n));
        lemma_past_at(d, r, h, k, n);
    }
    assert(op_before(d, r, i, n));
    lemma_past_at(d, r, h, i, n);
    assert(ran_apart(d, r)) by {
        assert(device_trace_ops_wf(d, r.trace));
        reveal(ran_apart);
    }
    lemma_events_replay(d, r, l, b, i);
    let ev = recorded_event_of(r, op_ref(o));
    let c = contract_consults(d, p, i);
    assert(agree_on(past_mem(d, r, i), ev.m0, c));
    assert(same_outside(o.event.m0, o.event.m1, o.event.stores));
    lemma_event_moved(d, r, i, ev.m0);
    lemma_ops_once(r);
    lemma_written_replays(d, l, b, r);
    lemma_written_shape(d, l, r.trace, b);
    assert(op_replayed(r, i)) by {
        reveal(ops_name_events);
        reveal(invocations_replay);
    }
    lemma_contract_at_device_trace(d, r, i);
    assert(contract_consults(d, r, i) == contract_reads(a.event, a.args, o.event.m0, o.event.m1));
}

/// **What is believed of a program's copies, of one run of it**: every item of the unit was copied
/// exactly.
proof fn lemma_items_exact(
    d: Deployment,
    table: Seq<ProgramData>,
    cx: CodecEnv,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    at: (nat, int, int),
    run: ProgramRan,
)
    requires
        copies_declared(d, table, cx, file_ran),
        copies_checked(d, table),
        launched_by(d, table, at.0, at.1, at.2),
        file_ran(table[at.2].file, run.ran),
        run.on.m == mem_of(run.laid),
        receives(contract_of(d, at.0, at.1).events[0], run.ev.args, run.on),
        lies_right(table[at.2], run.on, run.note, run.ran),
        ran_as(contract_of(d, at.0, at.1), run.ev, run_of_launch(table[at.2], run.laid, run.note)),
        args_ok(d, at.0, run.ev.args),
        event_ok(contract_of(d, at.0, at.1).events[0], run.ev.args, run.ev.events[0]),
    ensures
        forall|i: int|
            0 <= i < item_count(entry(run.ev), run.ev.args, contract_of(d, at.0, at.1))
                ==> #[trigger] copies_exact(cx, contract_of(d, at.0, at.1), run.ev, i),
{
    let ev = run.ev;
    let (p, k) = (table[at.2], contract_of(d, at.0, at.1));
    assert(ev.events.len() == 1 && ints_hold(k.events[0].int_pre, entry(ev), ev.args)) by {
        reveal(ran_as);
    }
    assert(copies_right(p, k, cx, file_ran)) by {
        reveal(copies_declared);
    }
    assert forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) implies #[trigger] copies_exact(
        cx,
        k,
        ev,
        i,
    ) by {
        assert forall|o: int|
            0 <= o < k.outputs.len() && 0 <= copy_source(k, o)
                < k.inputs.len() implies #[trigger] output_exact(cx, k, ev, i, o) by {
            assert(is_whole_copy(p, k, ev, o)) by {
                reveal(copies_checked);
            }
            lemma_one_exact(p, k, cx, file_ran, run, i, o);
        }
        lemma_all_exact(cx, k, ev, i);
    }
}

/// `copies_right`, at one run and one output.
proof fn lemma_one_exact(
    p: ProgramData,
    k: KernelContract,
    cx: CodecEnv,
    file_ran: spec_fn(Seq<u8>, RanLists) -> bool,
    run: ProgramRan,
    i: int,
    o: int,
)
    requires
        copies_right(p, k, cx, file_ran),
        file_ran(p.file, run.ran) && run.on.m == mem_of(run.laid),
        receives(k.events[0], run.ev.args, run.on) && lies_right(p, run.on, run.note, run.ran),
        ran_as(k, run.ev, run_of_launch(p, run.laid, run.note)),
        0 <= i < item_count(entry(run.ev), run.ev.args, k) && 0 <= o < k.outputs.len(),
        is_whole_copy(p, k, run.ev, o),
    ensures
        output_exact(cx, k, run.ev, i, o),
{
    reveal(copies_right);
}

/// What a program that ended did, as the event of its history: the trace's op, from the arrays that
/// it was launched over.
proof fn lemma_op_of_program(t: ToldDevice, h: History, i: int, p: ProgramData, note: LaunchNote)
    requires
        follows(t, h) && story_right(t.table, t.calls, t.dev, t.story),
        0 <= i < h.acts.len(),
        ended(h.acts[i]) && h.acts[i].work is Program,
        run_of_act(h.acts[i]) == run_of_launch(p, laid_before(h, i), note),
    ensures
        ({
            let (e, run) = (op_of(h, i).event, run_of_launch(p, laid_before(h, i), note));
            &&& mem_of(run.before) == e.m0 && mem_of(run.after()) == e.m1
            &&& e == event_of_program(h.acts[i].event, h.acts[i].args, run)
        }),
{
    theorem_held(t, h);
    reveal(held_is_memory);
}

/// A unit of one event that kept to it, and copied every item exactly, is all that is asked.
proof fn lemma_framed(cx: CodecEnv, k: KernelContract, ev: UnitEvent)
    requires
        k.events.len() == 1 && ev.events.len() == 1,
        event_ok(k.events[0], ev.args, ev.events[0]),
        forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> #[trigger] copies_exact(cx, k, ev, i),
    ensures
        meets_frame(k, cx, ev),
{
    reveal(meets_frame);
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(j == 0);
    }
}

/// The program that a call of the history ran is one of the table's, for its unit's one event.
proof fn lemma_unit_of_program(d: Deployment, table: Seq<ProgramData>, r: Run, a: BegunCall, k: int)
    requires
        copies_checked(d, table),
        act_named(d, r, a),
        0 <= k < table.len(),
        a.event.launches.len() == 1 && a.event.launches[0].digest == table[k].text,
    ensures
        launched_by(d, table, a.plan, a.at.unit as int, k),
        contract_of(d, a.plan, a.at.unit as int).events.len() == 1,
        contract_of(d, a.plan, a.at.unit as int).events[0] == a.event && a.at.local == 0,
{
    reveal(act_named);
    let c = contract_of(d, a.plan, a.at.unit as int);
    assert(c.events[a.at.local as int] == a.event);
    assert(launched_by(d, table, a.plan, a.at.unit as int, k)) by {
        reveal(launched_by);
    }
    reveal(copies_checked);
}

/// **A program's unit copied exactly.** `ev`: the unit as its invocation has it.
proof fn lemma_program_copies(sem: Sem, all: Ground, i: int, ev: UnitEvent)
    requires
        all.holds(),
        asked(all.x.den(), all.r),
        copies_declared(all.x.den(), all.t.table, sem.codecs, all.file_ran),
        copies_checked(all.x.den(), all.t.table),
        0 <= i < all.h.acts.len(),
        ended(all.h.acts[i]) && all.h.acts[i].work is Program,
        ev == all.r.invocations[all.h.acts[i].at.step as int].units[all.h.acts[i].at.unit as int],
        ev.args == all.h.acts[i].args && ev.events.len() == contract_of(
            all.x.den(),
            all.h.acts[i].plan,
            all.h.acts[i].at.unit as int,
        ).events.len(),
        args_ok(all.x.den(), all.h.acts[i].plan, all.h.acts[i].args),
    ensures
        meets_frame(
            contract_of(all.x.den(), all.h.acts[i].plan, all.h.acts[i].at.unit as int),
            sem.codecs,
            ev,
        ),
{
    let (x, t, r, h, file_ran) = (all.x, all.t, all.r, all.h, all.file_ran);
    let d = x.den();
    let (a, laid) = (h.acts[i], laid_before(h, i));
    let k = contract_of(d, a.plan, a.at.unit as int);
    assert(follows(t, h) && story_right(t.table, t.calls, t.dev, t.story) && ends_mean(
        t.calls,
        file_ran,
    ) && launches_received(t, h) && act_named(d, r, a)) by {
        reveal(units_ground);
        reveal(tells);
    }
    let (note, on) = lemma_launch_of(t, h, i, file_ran);
    let p = t.table[note.program];
    lemma_unit_of_program(d, t.table, r, a, note.program);
    let ran = t.calls[note.call]->ran;
    assert(lies_right(p, on, note, ran) && file_ran(p.file, ran)) by {
        reveal(launch_right);
    }
    let e0 = ev.events[0];
    assert(e0 == recorded_event_of(r, a.at));
    assert(ints_hold(a.event.int_pre, e0.m0, a.args) && event_ok(a.event, a.args, e0) && ran_as(
        k,
        ev,
        run_of_launch(p, laid, note),
    )) by {
        lemma_event_here(all, i);
        lemma_op_of_program(t, h, i, p, note);
        reveal(ran_as);
    }
    lemma_items_exact(
        d,
        t.table,
        sem.codecs,
        file_ran,
        (a.plan, a.at.unit as int, note.program),
        ProgramRan { ran, laid, on, note, ev },
    );
    lemma_framed(sem.codecs, k, ev);
}

/// A unit that ran as the plan's copy `of`, kept to its event and moved each byte of `moved`, is
/// all that is asked.
proof fn lemma_moved_whole(
    sem: Sem,
    of: (ContractData, FrameData, CopyMove),
    ev: UnitEvent,
    moved: CopyRun,
)
    requires
        copy_form(of.0) && form_names(of.0, of.2) && ports_inside(of.1, of.0),
        of.0.outputs@.len() <= u64::MAX && params_in(ev.args, of.1.params@),
        of.0.den().events.len() == 1 && ev.events.len() == 1,
        ints_hold(of.0.den().events[0].int_pre, ev.events[0].m0, ev.args),
        event_ok(of.0.den().events[0], ev.args, ev.events[0]),
        received(of.0.den().events[0].launches[0], ev.args, ev.events[0].m0) == copy_words(
            moved.source,
            moved.destination,
            moved.bytes,
        ),
        forall|z: int|
            0 <= z < moved.bytes ==> #[trigger] same_byte(
                ev.events[0].m1,
                addr_plus(moved.destination, z),
                ev.events[0].m0,
                addr_plus(moved.source, z),
            ),
    ensures
        meets_frame(of.0.den(), sem.codecs, ev),
{
    let ((kd, f, mv), m0) = (of, ev.events[0].m0);
    let (s, w, n) = (moved.source, moved.destination, moved.bytes);
    lemma_copy_footprint(kd, mv, ev.args, m0, moved);
    lemma_copy_reads_named(kd, ev.args, m0, s, n as int);
    lemma_byte_copy_run(kd, mv, ev, s, w, n);
    lemma_plan_copy_meets(sem, kd, f, mv, ev);
    lemma_meets_split(kd.den(), sem, ev);
}

/// **A read-back's unit is a copy of the plan's, whole.**
proof fn lemma_read_meets(sem: Sem, all: Ground, i: int)
    requires
        all.holds(),
        asked(all.x.den(), all.r),
        0 <= i < all.h.acts.len(),
        ended(all.h.acts[i]) && all.h.acts[i].work is Read,
        ({
            let ev =
                all.r.invocations[all.h.acts[i].at.step as int].units[all.h.acts[i].at.unit as int];
            ev.args == all.h.acts[i].args && ev.events.len() == contract_of(
                all.x.den(),
                all.h.acts[i].plan,
                all.h.acts[i].at.unit as int,
            ).events.len()
        }),
    ensures
        meets_frame(
            contract_of(all.x.den(), all.h.acts[i].plan, all.h.acts[i].at.unit as int),
            sem.codecs,
            all.r.invocations[all.h.acts[i].at.step as int].units[all.h.acts[i].at.unit as int],
        ),
{
    let (x, t, r, h) = (all.x, all.t, all.r, all.h);
    reveal(units_ground);
    let d = x.den();
    let (a, o, source) = (h.acts[i], r.trace.ops[i], read_source(t, h, i));
    let (q, u) = (a.plan as int, a.at.unit as int);
    let (k, ev) = (contract_of(d, a.plan, u), r.invocations[a.at.step as int].units[u]);
    lemma_event_here(all, i);
    assert(act_named(d, r, a)) by {
        reveal(tells);
    }
    let _mv = lemma_read_planned(x, r, a, source);
    let c = contract_data(x, q, u);
    let to = a.work->Read_0;
    let (s, w, n) = (source, to.at.addr(), to.at.len);
    assert(a.event.launches[0].peer is Some) by {
        reveal(read_copied);
        lemma_contract_den(c);
        lemma_event_den(c.events@[0]);
        lemma_launch_den(c.events@[0].launches@[0]);
    }
    assert(args_ok(d, a.plan, a.args)) by {
        reveal(act_named);
        assert(invocation_args_ok(d, r.invocations[a.at.step as int]));
    }
    assert(k.events[a.at.local as int] == a.event && a.event.launches.len() == 1 && a.at.local
        < k.events.len()) by {
        reveal(act_named);
    }
    let (kd, f, mv) = lemma_copy_planned(x, q, u, a.args, a.at.local as int);
    assert(k == kd.den() && a.at.local == 0);
    let e0 = ev.events[0];
    let moved = CopyRun { source: s, destination: w, bytes: n };
    assert(e0 == recorded_event_of(r, a.at));
    lemma_call_words(d, t, r, h, i, e0.m0);
    lemma_call_words(d, t, r, h, i, mem_of(a.held));
    assert(received(a.event.launches[0], a.args, e0.m0) == copy_words(s, w, n)) by {
        reveal(read_copied);
    }
    assert(views_write_bytes(mem_of(a.held), a.args, a.event.writes) == byte_range(w, n)
        && views_footprint(mem_of(a.held), a.args, a.event.reads) == byte_range(s, n)) by {
        reveal(read_copied);
        lemma_copy_footprint(kd, mv, a.args, mem_of(a.held), moved);
        lemma_copy_reads_named(kd, a.args, mem_of(a.held), s, n as int);
    }
    lemma_read_bytes(all, i, e0, k.events[0], s);
    lemma_moved_whole(sem, (kd, f, mv), ev, moved);
}

/// An event that laid the array `to`, whose bytes the memory had from `s` on, lays them from any
/// memory that has these bytes.
proof fn lemma_copied_bytes(held: Seq<Laid>, to: Laid, s: Addr, ev: EventExecution, m: Mem)
    requires
        laid_whole(to),
        ev.m0 == mem_of(held) && ev.m1 == mem_of(held.push(to)),
        forall|z: int|
            0 <= z < to.at.len ==> ev.m0.bytes.contains_key(#[trigger] addr_plus(s, z))
                && ev.m0.bytes[addr_plus(s, z)] == to.bytes[z],
        agree_on(m, ev.m0, byte_range(s, to.at.len)),
        byte_range(to.at.addr(), to.at.len).subset_of(ev.stores),
    ensures
        forall|z: int|
            0 <= z < to.at.len ==> #[trigger] same_byte(
                apply(m, ev),
                addr_plus(to.at.addr(), z),
                m,
                addr_plus(s, z),
            ),
{
    lemma_lay(held, to);
    assert forall|z: int| 0 <= z < to.at.len implies #[trigger] same_byte(
        apply(m, ev),
        addr_plus(to.at.addr(), z),
        m,
        addr_plus(s, z),
    ) by {
        let (y, v) = (addr_plus(s, z), addr_plus(to.at.addr(), z));
        assert(ev.m0.bytes.contains_key(y));
        assert(byte_range(s, to.at.len).contains(y));
        assert(covers(to, v) && byte_at(to, v) == to.bytes[z]);
        assert(byte_range(to.at.addr(), to.at.len).contains(v));
    }
}

/// Each byte of a read-back's source stands at its place in the slot, in the invocation's memories
/// too.
proof fn lemma_read_bytes(all: Ground, i: int, e0: EventExecution, e: AtomicEvent, s: Addr)
    requires
        all.holds(),
        asked(all.x.den(), all.r),
        0 <= i < all.h.acts.len(),
        ended(all.h.acts[i]) && all.h.acts[i].work is Read,
        s == read_source(all.t, all.h, i),
        e0 == recorded_event_of(all.r, all.h.acts[i].at),
        e == all.h.acts[i].event,
        views_write_bytes(mem_of(all.h.acts[i].held), all.h.acts[i].args, e.writes) == byte_range(
            all.h.acts[i].work->Read_0.at.addr(),
            all.h.acts[i].work->Read_0.at.len,
        ),
        views_footprint(mem_of(all.h.acts[i].held), all.h.acts[i].args, e.reads) == byte_range(
            s,
            all.h.acts[i].work->Read_0.at.len,
        ),
    ensures
        forall|z: int|
            0 <= z < all.h.acts[i].work->Read_0.at.len ==> #[trigger] same_byte(
                e0.m1,
                addr_plus(all.h.acts[i].work->Read_0.at.addr(), z),
                e0.m0,
                addr_plus(s, z),
            ),
{
    let (t, r, h) = (all.t, all.r, all.h);
    reveal(units_ground);
    let (a, o) = (h.acts[i], r.trace.ops[i]);
    let (to, m0) = (a.work->Read_0, mem_of(a.held));
    lemma_event_here(all, i);
    theorem_held(t, h);
    assert(m0 == o.event.m0) by {
        reveal(held_is_memory);
    }
    assert(run_of_act(a).given() =~= seq![to]);
    assert(run_of_act(a).after() =~= a.held.push(to));
    assert(o.event.m1 == mem_of(a.held.push(to)));
    assert(laid_whole(to) && forall|z: int|
        0 <= z < to.at.len ==> m0.bytes.contains_key(#[trigger] addr_plus(s, z))
            && m0.bytes[addr_plus(s, z)] == to.bytes[z]) by {
        reveal(read_copied);
    }
    let looks = contract_reads(e, a.args, o.event.m0, o.event.m1);
    assert(byte_range(s, to.at.len).subset_of(looks));
    assert(byte_range(to.at.addr(), to.at.len).subset_of(o.event.stores)) by {
        assert forall|v: Addr|
            byte_range(to.at.addr(), to.at.len).contains(v) implies o.event.stores.contains(v) by {
            assert(covers(to, v));
            lemma_newest(seq![to], v);
            assert(views_write_bytes(m0, a.args, e.writes).contains(v));
        }
    }
    lemma_copied_bytes(a.held, to, s, o.event, e0.m0);
}

/// **What is assumed of kernels holds of the run that is written down.**
pub proof fn lemma_kernels_ok(sem: Sem, all: Ground)
    requires
        all.holds(),
        copies_declared(all.x.den(), all.t.table, sem.codecs, all.file_ran),
        copies_checked(all.x.den(), all.t.table),
    ensures
        device_ok(sem, all.x.den(), all.r),
{
    let (x, r) = (all.x, all.r);
    let d = x.den();
    if asked(d, r) {
        assert forall|k: int, u: int|
            #![trigger r.invocations[k].units[u]]
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                && !unit_engine_built(d, r, k, u) && unit_finished(r, k, u) && unit_ops_agree(
                r,
                k,
                u,
            ) && invocation_shape_ok(d, r.invocations[k]) implies meets_frame(
            contract_of(d, r.invocations[k].plan, u),
            sem.codecs,
            r.invocations[k].units[u],
        ) by {
            lemma_unit(sem, all, k, u);
        }
        reveal(kernel_units_ok);
    }
}

/// One unit that ran to its end.
proof fn lemma_unit(sem: Sem, all: Ground, k: int, u: int)
    requires
        all.holds(),
        asked(all.x.den(), all.r),
        copies_declared(all.x.den(), all.t.table, sem.codecs, all.file_ran),
        copies_checked(all.x.den(), all.t.table),
        0 <= k < all.r.invocations.len() && 0 <= u < all.r.invocations[k].units.len(),
        !unit_engine_built(all.x.den(), all.r, k, u) && unit_finished(all.r, k, u),
        invocation_shape_ok(all.x.den(), all.r.invocations[k]),
    ensures
        meets_frame(
            contract_of(all.x.den(), all.r.invocations[k].plan, u),
            sem.codecs,
            all.r.invocations[k].units[u],
        ),
{
    let (x, r, h, l, b) = (all.x, all.r, all.h, all.l, all.b);
    reveal(units_ground);
    let d = x.den();
    let ev = r.invocations[k].units[u];
    assert(event_chain_ok(ev) && ev.args == r.invocations[k].args);
    assert(event_finished(r, k, u, 0)) by {
        reveal(unit_finished);
    }
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == 0 && finished(r.trace.ops[i]);
    assert(0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k && r.trace.ops[i].unit == u
        && finished(r.trace.ops[i])) by {
        reveal(event_finished);
    }
    let a = h.acts[i];
    assert(r.trace.ops.len() == h.acts.len() && r.trace.ops[i] == op_of(h, i) && act_named(d, r, a))
        by {
        reveal(tells);
    }
    let c = contract_of(d, a.plan, u);
    assert(a.at.step == k && a.at.unit == u && a.plan == r.invocations[k].plan && a.args == ev.args
        && c.events[a.at.local as int] == a.event && a.at.local < c.events.len()
        && a.event.launches.len() == 1) by {
        reveal(act_named);
    }
    assert(ev.events.len() == c.events.len()) by {
        reveal(written_over);
        lemma_written_shape(d, l, r.trace, b);
    }
    assert(!(a.work is Host)) by {
        reveal(act_named);
        if a.work is Host {
            assert(is_host(d.devices, c.events[a.at.local as int].launches[0].device));
            assert(unit_host_built(d, a.plan, u));
        }
    }
    assert(!(a.work is Upload)) by {
        if a.work is Upload {
            assert(r.trace.ops[i].staged is Some);
            reveal(unit_staged);
        }
    }
    if a.work is Program {
        assert(args_ok(d, a.plan, a.args)) by {
            assert(invocation_args_ok(d, r.invocations[k]));
        }
        lemma_program_copies(sem, all, i, ev);
    } else {
        lemma_read_meets(sem, all, i);
    }
}

} // verus!
