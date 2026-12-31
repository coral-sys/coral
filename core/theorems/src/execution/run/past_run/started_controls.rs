//! **Runs with a copy concurrent with a step, held against `unordered_ops_apart_before`**, the
//! condition that the assumptions about bytes ask: a table of one byte, a pool of two pages of one
//! byte each, a host slot. Stream 0 has the steps, stream 1 the copies.
//!
//! | Run, in the order of the log | What is proved |
//! | --- | --- |
//! | R0: the table is sent as page 1; page 0 is offloaded; a step writes page 1 beside it (`lemma_honest_offload`) | apart up to every operation, and each call started from what was sent for it |
//! | A: the table is sent as page 1; new bytes are restored for page 0; a step writes page 1 while page 0 is still old (`lemma_honest_restore`) | the same |
//! | B: a byte is sent; a replay stores it and then reads it (`lemma_honest_replay`) | each call started right; nothing counts as sent for the replay, since it may store the byte itself |
//! | L1: the table is sent as page 0, which is being restored (`lemma_restoring_page_table_races`) | apart up to the step, not after it, though each call started from what was sent |
//! | L2: the table is sent as page 1, and page 0 stands there when the step starts (`lemma_other_table_is_wrong`) | not apart after the step, which did not start from what was sent |
//! | E: page 0 is restored; beside it one half of a collective writes page 0; the copy ends, another starts, and then the collective's other half (`lemma_early_half_is_asked_about`) | not apart up to that other copy, though of the operations below it no two race |
//! | W: two calls of one invocation, the second after the first by the plan, on two streams with no wait (`lemma_order_without_a_wait_is_refused`) | `ordered_parts_have_waits`, one of our duties, refuses it; and so does `at_most_two_streams`, for neither of the two is a copy (`lemma_kernels_on_two_streams_are_refused`) |
//! | H: page 0 goes out; beside it stands one half of a collective that writes page 0, whose other half was never handed over (`lemma_orphan_half_is_refused`) | `early_parts_apart`, one of our duties, refuses it |
//! | Q: a copy back into page 0 is queued beside a step on page 1 (`lemma_queued_copy_is_let_in`) | `early_parts_apart` lets it in, though nothing orders the two |
//!
//! The runs say what the logs hold and what each call started from, and no more: that the plans are
//! sealed and the logs keep every other rule is not shown. What was sent for a call
//! (`op_started_right`) is no condition of an assumption: that a step starts from the table that
//! was sent for it is for our own proof to show.
#[cfg(verus_keep_ghost)]
use crate::execution::run::early_part_conflict::lemma_unordered_early_write_refused;
#[cfg(verus_keep_ghost)]
use super::two_gpus::{lemma_const_linear, part_launch};
#[cfg(verus_keep_ghost)]
use crate::execution::run::meet_proof::lemma_fact_meets;
use crate::execution::run::past_run::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use coral_spec::execution::run::started::*;
use coral_spec::execution::run::submit::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was sent for a call
/// The bytes that occurrence `e` may store to: those of its write views, from any memory that meets
/// its integer facts. No memory of the run is named.
spec fn may_write(d: Deployment, r: Run, e: EventRef) -> ISet<Addr> {
    let args = r.invocations[e.step as int].args;
    ISet::new(
        |x: Addr|
            exists|m: Mem|
                ints_hold(event_of(d, r, e).int_pre, m, args) && #[trigger] views_write_bytes(
                    m,
                    args,
                    event_of(d, r, e).writes,
                ).contains(x),
    )
}

/// The bytes that log entry `s` may store to: those of each occurrence that it holds.
#[verifier::opaque]
spec fn entry_may_write(d: Deployment, r: Run, s: Submission) -> ISet<Addr> {
    ISet::new(
        |x: Addr| exists|e: EventRef| #[trigger] entry_has(s, e) && may_write(d, r, e).contains(x),
    )
}

/// Entries `j` and `k` of `dev`'s log are on one stream.
spec fn one_line(r: Run, dev: DeviceId, j: int, k: int) -> bool {
    entry_stream(r.logs[dev][j]) is Some && entry_stream(r.logs[dev][j]) == entry_stream(
        r.logs[dev][k],
    )
}

/// The run's logs have an entry `at.1` of device `at.0`.
spec fn has_entry(r: Run, at: (DeviceId, int)) -> bool {
    r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len()
}

/// Entry `k` runs in the same stream as `at` and stands before entry `j` or after `at`: when `at`
/// starts it is over and `j` came after it, or it has not started.
spec fn out_of_the_way(r: Run, at: (DeviceId, int), j: int, k: (DeviceId, int)) -> bool {
    k.0 == at.0 && one_line(r, at.0, k.1, at.1) && (k.1 < j || at.1 < k.1)
}

/// **Byte `x` was sent for entry `at` by upload `j`**: earlier in the same stream `j` staged it,
/// and nothing else may have stored to it when `at` starts. So it is left out if an entry between
/// the two may store it, or an operation of `at`'s own entry (a replay), or anything on another
/// stream or in another log, wherever it stands there: that can run beside `at`.
#[verifier::opaque]
spec fn sent_for(d: Deployment, r: Run, at: (DeviceId, int), j: int, x: Addr) -> bool {
    &&& has_entry(r, at) && 0 <= j < at.1 && one_line(r, at.0, j, at.1) && x.device == at.0
    &&& r.logs[at.0][j] is Op && r.logs[at.0][j]->Op_staged is Some
        && r.logs[at.0][j]->Op_staged->Some_0.bytes.contains_key(x)
    &&& forall|k: (DeviceId, int)|
        has_entry(r, k) && k != (at.0, j) && !out_of_the_way(r, at, j, k) ==> !(
        #[trigger] entry_may_write(d, r, r.logs[k.0][k.1])).contains(x)
}

/// **Operation `i` started right**: its integer facts held at the memory it started from, and each
/// byte that was sent for it was there.
#[verifier::opaque]
spec fn op_started_right(d: Deployment, r: Run, i: int) -> bool {
    let m = r.trace.ops[i].event.m0;
    &&& op_entry_facts_hold(d, r, i)
    &&& forall|dev: DeviceId, k: int, j: int, x: Addr|
        #![trigger logged(r.logs, dev, k, op_ref(r.trace.ops[i])), sent_for(d, r, (dev, k), j, x)]
        logged(r.logs, dev, k, op_ref(r.trace.ops[i])) && sent_for(d, r, (dev, k), j, x)
            ==> m.bytes.contains_key(x) && m.bytes[x] == r.logs[dev][j]->Op_staged->Some_0.bytes[x]
}

// ---------------------------------------------------------------- One table, two pages, one slot
// of the host
spec fn card() -> DeviceId {
    DeviceId(1)
}

/// Buffer 0 is the table, buffer 1 the pool of two pages, both on the card; on the host buffer 2 is
/// the slot of the page and buffer 3 that of the table.
spec fn start_of(b: nat) -> Addr {
    if b == 0 {
        Addr { device: card(), offset: 256 }
    } else if b == 1 {
        Addr { device: card(), offset: 512 }
    } else if b == 2 {
        Addr { device: DeviceId(0), offset: 64 }
    } else {
        Addr { device: DeviceId(0), offset: 96 }
    }
}

spec fn page(p: int) -> Addr {
    addr_plus(start_of(1), p)
}

spec fn the_args() -> Args {
    Args {
        ints: IMap::empty(),
        base: IMap::new(|b: BufferId| b.0 < 4, |b: BufferId| start_of(b.0)),
    }
}

/// `c` plus `k` times the table's byte.
spec fn by_table(c: int, k: int) -> Affine {
    Affine {
        linear: constant_linear(c),
        words: seq![
            (k, Word { buffer: BufferId(0), index: constant_linear(0), kind: WordKind::U8 }),
        ],
    }
}

/// The one byte of buffer `b` at `off`.
spec fn byte_at(b: nat, off: Affine) -> View {
    let c = Cell { buffer: BufferId(b), offset: off, dtype: DType { width: 1 } };
    View {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        cells: seq![c],
        write_units: seq![c],
        codec: CodecId(0),
        lane: constant_linear(0),
    }
}

spec fn at_start(b: nat) -> View {
    byte_at(b, plain(constant_linear(0)))
}

/// The table names one of the two pages: `1 - table >= 0`.
spec fn names_a_page() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: by_table(1, -1),
    }
}

/// A fact that reads no word.
spec fn handed_on() -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: plain(constant_linear(0)),
    }
}

spec fn event_with(reads: Seq<View>, writes: Seq<View>, int_pre: Seq<MemAssert>) -> AtomicEvent {
    AtomicEvent {
        launches: Seq::empty(),
        preds: Seq::empty(),
        reads,
        writes,
        int_pre,
        int_post: Seq::empty(),
    }
}

/// Kind 0 sends the table, 1 copies page 0 out, 2 brings it back, 3 is a step that writes the page
/// its table names, 4 is a pair of calls: the first stores the table's byte, the second reads it. 5
/// is a collective of two GPUs that writes page 0. 6 is a pair of kernels of which the plan sets
/// the second after the first, whose fact it asks. 7, 8 and 9 are 1, 2 and 3 with their one launch
/// on this card.
spec fn event_no(kind: nat, local: nat) -> AtomicEvent {
    let none = Seq::empty();
    if kind == 0 {
        event_with(seq![at_start(3)], seq![at_start(0)], none)
    } else if kind == 1 {
        event_with(seq![at_start(1)], seq![at_start(2)], none)
    } else if kind == 2 {
        event_with(seq![at_start(2)], seq![at_start(1)], none)
    } else if kind == 3 {
        event_with(Seq::empty(), seq![byte_at(1, by_table(0, 1))], seq![names_a_page()])
    } else if kind == 4 {
        if local == 0 {
            event_with(Seq::empty(), seq![at_start(0)], none)
        } else {
            event_with(seq![at_start(0)], Seq::empty(), none)
        }
    } else if kind == 5 {
        AtomicEvent {
            launches: seq![part_launch(0), part_launch(1)],
            ..event_with(Seq::empty(), seq![at_start(1)], none)
        }
    } else if kind == 7 {
        AtomicEvent {
            launches: seq![copy_launch()],
            ..event_with(seq![at_start(1)], seq![at_start(2)], none)
        }
    } else if kind == 8 {
        AtomicEvent {
            launches: seq![copy_launch()],
            ..event_with(seq![at_start(2)], seq![at_start(1)], none)
        }
    } else if kind == 9 {
        AtomicEvent {
            launches: seq![part_launch(1)],
            ..event_with(Seq::empty(), seq![byte_at(1, by_table(0, 1))], seq![names_a_page()])
        }
    } else {
        let preds = if local == 0 {
            Seq::empty()
        } else {
            seq![EventId(0)]
        };
        AtomicEvent {
            launches: seq![part_launch(1)],
            preds,
            int_post: if local == 0 {
                seq![handed_on()]
            } else {
                Seq::empty()
            },
            ..event_with(
                Seq::empty(),
                Seq::empty(),
                if local == 0 {
                    none
                } else {
                    seq![handed_on()]
                },
            )
        }
    }
}

/// A driver's copy between this card and the host.
spec fn copy_launch() -> Launch {
    Launch { peer: Some(DeviceId(0)), ..part_launch(1) }
}

spec fn plan_no(kind: nat) -> ExecutionPlan {
    let (none, at) = (Seq::empty(), plain(constant_linear(0)));
    let binding = Binding {
        body_nodes: Seq::empty(),
        item_group: at,
        item_index: at,
        inputs: Seq::empty(),
        outputs: Seq::empty(),
    };
    ExecutionPlan {
        units: seq![Unit { contract: ContractId(kind), binding, stream: 0 }],
        streams: 1,
        sync: ISet::empty(),
        entry: none,
        exit: none,
        frame: arbitrary(),
    }
}

/// One plan a kind.
spec fn the_plans() -> Deployment {
    let of = |c: ContractId|
        KernelContract {
            events: seq![event_no(c.0, 0), event_no(c.0, 1)],
            items: plain(constant_linear(0)),
            inputs: Seq::empty(),
            body: Seq::empty(),
            outputs: Seq::empty(),
        };
    let host = DeviceInfo { node: 0, kind: DeviceKind::Host, ordinal: 0 };
    let gpu = DeviceInfo {
        node: 0,
        kind: DeviceKind::Device { backend: Seq::empty() },
        ordinal: 0,
    };
    Deployment {
        reference_graph: arbitrary(),
        cert: arbitrary(),
        contracts: IMap::new(|c: ContractId| c.0 < 10, of),
        plans: Seq::new(10, |q: int| plan_no(q as nat)),
        devices: seq![host, gpu],
    }
}

// ---------------------------------------------------------------- The runs
/// The byte at `x` alone.
spec fn one_byte(x: Addr, v: u8) -> Mem {
    Mem { bytes: IMap::new(|y: Addr| y == x, |y: Addr| v) }
}

/// The table holds `t`, page 0 the byte 3, page 1 the byte 4.
spec fn card_holds(t: u8) -> Mem {
    Mem {
        bytes: IMap::new(
            |y: Addr| y == start_of(0) || y == page(0) || y == page(1),
            |y: Addr|
                if y == start_of(0) {
                    t
                } else if y == page(0) {
                    3
                } else {
                    4
                },
        ),
    }
}

spec fn at_event(k: int, local: nat) -> EventRef {
    EventRef { step: k as nat, unit: 0, local }
}

/// Entry `k`, a call by itself.
spec fn call_entry(k: int, stream: nat, staged: Option<Mem>) -> Submission {
    Submission::Op {
        at: at_event(k, 0),
        num: k as nat,
        stream,
        sent: Seq::empty(),
        staged,
        waits: ISet::empty(),
        known: ISet::empty(),
    }
}

spec fn op_of(k: int, kind: nat, local: nat, m: Mem) -> DeviceOp {
    let event = EventExecution { m0: m, m1: m, loads: ISet::empty(), stores: ISet::empty() };
    DeviceOp {
        step: k as nat,
        plan: kind,
        unit: 0,
        local,
        sent: IMap::empty(),
        staged: None,
        event,
        unfinished: ISet::empty(),
    }
}

/// The run with the card's log `log` and the trace `ops`, whose invocation `k` runs plan
/// `kinds[k]`.
spec fn run_with(kinds: Seq<nat>, log: SubmitLog, ops: Seq<DeviceOp>) -> Run {
    let record = |k: int|
        PlanInvocation {
            steps: Seq::empty(),
            plan: kinds[k],
            args: the_args(),
            names: IMap::empty(),
            units: Seq::empty(),
        };
    let logs = IMap::new(|x: DeviceId| x == card(), |x: DeviceId| log);
    Run {
        step_graph: arbitrary(),
        invocations: Seq::new(kinds.len(), record),
        ingress: IMap::empty(),
        weights: IMap::empty(),
        engine_fed: ISet::empty(),
        emitted: Seq::empty(),
        trace: DeviceTrace { mem0: card_holds(0), ops },
        logs,
        sid: 0,
        captured: IMap::empty(),
        given: Seq::empty(),
    }
}

/// The table is sent as `sent`; then a copy of page 0, out (`kind` 1) or back (`kind` 2), on the
/// copies' stream; then a step, which finds `found` in its table and page 0 as it was.
spec fn concurrent_copy_run(sent: u8, kind: nat, found: u8) -> Run {
    let staged = if kind == 2 {
        Some(one_byte(page(0), 9))
    } else {
        None
    };
    let log = seq![
        call_entry(0, 0, Some(one_byte(start_of(0), sent))),
        call_entry(1, 1, staged),
        call_entry(2, 0, None),
    ];
    run_with(
        seq![0, kind, 3],
        log,
        seq![
            op_of(0, 0, 0, card_holds(0)),
            op_of(1, kind, 0, card_holds(sent)),
            op_of(2, 3, 0, card_holds(found)),
        ],
    )
}

/// A byte is sent; then one replay on the same stream, whose first call stores it and whose second
/// starts from what that left.
spec fn replayed_pair(sent: u8, stored: u8) -> Run {
    let launches = seq![(at_event(1, 0), 0nat), (at_event(1, 1), 0nat)];
    let replay = Submission::Replay {
        graph: arbitrary(),
        num: 1,
        stream: 0,
        launches,
        node_of: arbitrary(),
        edges: arbitrary(),
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    run_with(
        seq![0, 4],
        seq![call_entry(0, 0, Some(one_byte(start_of(0), sent))), replay],
        seq![
            op_of(0, 0, 0, card_holds(0)),
            op_of(1, 4, 0, card_holds(sent)),
            op_of(1, 4, 1, card_holds(stored)),
        ],
    )
}

// ---------------------------------------------------------------- What the views name
/// The table's word is its byte.
proof fn lemma_by_table(m: Mem, pt: Point, c: int, k: int)
    ensures
        m.bytes.contains_key(start_of(0)) ==> eval_affine(m, the_args(), pt, by_table(c, k))
            == Some(c + k * m.bytes[start_of(0)] as int),
        !m.bytes.contains_key(start_of(0)) ==> eval_affine(
            m,
            the_args(),
            pt,
            by_table(c, k),
        ) is None,
        affine_reads(the_args(), pt, by_table(c, k)) == byte_range(start_of(0), 1),
{
    let a = by_table(c, k);
    let w = a.words[0].1;
    lemma_const_linear(m, the_args(), pt, c);
    lemma_const_linear(m, the_args(), pt, 0);
    let x = start_of(0);
    assert(word_addr(the_args(), pt, w) == Some(addr_plus(x, 0)) && addr_plus(x, 0) == x);
    if m.bytes.contains_key(x) {
        assert forall|i: int| 0 <= i < 1 implies #[trigger] m.bytes.contains_key(
            addr_plus(x, i),
        ) by {
            assert(addr_plus(x, i) == x);
        }
        assert(read_bytes(m, x, 1)->Some_0[0] == m.bytes[addr_plus(x, 0)]);
    } else {
        assert(!m.bytes.contains_key(addr_plus(x, 0)));
    }
    reveal_with_fuel(sum_words, 2);
    assert(affine_reads(the_args(), pt, a) =~= byte_range(x, 1)) by {
        assert forall|y: Addr| byte_range(x, 1).contains(y) implies affine_reads(
            the_args(),
            pt,
            a,
        ).contains(y) by {
            assert(word_bytes(the_args(), pt, a.words[0].1).contains(y));
        }
    }
}

/// A view of one byte writes that byte, and reads it beside the words that say where it is.
proof fn lemma_byte_at(m: Mem, b: nat, off: Affine, o: int)
    requires
        b < 4 && eval_affine(m, the_args(), Seq::empty(), off) == Some(o),
    ensures
        views_write_bytes(m, the_args(), seq![byte_at(b, off)]) == byte_range(
            addr_plus(start_of(b), o),
            1,
        ),
        views_footprint(m, the_args(), seq![byte_at(b, off)]) == byte_range(
            addr_plus(start_of(b), o),
            1,
        ).union(affine_reads(the_args(), Seq::empty(), off)),
{
    let (v, pt, args) = (byte_at(b, off), Seq::<int>::empty(), the_args());
    let vs = seq![v];
    assert forall|p: Point| #[trigger] in_box(args, p, v.rank, v.bounds) implies p == pt by {
        assert(p =~= pt);
    }
    assert(in_box(args, pt, v.rank, v.bounds) && point_ok(m, args, v, pt));
    let s = byte_range(addr_plus(start_of(b), o), 1);
    assert(cell_bytes(m, args, pt, v.cells[0]) == s && v.write_units == v.cells);
    assert forall|x: Addr| cells_bytes(m, args, pt, v.cells).contains(x) <==> s.contains(x) by {
        if s.contains(x) {
            assert(cell_bytes(m, args, pt, v.cells[0]).contains(x));
        }
    }
    assert forall|x: Addr|
        cells_reads(args, pt, v.cells).contains(x) <==> affine_reads(args, pt, off).contains(x) by {
        if affine_reads(args, pt, off).contains(x) {
            assert(affine_reads(args, pt, v.cells[0].offset).contains(x));
        }
    }
    assert forall|x: Addr| !#[trigger] guards_reads(args, pt, v.guards).contains(x) by {}
    assert(view_write_bytes(m, args, v) =~= s);
    assert(view_footprint(m, args, v) =~= s.union(affine_reads(args, pt, off)));
    assert(views_write_bytes(m, args, vs) =~= s) by {
        assert(vs[0] == v);
        assert forall|x: Addr| s.contains(x) implies views_write_bytes(m, args, vs).contains(x) by {
            assert(view_write_bytes(m, args, vs[0]).contains(x));
        }
    }
    assert(views_footprint(m, args, vs) =~= view_footprint(m, args, v)) by {
        assert forall|x: Addr| view_footprint(m, args, v).contains(x) implies views_footprint(
            m,
            args,
            vs,
        ).contains(x) by {
            assert(view_footprint(m, args, vs[0]).contains(x));
        }
    }
}

/// The byte at the start of buffer `b`, which reads no word.
proof fn lemma_at_start(m: Mem, b: nat)
    requires
        b < 4,
    ensures
        views_write_bytes(m, the_args(), seq![at_start(b)]) == byte_range(start_of(b), 1),
        views_footprint(m, the_args(), seq![at_start(b)]) == byte_range(start_of(b), 1),
{
    let off = plain(constant_linear(0));
    lemma_const_linear(m, the_args(), Seq::empty(), 0);
    lemma_byte_at(m, b, off, 0);
    assert(addr_plus(start_of(b), 0) == start_of(b));
    assert(affine_reads(the_args(), Seq::empty(), off) =~= ISet::<Addr>::empty());
    assert(byte_range(start_of(b), 1).union(ISet::<Addr>::empty()) =~= byte_range(start_of(b), 1));
}

/// The step's fact says that its table names a page, and then it writes that page.
proof fn lemma_step_views(m: Mem)
    ensures
        ints_hold(event_no(3, 0).int_pre, m, the_args()) <==> m.bytes.contains_key(start_of(0))
            && m.bytes[start_of(0)] <= 1,
        m.bytes.contains_key(start_of(0)) ==> views_write_bytes(
            m,
            the_args(),
            event_no(3, 0).writes,
        ) == byte_range(page(m.bytes[start_of(0)] as int), 1),
{
    let (a, args) = (names_a_page(), the_args());
    let pt = Seq::<int>::empty();
    assert forall|p: Point| #[trigger] in_box(args, p, 0, Seq::empty()) implies p == pt by {
        assert(p =~= pt);
    }
    assert(in_box(args, pt, 0, Seq::empty()));
    assert(guards_hold(m, args, pt, Seq::empty()) && guards_defined(m, args, pt, Seq::empty()));
    lemma_by_table(m, pt, 1, -1);
    assert(event_no(3, 0).int_pre[0] == a && event_no(3, 0).int_pre.len() == 1);
    let ok = holds(no_codecs(), m, args, IMap::empty(), a, IMap::empty());
    assert(ok <==> m.bytes.contains_key(start_of(0)) && m.bytes[start_of(0)] <= 1);
    if m.bytes.contains_key(start_of(0)) {
        lemma_by_table(m, pt, 0, 1);
        lemma_byte_at(m, 1, by_table(0, 1), m.bytes[start_of(0)] as int);
    }
}

// ---------------------------------------------------------------- What an entry may store
/// The event of invocation `k`, and whether it may store the table's byte: the replay's first call
/// may; a copy of a page and a step may not.
proof fn lemma_may(r: Run, k: int, local: nat)
    requires
        0 <= k < r.invocations.len() && r.invocations[k].plan < 7 && r.invocations[k].args
            == the_args() && local < 2,
    ensures
        event_of(the_plans(), r, at_event(k, local)) == event_no(r.invocations[k].plan, local),
        r.invocations[k].plan == 4 && local == 0 ==> may_write(
            the_plans(),
            r,
            at_event(k, local),
        ).contains(start_of(0)),
        1 <= r.invocations[k].plan <= 3 ==> !may_write(the_plans(), r, at_event(k, local)).contains(
            start_of(0),
        ),
{
    let (d, q, e, x) = (the_plans(), r.invocations[k].plan, at_event(k, local), start_of(0));
    assert(d.plans[q as int] == plan_no(q) && d.contracts[ContractId(q)].events[local as int]
        == event_no(q, local));
    let ev = event_no(q, local);
    assert(event_of(d, r, e) == ev);
    if q == 4 && local == 0 {
        let m = card_holds(0);
        lemma_at_start(m, 0);
        assert(ints_hold(ev.int_pre, m, the_args()) && views_write_bytes(
            m,
            the_args(),
            ev.writes,
        ).contains(x));
    }
    if 1 <= q <= 3 {
        assert forall|m: Mem| ints_hold(ev.int_pre, m, the_args()) implies !(
        #[trigger] views_write_bytes(m, the_args(), ev.writes)).contains(x) by {
            if q == 1 {
                lemma_at_start(m, 2);
            } else if q == 2 {
                lemma_at_start(m, 1);
            } else {
                lemma_step_views(m);
            }
        }
    }
}

/// The entries of the run `concurrent_copy_run`: which occurrence each holds, its stream, and that
/// neither the copy nor the step may store the table's byte.
proof fn lemma_concurrent_copy_log(sent: u8, kind: nat, found: u8)
    requires
        kind == 1 || kind == 2,
    ensures
        ({
            let r = concurrent_copy_run(sent, kind, found);
            &&& r.logs.contains_key(card()) && r.logs[card()].len() == 3 && r.trace.ops.len() == 3
            &&& forall|x: DeviceId, k: int, e: EventRef| #[trigger]
                logged(r.logs, x, k, e) <==> x == card() && 0 <= k < 3 && e == at_event(k, 0)
            &&& forall|k: int| 0 <= k < 3 ==> op_ref(#[trigger] r.trace.ops[k]) == at_event(k, 0)
            &&& !entry_may_write(the_plans(), r, r.logs[card()][1]).contains(start_of(0))
                && !entry_may_write(the_plans(), r, r.logs[card()][2]).contains(start_of(0))
        }),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
    reveal(entry_has);
    reveal(entry_may_write);
    lemma_may(r, 1, 0);
    lemma_may(r, 2, 0);
    assert(forall|e: EventRef| entry_has(r.logs[card()][1], e) ==> e == at_event(1, 0));
    assert(forall|e: EventRef| entry_has(r.logs[card()][2], e) ==> e == at_event(2, 0));
}

/// Each call of `concurrent_copy_run` met its facts, but for a step whose table names no page.
proof fn lemma_concurrent_copy_facts(sent: u8, kind: nat, found: u8, i: int)
    requires
        (kind == 1 || kind == 2) && 0 <= i < 3 && found <= 1,
    ensures
        op_entry_facts_hold(the_plans(), concurrent_copy_run(sent, kind, found), i),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
    let q = r.invocations[i].plan;
    assert(q == if i == 0 {
        0nat
    } else if i == 1 {
        kind
    } else {
        3nat
    });
    assert(d.plans[q as int] == plan_no(q) && d.contracts[ContractId(q)].events[0] == event_no(
        q,
        0,
    ));
    if i == 2 {
        lemma_step_views(card_holds(found));
    }
}

/// **When the step starts from the table that was sent, each call of the run started right.** Of
/// what the copy staged for page 0 nothing is asked: it is on another stream.
proof fn lemma_concurrent_copy_started_right(sent: u8, kind: nat)
    requires
        (kind == 1 || kind == 2) && sent <= 1,
    ensures
        forall|i: int|
            0 <= i < 3 ==> #[trigger] op_started_right(
                the_plans(),
                concurrent_copy_run(sent, kind, sent),
                i,
            ),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, sent));
    lemma_concurrent_copy_log(sent, kind, sent);
    assert forall|i: int| 0 <= i < 3 implies #[trigger] op_started_right(d, r, i) by {
        lemma_concurrent_copy_facts(sent, kind, sent, i);
        reveal(op_started_right);
        reveal(sent_for);
        assert forall|dev: DeviceId, k: int, j: int, x: Addr|
            #![trigger logged(r.logs, dev, k, op_ref(r.trace.ops[i])), sent_for(d, r, (dev, k), j, x)]
            logged(r.logs, dev, k, op_ref(r.trace.ops[i])) && sent_for(
                d,
                r,
                (dev, k),
                j,
                x,
            ) implies r.trace.ops[i].event.m0.bytes.contains_key(x)
            && r.trace.ops[i].event.m0.bytes[x] == r.logs[dev][j]->Op_staged->Some_0.bytes[x] by {
            assert(k == i && k == 2 && j == 0 && x == start_of(0));
        }
    }
}

// ---------------------------------------------------------------- Who is ordered
/// The upload and the step are on one stream, and nothing waits for the copy or is waited for by
/// it.
proof fn lemma_concurrent_copy_waits(sent: u8, kind: nat, found: u8, a: Part, b: Part)
    requires
        kind == 1 || kind == 2,
    ensures
        waits_for(concurrent_copy_run(sent, kind, found).logs, a, b) <==> a == (
            at_event(0, 0),
            card(),
        ) && b == (at_event(2, 0), card()),
{
    let logs = concurrent_copy_run(sent, kind, found).logs;
    lemma_concurrent_copy_log(sent, kind, found);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    let log = logs[card()];
    let staged = if kind == 2 {
        Some(one_byte(page(0), 9))
    } else {
        None
    };
    assert(log[0] == call_entry(0, 0, Some(one_byte(start_of(0), sent))) && log[1] == call_entry(
        1,
        1,
        staged,
    ) && log[2] == call_entry(2, 0, None));
    assert forall|k: int| 0 <= k < 3 implies entry_waits(#[trigger] log[k]) == ISet::<Wait>::empty()
        && entry_saw(log[k]) == ISet::<EventRef>::empty() && entry_edges(log[k]) == ISet::<
        (EventRef, EventRef),
    >::empty() && entry_stream(log[k]) == Some(
        if k == 1 {
            1nat
        } else {
            0nat
        },
    ) by {}
    assert(!captured_wait(logs, a, b));
    assert(!device_wait(logs, a, b));
    assert(!host_seen_wait(logs, a, b));
    if a == (at_event(0, 0), card()) && b == (at_event(2, 0), card()) {
        assert(logged(logs, a.1, 0, a.0) && logged(logs, b.1, 2, b.0));
        assert(entry_stream(logs[a.1][0]) == entry_stream(logs[a.1][2]));
        assert(stream_wait(logs, a, b));
    }
    if stream_wait(logs, a, b) {
        let (n1, n2) = choose|n1: int, n2: int|
            n1 < n2 && #[trigger] logged(logs, a.1, n1, a.0) && #[trigger] logged(
                logs,
                b.1,
                n2,
                b.0,
            ) && entry_stream(logs[a.1][n1]) == entry_stream(logs[a.1][n2]);
        assert(a.1 == card() && 0 <= n1 < n2 < 3 && entry_stream(log[n1]) == entry_stream(log[n2]));
        assert(n1 == 0 && n2 == 2);
    }
}

/// The run's fences are the waits, with the devices left out.
proof fn lemma_fence(r: Run, p: (EventRef, EventRef))
    ensures
        run_fences(r).contains(p) <==> exists|x: DeviceId, y: DeviceId| #[trigger]
            waits_for(r.logs, (p.0, x), (p.1, y)),
{
    reveal(run_fences);
    reveal(submitted_waits);
}

/// So the one fence between two calls goes from the upload to the step.
proof fn lemma_concurrent_copy_fence(sent: u8, kind: nat, found: u8, a: int, b: int)
    requires
        kind == 1 || kind == 2,
        0 <= a < 3 && 0 <= b < 3,
    ensures
        run_fences(concurrent_copy_run(sent, kind, found)).contains(
            (at_event(a, 0), at_event(b, 0)),
        ) <==> a == 0 && b == 2,
{
    let r = concurrent_copy_run(sent, kind, found);
    let p = (at_event(a, 0), at_event(b, 0));
    assert(at_event(a, 0).step == a && at_event(b, 0).step == b);
    lemma_fence(r, p);
    if run_fences(r).contains(p) {
        let (g, h) = choose|g: DeviceId, h: DeviceId| #[trigger]
            waits_for(r.logs, (p.0, g), (p.1, h));
        lemma_concurrent_copy_waits(sent, kind, found, (p.0, g), (p.1, h));
        assert(at_event(0, 0).step == 0 && at_event(2, 0).step == 2);
    }
    if a == 0 && b == 2 {
        lemma_concurrent_copy_waits(sent, kind, found, (p.0, card()), (p.1, card()));
        assert(waits_for(r.logs, (p.0, card()), (p.1, card())));
    }
}

/// The one direct edge between the calls goes from the upload to the step.
proof fn lemma_concurrent_copy_edge(sent: u8, kind: nat, found: u8, a: int, b: int)
    requires
        kind == 1 || kind == 2,
        0 <= a < 3 && 0 <= b < 3,
    ensures
        ({
            let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
            hb_edge(d, run_fences(r), r.trace.ops[a], r.trace.ops[b]) <==> a == 0 && b == 2
        }),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
    let (x, y) = (r.trace.ops[a], r.trace.ops[b]);
    lemma_concurrent_copy_log(sent, kind, found);
    assert(op_ref(x) == at_event(a, 0) && op_ref(y) == at_event(b, 0) && x.step == a && y.step
        == b);
    lemma_concurrent_copy_fence(sent, kind, found, a, b);
    if a == b {
        let q = x.plan;
        assert(q < 4);
        assert(d.plans[q as int] == plan_no(q) && contract_of(d, q, 0).events[0] == event_no(q, 0));
        assert(event_no(q, 0).preds.len() == 0);
    }
}

/// So the copy is in no order with either, and the upload comes before the step.
proof fn lemma_concurrent_copy_order(sent: u8, kind: nat, found: u8, i: int, j: int)
    requires
        kind == 1 || kind == 2,
        0 <= i < 3 && 0 <= j < 3,
    ensures
        ({
            let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
            hb(d, run_fences(r), r.trace, i, j) <==> i == 0 && j == 2
        }),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
    let ops = r.trace.ops;
    assert(ops.len() == 3);
    if i == 0 && j == 2 {
        lemma_concurrent_copy_edge(sent, kind, found, 0, 2);
        let path = seq![0int, 2int];
        assert(path.len() == 2 && path[0] == 0 && path[1] == 2 && path.last() == 2);
        assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
            d,
            run_fences(r),
            ops[path[k]],
            ops[path[k + 1]],
        ) by {
            assert(k == 0);
        }
    }
    if hb(d, run_fences(r), r.trace, i, j) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    ops[path[k]],
                    ops[path[k + 1]],
                ));
        let (zero, l): (int, int) = (0, path.len() - 2);
        assert(0 <= path[zero] < 3 && 0 <= path[zero + 1] < 3 && 0 <= path[l] < 3 && 0 <= path[l
            + 1] < 3);
        lemma_concurrent_copy_edge(sent, kind, found, path[zero], path[zero + 1]);
        lemma_concurrent_copy_edge(sent, kind, found, path[l], path[l + 1]);
        assert(path[l + 1] == path.last());
    }
}

/// What each call of `concurrent_copy_run` may write and what it consults, at the memory it started
/// from.
proof fn lemma_concurrent_copy_bytes(sent: u8, kind: nat, found: u8)
    requires
        (kind == 1 || kind == 2) && sent <= 1 && found <= 1,
    ensures
        ({
            let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
            let (host, back, old, hit) = (
                byte_range(start_of(2), 1),
                byte_range(page(0), 1),
                byte_range(start_of(0), 1),
                byte_range(page(found as int), 1),
            );
            &&& contract_writes(d, r, 1) == (if kind == 1 {
                host
            } else {
                back
            }) && contract_consults(d, r, 1) == host.union(back)
            &&& contract_writes(d, r, 2) == hit && contract_consults(d, r, 2) == hit.union(old)
            &&& contract_writes(d, r, 0) == old && contract_consults(d, r, 0) == byte_range(
                start_of(3),
                1,
            ).union(old)
        }),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, kind, found));
    lemma_call_bytes(r, 0, card_holds(0));
    lemma_call_bytes(r, 1, card_holds(sent));
    lemma_call_bytes(r, 2, card_holds(found));
    let (host, back) = (byte_range(start_of(2), 1), byte_range(page(0), 1));
    assert(page(0) == start_of(1));
    assert(host.union(back) =~= back.union(host));
}

/// The bytes of one call by itself: what it reads and what it writes; for the step also its table.
proof fn lemma_call_bytes(r: Run, i: int, m: Mem)
    requires
        0 <= i < r.trace.ops.len() && 0 <= i < r.invocations.len(),
        r.invocations[i].args == the_args() && r.trace.ops[i].step == i && r.trace.ops[i].unit == 0
            && r.trace.ops[i].local == 0,
        r.trace.ops[i].plan == r.invocations[i].plan && r.invocations[i].plan <= 3,
        r.trace.ops[i].event.m0 == m && r.trace.ops[i].event.m1 == m,
        m.bytes.contains_key(start_of(0)) && m.bytes[start_of(0)] <= 1,
    ensures
        ({
            let (q, w, c) = (
                r.invocations[i].plan,
                contract_writes(the_plans(), r, i),
                contract_consults(the_plans(), r, i),
            );
            let of = |b: nat| byte_range(start_of(b), 1);
            &&& q == 0 ==> w == of(0) && c == of(3).union(of(0))
            &&& q == 1 ==> w == of(2) && c == of(1).union(of(2))
            &&& q == 2 ==> w == of(1) && c == of(2).union(of(1))
            &&& q == 3 ==> w == byte_range(page(m.bytes[start_of(0)] as int), 1) && c == w.union(
                of(0),
            )
        }),
{
    let (d, args, q) = (the_plans(), the_args(), r.invocations[i].plan);
    lemma_may(r, i, 0);
    let e = event_no(q, 0);
    assert(contract_of(d, q, 0).events[0] == e && e.int_post.len() == 0);
    assert(e.int_post =~= Seq::<MemAssert>::empty());
    lemma_table_words(m);
    let c = contract_consults(d, r, i);
    let (rs, ws) = (views_footprint(m, args, e.reads), views_write_bytes(m, args, e.writes));
    assert(c == rs.union(ws).union(views_index_words(args, e.writes)).union(
        asserts_footprint(m, args, e.int_pre),
    ).union(asserts_footprint(m, args, e.int_post)));
    if q == 3 {
        lemma_step_views(m);
        assert(e.reads =~= Seq::<View>::empty());
        assert(c =~= ws.union(byte_range(start_of(0), 1)));
    } else {
        assert(e.int_pre =~= Seq::<MemAssert>::empty());
        let (from, to): (nat, nat) = if q == 0 {
            (3, 0)
        } else if q == 1 {
            (1, 2)
        } else {
            (2, 1)
        };
        lemma_at_start(m, from);
        lemma_at_start(m, to);
        assert(e.reads == seq![at_start(from)] && e.writes == seq![at_start(to)]);
        assert(c =~= byte_range(start_of(from), 1).union(byte_range(start_of(to), 1)));
    }
}

/// The words that the step's view and its fact read are the table's byte; the views of the other
/// calls read none.
proof fn lemma_table_words(m: Mem)
    ensures
        views_index_words(the_args(), event_no(3, 0).writes) == byte_range(start_of(0), 1),
        asserts_footprint(m, the_args(), event_no(3, 0).int_pre) == byte_range(start_of(0), 1),
        views_footprint(m, the_args(), Seq::<View>::empty()) == ISet::<Addr>::empty(),
        asserts_footprint(m, the_args(), Seq::<MemAssert>::empty()) == ISet::<Addr>::empty(),
        forall|b: nat|
            b < 4 ==> views_index_words(the_args(), seq![#[trigger] at_start(b)]) == ISet::<
                Addr,
            >::empty(),
{
    let (args, pt, x) = (the_args(), Seq::<int>::empty(), byte_range(start_of(0), 1));
    lemma_by_table(m, pt, 0, 1);
    lemma_by_table(m, pt, 1, -1);
    let (v, a) = (byte_at(1, by_table(0, 1)), names_a_page());
    let (vs, fs) = (event_no(3, 0).writes, event_no(3, 0).int_pre);
    assert(vs[0] == v && fs[0] == a);
    assert forall|p: Point| #[trigger] in_box(args, p, 0, Seq::empty()) implies p == pt by {
        assert(p =~= pt);
    }
    assert(in_box(args, pt, v.rank, v.bounds) && in_box(args, pt, 0, Seq::empty()));
    assert(views_index_words(args, vs) =~= x) by {
        assert forall|y: Addr| x.contains(y) implies views_index_words(args, vs).contains(y) by {
            assert(affine_reads(args, pt, v.cells[0].offset).contains(y));
            assert(cells_reads(args, pt, v.cells).contains(y));
            assert(view_index_words(args, vs[0]).contains(y));
        }
    }
    assert(footprint(m, args, a) =~= x);
    assert(asserts_footprint(m, args, fs) =~= x) by {
        assert forall|y: Addr| x.contains(y) implies asserts_footprint(m, args, fs).contains(y) by {
            assert(footprint(m, args, fs[0]).contains(y));
        }
    }
    assert(views_footprint(m, args, Seq::<View>::empty()) =~= ISet::<Addr>::empty());
    assert(asserts_footprint(m, args, Seq::<MemAssert>::empty()) =~= ISet::<Addr>::empty());
    assert forall|b: nat| b < 4 implies views_index_words(args, seq![#[trigger] at_start(b)])
        == ISet::<Addr>::empty() by {
        let us = seq![at_start(b)];
        assert forall|y: Addr| !views_index_words(args, us).contains(y) by {
            assert forall|k: int| 0 <= k < us.len() implies !(#[trigger] view_index_words(
                args,
                us[k],
            )).contains(y) by {
                assert(us[k] == at_start(b));
            }
        }
        assert(views_index_words(args, us) =~= ISet::<Addr>::empty());
    }
}

// ---------------------------------------------------------------- The five runs
/// **R0, a page goes out concurrently with a step that writes another page of the same buffer**:
/// each call started right, and no two race.
proof fn lemma_honest_offload()
    ensures
        forall|i: int|
            0 <= i < 3 ==> #[trigger] op_started_right(
                the_plans(),
                concurrent_copy_run(1, 1, 1),
                i,
            ),
        forall|n: int| #[trigger]
            unordered_ops_apart_before(the_plans(), concurrent_copy_run(1, 1, 1), n),
{
    lemma_concurrent_copy_started_right(1, 1);
    lemma_apart(1);
}

/// **A, new bytes come back for a page beside a step that uses another one**: the step starts with
/// the old bytes of that page, and right.
proof fn lemma_honest_restore()
    ensures
        forall|i: int|
            0 <= i < 3 ==> #[trigger] op_started_right(
                the_plans(),
                concurrent_copy_run(1, 2, 1),
                i,
            ),
        forall|n: int| #[trigger]
            unordered_ops_apart_before(the_plans(), concurrent_copy_run(1, 2, 1), n),
{
    lemma_concurrent_copy_started_right(1, 2);
    lemma_apart(2);
}

/// With page 1 in the table no two calls race.
proof fn lemma_apart(kind: nat)
    requires
        kind == 1 || kind == 2,
    ensures
        forall|n: int| #[trigger]
            unordered_ops_apart_before(the_plans(), concurrent_copy_run(1, kind, 1), n),
{
    let (d, r) = (the_plans(), concurrent_copy_run(1, kind, 1));
    lemma_concurrent_copy_log(1, kind, 1);
    lemma_concurrent_copy_bytes(1, kind, 1);
    reveal(unordered_ops_apart_before);
    assert forall|i: int, i2: int|
        0 <= i < 3 && 0 <= i2 < 3 && #[trigger] ops_unordered(d, r, i, i2) implies contract_writes(
        d,
        r,
        i,
    ).disjoint(contract_consults(d, r, i2)) by {
        lemma_concurrent_copy_order(1, kind, 1, i, i2);
        lemma_concurrent_copy_order(1, kind, 1, i2, i);
    }
}

/// **B, a replay stores a byte that was sent and then reads it**: nothing was sent for it, since
/// its own entry may store the byte, so both its calls started right.
proof fn lemma_honest_replay()
    ensures
        forall|i: int|
            0 <= i < 3 ==> #[trigger] op_started_right(the_plans(), replayed_pair(1, 5), i),
{
    let (d, r) = (the_plans(), replayed_pair(1, 5));
    let log = r.logs[card()];
    reveal(entry_has);
    lemma_may(r, 1, 0);
    lemma_may(r, 1, 1);
    lemma_may(r, 0, 0);
    let at = log[1]->Replay_launches;
    assert(at[0].0 == at_event(1, 0) && at[1].0 == at_event(1, 1));
    assert(entry_has(log[1], at_event(1, 0)));
    assert(entry_may_write(d, r, log[1]).contains(start_of(0))) by {
        reveal(entry_may_write);
    }
    assert forall|i: int| 0 <= i < 3 implies #[trigger] op_started_right(d, r, i) by {
        let q = r.trace.ops[i].plan;
        assert(d.plans[q as int] == plan_no(q) && contract_of(
            d,
            q,
            0,
        ).events[r.trace.ops[i].local as int] == event_no(q, r.trace.ops[i].local));
        assert(op_entry_facts_hold(d, r, i));
        reveal(op_started_right);
        reveal(sent_for);
        assert forall|dev: DeviceId, k: int, j: int, x: Addr|
            #![trigger logged(r.logs, dev, k, op_ref(r.trace.ops[i])), sent_for(d, r, (dev, k), j, x)]
            logged(r.logs, dev, k, op_ref(r.trace.ops[i])) && sent_for(
                d,
                r,
                (dev, k),
                j,
                x,
            ) implies false by {
            assert(dev == card() && 0 <= j < k < 2);
            assert(k == 1 && j == 0 && x == start_of(0));
            let own = (card(), 1int);
            assert(has_entry(r, own) && own != (card(), 0int) && !out_of_the_way(
                r,
                (dev, k),
                j,
                own,
            ));
            assert(!entry_may_write(d, r, r.logs[own.0][own.1]).contains(x));
        }
    }
}

/// No call of `concurrent_copy_run` is a collective.
proof fn lemma_concurrent_copy_no_collective(sent: u8, kind: nat, found: u8, i: int)
    requires
        (kind == 1 || kind == 2) && 0 <= i < 3,
    ensures
        ev_of(the_plans(), concurrent_copy_run(sent, kind, found), i).launches.len() == 0,
{
    let (d, q) = (the_plans(), concurrent_copy_run(sent, kind, found).trace.ops[i].plan);
    assert(q < 4 && d.plans[q as int] == plan_no(q) && contract_of(d, q, 0).events[0] == event_no(
        q,
        0,
    ));
}

/// The upload and the copy back share no byte.
proof fn lemma_first_two(sent: u8, i: int, i2: int)
    requires
        sent <= 1,
        0 <= i < 2 && 0 <= i2 < 2 && i != i2,
    ensures
        contract_writes(the_plans(), concurrent_copy_run(sent, 2, 0), i).disjoint(
            contract_consults(the_plans(), concurrent_copy_run(sent, 2, 0), i2),
        ),
{
    hide(contract_writes);
    hide(contract_consults);
    hide(concurrent_copy_run);
    lemma_concurrent_copy_bytes(sent, 2, 0);
    let (table, back, host, first) = (
        byte_range(start_of(0), 1),
        byte_range(page(0), 1),
        byte_range(start_of(2), 1),
        byte_range(start_of(3), 1),
    );
    assert(table.disjoint(host.union(back)) && back.disjoint(first.union(table)));
}

/// Up to the step nobody is asked about a page that a copy brings back and the step uses.
proof fn lemma_apart_before_the_step(sent: u8)
    requires
        sent <= 1,
    ensures
        unordered_ops_apart_before(the_plans(), concurrent_copy_run(sent, 2, 0), 2),
{
    hide(contract_writes);
    hide(contract_consults);
    hide(hb);
    let (d, r) = (the_plans(), concurrent_copy_run(sent, 2, 0));
    assert(r.trace.ops.len() == 3);
    reveal(unordered_ops_apart_before);
    assert forall|i: int, i2: int|
        0 <= i < 3 && 0 <= i2 < 3 && #[trigger] ops_unordered(d, r, i, i2) && started_by(d, r, i, 2)
            && started_by(d, r, i2, 2) implies contract_writes(d, r, i).disjoint(
        contract_consults(d, r, i2),
    ) by {
        lemma_concurrent_copy_no_collective(sent, 2, 0, i);
        lemma_concurrent_copy_no_collective(sent, 2, 0, i2);
        assert(i < 2 && i2 < 2 && i != i2);
        lemma_first_two(sent, i, i2);
    }
}

/// **The copy back and a step whose table names page 0 race**: after the step the condition is
/// false.
proof fn lemma_page_shared(sent: u8)
    requires
        sent <= 1,
    ensures
        unordered_ops_apart_before(the_plans(), concurrent_copy_run(sent, 2, 0), 2),
        !unordered_ops_apart_before(the_plans(), concurrent_copy_run(sent, 2, 0), 3),
{
    let (d, r) = (the_plans(), concurrent_copy_run(sent, 2, 0));
    lemma_apart_before_the_step(sent);
    lemma_concurrent_copy_bytes(sent, 2, 0);
    lemma_concurrent_copy_order(sent, 2, 0, 1, 2);
    lemma_concurrent_copy_order(sent, 2, 0, 2, 1);
    assert(r.trace.ops.len() == 3);
    assert(ops_unordered(d, r, 1, 2) && started_by(d, r, 1, 3) && started_by(d, r, 2, 3));
    assert(byte_range(page(0), 1).contains(page(0)));
    assert(contract_writes(d, r, 1).contains(page(0)) && contract_consults(d, r, 2).contains(
        page(0),
    ));
    reveal(unordered_ops_apart_before);
}

/// **L1, the faulty server: it sends a table that names the page which is being restored.** The
/// table is in memory as it was sent, so each call started right; and the copy and the step race,
/// so after the step the assumptions are silent. That no server of ours sends such a table is our
/// duty, over the logs.
proof fn lemma_restoring_page_table_races()
    ensures
        forall|i: int|
            0 <= i < 3 ==> #[trigger] op_started_right(
                the_plans(),
                concurrent_copy_run(0, 2, 0),
                i,
            ),
        unordered_ops_apart_before(the_plans(), concurrent_copy_run(0, 2, 0), 2),
        !unordered_ops_apart_before(the_plans(), concurrent_copy_run(0, 2, 0), 3),
{
    lemma_concurrent_copy_started_right(0, 2);
    lemma_page_shared(0);
}

/// **L2, another table in memory than was sent**: every integer fact holds, the step did not start
/// from what was sent for it, and after it the assumptions are silent.
proof fn lemma_other_table_is_wrong()
    ensures
        op_entry_facts_hold(the_plans(), concurrent_copy_run(1, 2, 0), 2),
        !op_started_right(the_plans(), concurrent_copy_run(1, 2, 0), 2),
        !unordered_ops_apart_before(the_plans(), concurrent_copy_run(1, 2, 0), 3),
{
    let (d, r) = (the_plans(), concurrent_copy_run(1, 2, 0));
    lemma_page_shared(1);
    lemma_concurrent_copy_facts(1, 2, 0, 2);
    lemma_concurrent_copy_log(1, 2, 0);
    let (at, x) = ((card(), 2int), start_of(0));
    assert(sent_for(d, r, at, 0, x)) by {
        reveal(sent_for);
        assert forall|k: (DeviceId, int)|
            has_entry(r, k) && k != (at.0, 0int) && !out_of_the_way(r, at, 0, k) implies !(
        #[trigger] entry_may_write(d, r, r.logs[k.0][k.1])).contains(x) by {
            assert(k.0 == card() && (k.1 == 1 || k.1 == 2));
        }
    }
    assert(logged(r.logs, card(), 2, op_ref(r.trace.ops[2])));
    reveal(op_started_right);
}

// ---------------------------------------------------------------- A collective whose first half
// ran early
/// Invocation 0 brings page 0 back, on the copies' stream; invocation 1 is the collective, whose
/// half on this card is on the steps' stream; invocation 2 is a copy after the first one. The
/// collective's last half started last.
spec fn early_half() -> Run {
    let log = seq![
        call_entry(0, 1, Some(one_byte(page(0), 9))),
        call_entry(1, 0, None),
        call_entry(2, 1, None),
    ];
    run_with(
        seq![2, 5, 1],
        log,
        seq![
            op_of(0, 2, 0, card_holds(0)),
            op_of(2, 1, 0, card_holds(0)),
            op_of(1, 5, 0, card_holds(0)),
        ],
    )
}

/// Nothing waits for the collective, nor it for anything.
proof fn lemma_early_waits(a: Part, b: Part)
    requires
        a.0 == at_event(1, 0) || b.0 == at_event(1, 0),
    ensures
        !waits_for(early_half().logs, a, b),
{
    let logs = early_half().logs;
    reveal(entry_has);
    reveal(waits_for);
    reveal(wait_kind);
    reveal(stream_wait);
    reveal(captured_wait);
    reveal(device_wait);
    reveal(host_seen_wait);
    let log = logs[card()];
    assert(log[0] == call_entry(0, 1, Some(one_byte(page(0), 9))) && log[1] == call_entry(
        1,
        0,
        None,
    ) && log[2] == call_entry(2, 1, None));
}

/// **E, the early half of a collective is asked about**: up to operation 1, a copy that starts when
/// the first copy has ended, the operations below are the first copy alone, so of them no two race.
/// But one half of the collective ran beside that copy, on its page, though the collective stands
/// after operation 1. `unordered_ops_apart_before` asks about it, and is false: the assumptions do
/// not say that the page holds what the copy stored.
proof fn lemma_early_half_is_asked_about()
    ensures
        forall|i: int, i2: int|
            0 <= i < 1 && 0 <= i2 < 1 ==> !#[trigger] ops_unordered(
                the_plans(),
                early_half(),
                i,
                i2,
            ),
        !unordered_ops_apart_before(the_plans(), early_half(), 1),
{
    let (d, r) = (the_plans(), early_half());
    let ops = r.trace.ops;
    assert forall|a: int, b: int|
        0 <= a < 3 && 0 <= b < 3 && (a == 2 || b == 2) implies !#[trigger] hb_edge(
        d,
        run_fences(r),
        ops[a],
        ops[b],
    ) by {
        lemma_fence(r, (op_ref(ops[a]), op_ref(ops[b])));
        assert forall|x: DeviceId, y: DeviceId|
            !#[trigger] waits_for(r.logs, (op_ref(ops[a]), x), (op_ref(ops[b]), y)) by {
            lemma_early_waits((op_ref(ops[a]), x), (op_ref(ops[b]), y));
        }
        if a == b {
            assert(d.plans[5] == plan_no(5) && d.contracts[ContractId(5)].events[0] == event_no(
                5,
                0,
            ));
        }
    }
    lemma_no_edge_no_order(d, r, 2, 0);
    lemma_may(r, 0, 0);
    lemma_may(r, 1, 0);
    let m = card_holds(0);
    lemma_at_start(m, 1);
    lemma_at_start(m, 2);
    assert(page(0) == start_of(1) && byte_range(page(0), 1).contains(page(0)));
    assert(ev_of(d, r, 0) == event_no(2, 0) && ev_of(d, r, 2) == event_no(5, 0));
    assert(ops_unordered(d, r, 0, 2) && started_by(d, r, 0, 1) && started_by(d, r, 2, 1));
    assert(contract_writes(d, r, 0).contains(page(0)) && contract_consults(d, r, 2).contains(
        page(0),
    ));
    reveal(unordered_ops_apart_before);
}

/// An operation with no edge to any and from none is in no order.
proof fn lemma_no_edge_no_order(d: Deployment, r: Run, i: int, j: int)
    requires
        0 <= i < r.trace.ops.len() && 0 <= j < r.trace.ops.len(),
        forall|a: int, b: int|
            0 <= a < r.trace.ops.len() && 0 <= b < r.trace.ops.len() && (a == i || b == i)
                ==> !#[trigger] hb_edge(d, run_fences(r), r.trace.ops[a], r.trace.ops[b]),
    ensures
        !hb(d, run_fences(r), r.trace, i, j) && !hb(d, run_fences(r), r.trace, j, i),
{
    let ops = r.trace.ops;
    if hb(d, run_fences(r), r.trace, i, j) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    ops[path[k]],
                    ops[path[k + 1]],
                ));
        let zero: int = 0;
        assert(0 <= path[zero + 1] < ops.len() && hb_edge(
            d,
            run_fences(r),
            ops[path[zero]],
            ops[path[zero + 1]],
        ));
    }
    if hb(d, run_fences(r), r.trace, j, i) {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == j && path.last() == i && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    ops[path[k]],
                    ops[path[k + 1]],
                ));
        let l = path.len() - 2;
        assert(path[l + 1] == path.last() && 0 <= path[l] < ops.len() && hb_edge(
            d,
            run_fences(r),
            ops[path[l]],
            ops[path[l + 1]],
        ));
    }
}

// ---------------------------------------------------------------- An order with no wait behind it
/// One invocation of two kernels, the second after the first by the plan; the first is on stream 0,
/// the second on stream 1, and it waits for nothing.
spec fn no_wait() -> Run {
    let second = Submission::Op {
        at: at_event(0, 1),
        num: 1,
        stream: 1,
        sent: Seq::empty(),
        staged: None,
        waits: ISet::empty(),
        known: ISet::empty(),
    };
    run_with(
        seq![6],
        seq![call_entry(0, 0, None), second],
        seq![op_of(0, 6, 0, card_holds(0)), op_of(0, 6, 1, card_holds(0))],
    )
}

/// **W, two ordered calls on two streams with no wait between them are refused by
/// `ordered_parts_have_waits`**: `hb` counts the plan's order, and that rule asks a chain of real
/// waits behind it. Without it "the part had ended" could be read from an order that no machine
/// keeps.
proof fn lemma_order_without_a_wait_is_refused()
    ensures
        hb(the_plans(), run_fences(no_wait()), no_wait().trace, 0, 1),
        !ordered_parts_have_waits(the_plans(), no_wait()),
{
    let (d, r) = (the_plans(), no_wait());
    let (ops, log) = (r.trace.ops, r.logs[card()]);
    let (a, b) = ((at_event(0, 0), card()), (at_event(0, 1), card()));
    lemma_may(r, 0, 0);
    lemma_may(r, 0, 1);
    let (e0, e1) = (event_no(6, 0), event_no(6, 1));
    assert(op_ref(ops[0]) == a.0 && op_ref(ops[1]) == b.0);
    assert(e0.launches[0].device == card() && e1.launches[0].device == card());
    assert(launched_on(e0, card()) && launched_on(e1, card()));
    let f = d.plans[6].frame;
    assert(events_meet(f, e0, e1)) by {
        reveal(share_card);
        assert(e0.int_post[0] == e1.int_pre[0]);
        lemma_fact_meets(f, e0, e1, 0, 0);
    }
    assert(e1.preds == seq![EventId(0)]);
    assert(seq![EventId(0)][0] == EventId(0));
    assert(e1.preds.contains(EventId(0)));
    assert(contract_of(d, 6, 0).events[0] == e0 && contract_of(d, 6, 0).events[1] == e1);
    assert(hb_edge(d, run_fences(r), ops[0], ops[1]));
    let path = seq![0int, 1int];
    assert(path.len() == 2 && path[0] == 0 && path.last() == 1);
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        run_fences(r),
        ops[path[k]],
        ops[path[k + 1]],
    ) by {
        assert(k == 0);
    }
    assert(hb(d, run_fences(r), r.trace, 0, 1));
    assert forall|x: Part, y: Part| !#[trigger] waits_for(r.logs, x, y) by {
        reveal(entry_has);
        reveal(waits_for);
        reveal(wait_kind);
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
        assert(log[0] == call_entry(0, 0, None) && entry_stream(log[1]) == Some(1nat));
    }
    assert(!part_path(r.logs, a, b)) by {
        if part_path(r.logs, a, b) {
            let way = choose|way: Seq<Part>|
                #![trigger way.len(), way[0]]
                way.len() >= 2 && way[0] == a && way.last() == b && forall|k: int|
                    0 <= k < way.len() - 1 ==> #[trigger] part_link(r.logs, way, k);
            assert(part_link(r.logs, way, 0));
        }
    }
    assert(parts(d, r, a.0).contains(card()) && parts(d, r, b.0).contains(card()));
    assert(part_logged(r.logs, a) && part_logged(r.logs, b)) by {
        reveal(part_logged);
        reveal(entry_has);
        assert(entry_has(log[0], a.0) && entry_has(log[1], b.0));
        assert(logged(r.logs, a.1, 0, a.0) && logged(r.logs, b.1, 1, b.0));
    }
    assert(order_meet(d, r, a, b)) by {
        reveal(order_meet);
        assert(d.devices[1].kind is Device && !is_host(d.devices, card()));
        assert(touches(d, r, a.0, a.1).contains(card()) && touches(d, r, b.0, b.1).contains(
            card(),
        ));
    }
    assert(hb(d, submitted_waits(r.logs), r.trace, 0, 1)) by {
        reveal(run_fences);
    }
    reveal(ordered_parts_have_waits);
}

// ---------------------------------------------------------------- Work that is in no trace
/// The run with two events in each invocation's one unit, one for each event of the contract, as
/// `is_event` asks.
spec fn with_events(r: Run) -> Run {
    let event = EventExecution {
        m0: card_holds(0),
        m1: card_holds(0),
        loads: ISet::empty(),
        stores: ISet::empty(),
    };
    let of = |k: int|
        PlanInvocation {
            units: seq![
                UnitEvent {
                    args: the_args(),
                    events: seq![event, event],
                    body_values: IMap::empty(),
                },
            ],
            ..r.invocations[k]
        };
    Run { invocations: Seq::new(r.invocations.len(), of), ..r }
}

/// Invocation 0 copies page 0 out, on the copies' stream, and runs. Of invocation 1, a collective
/// that writes page 0, only the half on this card was handed over: the other one never was, so the
/// collective is in no trace.
spec fn orphan_half() -> Run {
    with_events(
        run_with(
            seq![7, 5],
            seq![call_entry(0, 1, None), call_entry(1, 0, None)],
            seq![op_of(0, 7, 0, card_holds(0))],
        ),
    )
}

/// Invocation 0 is a step whose table names page 1, and runs. Invocation 1 brings page 0 back on
/// the copies' stream and is queued: it has not started.
spec fn queued_back() -> Run {
    with_events(
        run_with(
            seq![9, 8],
            seq![call_entry(0, 0, None), call_entry(1, 1, Some(one_byte(page(0), 9)))],
            seq![op_of(0, 9, 0, card_holds(1))],
        ),
    )
}

/// In logs where no part waits for another, no path leads from one part to another.
proof fn lemma_no_waits_no_path(logs: IMap<DeviceId, SubmitLog>, a: Part, b: Part)
    requires
        forall|x: Part, y: Part| !#[trigger] waits_for(logs, x, y),
    ensures
        !part_path(logs, a, b),
{
    if part_path(logs, a, b) {
        let way = choose|way: Seq<Part>|
            #![trigger way.len(), way[0]]
            way.len() >= 2 && way[0] == a && way.last() == b && forall|k: int|
                0 <= k < way.len() - 1 ==> #[trigger] part_link(logs, way, k);
        assert(part_link(logs, way, 0));
    }
}

/// The logs of `orphan_half`: both parts are in them, and nothing waits.
proof fn lemma_orphan_logs()
    ensures
        part_logged(orphan_half().logs, (at_event(0, 0), card())) && part_logged(
            orphan_half().logs,
            (at_event(1, 0), card()),
        ),
        forall|x: Part, y: Part| !#[trigger] waits_for(orphan_half().logs, x, y),
        op_ref(orphan_half().trace.ops[0]) == at_event(0, 0) && !op_present(
            orphan_half(),
            at_event(1, 0),
        ),
{
    let r = orphan_half();
    let log = r.logs[card()];
    reveal(entry_has);
    assert(log[0] == call_entry(0, 1, None) && log[1] == call_entry(1, 0, None));
    let (a, b): (Part, Part) = ((at_event(0, 0), card()), (at_event(1, 0), card()));
    assert(part_logged(r.logs, a) && part_logged(r.logs, b)) by {
        reveal(part_logged);
        assert(logged(r.logs, a.1, 0, a.0) && logged(r.logs, b.1, 1, b.0));
    }
    reveal(op_present);
    assert forall|x: Part, y: Part| !#[trigger] waits_for(r.logs, x, y) by {
        reveal(waits_for);
        reveal(wait_kind);
        reveal(stream_wait);
        reveal(captured_wait);
        reveal(device_wait);
        reveal(host_seen_wait);
    }
}

/// The collective may write page 0, and the copy's contract names it.
proof fn lemma_orphan_bytes()
    ensures
        event_write_bytes(the_plans(), orphan_half(), at_event(1, 0)).contains(page(0)),
        contract_consults(the_plans(), orphan_half(), 0).contains(page(0)),
{
    let (d, r, m) = (the_plans(), orphan_half(), card_holds(0));
    let (w, c) = (event_no(5, 0), event_no(7, 0));
    assert(d.plans[5] == plan_no(5) && d.plans[7] == plan_no(7));
    assert(event_of(d, r, at_event(1, 0)) == w && contract_of(d, 7, 0).events[0] == c);
    lemma_at_start(m, 1);
    assert(page(0) == start_of(1) && byte_range(page(0), 1).contains(page(0)));
    assert(w.writes == seq![at_start(1)] && c.reads == seq![at_start(1)]);
    assert(views_write_bytes(m, the_args(), w.writes).contains(page(0)));
    assert(event_write_bytes(d, r, at_event(1, 0)).contains(page(0))) by {
        reveal(event_write_bytes);
    }
    assert(views_footprint(m, the_args(), c.reads).contains(page(0)));
    assert(r.trace.ops[0].event.m0 == m && r.invocations[0].args == the_args());
}

/// The half is one of a collective's two parts, and it and the copy are on this card.
proof fn lemma_orphan_meets()
    ensures
        ({
            let (d, r, a, e) = (the_plans(), orphan_half(), at_event(0, 0), at_event(1, 0));
            &&& is_event(d, r, e) && runs_early(d, event_of(d, r, e))
            &&& parts(d, r, a).contains(card()) && order_meet(d, r, (a, card()), (e, card()))
        }),
{
    let (d, r) = (the_plans(), orphan_half());
    let (a, e): (Part, Part) = ((at_event(0, 0), card()), (at_event(1, 0), card()));
    let (w, c) = (event_no(5, 0), event_no(7, 0));
    assert(d.plans[5] == plan_no(5) && d.plans[7] == plan_no(7));
    assert(is_event(d, r, e.0) && event_of(d, r, e.0) == w && event_of(d, r, a.0) == c);
    assert(runs_early(d, w));
    assert(c.launches[0].device == card());
    assert(launched_on(c, card()) && parts(d, r, a.0).contains(card()));
    assert(order_meet(d, r, a, e)) by {
        reveal(order_meet);
        assert(d.devices[1].kind is Device && !is_host(d.devices, card()));
        assert(touches(d, r, a.0, a.1).contains(card()) && touches(d, r, e.0, e.1).contains(
            card(),
        ));
    }
}

/// **H, a half of a collective whose other half was never handed over, beside a copy out of its
/// buffer: refused.** The collective is in no trace, so no word about two calls of the trace sees
/// it. `early_parts_apart` does: the half may have run, its bytes are the copy's, and nothing joins
/// the two.
proof fn lemma_orphan_half_is_refused()
    ensures
        !early_parts_apart(the_plans(), orphan_half()),
{
    let (a, e): (Part, Part) = ((at_event(0, 0), card()), (at_event(1, 0), card()));
    lemma_orphan_logs();
    lemma_orphan_bytes();
    lemma_orphan_meets();
    lemma_no_waits_no_path(orphan_half().logs, a, e);
    lemma_no_waits_no_path(orphan_half().logs, e, a);
    lemma_unordered_early_write_refused(the_plans(), orphan_half(), a, e, 0, page(0));
}

/// **Q, a copy back that is queued beside a step on another page: let in.** Nothing joins the two
/// and both are on this card. But a call of one launch that is in no trace has not started, so
/// there is nothing to keep off.
proof fn lemma_queued_copy_is_let_in()
    ensures
        early_parts_apart(the_plans(), queued_back()),
        part_logged(queued_back().logs, (at_event(1, 0), card())) && !op_present(
            queued_back(),
            at_event(1, 0),
        ),
{
    let (d, r) = (the_plans(), queued_back());
    assert(d.plans[8] == plan_no(8) && d.plans[9] == plan_no(9));
    assert(d.devices[1].kind is Device && !is_host(d.devices, card()));
    assert forall|e: EventRef| #[trigger] is_event(d, r, e) implies !runs_early(
        d,
        event_of(d, r, e),
    ) by {
        let q = r.invocations[e.step as int].plan;
        assert(q == 8 || q == 9);
        assert(event_of(d, r, e) == event_no(q, e.local));
    }
    reveal(early_parts_apart);
    reveal(entry_has);
    assert(r.logs[card()][1] == call_entry(1, 1, Some(one_byte(page(0), 9))));
    let b: Part = (at_event(1, 0), card());
    assert(part_logged(r.logs, b)) by {
        reveal(part_logged);
        assert(logged(r.logs, b.1, 1, b.0));
    }
    reveal(op_present);
    assert(op_ref(r.trace.ops[0]) == at_event(0, 0));
}

/// **Two kernels on two streams of a GPU are refused by `at_most_two_streams`** too, in the same
/// run: beside the steps' stream there is one for the driver's copies, and neither call is a copy.
proof fn lemma_kernels_on_two_streams_are_refused()
    ensures
        !at_most_two_streams(the_plans(), no_wait()),
{
    let (d, r) = (the_plans(), no_wait());
    let log = r.logs[card()];
    lemma_may(r, 0, 0);
    lemma_may(r, 0, 1);
    assert(event_no(6, 0).launches[0].peer is None && event_no(6, 1).launches[0].peer is None);
    assert(log[0] == call_entry(0, 0, None) && log[0]->Op_at == at_event(0, 0) && log[1]->Op_at
        == at_event(0, 1));
    assert(!may_use_copy_stream(d, r, card(), log[0]) && !may_use_copy_stream(
        d,
        r,
        card(),
        log[1],
    ));
    assert(r.logs.contains_key(card()) && d.devices[1].kind is Device && !is_host(
        d.devices,
        card(),
    ));
    if at_most_two_streams(d, r) {
        reveal(at_most_two_streams);
        reveal(two_streams);
        let (steps, copies) = choose|steps: nat, copies: nat|
            two_streams(d, r, card(), steps, copies);
        assert(!(r.logs[card()][0] is Saw) && !(r.logs[card()][1] is Saw));
        assert(entry_stream(r.logs[card()][0]) == Some(steps) && entry_stream(r.logs[card()][1])
            == Some(steps));
    }
}

} // verus!
