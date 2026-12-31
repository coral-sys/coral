//! **What the logs and the trace of the run say, entry by entry**, and the rules of submission that
//! need no more than that: which event each entry hands over, that none is handed over twice, that
//! each log is in order, that every wait and every token names an earlier entry, and that every
//! event ran and was logged.
//!
//! `lemma_event` opens one event, `lemma_logged_at` and `lemma_entry` one entry; no other lemma
//! here unfolds the plans.
#[cfg(verus_keep_ghost)]
use crate::facts::*;
use crate::plans::*;
use crate::run::*;
#[cfg(verus_keep_ghost)]
use crate::startup_shape::{lemma_bounds_plain, lemma_plan_count};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::host_entries_own;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One event
/// One event of one launch on row `x`, which asks no order inside its unit, and no fact about
/// integers but of its parameters.
pub open spec fn one_call(k: KernelContract, x: nat) -> bool {
    &&& k.events.len() == 1 && k.events[0].launches.len() == 1 && k.events[0].preds.len() == 0
    &&& plain_facts(k.events[0].int_pre) && k.events[0].int_post.len() == 0
    &&& k.events[0].launches[0].comm is None && dims_one(k.events[0].launches[0])
    &&& k.events[0].launches[0].device == DeviceId(x)
}

/// A contract of one such event.
proof fn lemma_call(k: KernelContract, l: Launch, reads: Seq<View>, writes: Seq<View>)
    requires
        k.events.len() == 1 && k.events[0] == (AtomicEvent {
            int_pre: k.events[0].int_pre,
            ..event_of_call(l, reads, writes)
        }),
        plain_facts(k.events[0].int_pre) && l.comm is None && dims_one(l),
    ensures
        one_call(k, l.device.0) && k.events[0].launches[0] == l && k.events[0].reads == reads
            && k.events[0].writes == writes,
{
    assert(l.device == DeviceId(l.device.0));
}

/// **What a copy's event is**: its launch, the one range it reads and the one it writes.
pub proof fn lemma_copy_event(x: CopyOf)
    ensures
        one_call(contract_of_copy(x), x.by.1),
        contract_of_copy(x).events[0].launches[0] == copy_launch(x.by, x.src, x.dst, x.n),
        contract_of_copy(x).events[0].reads == seq![flat(x.src.0, x.src.1, x.n, false)],
        contract_of_copy(x).events[0].writes == seq![flat(x.dst.0, x.dst.1, x.n, true)],
{
    lemma_call(
        contract_of_copy(x),
        copy_launch(x.by, x.src, x.dst, x.n),
        seq![flat(x.src.0, x.src.1, x.n, false)],
        seq![flat(x.dst.0, x.dst.1, x.n, true)],
    );
}

/// What the events of the round and of the host's read are.
pub proof fn lemma_own_calls()
    ensures
        one_call(round_contract(), 1) && round_contract().events[0].launches[0] == round_launch(),
        round_contract().events[0].reads == round_reads() && round_contract().events[0].writes
            == seq![round_writes()],
        one_call(read_contract(), 2) && read_contract().events[0].launches[0] == launch(
            3,
            2,
            None,
            seq![],
        ),
        read_contract().events[0].reads == seq![flat(3, BlockPart::Moved, 8, false)]
            && read_contract().events[0].writes == Seq::<View>::empty(),
{
    lemma_bounds_plain();
    lemma_call(round_contract(), round_launch(), round_reads(), seq![round_writes()]);
    lemma_call(
        read_contract(),
        launch(3, 2, None, seq![]),
        seq![flat(3, BlockPart::Moved, 8, false)],
        seq![],
    );
}

/// **Each contract is one event of one launch, on one row.**
pub proof fn lemma_contract(c: nat)
    requires
        c < 7,
    ensures
        one_call(
            contract_at(c),
            if c == 0 || c == 5 {
                0
            } else if c == 4 {
                2
            } else {
                1
            },
        ),
{
    lemma_own_calls();
    lemma_copy_event(copy_at(c));
}

/// The unit of event `j` has its contract.
pub proof fn lemma_unit_contract(j: nat)
    requires
        j < 7,
    ensures
        ({
            let (e, q) = (event_ref(j), plan_of(event_ref(j).step));
            &&& q < 3 && e.unit < block_d().plans[q as int].units.len()
            &&& plan_unit(block_d(), q, e.unit as int).contract == ContractId(contract_no(j))
            &&& contract_of(block_d(), q, e.unit as int) == contract_at(contract_no(j))
            &&& block_d().contracts.contains_key(plan_unit(block_d(), q, e.unit as int).contract)
        }),
{
    lemma_block_deployment();
    lemma_units();
}

/// The records' steps, plans and units: one event a unit.
pub proof fn lemma_records()
    ensures
        block_run().invocations.len() == 3,
        forall|k: int|
            0 <= k < 3 ==> #[trigger] block_run().invocations[k] == run_invocation(k as nat),
        forall|k: nat|
            k < 3 ==> (#[trigger] run_invocation(k)).units.len() == units_of(k) && run_invocation(
                k,
            ).plan == plan_of(k) && run_invocation(k).args == run_args(k),
        forall|k: nat, u: int|
            k < 3 && 0 <= u < units_of(k) ==> (#[trigger] run_invocation(k).units[u]).events.len()
                == 1 && run_invocation(k).units[u].events[0] == run_event(event_no(k, u as nat))
                && run_invocation(k).units[u].args == run_args(k),
{
    lemma_block_run();
}

/// **An event of the run is one of these seven.**
pub proof fn lemma_in_run(k: int, u: int, l: int) -> (j: nat)
    requires
        0 <= k < block_run().invocations.len() && 0 <= u < block_run().invocations[k].units.len()
            && 0 <= l < block_run().invocations[k].units[u].events.len(),
    ensures
        j < 7 && j == event_no(k as nat, u as nat) && event_ref(j) == (EventRef {
            step: k as nat,
            unit: u as nat,
            local: l as nat,
        }),
{
    lemma_records();
    assert(block_run().invocations[k] == run_invocation(k as nat));
    event_no(k as nat, u as nat)
}

/// What the run's record says at event `j`.
proof fn lemma_event_record(j: nat)
    requires
        j < 7,
    ensures
        is_event(block_d(), block_run(), event_ref(j)),
        block_run().invocations[event_ref(j).step as int] == run_invocation(event_ref(j).step),
        block_run().invocations[event_ref(j).step as int].plan == plan_of(event_ref(j).step),
        block_run().invocations[event_ref(j).step as int].args == run_args(event_ref(j).step),
        block_run().invocations[event_ref(j).step as int].units[event_ref(j).unit as int].events[0]
            == run_event(j),
{
    lemma_records();
    lemma_unit_contract(j);
    lemma_plan_count();
    assert(block_run().invocations[event_ref(j).step as int] == run_invocation(event_ref(j).step));
}

/// Event `j` is the one event of its contract, with the launch that the contract names.
proof fn lemma_event_call(j: nat)
    requires
        j < 7,
    ensures
        event_of(block_d(), block_run(), event_ref(j)) == contract_at(contract_no(j)).events[0],
        event_of(block_d(), block_run(), event_ref(j)).launches == seq![launch_at(j)],
        launch_at(j).device == DeviceId(event_row(j)) && launch_at(j).comm is None,
        event_of(block_d(), block_run(), event_ref(j)).preds.len() == 0,
{
    lemma_event_record(j);
    lemma_unit_contract(j);
    lemma_contract(contract_no(j));
    let ev = event_of(block_d(), block_run(), event_ref(j));
    assert(ev.launches =~= seq![launch_at(j)]);
}

/// **Event `j`**: it is one of the run's, it has the launch that its contract names, and one part,
/// on its row.
pub proof fn lemma_event(j: nat)
    requires
        j < 7,
    ensures
        is_event(block_d(), block_run(), event_ref(j)),
        event_of(block_d(), block_run(), event_ref(j)) == contract_at(contract_no(j)).events[0],
        event_of(block_d(), block_run(), event_ref(j)).launches == seq![launch_at(j)],
        launch_at(j).device == DeviceId(event_row(j)) && launch_at(j).comm is None,
        forall|x: DeviceId| #[trigger]
            parts(block_d(), block_run(), event_ref(j)).contains(x) <==> x == DeviceId(
                event_row(j),
            ),
        block_d().contracts.contains_key(
            plan_unit(block_d(), plan_of(event_ref(j).step), event_ref(j).unit as int).contract,
        ),
        block_run().invocations[event_ref(j).step as int] == run_invocation(event_ref(j).step),
        block_run().invocations[event_ref(j).step as int].plan == plan_of(event_ref(j).step),
        block_run().invocations[event_ref(j).step as int].args == run_args(event_ref(j).step),
        block_run().invocations[event_ref(j).step as int].units[event_ref(j).unit as int].events[0]
            == run_event(j),
        event_of(block_d(), block_run(), event_ref(j)).preds.len() == 0,
{
    lemma_event_record(j);
    lemma_event_call(j);
    lemma_unit_contract(j);
    assert(event_of(block_d(), block_run(), event_ref(j)).launches[0] == launch_at(j));
}

/// The events of the run are these seven.
pub proof fn lemma_event_is(e: EventRef) -> (j: nat)
    requires
        is_event(block_d(), block_run(), e),
    ensures
        j < 7 && e == event_ref(j),
{
    lemma_in_run(e.step as int, e.unit as int, e.local as int)
}

/// The events are in the order of their numbers.
pub proof fn lemma_ref_order(i: nat, j: nat)
    requires
        i < 7 && j < 7,
    ensures
        ref_lt(event_ref(i), event_ref(j)) <==> i < j,
        event_ref(i) == event_ref(j) <==> i == j,
{
}

// ---------------------------------------------------------------- One entry
/// Where event `j`'s entry is in its row's log.
pub open spec fn pos_of(j: nat) -> int {
    if j < 2 || j == 6 {
        0
    } else if j < 4 {
        j - 1
    } else {
        j as int
    }
}

/// The logs are the rows'.
proof fn lemma_logs()
    ensures
        forall|x: DeviceId| #[trigger] block_run().logs.contains_key(x) <==> x.0 < 3,
        forall|x: DeviceId| x.0 < 3 ==> (#[trigger] block_run().logs[x]).len() == row_len(x.0),
        forall|x: DeviceId, n: int|
            x.0 < 3 && 0 <= n < row_len(x.0) ==> #[trigger] block_run().logs[x][n] == entry_at(
                x.0,
                n as nat,
            ),
{
    lemma_block_run();
    lemma_row_at(0);
    lemma_row_at(1);
    lemma_row_at(2);
}

/// A note follows the entry of event `j`.
pub open spec fn noted(j: nat) -> bool {
    j == 1 || j == 3 || j == 5 || j == 6
}

/// Event `j` is at its place, and the note after it.
proof fn lemma_places_of(j: nat)
    requires
        j < 7,
    ensures
        event_row(j) < 3 && 0 <= pos_of(j) < row_len(event_row(j)),
        event_at(event_row(j), pos_of(j) as nat) == j && !is_note(event_row(j), pos_of(j) as nat),
        noted(j) ==> pos_of(j) + 1 < row_len(event_row(j)) && event_at(
            event_row(j),
            (pos_of(j) + 1) as nat,
        ) == j && is_note(event_row(j), (pos_of(j) + 1) as nat),
{
}

/// Entry `j` of the row's log is event `j`'s.
pub proof fn lemma_entry(j: nat)
    requires
        j < 7,
    ensures
        block_run().logs.contains_key(DeviceId(event_row(j))),
        0 <= pos_of(j) < block_run().logs[DeviceId(event_row(j))].len(),
        block_run().logs[DeviceId(event_row(j))][pos_of(j)] == op_entry(j),
        logged(block_run().logs, DeviceId(event_row(j)), pos_of(j), event_ref(j)),
{
    lemma_logs();
    lemma_places_of(j);
    assert(block_run().logs[DeviceId(event_row(j))][pos_of(j)] == entry_at(
        event_row(j),
        pos_of(j) as nat,
    ));
    lemma_op_entry(j);
    reveal(entry_has);
}

proof fn lemma_op_entry(j: nat)
    ensures
        op_entry(j) is Op && op_entry(j)->Op_at == event_ref(j) && op_entry(j)->Op_num == num_of(j)
            && op_entry(j)->Op_stream == 0,
{
}

/// **Every entry is an event's, at its place, or a note** that an event finished: the last one of
/// the row before it.
pub proof fn lemma_at(x: DeviceId, n: int) -> (j: nat)
    requires
        block_run().logs.contains_key(x) && 0 <= n < block_run().logs[x].len(),
    ensures
        j < 7 && x == DeviceId(event_row(j)),
        ({
            let s = block_run().logs[x][n];
            ||| s == op_entry(j) && n == pos_of(j)
            ||| s == saw_entry(note_num(j), j) && n == pos_of(j) + 1 && noted(j)
        }),
{
    lemma_logs();
    assert(block_run().logs[x][n] == entry_at(x.0, n as nat));
    event_at(x.0, n as nat)
}

/// **What is logged where.**
pub proof fn lemma_logged_at(x: DeviceId, n: int, e: EventRef) -> (j: nat)
    requires
        logged(block_run().logs, x, n, e),
    ensures
        j < 7 && x == DeviceId(event_row(j)) && n == pos_of(j) && e == event_ref(j)
            && block_run().logs[x][n] == op_entry(j),
{
    reveal(entry_has);
    let j = lemma_at(x, n);
    j
}

// ---------------------------------------------------------------- The rules of the logs
/// No event is handed over twice.
pub proof fn lemma_once()
    ensures
        submissions_at_most_once(block_run()),
{
    reveal(submissions_at_most_once);
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef| #[trigger]
        logged(block_run().logs, x, n, e) && #[trigger] logged(block_run().logs, x, n2, e) implies n
        == n2 by {
        let (i, j) = (lemma_logged_at(x, n, e), lemma_logged_at(x, n2, e));
        lemma_ref_order(i, j);
    }
}

/// The notes list no event.
proof fn lemma_no_refs(x: DeviceId, n: int, e: EventRef)
    requires
        block_run().logs.contains_key(x) && 0 <= n < block_run().logs[x].len(),
    ensures
        !entry_saw(block_run().logs[x][n]).contains(e),
{
    let j = lemma_at(x, n);
}

/// Each log is in the order of submission.
pub proof fn lemma_logs_ordered()
    ensures
        logs_ordered(block_run()),
{
    reveal(logs_ordered);
    let r = block_run();
    assert forall|x: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
        n1 < n2 && #[trigger] logged(r.logs, x, n1, e1) && #[trigger] logged(
            r.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e1, e2) by {
        let (i, j) = (lemma_logged_at(x, n1, e1), lemma_logged_at(x, n2, e2));
        lemma_ref_order(i, j);
    }
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        r.logs.contains_key(x) && 0 <= n < n2 && #[trigger] entry_saw(r.logs[x][n]).contains(e)
            && #[trigger] logged(r.logs, x, n2, e2) implies ref_lt(e, e2) by {
        lemma_no_refs(x, n, e);
    }
    assert forall|x: DeviceId, n: int, e: EventRef|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_saw(
            r.logs[x][n],
        ).contains(e) implies exists|x2: DeviceId, n2: int| #[trigger]
        logged(r.logs, x2, n2, e) by {
        lemma_no_refs(x, n, e);
    }
}

/// No entry replays a graph.
pub proof fn lemma_no_replay()
    ensures
        replays_match(block_d(), block_run()),
{
    reveal(replays_match);
    let r = block_run();
    assert forall|x: DeviceId, n: int|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() implies replay_ok(
        block_d(),
        r,
        x,
        #[trigger] r.logs[x][n],
    ) by {
        let j = lemma_at(x, n);
        reveal(replay_ok);
        assert(!(r.logs[x][n] is Replay));
    }
}

/// No event runs on a communicator.
pub proof fn lemma_no_comm()
    ensures
        comm_ordered(block_d(), block_run()),
{
    reveal(comm_ordered);
    let (d, r) = (block_d(), block_run());
    reveal(comm_of);
    assert forall|e: EventRef| is_event(d, r, e) implies #[trigger] comm_of(d, r, e) is None by {
        let j = lemma_event_is(e);
        lemma_event(j);
    }
}

// ---------------------------------------------------------------- Waits and tokens
/// **What an entry waits on and knows**: at most one event, `i`, an earlier one that is logged.
pub proof fn lemma_knows(x: DeviceId, n: int) -> (i: Option<nat>)
    requires
        block_run().logs.contains_key(x) && 0 <= n < block_run().logs[x].len(),
    ensures
        ({
            let s = block_run().logs[x][n];
            &&& forall|k: Know| #[trigger]
                entry_known(s).contains(k) <==> i is Some && k == done_of(i->0)
            &&& forall|w: Wait| #[trigger]
                entry_waits(s).contains(w) ==> i is Some && w == Wait::HostObserved(
                    event_ref(i->0),
                    DeviceId(event_row(i->0)),
                )
            &&& i matches Some(j) ==> j < 7 && num_of(j) < entry_num(s) && forall|
                n2: int,
                e2: EventRef,
            | #[trigger]
                logged(block_run().logs, x, n2, e2) && n <= n2 ==> ref_lt(event_ref(j), e2)
        }),
{
    let j = lemma_at(x, n);
    let s = block_run().logs[x][n];
    let i = if s is Saw {
        Some(j)
    } else {
        held_by(j)
    };
    if i is Some {
        assert forall|n2: int, e2: EventRef| #[trigger]
            logged(block_run().logs, x, n2, e2) && n <= n2 implies ref_lt(event_ref(i->0), e2) by {
            let j2 = lemma_logged_at(x, n2, e2);
            lemma_ref_order(i->0, j2);
        }
    }
    i
}

/// Every wait names a logged event, and none is a device's.
pub proof fn lemma_waits_named()
    ensures
        waits_named(block_d(), block_run()),
{
    let (d, r) = (block_d(), block_run());
    reveal(waits_named);
    assert forall|x: DeviceId, n: int, w: Wait|
        r.logs.contains_key(x) && 0 <= n < r.logs[x].len() && #[trigger] entry_waits(
            r.logs[x][n],
        ).contains(w) implies is_event(d, r, wait_ref(w)) && parts(d, r, wait_ref(w)).contains(
        wait_dev(w),
    ) && (exists|n0: int| #[trigger] logged(r.logs, wait_dev(w), n0, wait_ref(w))) && (w is Device
        ==> !is_host(d.devices, wait_dev(w))) && (is_host(d.devices, x) ==> w is HostObserved) by {
        let known = lemma_knows(x, n);
        let i = known->0;
        lemma_event(i);
        lemma_entry(i);
    }
}

/// **A token that an entry holds** is the completion of one earlier event.
proof fn lemma_token(x: DeviceId, n: int, k: Know) -> (i: nat)
    requires
        knew(block_run(), x, n, k),
    ensures
        i < 7 && k == done_of(i) && num_of(i) < entry_num(block_run().logs[x][n]),
        logged(block_run().logs, DeviceId(event_row(i)), pos_of(i), event_ref(i)) && entry_num(
            block_run().logs[DeviceId(event_row(i))][pos_of(i)],
        ) == num_of(i),
        forall|n2: int, e2: EventRef| #[trigger]
            logged(block_run().logs, x, n2, e2) && n <= n2 ==> ref_lt(event_ref(i), e2),
{
    let known = lemma_knows(x, n);
    assert(entry_known(block_run().logs[x][n]).contains(k));
    lemma_entry(known->0);
    lemma_op_entry(known->0);
    known->0
}

/// `tokens_ok`'s line about one token.
spec fn token_named(r: Run, x: DeviceId, n: int, k: Know) -> bool {
    match k {
        Know::Submitted(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && exists|
            n0: int,
        | #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && exists|n0: int|
         #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num,
    }
}

proof fn lemma_token_named(x: DeviceId, n: int, k: Know)
    requires
        knew(block_run(), x, n, k),
    ensures
        token_named(block_run(), x, n, k),
{
    let r = block_run();
    let i = lemma_token(x, n, k);
    lemma_sid();
    let (e, y, n0) = (event_ref(i), DeviceId(event_row(i)), pos_of(i));
    assert(k is Done && k->Done_0 == r.sid && k->Done_1 == num_of(i) && k->Done_2 == e && k->Done_3
        == y);
    assert(logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num_of(i));
}

/// The entries of a log have rising numbers.
proof fn lemma_nums(x: DeviceId, n: int, n2: int)
    requires
        block_run().logs.contains_key(x) && 0 <= n < n2 < block_run().logs[x].len(),
    ensures
        entry_num(block_run().logs[x][n]) < entry_num(block_run().logs[x][n2]),
{
    let (i, j) = (lemma_at(x, n), lemma_at(x, n2));
    lemma_op_entry(i);
    lemma_op_entry(j);
}

/// The tokens are of this session, of earlier entries, and each entry is one event's.
pub proof fn lemma_tokens()
    ensures
        tokens_ok(block_run()),
{
    let r = block_run();
    lemma_sid();
    reveal(tokens_ok);
    assert forall|x: DeviceId, n: int, n2: int|
        r.logs.contains_key(x) && 0 <= n < n2 < r.logs[x].len() implies entry_num(
        #[trigger] r.logs[x][n],
    ) < entry_num(#[trigger] r.logs[x][n2]) by {
        lemma_nums(x, n, n2);
    }
    assert forall|x: DeviceId, n: int, k: Know| #[trigger] knew(r, x, n, k) implies match k {
        Know::Submitted(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && exists|
            n0: int,
        | #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num,
        Know::Done(s, num, e, y) => s == r.sid && num < entry_num(r.logs[x][n]) && exists|n0: int|
         #[trigger]
            logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num,
    } by {
        lemma_token_named(x, n, k);
    }
    assert forall|
        x: DeviceId,
        n: int,
        n2: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Done(s, num, e, y)) && n <= n2 && #[trigger] logged(
            r.logs,
            x,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        let i = lemma_token(x, n, Know::Done(s, num, e, y));
    }
    assert forall|
        x: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Submitted(s, num, e, y)) && #[trigger] logged(r.logs, y, n0, e2)
            && entry_num(r.logs[y][n0]) == num implies knew(
        r,
        x,
        n,
        Know::Submitted(s, num, e2, y),
    ) by {
        let i = lemma_token(x, n, Know::Submitted(s, num, e, y));
    }
    assert forall|
        x: DeviceId,
        n: int,
        s: SessionId,
        num: nat,
        e: EventRef,
        y: DeviceId,
        n0: int,
        e2: EventRef,
    | #[trigger]
        knew(r, x, n, Know::Done(s, num, e, y)) && #[trigger] logged(r.logs, y, n0, e2)
            && entry_num(r.logs[y][n0]) == num implies knew(r, x, n, Know::Done(s, num, e2, y)) by {
        let i = lemma_token(x, n, Know::Done(s, num, e, y));
        let j = lemma_logged_at(y, n0, e2);
        lemma_op_entry(j);
        lemma_num_once(i, j);
    }
}

/// No two events of one row have one number.
proof fn lemma_num_once(i: nat, j: nat)
    requires
        i < 7 && j < 7 && num_of(i) == num_of(j) && event_row(i) == event_row(j),
    ensures
        i == j,
{
}

// ---------------------------------------------------------------- The trace
/// Op `i` of the trace is event `i`, and it finished.
pub proof fn lemma_op(i: int)
    requires
        0 <= i < 7,
    ensures
        block_run().trace.ops.len() == 7 && block_run().trace.ops[i] == run_op(i as nat),
        op_ref(block_run().trace.ops[i]) == event_ref(i as nat),
        block_run().trace.ops[i].event == run_event(i as nat),
        block_run().trace.ops[i].staged == staged_of(i as nat),
        block_run().trace.ops[i].sent == IMap::<nat, Sent>::empty().insert(0nat, sent_at(i as nat)),
        block_run().trace.ops[i].plan == plan_of(event_ref(i as nat).step),
        block_run().trace.ops[i].unfinished == ISet::<DeviceId>::empty(),
{
    lemma_block_run();
}

/// Each op is its event, of its record's plan, and no event has two.
pub proof fn lemma_ops_named()
    ensures
        ops_name_events(block_run()),
        device_trace_logged(block_d(), block_run()),
{
    let r = block_run();
    lemma_op(0);
    reveal(op_logged);
    assert forall|i: int| 0 <= i < 7 implies op_ref(#[trigger] r.trace.ops[i]) == event_ref(
        i as nat,
    ) && op_logged(r, i) && ({
        let o = r.trace.ops[i];
        o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan && o.unit
            < r.invocations[o.step as int].units.len() && o.local
            < r.invocations[o.step as int].units[o.unit as int].events.len()
    }) by {
        lemma_op(i);
        lemma_entry(i as nat);
        lemma_event(i as nat);
        lemma_records();
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < 7 implies op_ref(#[trigger] r.trace.ops[i])
        != op_ref(#[trigger] r.trace.ops[i2]) by {
        lemma_ref_order(i as nat, i2 as nat);
    }
    assert forall|i: int| 0 <= i < 7 implies #[trigger] op_logged(r, i) by {
        lemma_op(i);
        lemma_entry(i as nat);
        assert(op_ref(r.trace.ops[i]) == event_ref(i as nat));
    }
    reveal(ops_name_events);
    reveal(device_trace_logged);
}

/// Every event ran and was logged, up to any record.
pub proof fn lemma_complete(k: int)
    ensures
        invocations_complete(block_d(), block_run(), k),
{
    let (d, r) = (block_d(), block_run());
    reveal(invocations_complete);
    reveal(has_op);
    lemma_op(0);
    assert forall|k2: int, u: int, l: int, x: DeviceId|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= l
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: l as nat },
        ).contains(x) implies exists|n: int| #[trigger]
        logged(r.logs, x, n, EventRef { step: k2 as nat, unit: u as nat, local: l as nat }) by {
        let i = lemma_in_run(k2, u, l);
        lemma_event(i);
        lemma_entry(i);
    }
    assert forall|k2: int, u: int, l: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= l
            < r.invocations[k2].units[u].events.len() implies #[trigger] has_op(r, k2, u, l) by {
        let i = lemma_in_run(k2, u, l);
        lemma_op(i as int);
        assert(op_ref(r.trace.ops[i as int]) == event_ref(i));
        assert(r.trace.ops[i as int].step == k2);
    }
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= k implies finished(
        r.trace.ops[i],
    ) by {
        lemma_op(i);
    }
}

/// A host entry is of one part, its row's.
pub proof fn lemma_host_own()
    ensures
        host_entries_own(block_d(), block_run()),
{
    reveal(host_entries_own);
    assert forall|h: DeviceId, n: int, e: EventRef|
        is_host(block_d().devices, h) && #[trigger] logged(
            block_run().logs,
            h,
            n,
            e,
        ) implies is_event(block_d(), block_run(), e) && forall|y: DeviceId| #[trigger]
        parts(block_d(), block_run(), e).contains(y) <==> y == h by {
        let j = lemma_logged_at(h, n, e);
        lemma_event(j);
    }
}

proof fn lemma_sid()
    ensures
        block_run().sid == 0,
{
    lemma_block_run();
}

/// The call of an event held what it waits on.
pub proof fn lemma_held(j: nat)
    requires
        j < 7 && held_by(j) is Some,
    ensures
        knew_done(
            block_run(),
            DeviceId(event_row(j)),
            pos_of(j),
            event_ref(held_by(j)->0),
            DeviceId(event_row(held_by(j)->0)),
        ),
{
    let (r, x, i) = (block_run(), DeviceId(event_row(j)), held_by(j)->0);
    lemma_entry(j);
    lemma_sid();
    assert(entry_known(op_entry(j)).contains(done_of(i)));
    reveal(knew_done);
    assert(knew(
        r,
        x,
        pos_of(j),
        Know::Done(r.sid, num_of(i), event_ref(i), DeviceId(event_row(i))),
    ));
}

} // verus!
