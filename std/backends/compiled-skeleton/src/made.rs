//! **A history made of a device's story and the hosts' logs** (`lemma_history_made`): so the run
//! that the story writes down exists, and what is shown of it is no empty word.
//!
//! **The order is that of the entries' numbers.** A number grows along each log, and a call that
//! holds a token has a larger one than the entry that the token names (`tokens_ok`). So all entries
//! of all logs, sorted by their numbers, stand in an order that each log has, and whatever a call
//! knew to have ended stands before it. Of the device's entries those up to the first whose work is
//! not over are written down, and that one stands last of them, begun and not ended. Of the hosts'
//! entries all are, each with the bytes that the session noted of its work.
//!
//! **The first memory** has the device's bytes as its story says them, and over them each source
//! that a unit of a host was given to read. Notes that give one address two contents make up a
//! memory too: the source laid last wins (`lemma_a_source_lies`). It is the byte that each such
//! unit was given just where the session's names are honest (`names_honest`), and there alone the
//! trust file speaks of it.
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ends::{begun_from, ended_as, ends_in_time};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::known::known_ends_told;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::noted::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::story::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::told::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::whole::written_down;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{written, BodyValues};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{executions_match_trace, run_of, SessionTrace};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use crate::host_work::{host_work_noted, noted_effect};
#[cfg(verus_keep_ghost)]
use crate::sorted::*;
use coral_backend_compiled_model::laid::Laid;
use coral_backend_compiled_model::told::ToldDevice;
#[cfg(verus_keep_ghost)]
use coral_runtime_session::execution_state::by_invariant::sources_on_hosts;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{names_honest, source_byte};
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::run::Run;
use crate::sorted::LogPlace;
use vstd::prelude::*;

verus! {

/// **The names of the two runs are the same**: their logs, and of each invocation the plan, the
/// arguments and how many units and events it has. Runs of one session's trace differ in what the
/// devices did, and in nothing of this.
#[verifier::opaque]
pub open spec fn same_names(r: Run, r2: Run) -> bool {
    &&& r2.logs == r.logs && r2.sid == r.sid && r2.captured == r.captured
    &&& r2.invocations.len() == r.invocations.len()
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> {
            let (a, b) = (#[trigger] r.invocations[k], #[trigger] r2.invocations[k]);
            a.plan == b.plan && a.args == b.args && a.units.len() == b.units.len()
        }
    &&& forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() ==> (
        #[trigger] r.invocations[k].units[u]).events.len() == (
        #[trigger] r2.invocations[k].units[u]).events.len()
}

/// **The session noted the work of each entry of a host's log**: a unit's slot lies on that host.
#[verifier::opaque]
pub open spec fn host_logs_noted(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && is_host(d.devices, x) ==> ran.contains_key((x, n)) && match ran[(
            x,
            n,
        )] {
            HostWorkEntry::Unit { dst, after, .. } => dst.device() == x && after.len() == dst.len,
            _ => true,
        }
}

/// **Each occurrence that a host's log has, or that the story tells of the device's, is an event of
/// the plans, and that event is one launch**, on that log's device. Of a call that may have run,
/// behind the story's last entry, nothing is said: it stands in no history.
#[verifier::opaque]
pub open spec fn logged_events_lone(d: Deployment, t: ToldDevice, r: Run) -> bool {
    forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && (x == t.dev ==> ops_before(r.logs[x], n) < t.story.entries.len())
            ==> is_event(d, r, e) && event_of(d, r, e).launches.len() == 1 && event_of(
            d,
            r,
            e,
        ).launches[0].device == x
}

/// All that the history is made from.
#[verifier::opaque]
pub open spec fn can_be_written(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& r.logs.contains_key(t.dev) && log_tells(t, r.logs[t.dev]) && known_ends_told(r, t)
    &&& one_queue(d, r, t.dev)
    &&& submissions_at_most_once(r) && tokens_ok(r) && submitted_launches_ok(d, r)
    &&& logged_events_lone(d, t, r) && host_logs_noted(d, r, ran) && sources_on_hosts(d, ran)
}

/// **The history has the whole of the logs that can be written down**: each entry of a host's log,
/// and each of the device whose end the driver told, stands in it, ended; and its calls stand by
/// the entries' numbers.
#[verifier::opaque]
pub open spec fn written_in_full(d: Deployment, t: ToldDevice, r: Run, h: History) -> bool {
    &&& forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r.logs, x, n, e) && (is_host(d.devices, x) || (x == t.dev && may_tell(
            t.calls,
            t.story,
            ops_before(r.logs[x], n),
        ))) ==> exists|i: int| #[trigger] ended_as(h, i, e)
    &&& forall|i: int, j: int, x: DeviceId, n: int, y: DeviceId, m: int|
        0 <= i < j < h.acts.len() && #[trigger] logged(r.logs, x, n, h.acts[i].at)
            && #[trigger] logged(r.logs, y, m, h.acts[j].at) ==> entry_num(r.logs[x][n])
            <= entry_num(r.logs[y][m])
}

/// **The first memory has what each unit of a host was given to read**, if the names are honest.
#[verifier::opaque]
pub open spec fn sources_lie(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    m0: Mem,
) -> bool {
    names_honest(ran) ==> forall|x: DeviceId, n: int, e: EventRef, a: Addr| #[trigger]
        logged(r.logs, x, n, e) && is_host(d.devices, x) && ran.contains_key((x, n))
            && #[trigger] source_byte(ran[(x, n)], a) is Some ==> m0.bytes.contains_key(a)
            && source_byte(ran[(x, n)], a) == Some(m0.bytes[a])
}

// ---------------------------------------------------------------- The history
/// What the history is made from: the entries that stand in it (`ps`, by their numbers), what the
/// device told, the logs, the notes of the hosts' work, and the arrays at the start.
pub ghost struct Making {
    /// The deployment.
    pub d: Deployment,
    /// What the device told.
    pub t: ToldDevice,
    /// A run of these names, for its logs.
    pub r: Run,
    /// The work of each entry of a host's log.
    pub ran: IMap<(DeviceId, int), HostWorkEntry>,
    /// The entries that stand in the history.
    pub ps: Seq<LogPlace>,
    /// The arrays at the start.
    pub start: Seq<Laid>,
}

/// The source of the unit at place `p`, as an array; of any other entry one without a byte.
spec fn source_at(ran: IMap<(DeviceId, int), HostWorkEntry>, p: LogPlace) -> Laid {
    let none = Laid { at: MemRange { device: p.log, base: 0, len: 0 }, bytes: Seq::empty() };
    if ran.contains_key((p.log, p.n)) {
        match ran[(p.log, p.n)] {
            HostWorkEntry::Unit { src, from, .. } => if from.len() == src.len {
                Laid { at: src, bytes: from }
            } else {
                none
            },
            _ => none,
        }
    } else {
        none
    }
}

/// The arrays at the start: the device's, and over them the hosts' sources.
spec fn first_laid(
    t: ToldDevice,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    ps: Seq<LogPlace>,
) -> Seq<Laid> {
    t.story.start + Seq::new(ps.len(), |i: int| source_at(ran, ps[i]))
}

/// **Where a listed unit has its source, the first memory has a byte that some unit was given
/// there**, whatever the notes say: the source laid last.
proof fn lemma_a_source_lies(
    t: ToldDevice,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    ps: Seq<LogPlace>,
    i: int,
    a: Addr,
) -> (k: (DeviceId, int))
    requires
        0 <= i < ps.len(),
        ran.contains_key((ps[i].log, ps[i].n)),
        source_byte(ran[(ps[i].log, ps[i].n)], a) is Some,
    ensures
        ran.contains_key(k),
        mem_of(first_laid(t, ran, ps)).bytes.contains_key(a),
        source_byte(ran[k], a) == Some(mem_of(first_laid(t, ran, ps)).bytes[a]),
{
    let more = Seq::new(ps.len(), |i: int| source_at(ran, ps[i]));
    assert(covers(more[i], a));
    lemma_newest(more, a);
    lemma_lay_all(t.story.start, more);
    assert(ranges(more).contains(a));
    let j = newest(more, a)->0;
    assert(more[j] == source_at(ran, ps[j]));
    (ps[j].log, ps[j].n)
}

/// The sources change nothing on the device.
proof fn lemma_sources_elsewhere(
    d: Deployment,
    t: ToldDevice,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    ps: Seq<LogPlace>,
)
    requires
        sources_on_hosts(d, ran),
        !is_host(d.devices, t.dev),
    ensures
        same_on(t.dev, mem_of(first_laid(t, ran, ps)), mem_of(t.story.start)),
{
    let more = Seq::new(ps.len(), |i: int| source_at(ran, ps[i]));
    lemma_lay_all(t.story.start, more);
    assert forall|x: Addr| x.device == t.dev implies !#[trigger] ranges(more).contains(x) by {
        lemma_newest(more, x);
        if let Some(j) = newest(more, x) {
            assert(more[j] == source_at(ran, ps[j]));
            assert(source_byte(ran[(ps[j].log, ps[j].n)], x) is Some);
            reveal(sources_on_hosts);
        }
    }
    let (m0, m1) = (mem_of(first_laid(t, ran, ps)), mem_of(t.story.start));
    assert(first_laid(t, ran, ps) == t.story.start + more);
    assert forall|x: Addr| x.device == t.dev implies (#[trigger] m0.bytes.contains_key(x)
        <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x) ==> m0.bytes[x]
        == m1.bytes[x]) by {
        assert(!ranges(more).contains(x));
        assert(ranges(more).complement().contains(x));
    }
    reveal(same_on);
}

/// The entry of the story that place `p` of the device's log is.
spec fn told_at(m: Making, p: LogPlace) -> StoryEntry {
    m.t.story.entries[turn(m.t, m.r, p)]
}

/// The entry at place `p` as a call, over the arrays that lie there.
spec fn call_at(m: Making, p: LogPlace, laid: Seq<Laid>) -> BegunCall {
    let at = entry_at(m.r, p)->Op_at;
    let bare = BegunCall {
        at,
        plan: m.r.invocations[at.step as int].plan,
        event: event_of(m.d, m.r, at),
        args: m.r.invocations[at.step as int].args,
        sent: IMap::empty(),
        held: laid,
        work: noted_effect(m.ran[(p.log, p.n)]),
        running: ISet::empty(),
    };
    if p.log == m.t.dev {
        let e = told_at(m, p);
        BegunCall {
            sent: IMap::<nat, Sent>::empty().insert(0, e.sent),
            held: held_at(laid, e.note),
            work: effect_of(m.t.table, laid, e.note),
            running: if entry_over(m.t.calls, e.note) {
                ISet::empty()
            } else {
                ISet::empty().insert(m.t.dev)
            },
            ..bare
        }
    } else {
        bare
    }
}

/// The arrays that lie there when call `i` begins.
spec fn laid_by(m: Making, i: int) -> Seq<Laid>
    decreases i,
{
    if i <= 0 {
        m.start
    } else {
        let a = call_at(m, m.ps[i - 1], laid_by(m, i - 1));
        if ended(a) {
            run_of_act(a).after()
        } else {
            laid_by(m, i - 1)
        }
    }
}

/// **The history**: the entries in their order.
spec fn made(m: Making) -> History {
    History {
        start: m.start,
        acts: Seq::new(m.ps.len(), |i: int| call_at(m, m.ps[i], laid_by(m, i))),
    }
}

/// What the parts of the history's proof start from.
#[verifier::opaque]
spec fn ready(m: Making) -> bool {
    &&& can_be_written(m.d, m.t, m.r, m.ran)
    &&& in_order(m.r, m.ps)
    &&& forall|q: LogPlace| #[trigger] m.ps.contains(q) <==> stands(m.t, m.r, q)
    &&& same_on(m.t.dev, mem_of(m.start), mem_of(m.t.story.start))
}

/// Call `i` of the history is the entry at place `i` of the list, which stands in the history.
proof fn lemma_act(m: Making, i: int)
    requires
        ready(m),
        0 <= i < m.ps.len(),
    ensures
        laid_before(made(m), i) == laid_by(m, i),
        made(m).acts[i] == call_at(m, m.ps[i], laid_by(m, i)),
        stands(m.t, m.r, m.ps[i]),
        m.r.logs.contains_key(m.ps[i].log) && 0 <= m.ps[i].n < m.r.logs[m.ps[i].log].len(),
        entry_at(m.r, m.ps[i]) is Op && made(m).acts[i].at == entry_at(m.r, m.ps[i])->Op_at,
        logged(m.r.logs, m.ps[i].log, m.ps[i].n, made(m).acts[i].at),
        made(m).acts[i].work is Host <==> m.ps[i].log != m.t.dev,
        m.ps[i].log != m.t.dev ==> is_host(m.d.devices, m.ps[i].log) && ended(made(m).acts[i]),
{
    lemma_laid(m, i);
    reveal(ready);
    assert(m.ps.contains(m.ps[i]));
    reveal(stands);
    reveal(entry_has);
    reveal(can_be_written);
    reveal(one_queue);
}

/// The arrays before each call are those that the history says.
proof fn lemma_laid(m: Making, i: int)
    requires
        0 <= i <= m.ps.len(),
    ensures
        laid_before(made(m), i) == laid_by(m, i),
    decreases i,
{
    if i > 0 {
        lemma_laid(m, i - 1);
        assert(made(m).acts[i - 1] == call_at(m, m.ps[i - 1], laid_by(m, i - 1)));
    }
}

// ---------------------------------------------------------------- Its device's calls are the
// story's entries, in turn
/// Among the first `i` calls the device's are just the entries of the turns below
/// `entries_before(h, i)`.
#[verifier::opaque]
spec fn counted(m: Making, i: int) -> bool {
    let c = entries_before(made(m), i);
    &&& 0 <= c
    &&& forall|j: int|
        0 <= j < i && (#[trigger] m.ps[j]).log == m.t.dev ==> turn(m.t, m.r, m.ps[j]) < c
    &&& forall|q: LogPlace| #[trigger]
        stands(m.t, m.r, q) && q.log == m.t.dev && turn(m.t, m.r, q) < c ==> exists|j: int|
            0 <= j < i && #[trigger] m.ps[j] == q
}

/// The device's call that comes next has the next turn.
proof fn lemma_next_turn(m: Making, i: int)
    requires
        ready(m),
        counted(m, i),
        0 <= i < m.ps.len(),
        m.ps[i].log == m.t.dev,
    ensures
        turn(m.t, m.r, m.ps[i]) == entries_before(made(m), i),
{
    lemma_act(m, i);
    reveal(counted);
    let (p, c) = (m.ps[i], entries_before(made(m), i));
    if turn(m.t, m.r, p) < c {
        let j = choose|j: int| 0 <= j < i && #[trigger] m.ps[j] == p;
        reveal(ready);
        reveal(in_order);
        assert(m.ps[j] != m.ps[i]);
    } else if turn(m.t, m.r, p) > c {
        assert(tokens_ok(m.r)) by {
            reveal(ready);
            reveal(can_be_written);
        }
        let q = lemma_earlier_turn(m.t, m.r, p, c);
        assert(m.ps.contains(q)) by {
            reveal(ready);
        }
        let j = choose|j: int| 0 <= j < m.ps.len() && m.ps[j] == q;
        reveal(ready);
        reveal(in_order);
        assert(m.ps[j] == q && j != i);
        if i < j {
            assert(entry_num(entry_at(m.r, m.ps[i])) <= entry_num(entry_at(m.r, m.ps[j])));
        }
        assert(m.ps[j].log == m.t.dev);
    }
}

/// So it is at each call.
proof fn lemma_counted(m: Making, i: int)
    requires
        ready(m),
        0 <= i <= m.ps.len(),
    ensures
        counted(m, i),
    decreases i,
{
    if i == 0 {
        reveal(counted);
        assert forall|q: LogPlace| #[trigger] stands(m.t, m.r, q) && q.log == m.t.dev implies turn(
            m.t,
            m.r,
            q,
        ) >= 0 by {
            lemma_ops_count(m.r.logs[m.t.dev], q.n);
        }
    } else {
        lemma_counted(m, i - 1);
        lemma_act(m, i - 1);
        let (p, c, c2) = (m.ps[i - 1], entries_before(made(m), i - 1), entries_before(made(m), i));
        if p.log != m.t.dev {
            assert(c2 == c);
            reveal(counted);
        } else {
            lemma_next_turn(m, i - 1);
            assert(c2 == c + 1);
            reveal(counted);
            assert forall|q: LogPlace| #[trigger]
                stands(m.t, m.r, q) && q.log == m.t.dev && turn(m.t, m.r, q) < c2 implies exists|
                j: int,
            |
                0 <= j < i && #[trigger] m.ps[j] == q by {
                if turn(m.t, m.r, q) == c {
                    lemma_one_turn(m.t, m.r, p, q);
                    assert(m.ps[i - 1] == q);
                } else {
                    let j = choose|j: int| 0 <= j < i - 1 && #[trigger] m.ps[j] == q;
                    assert(m.ps[j] == q);
                }
            }
        }
    }
}

/// The turn of a call of the device, and that it is the entry of that turn.
proof fn lemma_is_entry(m: Making, i: int)
    requires
        ready(m),
        0 <= i < m.ps.len(),
        m.ps[i].log == m.t.dev,
    ensures
        entries_before(made(m), i) == turn(m.t, m.r, m.ps[i]),
        0 <= turn(m.t, m.r, m.ps[i]) < m.t.story.entries.len(),
        over_before(m.t, turn(m.t, m.r, m.ps[i])),
        is_entry(m.t, made(m), i, entries_before(made(m), i)),
        ended(made(m).acts[i]) <==> entry_over(m.t.calls, told_at(m, m.ps[i]).note),
{
    lemma_act(m, i);
    lemma_counted(m, i);
    lemma_next_turn(m, i);
    let p = m.ps[i];
    lemma_ops_count(m.r.logs[m.t.dev], p.n);
    reveal(stands);
    let a = made(m).acts[i];
    if !entry_over(m.t.calls, told_at(m, p).note) {
        assert(a.running.contains(m.t.dev));
    }
    reveal(is_entry);
}

/// **The history follows the story.**
proof fn lemma_made_follows(m: Making)
    requires
        ready(m),
    ensures
        follows(m.t, made(m)),
{
    let h = made(m);
    assert forall|i: int| 0 <= i < h.acts.len() implies if (#[trigger] h.acts[i]).work is Host {
        h.acts[i].held == laid_before(h, i) && stays_on_the_host(m.t.dev, h.acts[i])
    } else {
        is_entry(m.t, h, i, entries_before(h, i))
    } by {
        lemma_act(m, i);
        if m.ps[i].log == m.t.dev {
            lemma_is_entry(m, i);
        } else {
            lemma_host_stays(m, i);
        }
    }
    assert forall|i: int, j: int|
        0 <= i < j < h.acts.len() && !((#[trigger] h.acts[i]).work is Host) && !((
        #[trigger] h.acts[j]).work is Host) implies ended(h.acts[i]) by {
        lemma_act(m, i);
        lemma_act(m, j);
        lemma_is_entry(m, i);
        lemma_is_entry(m, j);
        lemma_counted(m, j);
        assert(turn(m.t, m.r, m.ps[i]) < turn(m.t, m.r, m.ps[j])) by {
            reveal(counted);
        }
        reveal(over_before);
    }
    assert(same_on(m.t.dev, mem_of(h.start), mem_of(m.t.story.start))) by {
        reveal(ready);
    }
    reveal(follows);
}

/// A host's work lays its slot alone, which is on that host.
proof fn lemma_host_stays(m: Making, i: int)
    requires
        ready(m),
        0 <= i < m.ps.len(),
        m.ps[i].log != m.t.dev,
    ensures
        stays_on_the_host(m.t.dev, made(m).acts[i]),
{
    lemma_act(m, i);
    reveal(ready);
    reveal(can_be_written);
    reveal(host_logs_noted);
    reveal(stays_on_the_host);
    let p = m.ps[i];
    assert(m.ran.contains_key((p.log, p.n)));
}

// ---------------------------------------------------------------- Its names are the run's
/// Of two runs with the same names an occurrence is one event.
proof fn lemma_same_event(d: Deployment, r: Run, r2: Run, e: EventRef)
    requires
        same_names(r, r2),
        is_event(d, r, e),
    ensures
        is_event(d, r2, e),
        event_of(d, r2, e) == event_of(d, r, e),
        r2.invocations[e.step as int].plan == r.invocations[e.step as int].plan,
        r2.invocations[e.step as int].args == r.invocations[e.step as int].args,
{
    reveal(same_names);
    let k = e.step as int;
    assert(r2.invocations[k].plan == r.invocations[k].plan);
    assert(r.invocations[k].units[e.unit as int].events.len()
        == r2.invocations[k].units[e.unit as int].events.len());
}

/// The event of call `i` is one launch, on the device whose log has it.
proof fn lemma_act_lone(m: Making, i: int)
    requires
        ready(m),
        0 <= i < m.ps.len(),
    ensures
        ({
            let e = made(m).acts[i].at;
            &&& is_event(m.d, m.r, e) && event_of(m.d, m.r, e).launches.len() == 1
            &&& event_of(m.d, m.r, e).launches[0].device == m.ps[i].log
        }),
{
    lemma_act(m, i);
    if m.ps[i].log == m.t.dev {
        lemma_is_entry(m, i);
    }
    reveal(ready);
    reveal(can_be_written);
    reveal(logged_events_lone);
}

/// The names of call `i` are those of any run with these names.
proof fn lemma_act_named(m: Making, r2: Run, i: int)
    requires
        ready(m),
        same_names(m.r, r2),
        0 <= i < m.ps.len(),
    ensures
        act_named(m.d, r2, made(m).acts[i]),
        logged(r2.logs, m.ps[i].log, m.ps[i].n, made(m).acts[i].at),
{
    let a = made(m).acts[i];
    lemma_act(m, i);
    lemma_act_lone(m, i);
    lemma_same_event(m.d, m.r, r2, a.at);
    assert(r2.logs == m.r.logs) by {
        reveal(same_names);
    }
    assert(!is_host(m.d.devices, m.t.dev)) by {
        reveal(ready);
        reveal(can_be_written);
        reveal(one_queue);
    }
    let ls = event_of(m.d, r2, a.at).launches;
    assert(ls[0].device == m.ps[i].log);
    assert(a.running.subset_of(parts(m.d, r2, a.at)));
    reveal(act_named);
}

/// Where an occurrence of the history stands in a log, there is its place: no other entry has it.
proof fn lemma_one_place(m: Making, i: int, x: DeviceId, n: int)
    requires
        ready(m),
        0 <= i < m.ps.len(),
        logged(m.r.logs, x, n, made(m).acts[i].at),
    ensures
        x == m.ps[i].log && n == m.ps[i].n,
{
    lemma_act(m, i);
    lemma_act_lone(m, i);
    let e = made(m).acts[i].at;
    reveal(ready);
    reveal(can_be_written);
    assert(parts(m.d, m.r, e).contains(x)) by {
        reveal(entry_has);
        reveal(log_tells);
        reveal(one_queue);
        let s = m.r.logs[x][n];
        assert(s is Op || s is Replay);
        if s is Replay {
            assert(!is_host(m.d.devices, x));
            assert(x == m.t.dev);
        }
    }
    let ls = event_of(m.d, m.r, e).launches;
    let l = choose|l: int| 0 <= l < ls.len() && (#[trigger] ls[l]).device == x;
    assert(l == 0);
    reveal(submissions_at_most_once);
}

/// **The run is the history's**, and its device's calls stand in the log at their turn.
proof fn lemma_made_told(m: Making, r2: Run)
    requires
        ready(m),
        same_names(m.r, r2),
        r2.trace == trace_of(made(m)),
    ensures
        tells(m.d, r2, made(m)),
        calls_in_log(m.t, r2, made(m)),
{
    let h = made(m);
    assert(r2.logs == m.r.logs) by {
        reveal(same_names);
    }
    assert forall|i: int| 0 <= i < h.acts.len() implies act_named(m.d, r2, #[trigger] h.acts[i])
        && exists|x: DeviceId, n: int| #[trigger] logged(r2.logs, x, n, h.acts[i].at) by {
        lemma_act_named(m, r2, i);
    }
    assert forall|i: int, j: int| 0 <= i < j < h.acts.len() implies (#[trigger] h.acts[i]).at != (
    #[trigger] h.acts[j]).at by {
        lemma_act(m, i);
        if h.acts[i].at == h.acts[j].at {
            lemma_one_place(m, j, m.ps[i].log, m.ps[i].n);
            reveal(ready);
            reveal(in_order);
            assert(m.ps[i] != m.ps[j]);
            assert(m.ps[i] == m.ps[j]);
        }
    }
    reveal(tells);
    assert forall|i: int|
        0 <= i < h.acts.len() && !((#[trigger] h.acts[i]).work is Host) implies exists|n: int|
     #[trigger]
        logged(r2.logs, m.t.dev, n, h.acts[i].at) && ops_before(r2.logs[m.t.dev], n)
            == entries_before(h, i) by {
        lemma_act(m, i);
        lemma_is_entry(m, i);
        assert(logged(r2.logs, m.t.dev, m.ps[i].n, h.acts[i].at));
    }
    assert forall|i: int, n: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Host implies !#[trigger] logged(
        r2.logs,
        m.t.dev,
        n,
        h.acts[i].at,
    ) by {
        lemma_act(m, i);
        if logged(r2.logs, m.t.dev, n, h.acts[i].at) {
            lemma_one_place(m, i, m.t.dev, n);
        }
    }
    assert(m.r.logs.contains_key(m.t.dev) && log_tells(m.t, m.r.logs[m.t.dev])) by {
        reveal(ready);
        reveal(can_be_written);
    }
    reveal(calls_in_log);
}

// ---------------------------------------------------------------- What was known to have ended has
/// An end that a log knew is one of the device, told by its driver: the history has that call,
/// ended, and with a smaller number than the entry that knew it.
proof fn lemma_known_end(m: Making, x: DeviceId, n: int, e: EventRef, y: DeviceId) -> (i: int)
    requires
        ready(m),
        knew_done(m.r, x, n, e, y),
        !is_host(m.d.devices, y),
    ensures
        y == m.t.dev,
        ended_as(made(m), i, e),
        0 <= i < m.ps.len(),
        m.r.logs.contains_key(x) && 0 <= n < m.r.logs[x].len(),
        entry_num(entry_at(m.r, m.ps[i])) < entry_num(m.r.logs[x][n]),
{
    reveal(ready);
    reveal(can_be_written);
    let (r, dev) = (m.r, m.t.dev);
    let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
    assert(knew(r, x, n, Know::Done(r.sid, num, e, y))) by {
        reveal(knew_done);
    }
    assert(num < entry_num(r.logs[x][n]) && exists|n0: int| #[trigger]
        logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num) by {
        reveal(tokens_ok);
    }
    let n0 = choose|n0: int| #[trigger] logged(r.logs, y, n0, e) && entry_num(r.logs[y][n0]) == num;
    assert(y == dev) by {
        reveal(one_queue);
    }
    let k = choose|k: int| #[trigger]
        logged(r.logs, dev, k, e) && may_tell(m.t.calls, m.t.story, ops_before(r.logs[dev], k));
    assert(logged(r.logs, dev, k, e) && may_tell(m.t.calls, m.t.story, ops_before(r.logs[dev], k)))
        by {
        reveal(known_ends_told);
    }
    assert(k == n0) by {
        reveal(submissions_at_most_once);
    }
    let p = LogPlace { log: dev, n: k };
    assert(r.logs[dev][k] is Op && r.logs[dev][k]->Op_at == e) by {
        reveal(entry_has);
        reveal(log_tells);
    }
    assert(over_before(m.t, turn(m.t, r, p))) by {
        reveal(may_tell);
        reveal(over_before);
    }
    assert(stands(m.t, r, p)) by {
        reveal(may_tell);
        reveal(stands);
    }
    assert(m.ps.contains(p));
    let i = choose|i: int| 0 <= i < m.ps.len() && m.ps[i] == p;
    lemma_act(m, i);
    lemma_is_entry(m, i);
    assert(entry_over(m.t.calls, told_at(m, p).note)) by {
        reveal(may_tell);
    }
    i
}

/// **What any log knew to have ended stands ended in the history, before all that was begun with
/// that knowledge.**
proof fn lemma_made_in_time(m: Making, r2: Run)
    requires
        ready(m),
        same_names(m.r, r2),
    ensures
        ends_in_time(m.d, r2, made(m), m.t.dev),
{
    let h = made(m);
    assert(r2.logs == m.r.logs && r2.sid == m.r.sid) by {
        reveal(same_names);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r2, x, n, e, y) && !is_host(m.d.devices, y) implies y == m.t.dev && exists|i: int|
     #[trigger]
        ended_as(h, i, e) && forall|j: int|
            0 <= j < h.acts.len() && #[trigger] begun_from(r2, h, x, n, j) ==> i < j by {
        assert(knew_done(m.r, x, n, e, y)) by {
            reveal(knew_done);
            let num = choose|num: nat| #[trigger] knew(r2, x, n, Know::Done(r2.sid, num, e, y));
            assert(knew(m.r, x, n, Know::Done(m.r.sid, num, e, y)));
        }
        let i = lemma_known_end(m, x, n, e, y);
        assert forall|j: int|
            0 <= j < h.acts.len() && #[trigger] begun_from(r2, h, x, n, j) implies i < j by {
            lemma_begun_later(m, r2, x, n, i, j);
        }
        assert(ended_as(h, i, e));
    }
    reveal(ends_in_time);
}

/// A call that stands in a log at entry `n` or behind it comes after each call with a smaller
/// number than entry `n`.
proof fn lemma_begun_later(m: Making, r2: Run, x: DeviceId, n: int, i: int, j: int)
    requires
        ready(m),
        r2.logs == m.r.logs,
        0 <= i < m.ps.len() && 0 <= j < m.ps.len(),
        begun_from(r2, made(m), x, n, j),
        m.r.logs.contains_key(x) && 0 <= n < m.r.logs[x].len(),
        entry_num(entry_at(m.r, m.ps[i])) < entry_num(m.r.logs[x][n]),
    ensures
        i < j,
{
    reveal(begun_from);
    let n2 = choose|n2: int| n <= n2 && #[trigger] logged(r2.logs, x, n2, made(m).acts[j].at);
    lemma_one_place(m, j, x, n2);
    assert(tokens_ok(m.r)) by {
        reveal(ready);
        reveal(can_be_written);
    }
    if n < n2 {
        lemma_number_rises(m.r, x, n, n2);
    }
    assert(entry_num(entry_at(m.r, m.ps[i])) < entry_num(entry_at(m.r, m.ps[j])));
    if j < i {
        reveal(ready);
        reveal(in_order);
        assert(entry_num(entry_at(m.r, m.ps[j])) <= entry_num(entry_at(m.r, m.ps[i])));
    }
}

/// The hosts' work stands in the history as the session noted it.
proof fn lemma_made_noted(m: Making, r2: Run)
    requires
        ready(m),
        same_names(m.r, r2),
    ensures
        host_work_noted(m.d, r2, made(m), m.ran),
{
    let h = made(m);
    assert(r2.logs == m.r.logs) by {
        reveal(same_names);
    }
    reveal(host_work_noted);
    assert forall|i: int|
        0 <= i < h.acts.len() && (#[trigger] h.acts[i]).work is Host implies exists|
        x: DeviceId,
        n: int,
    | #[trigger]
        logged(r2.logs, x, n, h.acts[i].at) && is_host(m.d.devices, x) && m.ran.contains_key((x, n))
            && h.acts[i].work == noted_effect(m.ran[(x, n)]) by {
        lemma_act(m, i);
        let (p, a) = (m.ps[i], h.acts[i]);
        assert(m.ran.contains_key((p.log, p.n))) by {
            reveal(ready);
            reveal(can_be_written);
            reveal(host_logs_noted);
        }
        assert(logged(r2.logs, p.log, p.n, a.at));
    }
}

/// The call of the history that is the entry at place `p`, which stands.
proof fn lemma_place_stands(m: Making, p: LogPlace) -> (i: int)
    requires
        ready(m),
        stands(m.t, m.r, p),
    ensures
        0 <= i < m.ps.len() && m.ps[i] == p,
        made(m).acts[i].at == entry_at(m.r, p)->Op_at,
        p.log != m.t.dev || entry_over(m.t.calls, told_at(m, p).note) ==> ended(made(m).acts[i]),
{
    assert(m.ps.contains(p)) by {
        reveal(ready);
    }
    let i = choose|i: int| 0 <= i < m.ps.len() && m.ps[i] == p;
    lemma_act(m, i);
    if p.log == m.t.dev {
        lemma_is_entry(m, i);
    }
    i
}

/// An entry of a host's log stands, and one of the device whose end was told.
proof fn lemma_log_stands(m: Making, x: DeviceId, n: int, e: EventRef)
    requires
        ready(m),
        logged(m.r.logs, x, n, e),
        is_host(m.d.devices, x) || (x == m.t.dev && may_tell(
            m.t.calls,
            m.t.story,
            ops_before(m.r.logs[x], n),
        )),
    ensures
        stands(m.t, m.r, LogPlace { log: x, n }),
        entry_at(m.r, LogPlace { log: x, n })->Op_at == e,
{
    assert(submitted_launches_ok(m.d, m.r) && log_tells(m.t, m.r.logs[m.t.dev]) && !is_host(
        m.d.devices,
        m.t.dev,
    )) by {
        reveal(ready);
        reveal(can_be_written);
        reveal(one_queue);
    }
    assert(m.r.logs[x][n] is Op) by {
        reveal(entry_has);
        reveal(submitted_launches_ok);
        reveal(log_tells);
        assert(!(m.r.logs[x][n] is Saw));
    }
    reveal(entry_has);
    reveal(stands);
    reveal(may_tell);
    reveal(over_before);
}

/// The history has the whole of the logs.
proof fn lemma_made_full(m: Making, r2: Run)
    requires
        ready(m),
        same_names(m.r, r2),
    ensures
        written_in_full(m.d, m.t, r2, made(m)),
{
    let (h, r, t) = (made(m), m.r, m.t);
    assert(r2.logs == r.logs) by {
        reveal(same_names);
    }
    assert(!is_host(m.d.devices, t.dev)) by {
        reveal(ready);
        reveal(can_be_written);
        reveal(one_queue);
    }
    assert forall|x: DeviceId, n: int, e: EventRef| #[trigger]
        logged(r2.logs, x, n, e) && (is_host(m.d.devices, x) || (x == t.dev && may_tell(
            t.calls,
            t.story,
            ops_before(r2.logs[x], n),
        ))) implies exists|i: int| #[trigger] ended_as(h, i, e) by {
        let p = LogPlace { log: x, n };
        lemma_log_stands(m, x, n, e);
        let i = lemma_place_stands(m, p);
        if x == t.dev {
            assert(entry_over(t.calls, told_at(m, p).note)) by {
                reveal(may_tell);
            }
        }
        assert(ended_as(h, i, e));
    }
    assert forall|i: int, j: int, x: DeviceId, n: int, y: DeviceId, k: int|
        0 <= i < j < h.acts.len() && #[trigger] logged(r2.logs, x, n, h.acts[i].at)
            && #[trigger] logged(r2.logs, y, k, h.acts[j].at) implies entry_num(r2.logs[x][n])
        <= entry_num(r2.logs[y][k]) by {
        lemma_one_place(m, i, x, n);
        lemma_one_place(m, j, y, k);
        assert(entry_num(entry_at(r, m.ps[i])) <= entry_num(entry_at(r, m.ps[j]))) by {
            reveal(ready);
            reveal(in_order);
        }
    }
    reveal(written_in_full);
}

/// The first memory has the source of each unit of a host.
proof fn lemma_sources_lie(m: Making)
    requires
        ready(m),
        m.start == first_laid(m.t, m.ran, m.ps),
    ensures
        sources_lie(m.d, m.r, m.ran, mem_of(m.start)),
{
    let m0 = mem_of(m.start);
    if names_honest(m.ran) {
        assert forall|x: DeviceId, n: int, e: EventRef, a: Addr| #[trigger]
            logged(m.r.logs, x, n, e) && is_host(m.d.devices, x) && m.ran.contains_key((x, n))
                && #[trigger] source_byte(m.ran[(x, n)], a) is Some implies m0.bytes.contains_key(a)
            && source_byte(m.ran[(x, n)], a) == Some(m0.bytes[a]) by {
            let p = LogPlace { log: x, n };
            lemma_log_stands(m, x, n, e);
            let i = lemma_place_stands(m, p);
            let k = lemma_a_source_lies(m.t, m.ran, m.ps, i, a);
            reveal(names_honest);
            assert(source_byte(m.ran[k], a) is Some);
        }
    }
    reveal(sources_lie);
}

/// **There is a history that every run of these names is written down by, if its trace is the
/// history's**: the whole of the logs is in it, and before its first call lay what the hosts' units
/// were given to read.
///
/// So the run that the device's story writes down exists.
pub proof fn lemma_history_made(
    d: Deployment,
    t: ToldDevice,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> (h: History)
    requires
        can_be_written(d, t, r, ran),
    ensures
        forall|r2: Run| #[trigger]
            same_names(r, r2) && r2.trace == trace_of(h) ==> written_down(d, t, r2, h)
                && host_work_noted(d, r2, h, ran) && written_in_full(d, t, r2, h) && sources_lie(
                d,
                r2,
                ran,
                mem_of(h.start),
            ),
{
    assert(r.logs.contains_key(t.dev) && one_queue(d, r, t.dev) && sources_on_hosts(d, ran)) by {
        reveal(can_be_written);
    }
    let ps = lemma_all_listed(d, t, r);
    let m = Making { d, t, r, ran, ps, start: first_laid(t, ran, ps) };
    assert(!is_host(d.devices, t.dev)) by {
        reveal(one_queue);
    }
    lemma_sources_elsewhere(d, t, ran, ps);
    assert(ready(m)) by {
        reveal(ready);
    }
    lemma_made_follows(m);
    assert forall|r2: Run| #[trigger]
        same_names(r, r2) && r2.trace == trace_of(made(m)) implies written_down(d, t, r2, made(m))
        && host_work_noted(d, r2, made(m), ran) && written_in_full(d, t, r2, made(m))
        && sources_lie(d, r2, ran, mem_of(made(m).start)) by {
        lemma_made_full(m, r2);
        assert(r2.logs == r.logs) by {
            reveal(same_names);
        }
        lemma_sources_lie(m);
        reveal(sources_lie);
        lemma_made_told(m, r2);
        lemma_made_in_time(m, r2);
        lemma_made_noted(m, r2);
        reveal(written_down);
    }
    made(m)
}

/// Two runs that one session's trace can be have the same names.
pub proof fn lemma_one_trace_names(t: SessionTrace, w: Served, w2: Served)
    requires
        run_of(t, w),
        run_of(t, w2),
    ensures
        same_names(w.r, w2.r),
{
    reveal(run_of);
    reveal(executions_match_trace);
    reveal(same_names);
    let (d, l) = (t.opened.d, t.submitted_invocations);
    let b = choose|b: BodyValues| w.r.invocations == #[trigger] written(d, l, w.r.trace, b);
    let b2 = choose|b: BodyValues| w2.r.invocations == #[trigger] written(d, l, w2.r.trace, b);
    lemma_written_shape(d, l, w.r.trace, b);
    lemma_written_shape(d, l, w2.r.trace, b2);
    assert forall|k: int| 0 <= k < l.len() implies {
        let (x, y) = (#[trigger] w.r.invocations[k], #[trigger] w2.r.invocations[k]);
        &&& x.plan == y.plan && x.args == y.args && x.units.len() == y.units.len()
        &&& forall|u: int|
            0 <= u < x.units.len() ==> (#[trigger] x.units[u]).events.len() == (
            #[trigger] y.units[u]).events.len()
    } by {
        assert(invocation_shape_ok(d, w.r.invocations[k]));
        assert(invocation_shape_ok(d, w2.r.invocations[k]));
    }
}

} // verus!
