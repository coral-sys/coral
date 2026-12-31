//! What the conflict check's lists give (the core's `unordered_spare_index_words` and
//! `unordered_writes_disjoint`, on the plan data): from tile lists that name everything an event
//! touches (`lists_ok`) and pass the two ordering checks (`lists_pass`), two events the plan leaves
//! unordered never store where the other loads, stores, or keeps a table
//! (`lemma_unordered_events`), and the storing event writes no table of the other whatever memory
//! that one sees (`lemma_unordered_tables`).
//!
//! Each event is read at a memory where its own `int_pre` holds: a paged cell is placed by its page
//! word, which only those facts bound. With no paged cell the facts are not used. The clause about
//! tables uses only the storing event's facts.
use crate::conflicts::*;
use coral_plan_ir::data::*;
use coral_plan_analysis::events::*;
use coral_plan_analysis::inside::*;
use coral_plan_analysis::order::*;
use coral_plan_analysis::tiles::*;
use coral_plan_analysis::touch::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// What the conflict check computed for one plan: the plan and the contracts, each unit's events'
/// tile lists (`ev(u)[j]` for event `j` of unit `u`), and each unit's own list (`un[u]`).
pub ghost struct CheckedLists {
    /// The plan.
    pub p: PlanData,
    /// The deployment's contracts.
    pub cs: Seq<ContractData>,
    /// Each unit's events' lists.
    pub ev: spec_fn(int) -> Seq<Access>,
    /// Each unit's list.
    pub un: Seq<Access>,
}

/// Plan `q` of deployment `d`, at arguments `args` that its frame admits, and the checked plan data
/// denoting its frame.
pub ghost struct PlanAt {
    /// The deployment.
    pub d: Deployment,
    /// The plan.
    pub q: nat,
    /// The step's arguments.
    pub args: Args,
}

/// `args` fits plan `q`, whose frame is the checked plan's.
// verus-lint: allow(no-new-open-spec): the two premises every conflict lemma starts from, unfolded at each use
pub open spec fn at_ok(a: PlanAt, k: CheckedLists) -> bool {
    args_ok(a.d, a.q, a.args) && a.d.plans[a.q as int].frame == k.p.frame.den()
}

/// Every tile of `x` is in `y`, reads in reads and writes in writes.
#[verifier::opaque]
pub open spec fn within_list(x: Access, y: Access) -> bool {
    &&& forall|t: int| #[trigger] has(x.reads@, t) ==> has(y.reads@, t)
    &&& forall|t: int| #[trigger] has(x.writes@, t) ==> has(y.writes@, t)
}

/// The contract of unit `u`.
// verus-lint: allow(no-new-open-spec): one index read of the plan data, unfolded by every list lemma
pub open spec fn unit_contract(p: PlanData, cs: Seq<ContractData>, u: int) -> ContractData {
    cs[p.units@[u].contract.0 as int]
}

/// The lists of unit `u`: one an event (`ev`), naming all it touches, and one for the unit (`un`),
/// covering them.
#[verifier::opaque]
pub open spec fn unit_lists_ok(
    p: PlanData,
    cs: Seq<ContractData>,
    ev: Seq<Access>,
    un: Access,
    u: int,
) -> bool {
    let es = unit_contract(p, cs, u).events@;
    &&& p.units@[u].contract.0 < cs.len()
    &&& ev.len() == es.len()
    &&& forall|j: int|
        0 <= j < es.len() ==> event_fits(p.frame, #[trigger] es[j]) && event_listed(
            p.frame,
            ev[j],
            es[j],
        ) && within_list(ev[j], un)
}

/// Every unit's lists are right.
#[verifier::opaque]
pub open spec fn lists_ok(k: CheckedLists) -> bool {
    &&& k.un.len() == k.p.units@.len()
    &&& forall|u: int|
        0 <= u < k.p.units@.len() ==> #[trigger] unit_lists_ok(k.p, k.cs, (k.ev)(u), k.un[u], u)
}

/// The two ordering checks pass: between the units, and inside each unit's kernel.
#[verifier::opaque]
pub open spec fn lists_pass(k: CheckedLists) -> bool {
    &&& clashes_ordered(k.p.units@, k.un)
    &&& forall|u: int|
        0 <= u < k.p.units@.len() ==> events_ordered(
            unit_contract(k.p, k.cs, u).events@,
            #[trigger] (k.ev)(u),
        )
}

/// Event `(unit, event)` happens before another: inside one unit by a direct predecessor, between
/// units by the plan's order.
// verus-lint: allow(no-new-open-spec): the data's happens-before, which lemma_plan_hb_data ties to the core's plan_hb
pub open spec fn before(k: CheckedLists, x: (int, int), y: (int, int)) -> bool {
    if x.0 == y.0 {
        lists_predecessor(unit_contract(k.p, k.cs, x.0).events@, x.1 as nat, y.1 as nat)
    } else {
        ordered(k.p.units@, x.0 as nat, y.0 as nat)
    }
}

/// `x` names an event of the plan.
// verus-lint: allow(no-new-open-spec): two index bounds, unfolded by every list lemma
pub open spec fn is_event(k: CheckedLists, x: (int, int)) -> bool {
    0 <= x.0 < k.p.units@.len() && 0 <= x.1 < unit_contract(k.p, k.cs, x.0).events@.len()
}

/// Event `x` of the plan.
// verus-lint: allow(no-new-open-spec): one index read of the plan data, unfolded by every list lemma
pub open spec fn event_of(k: CheckedLists, x: (int, int)) -> EventData {
    unit_contract(k.p, k.cs, x.0).events@[x.1]
}

/// Two different events of the plan, neither before the other.
// verus-lint: allow(no-new-open-spec): the data's unordered pair, which lemma_unordered_den ties to plan_unordered
pub open spec fn unordered(k: CheckedLists, x: (int, int), y: (int, int)) -> bool {
    x != y && !before(k, x, y) && !before(k, y, x)
}

/// All an event can touch, at any memory: loads, tables and stores.
// verus-lint: allow(no-new-open-spec): the union of loads, tables and stores, unfolded at each use
pub open spec fn touched(m: Mem, args: Args, e: AtomicEvent) -> ISet<Addr> {
    event_tables(m, args, e).union(views_footprint(m, args, e.reads)).union(
        views_write_bytes(m, args, e.writes),
    )
}

/// A list that grows keeps the bytes it covers.
pub proof fn lemma_in_run_mono(args: Args, f: FrameData, s: Seq<usize>, t: Seq<usize>, x: Addr)
    requires
        in_run(args, f, s, x),
        forall|k: int| #[trigger] has(s, k) ==> has(t, k),
    ensures
        in_run(args, f, t, x),
{
    reveal(in_run);
    reveal(run_listed);
    let b = choose|b: int|
        0 <= b < f.buffers@.len() && #[trigger] run_listed(f, s, b) && buffer_bytes(
            args,
            f.den(),
            BufferId(b as nat),
        ).contains(x);
    assert forall|k: int|
        f.buffers@[b].first <= k < f.buffers@[b].first + f.buffers@[b].count implies has(
        t,
        #[trigger] tile_no(f, b, k),
    ) by {
        assert(has(s, tile_no(f, b, k)));
    }
    assert(run_listed(f, t, b));
}

/// What an event touches is in its own list, reads (and tables) or writes, at a memory where that
/// is settled (`settled`).
proof fn lemma_touched_run(m: Mem, args: Args, f: FrameData, a: Access, e: EventData, x: Addr)
    requires
        ready(args, f),
        event_fits(f, e),
        event_listed(f, a, e),
        settled(m, args, e.den()),
        touched(m, args, e.den()).contains(x),
    ensures
        in_run(args, f, a.reads@, x) || in_run(args, f, a.writes@, x),
{
    if event_tables(m, args, e.den()).contains(x) {
        lemma_tables_run(m, args, f, (a.reads@, a.writes@), e, x);
    } else if views_footprint(m, args, e.den().reads).contains(x) {
        lemma_reads_run(m, args, f, (a.reads@, a.writes@), e, x);
    } else {
        lemma_writes_run(m, args, f, (a.reads@, a.writes@), e, x);
    }
}

/// The same in the unit's list.
proof fn lemma_touched_unit(
    m: Mem,
    args: Args,
    f: FrameData,
    a: Access,
    w: Access,
    e: EventData,
    x: Addr,
)
    requires
        ready(args, f),
        event_fits(f, e),
        event_listed(f, a, e),
        within_list(a, w),
        settled(m, args, e.den()),
    ensures
        touched(m, args, e.den()).contains(x) ==> in_run(args, f, w.reads@, x) || in_run(
            args,
            f,
            w.writes@,
            x,
        ),
        views_write_bytes(m, args, e.den().writes).contains(x) ==> in_run(args, f, w.writes@, x),
{
    reveal(within_list);
    if touched(m, args, e.den()).contains(x) {
        lemma_touched_run(m, args, f, a, e, x);
        if in_run(args, f, a.reads@, x) {
            lemma_in_run_mono(args, f, a.reads@, w.reads@, x);
        } else {
            lemma_in_run_mono(args, f, a.writes@, w.writes@, x);
        }
    }
    if views_write_bytes(m, args, e.den().writes).contains(x) {
        lemma_writes_run(m, args, f, (a.reads@, a.writes@), e, x);
        lemma_in_run_mono(args, f, a.writes@, w.writes@, x);
    }
}

/// Unit `u`'s lists, from `lists_ok`.
pub proof fn lemma_unit_lists(k: CheckedLists, x: (int, int))
    requires
        lists_ok(k),
        is_event(k, x),
    ensures
        event_fits(k.p.frame, event_of(k, x)),
        event_listed(k.p.frame, (k.ev)(x.0)[x.1], event_of(k, x)),
        within_list((k.ev)(x.0)[x.1], k.un[x.0]),
        within_list((k.ev)(x.0)[x.1], (k.ev)(x.0)[x.1]),
{
    reveal(lists_ok);
    reveal(unit_lists_ok);
    reveal(within_list);
    assert(unit_lists_ok(k.p, k.cs, (k.ev)(x.0), k.un[x.0], x.0));
}

/// `clash` does not depend on the order of the two.
proof fn lemma_clash_sym(a: Seq<Access>, x: int, y: int)
    requires
        forall|t: int| !#[trigger] clash(a, x, y, t),
    ensures
        forall|t: int| !#[trigger] clash(a, y, x, t),
{
    assert forall|t: int| !#[trigger] clash(a, y, x, t) by {
        assert(!clash(a, x, y, t));
    }
}

/// Unordered events of one unit do not clash in its events' lists; of two units, not in the units'
/// lists.
pub proof fn lemma_unordered_no_clash(k: CheckedLists, x: (int, int), y: (int, int))
    requires
        lists_ok(k),
        lists_pass(k),
        is_event(k, x) && is_event(k, y),
        unordered(k, x, y),
    ensures
        x.0 == y.0 ==> forall|t: int| !#[trigger] clash((k.ev)(x.0), x.1, y.1, t),
        x.0 != y.0 ==> forall|t: int| !#[trigger] clash(k.un, x.0, y.0, t),
{
    reveal(lists_pass);
    reveal(events_ordered);
    reveal(clashes_ordered);
    reveal(unit_ok);
    if x.0 == y.0 {
        assert(events_ordered(unit_contract(k.p, k.cs, x.0).events@, (k.ev)(x.0)));
        if x.1 < y.1 {
            assert forall|t: int| !#[trigger] clash((k.ev)(x.0), x.1, y.1, t) by {}
        } else {
            assert forall|t: int| !#[trigger] clash((k.ev)(x.0), y.1, x.1, t) by {}
            lemma_clash_sym((k.ev)(x.0), y.1, x.1);
        }
    } else if x.0 < y.0 {
        assert(unit_ok(k.p.units@, k.un, y.0));
        assert forall|t: int| !#[trigger] clash(k.un, x.0, y.0, t) by {}
    } else {
        assert(unit_ok(k.p.units@, k.un, x.0));
        assert forall|t: int| !#[trigger] clash(k.un, y.0, x.0, t) by {}
        lemma_clash_sym(k.un, y.0, x.0);
    }
}

/// The list that orders a pair: the unit's events' lists for one unit, the units' lists for two.
// verus-lint: allow(no-new-open-spec): picks the list family a pair is checked in, unfolded with the pair lemmas
pub open spec fn pair_lists(k: CheckedLists, x: (int, int), y: (int, int)) -> (
    Seq<Access>,
    int,
    int,
) {
    if x.0 == y.0 {
        ((k.ev)(x.0), x.1, y.1)
    } else {
        (k.un, x.0, y.0)
    }
}

/// **On the plan data, unordered events do not interfere.** Two different events, neither before
/// the other: what one stores at `m1` is disjoint from all the other touches at `m2` (loads,
/// tables, stores), where each one's places are settled at its memory (`settled`).
pub proof fn lemma_unordered_events(
    a: PlanAt,
    k: CheckedLists,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        at_ok(a, k),
        lists_ok(k),
        lists_pass(k),
        is_event(k, x) && is_event(k, y),
        unordered(k, x, y),
        settled(m1, a.args, event_of(k, x).den()),
        settled(m2, a.args, event_of(k, y).den()),
    ensures
        views_write_bytes(m1, a.args, event_of(k, x).den().writes).disjoint(
            touched(m2, a.args, event_of(k, y).den()),
        ),
{
    reveal(ready);
    reveal(ints_hold);
    reveal(lists_ok);
    reveal(lists_pass);
    reveal(views_write_bytes);
    reveal(within_list);
    let f = k.p.frame;
    lemma_frame_params(a.d, a.q, a.args, f);
    lemma_unordered_no_clash(k, x, y);
    lemma_unit_lists(k, x);
    lemma_unit_lists(k, y);
    let (l, i, i2) = pair_lists(k, x, y);
    lemma_no_clash_bytes(a.d, a.q, a.args, f, l, i, i2);
    let (lx, ly) = if x.0 == y.0 {
        ((k.ev)(x.0)[x.1], (k.ev)(y.0)[y.1])
    } else {
        (k.un[x.0], k.un[y.0])
    };
    assert(l[i] == lx && l[i2] == ly);
    assert(within_list((k.ev)(x.0)[x.1], lx) && within_list((k.ev)(y.0)[y.1], ly));
    assert forall|z: Addr|
        !(#[trigger] views_write_bytes(m1, a.args, event_of(k, x).den().writes).contains(z)
            && touched(m2, a.args, event_of(k, y).den()).contains(z)) by {
        lemma_touched_unit(m1, a.args, f, (k.ev)(x.0)[x.1], lx, event_of(k, x), z);
        lemma_touched_unit(m2, a.args, f, (k.ev)(y.0)[y.1], ly, event_of(k, y), z);
    }
}

/// **On the plan data, an event stores in no table of an unordered event**, whatever memory that
/// event sees. Only the storing event's facts are used (they place its paged cells); a table's
/// bytes depend on no memory.
pub proof fn lemma_unordered_tables(
    a: PlanAt,
    k: CheckedLists,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        at_ok(a, k),
        lists_ok(k),
        lists_pass(k),
        is_event(k, x) && is_event(k, y),
        unordered(k, x, y),
        settled(m1, a.args, event_of(k, x).den()),
    ensures
        views_write_bytes(m1, a.args, event_of(k, x).den().writes).disjoint(
            event_tables(m2, a.args, event_of(k, y).den()),
        ),
{
    reveal(ready);
    reveal(ints_hold);
    reveal(lists_ok);
    reveal(lists_pass);
    reveal(views_write_bytes);
    let f = k.p.frame;
    lemma_frame_params(a.d, a.q, a.args, f);
    lemma_unordered_no_clash(k, x, y);
    lemma_unit_lists(k, x);
    lemma_unit_lists(k, y);
    let (l, i, i2) = pair_lists(k, x, y);
    lemma_no_clash_bytes(a.d, a.q, a.args, f, l, i, i2);
    let (lx, ly) = if x.0 == y.0 {
        ((k.ev)(x.0)[x.1], (k.ev)(y.0)[y.1])
    } else {
        (k.un[x.0], k.un[y.0])
    };
    assert(l[i] == lx && l[i2] == ly);
    reveal(within_list);
    assert forall|z: Addr|
        !(#[trigger] views_write_bytes(m1, a.args, event_of(k, x).den().writes).contains(z)
            && event_tables(m2, a.args, event_of(k, y).den()).contains(z)) by {
        if views_write_bytes(m1, a.args, event_of(k, x).den().writes).contains(z) {
            lemma_writes_run(
                m1,
                a.args,
                f,
                ((k.ev)(x.0)[x.1].reads@, (k.ev)(x.0)[x.1].writes@),
                event_of(k, x),
                z,
            );
            lemma_in_run_mono(a.args, f, (k.ev)(x.0)[x.1].writes@, lx.writes@, z);
            if event_tables(m2, a.args, event_of(k, y).den()).contains(z) {
                lemma_tables_run(
                    m2,
                    a.args,
                    f,
                    ((k.ev)(y.0)[y.1].reads@, (k.ev)(y.0)[y.1].writes@),
                    event_of(k, y),
                    z,
                );
                lemma_in_run_mono(a.args, f, (k.ev)(y.0)[y.1].reads@, ly.reads@, z);
            }
        }
    }
}

} // verus!
