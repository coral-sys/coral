//! **What the core asks of unordered events, from the conflict check**
//! (`execution::plan_verifier::unordered_spare_index_words`, `unordered_writes_disjoint`, conjuncts
//! of `plan_accesses_safe`): plan data that passes `conflict_seal::check_plan_conflicts` for every
//! plan meets both, for the deployment it denotes (`lemma_c2_sound`).
//!
//! The list lemmas speak of the plan data's events and `before`; this file carries them to the
//! deployment's events and `plan_hb` (`hb::lemma_plan_hb_data`: a direct predecessor inside a unit,
//! the closed waits between units). The clause about tables uses only the storing event's integer
//! precondition, the one about data both events'. No agreement of the two memories is needed: a
//! paged access lists its whole pool.
use crate::conflict_lemmas::*;
use crate::conflict_seal::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_analysis::events::*;
use coral_plan_analysis::hb::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::meet::{lemma_apart_pair, lemma_meet_sym, meet_facts};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::meet_tiles::{lemma_accesses_in, lemma_no_shared_tile, ListedEvent};
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use crate::writers_ordered::lemma_writers_ordered;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::buffer_writers_ordered;
use coral_plan_analysis::touch::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::lemma_unmet_events_write_apart;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Plan `q` of `dd`'s deployment passed the conflict check.
// verus-lint: allow(no-new-open-spec): the check's result on one plan, unfolded by its lemmas
pub open spec fn plan_checked(dd: DeploymentData, q: nat) -> bool {
    q < dd.plans@.len() && conflicts_pass(dd.plans@[q as int], dd.contracts@)
}

/// The checked lists of plan `q`, as `conflicts_pass` names them.
pub proof fn lemma_checked(dd: DeploymentData, q: nat) -> (k: CheckedLists)
    requires
        plan_checked(dd, q),
    ensures
        k.p == dd.plans@[q as int] && k.cs == dd.contracts@ && lists_ok(k) && lists_pass(k),
{
    reveal(conflicts_pass);
    choose|k: CheckedLists|
        k.p == dd.plans@[q as int] && k.cs == dd.contracts@ && lists_ok(k) && #[trigger] lists_pass(
            k,
        )
}

/// Event `(u, j)` of plan `q` is an event of the plan data, and the data's event denotes the
/// deployment's.
pub proof fn lemma_event_den(dd: DeploymentData, k: CheckedLists, q: nat, x: (int, int))
    requires
        q < dd.plans@.len(),
        k.p == dd.plans@[q as int] && k.cs == dd.contracts@,
        lists_ok(k),
        plan_event(dd.den(), q, x.0, x.1),
    ensures
        is_event(k, x),
        event_of(k, x).den() == contract_of(dd.den(), q, x.0).events[x.1],
        k.p.units@[x.0].contract.0 < dd.contracts@.len(),
{
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(lists_ok);
    reveal(unit_lists_ok);
    let d = dd.den();
    let p = k.p;
    assert(d.plans[q as int] == p.den());
    assert(d.plans[q as int].units[x.0] == p.units@[x.0].den());
    assert(unit_lists_ok(k.p, k.cs, (k.ev)(x.0), k.un[x.0], x.0));
    let c = p.units@[x.0].contract.0;
    assert(c < k.cs.len());
    assert(contract_of(d, q, x.0) == k.cs[c as int].den());
}

/// The data's `before` between two events of plan `q` that meet is the deployment's `plan_hb`.
pub proof fn lemma_data_order_is_plan_order(
    dd: DeploymentData,
    k: CheckedLists,
    q: nat,
    x: (int, int),
    y: (int, int),
)
    requires
        q < dd.plans@.len(),
        k.p == dd.plans@[q as int] && k.cs == dd.contracts@,
        lists_ok(k),
        plan_event(dd.den(), q, x.0, x.1),
        plan_event(dd.den(), q, y.0, y.1),
    ensures
        plan_hb(dd.den(), q, x.0, x.1, y.0, y.1) == (before(k, x, y) && events_meet(
            dd.den().plans[q as int].frame,
            contract_of(dd.den(), q, x.0).events[x.1],
            contract_of(dd.den(), q, y.0).events[y.1],
        )),
{
    reveal(lists_ok);
    reveal(contract_lists_predecessor);
    reveal(lists_predecessor);
    lemma_event_den(dd, k, q, x);
    lemma_event_den(dd, k, q, y);
    lemma_plan_hb_data(dd, q as int, x.0, x.1, y.0, y.1);
    let ps = dd.contracts@[dd.plans@[q as int].units@[y.0].contract.0 as int].events@[y.1].preds@;
    if contract_lists_predecessor(ps, x.1) {
        let i = choose|i: int| 0 <= i < ps.len() && ps[i] as int == x.1;
        assert(ps[i] == x.1 as nat);
    }
    if x.0 == y.0 && lists_predecessor(
        unit_contract(k.p, k.cs, y.0).events@,
        x.1 as nat,
        y.1 as nat,
    ) {
        let i = choose|i: int| 0 <= i < ps.len() && #[trigger] ps[i] == x.1 as nat;
        assert(contract_lists_predecessor(ps, x.1));
    }
}

/// Two unordered events of a checked plan that meet, the first's places settled at `m1`: what it
/// stores misses the second's tables at any `m2`, and all the second touches where its own places
/// are settled.
proof fn lemma_unordered_den(
    a: PlanAt,
    dd: DeploymentData,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        a.d == dd.den(),
        plan_checked(dd, a.q),
        args_ok(a.d, a.q, a.args),
        plan_unordered(a.d, a.q, x.0, x.1, y.0, y.1),
        events_meet(
            a.d.plans[a.q as int].frame,
            contract_of(a.d, a.q, x.0).events[x.1],
            contract_of(a.d, a.q, y.0).events[y.1],
        ),
        settled(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1]),
    ensures
        views_write_bytes(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1].writes).disjoint(
            event_tables(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]),
        ),
        settled(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]) ==> views_write_bytes(
            m1,
            a.args,
            contract_of(a.d, a.q, x.0).events[x.1].writes,
        ).disjoint(touched(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1])),
{
    reveal(plan_unordered);
    reveal(PlanData::den);
    let k = lemma_checked(dd, a.q);
    lemma_event_den(dd, k, a.q, x);
    lemma_event_den(dd, k, a.q, y);
    lemma_data_order_is_plan_order(dd, k, a.q, x, y);
    lemma_data_order_is_plan_order(dd, k, a.q, y, x);
    lemma_meet_sym(
        a.d.plans[a.q as int].frame,
        contract_of(a.d, a.q, x.0).events[x.1],
        contract_of(a.d, a.q, y.0).events[y.1],
    );
    assert(unordered(k, x, y));
    assert(a.d.plans[a.q as int] == k.p.den());
    assert(at_ok(a, k));
    lemma_unordered_tables(a, k, x, y, m1, m2);
    if settled(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]) {
        lemma_unordered_events(a, k, x, y, m1, m2);
    }
}

/// Two events of a checked plan of which the first stores into no tile that the second accesses:
/// what the first stores where its places are settled misses the second's tables, and all that the
/// second touches where its own are, whatever the plan's order says of the two
/// (`lemma_no_shared_tile`).
proof fn lemma_no_tile_den(
    a: PlanAt,
    dd: DeploymentData,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        a.d == dd.den(),
        plan_checked(dd, a.q),
        meet_facts(a.d),
        args_ok(a.d, a.q, a.args),
        plan_event(a.d, a.q, x.0, x.1) && plan_event(a.d, a.q, y.0, y.1),
        !stores_where_read(
            a.d.plans[a.q as int].frame,
            contract_of(a.d, a.q, x.0).events[x.1],
            contract_of(a.d, a.q, y.0).events[y.1],
        ),
        settled(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1]),
    ensures
        views_write_bytes(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1].writes).disjoint(
            event_tables(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]),
        ),
        settled(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]) ==> views_write_bytes(
            m1,
            a.args,
            contract_of(a.d, a.q, x.0).events[x.1].writes,
        ).disjoint(touched(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1])),
{
    let k = lemma_checked(dd, a.q);
    lemma_event_den(dd, k, a.q, x);
    lemma_event_den(dd, k, a.q, y);
    lemma_unit_lists(k, x);
    lemma_unit_lists(k, y);
    let f = k.p.frame;
    assert(a.d.plans[a.q as int].frame == f.den()) by {
        reveal(PlanData::den);
        assert(a.d.plans[a.q as int] == k.p.den());
    }
    let (e, e2) = (event_of(k, x), event_of(k, y));
    let (l, l2) = ((k.ev)(x.0)[x.1], (k.ev)(y.0)[y.1]);
    assert(event_on_devices(f.den(), e.den()) && event_on_devices(f.den(), e2.den())) by {
        let qi = a.q as int;
        assert(event_on_devices(a.d.plans[qi].frame, contract_of(a.d, qi as nat, x.0).events[x.1]));
        assert(event_on_devices(a.d.plans[qi].frame, contract_of(a.d, qi as nat, y.0).events[y.1]));
    }
    lemma_accesses_in(f.den(), e.den());
    lemma_accesses_in(f.den(), e2.den());
    let s = ListedEvent { e, l: (l.reads@, l.writes@) };
    let s2 = ListedEvent { e: e2, l: (l2.reads@, l2.writes@) };
    let w = views_write_bytes(m1, a.args, e.den().writes);
    assert forall|z: Addr| #[trigger] w.contains(z) implies !event_tables(
        m2,
        a.args,
        e2.den(),
    ).contains(z) && (settled(m2, a.args, e2.den()) ==> !touched(m2, a.args, e2.den()).contains(
        z,
    )) by {
        lemma_no_shared_tile((a.d, a.q, a.args, f), s, s2, (m1, m2), z);
    }
}

/// Two events of a checked plan that it does not order, on one card: the same. Where a tile is
/// common they meet, so the conflict check compared their lists.
proof fn lemma_one_card_den(
    a: PlanAt,
    dd: DeploymentData,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        a.d == dd.den(),
        plan_checked(dd, a.q),
        meet_facts(a.d),
        args_ok(a.d, a.q, a.args),
        plan_unordered(a.d, a.q, x.0, x.1, y.0, y.1),
        share_card(contract_of(a.d, a.q, x.0).events[x.1], contract_of(a.d, a.q, y.0).events[y.1]),
        settled(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1]),
    ensures
        views_write_bytes(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1].writes).disjoint(
            event_tables(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]),
        ),
        settled(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]) ==> views_write_bytes(
            m1,
            a.args,
            contract_of(a.d, a.q, x.0).events[x.1].writes,
        ).disjoint(touched(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1])),
{
    if stores_where_read(
        a.d.plans[a.q as int].frame,
        contract_of(a.d, a.q, x.0).events[x.1],
        contract_of(a.d, a.q, y.0).events[y.1],
    ) {
        reveal(events_meet);
        lemma_unordered_den(a, dd, x, y, m1, m2);
    } else {
        reveal(plan_unordered);
        lemma_no_tile_den(a, dd, x, y, m1, m2);
    }
}

/// Disjoint from a set, disjoint from each part of it.
proof fn lemma_disjoint_part(a: ISet<Addr>, b: ISet<Addr>, c: ISet<Addr>)
    requires
        a.disjoint(c),
        b.subset_of(c),
    ensures
        a.disjoint(b),
{
    assert forall|z: Addr| !(a.contains(z) && b.contains(z)) by {
        if b.contains(z) {
            assert(c.contains(z));
        }
    }
}

/// **Unordered events of a checked plan spare each other's tables**
/// (`execution::plan_verifier::spares_index_words_of`).
proof fn lemma_c2a_checked(
    a: PlanAt,
    dd: DeploymentData,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        a.d == dd.den(),
        plan_checked(dd, a.q),
        meet_facts(a.d),
        args_ok(a.d, a.q, a.args),
        plan_unordered(a.d, a.q, x.0, x.1, y.0, y.1),
        settled(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1]),
    ensures
        spares_index_words_of(a.d, a.q, a.args, x.0, x.1, y.0, y.1, m1, m2),
{
    let w = views_write_bytes(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1].writes);
    let e = contract_of(a.d, a.q, y.0).events[y.1];
    if !share_card(contract_of(a.d, a.q, x.0).events[x.1], e) {
        // A pair that shares no card, in one unit or between two: no byte one writes is one the
        // other names (the core's byte lemma).
        reveal(plan_unordered);
        reveal(args_ok);
        lemma_apart_pair(a.d, a.q, x, y);
        lemma_unmet_events_write_apart(a.d, a.q, x, y, a.args, (m1, m2));
    } else {
        lemma_one_card_den(a, dd, x, y, m1, m2);
        assert(pre_tables(m2, a.args, e).subset_of(event_tables(m2, a.args, e)));
        assert(asserts_footprint(m2, a.args, e.int_post).subset_of(event_tables(m2, a.args, e)));
        lemma_disjoint_part(w, pre_tables(m2, a.args, e), event_tables(m2, a.args, e));
        lemma_disjoint_part(
            w,
            asserts_footprint(m2, a.args, e.int_post),
            event_tables(m2, a.args, e),
        );
    }
}

/// **The writes of unordered events of a checked plan are apart**
/// (`execution::plan_verifier::writes_disjoint_from`). The two memories need not agree: the check
/// lists every tile a view may reach, whatever its index words hold.
proof fn lemma_c2b_checked(
    a: PlanAt,
    dd: DeploymentData,
    x: (int, int),
    y: (int, int),
    m1: Mem,
    m2: Mem,
)
    requires
        a.d == dd.den(),
        plan_checked(dd, a.q),
        meet_facts(a.d),
        args_ok(a.d, a.q, a.args),
        plan_unordered(a.d, a.q, x.0, x.1, y.0, y.1),
        settled(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1]),
        settled(m2, a.args, contract_of(a.d, a.q, y.0).events[y.1]),
    ensures
        writes_disjoint_from(a.d, a.q, a.args, x.0, x.1, y.0, y.1, m1, m2),
{
    let w = views_write_bytes(m1, a.args, contract_of(a.d, a.q, x.0).events[x.1].writes);
    let e = contract_of(a.d, a.q, y.0).events[y.1];
    if !share_card(contract_of(a.d, a.q, x.0).events[x.1], e) {
        // A pair that shares no card, in one unit or between two: no byte one writes is one the
        // other names (the core's byte lemma).
        reveal(plan_unordered);
        reveal(args_ok);
        lemma_apart_pair(a.d, a.q, x, y);
        lemma_unmet_events_write_apart(a.d, a.q, x, y, a.args, (m1, m2));
    } else {
        lemma_one_card_den(a, dd, x, y, m1, m2);
        assert(views_footprint(m2, a.args, e.reads).subset_of(touched(m2, a.args, e)));
        assert(views_write_bytes(m2, a.args, e.writes).subset_of(touched(m2, a.args, e)));
        lemma_disjoint_part(w, views_footprint(m2, a.args, e.reads), touched(m2, a.args, e));
        lemma_disjoint_part(w, views_write_bytes(m2, a.args, e.writes), touched(m2, a.args, e));
    }
}

/// Every plan of the data passed the conflict check.
#[verifier::opaque]
pub open spec fn plans_checked(dd: DeploymentData) -> bool {
    forall|q: nat| q < dd.plans@.len() ==> #[trigger] plan_checked(dd, q)
}

/// No byte is of an index word of a collective's views. The cases give the solver both halves of
/// what `joint_plain` says of a byte.
proof fn lemma_joint_reads_no_word(d: Deployment, q: nat, e: AtomicEvent, args: Args, y: Addr)
    requires
        joint_plain(d, q, e),
    ensures
        !views_index_words(args, e.reads).contains(y) && !views_index_words(
            args,
            e.writes,
        ).contains(y),
{
    reveal(joint_plain);
    if views_index_words(args, e.reads).contains(y) {
        if views_index_words(args, e.writes).contains(y) {
            assert(false);
        } else {
            assert(false);
        }
    }
    if views_index_words(args, e.writes).contains(y) {
        assert(!views_index_words(args, e.reads).contains(y));
        assert(false);
    }
}

/// What the core asks to be known of an event places it: its facts hold, or it is a collective,
/// whose views read no index word (`joint_plain`).
proof fn lemma_placed_settled(d: Deployment, q: nat, x: (int, int), m: Mem, args: Args)
    requires
        joints_plain(d),
        q < d.plans.len() && plan_event(d, q, x.0, x.1),
        facts_place(contract_of(d, q, x.0).events[x.1], m, args),
    ensures
        settled(m, args, contract_of(d, q, x.0).events[x.1]),
{
    let e = contract_of(d, q, x.0).events[x.1];
    if e.launches.len() > 1 {
        assert(joint_plain(d, q, e)) by {
            reveal(joints_plain);
        }
        assert(no_index_words(args, e.reads)) by {
            reveal(no_index_words);
            assert forall|y: Addr| !#[trigger] views_index_words(args, e.reads).contains(y) by {
                lemma_joint_reads_no_word(d, q, e, args, y);
            }
        }
        assert(no_index_words(args, e.writes)) by {
            reveal(no_index_words);
            assert forall|y: Addr| !#[trigger] views_index_words(args, e.writes).contains(y) by {
                lemma_joint_reads_no_word(d, q, e, args, y);
            }
        }
    }
}

/// **The conflict check gives `unordered_spare_index_words` and `unordered_writes_disjoint`** for
/// the deployment the data denotes, whose collectives are plain.
pub proof fn lemma_c2_sound(dd: DeploymentData)
    requires
        joints_plain(dd.den()),
        plans_checked(dd),
        meet_facts(dd.den()),
    ensures
        unordered_spare_index_words(dd.den()),
        unordered_writes_disjoint(dd.den()),
{
    reveal(plans_checked);
    reveal(args_ok);
    reveal(ints_hold);
    reveal(unordered_spare_index_words);
    reveal(unordered_writes_disjoint);
    reveal(plan_unordered);
    reveal(args_ok);
    let d = dd.den();
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) implies spares_index_words_of(d, q, args, u, j, u2, j2, m1, m2) by {
        assert(q < d.plans.len());
        assert(plan_checked(dd, q));
        lemma_placed_settled(d, q, (u, j), m1, args);
        lemma_c2a_checked(PlanAt { d, q, args }, dd, (u, j), (u2, j2), m1, m2);
    }
    assert forall|q: nat, args: Args, u: int, j: int, u2: int, j2: int, m1: Mem, m2: Mem|
        #![trigger writes_disjoint_from(d, q, args, u, j, u2, j2, m1, m2)]
        args_ok(d, q, args) && plan_unordered(d, q, u, j, u2, j2) && facts_place(
            contract_of(d, q, u).events[j],
            m1,
            args,
        ) && facts_place(contract_of(d, q, u2).events[j2], m2, args) implies writes_disjoint_from(
        d,
        q,
        args,
        u,
        j,
        u2,
        j2,
        m1,
        m2,
    ) by {
        assert(q < d.plans.len());
        assert(plan_checked(dd, q));
        lemma_placed_settled(d, q, (u, j), m1, args);
        lemma_placed_settled(d, q, (u2, j2), m2, args);
        lemma_c2b_checked(PlanAt { d, q, args }, dd, (u, j), (u2, j2), m1, m2);
    }
}

/// `conflicts_pass`, asked of each plan.
struct PlanConflicts<'a> {
    dd: &'a DeploymentData,
    /// What each event touches.
    lists: Arc<Vec<EventTiles>>,
}

/// The conflict check of plan `q`, or its refusal with the plan and the unit.
fn check_conflicts_of(dd: &DeploymentData, lists: &EventTiles, q: usize, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        q < dd.plans@.len(),
        lists.are_of(dd.plans@[q as int], dd.contracts@),
    ensures
        r is Ok ==> plan_checked(*dd, q as nat),
{
    match check_plan_conflicts(&dd.plans[q], &dd.contracts, lists, steps) {
        Ok(()) => Ok(()),
        Err(e) => {
            #[allow(clippy::manual_map, reason = "Verus reads the explicit match")]
            let unit = match e.unit {
                Some(u) => Some(coral_plan_ir::ids::UnitIx(u)),
                None => None,
            };
            let site = Site {
                plan: Some(q as u64),
                unit,
                contract: None,
                buffer: None,
                port: None,
                node: None,
            };
            // For two unordered units: the plan, the earlier unit, the later unit and their shared
            // tile.
            let values = match e.clash {
                Some(k) => vec![q as i64, k.earlier as i64, k.later as i64, k.tile as i64],
                None => vec![q as i64],
            };
            Err(Refusal::Failed { rule: Rule::Conflicts, cause: e.cause, site, values })
        },
    }
}

impl PerPartCheck for PlanConflicts<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        plans_listed(*self.dd, self.lists@)
    }

    closed spec fn parts(&self) -> int {
        self.dd.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_checked(*self.dd, p as nat)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(plans_listed);
        }
        check_conflicts_of(self.dd, &self.lists[p], p, steps)
    }
}

/// **Rule `Conflicts`, the half about unordered events**: two events a plan leaves unordered never
/// touch one byte where one of them writes (`unordered_spare_index_words`,
/// `unordered_writes_disjoint`), and the plan orders every two events that share a buffer one of
/// them stores into (`buffer_writers_ordered`); or the refusal naming the plan, the unit and the
/// cause. That each access is inside its buffer is checked separately. `hands` ask the plans.
pub fn check_conflicts<'a, H: CheckExecutor<'a>>(
    dd: &'a DeploymentData,
    lists: &Arc<Vec<EventTiles>>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        meet_facts(dd.den()) && joints_plain(dd.den()) && plans_listed(*dd, lists@),
    ensures
        r is Ok ==> unordered_spare_index_words(dd.den()) && unordered_writes_disjoint(dd.den())
            && buffer_writers_ordered(dd.den()),
{
    let question = PlanConflicts { dd, lists: Arc::clone(lists) };
    let ghost asked = question;
    let _yeses = hands.every(question, dd.plans.len(), steps)?;
    proof {
        assert forall|q: nat| q < dd.plans@.len() implies #[trigger] plan_checked(*dd, q) by {
            reveal(all_answered);
            assert(asked.answered(q as int, _yeses@[q as int]));
        }
        reveal(unordered_spare_index_words);
        reveal(unordered_writes_disjoint);
        reveal(plans_checked);
        lemma_c2_sound(*dd);
        lemma_writers_ordered(*dd);
    }
    Ok(())
}

} // verus!
