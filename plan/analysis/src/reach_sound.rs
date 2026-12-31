//! **The integer forward pass is sound**: its data result (`int_pass::fact_src_data`, one per
//! int_pre fact) gives core's `int_fact_sourced` for that fact at every argument the frame admits,
//! the `int_facts_sourced` conjunct of `reaching_defs_ok`. Bytes come from the `touch` lemmas: a
//! fact's footprint lies in its listed tiles' buffers, an event's write bytes lie in its unit's
//! write tiles' buffers, and tile lists with no common tile name disjoint bytes.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::meet_proof::{lemma_apart_writes_miss, lemma_fact_meets};
#[cfg(verus_keep_ghost)]
use crate::meet::{lemma_apart_pair, meet_facts};
#[cfg(verus_keep_ghost)]
use crate::meet_tiles::{
    lemma_accesses_in, lemma_no_store_met, lemma_own_apart, lemma_own_fact, lemma_own_written,
    loaded, tiles_in, written,
};
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use crate::tiles::*;
use crate::inside::*;
use crate::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use crate::event_tiles::plans_listed;
use crate::int_pass::*;
use crate::lists::*;
use crate::order::*;
use coral_plan_ir::place::*;
use coral_plan_ir::bounds::*;
use crate::hb::*;
#[cfg(verus_keep_ghost)]
use crate::write_spares::{event_spares_always, lemma_event_spares_always};
use crate::int_lists::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_plan_ir::refusal::*;
use crate::touch::*;
use coral_plan_ir::data::*;
use crate::int_args::*;
use coral_plan_ir::ids::*;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What the assembly gives
/// Of every event of every unit, the int_pre facts and the write views fit the frame, and the
/// unit's list has every tile that the event writes (a unit's list joins those of its events,
/// `event_lists`).
spec fn units_listed(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>) -> bool {
    forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j < ks[p.units@[u].contract.0 as int].events@.len()
            ==> #[trigger] unit_event_listed(p, ks, a, u, j)
}

spec fn unit_event_listed(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    u: int,
    j: int,
) -> bool {
    let e = ks[p.units@[u].contract.0 as int].events@[j];
    &&& pres_fit(p.frame, e)
    &&& event_writes_ok(p.frame, e, a[u].writes@)
}

/// The event's int_pre facts fit the frame.
// verus-lint: allow(no-new-open-spec): a conclusion of lemma_listed_writes_ok, which only_upload calls too
pub(crate) open spec fn pres_fit(f: FrameData, e: EventData) -> bool {
    forall|k: int| 0 <= k < e.int_pre@.len() ==> assert_fits(f, #[trigger] e.int_pre@[k])
}

/// A write view's bytes lie in the buffers of `wl`'s tiles: a plain view that fits, or one that
/// fits by the event's int_pre facts (`view_fits_pre`), as a view does whose offsets load a word.
// verus-lint: allow(no-new-open-spec): the two arms of a listed write view, read by the listing and the byte lemmas
pub open spec fn write_view_ok(
    f: FrameData,
    pre: Seq<AssertData>,
    wl: Seq<usize>,
    v: ViewData,
) -> bool {
    ||| view_fits(f, v) && cells_listed(f, wl, v.write_units@)
    ||| view_fits_pre(f, v, pre) && cells_listed(f, wl, v.write_units@)
}

/// Every write view of the event is listed in `wl`.
#[verifier::opaque]
pub open spec fn event_writes_ok(f: FrameData, e: EventData, wl: Seq<usize>) -> bool {
    forall|k: int|
        0 <= k < e.writes@.len() ==> #[trigger] write_view_ok(f, e.int_pre@, wl, e.writes@[k])
}

/// The tile list of a fitting event lists its writes.
pub(crate) proof fn lemma_listed_writes_ok(f: FrameData, acc: Access, e: EventData)
    requires
        event_fits(f, e),
        event_listed(f, acc, e),
    ensures
        event_writes_ok(f, e, acc.writes@),
        pres_fit(f, e),
{  /* reveals */
    reveal(event_fits);
    reveal(names_all);  /* reveals */
    reveal(event_writes_ok);
    assert forall|k: int| 0 <= k < e.writes@.len() implies #[trigger] write_view_ok(
        f,
        e.int_pre@,
        acc.writes@,
        e.writes@[k],
    ) by {
        assert(view_fits_pre(f, e.writes@[k], e.int_pre@));
        assert(write_listed(f, acc.reads@, acc.writes@, e.writes@[k]));
    }
}

proof fn lemma_run_listed_in_longer_list(f: FrameData, s: Seq<usize>, t: Seq<usize>, b: int)
    requires
        grows(s, t),
        run_listed(f, s, b),
    ensures
        run_listed(f, t, b),
{  /* reveals */
    reveal(grows);
    reveal(has);
    reveal(run_listed);
    assert forall|k: int|
        f.buffers@[b].first <= k < f.buffers@[b].first + f.buffers@[b].count implies has(
        t,
        #[trigger] tile_no(f, b, k),
    ) by {
        assert(has(s, tile_no(f, b, k)));
    }
}

/// A byte in a listed run stays in a list that grows.
proof fn lemma_in_run_grows(args: Args, f: FrameData, s: Seq<usize>, t: Seq<usize>, x: Addr)
    requires
        grows(s, t),
        in_run(args, f, s, x),
    ensures
        in_run(args, f, t, x),
{  /* reveals */
    reveal(grows);
    reveal(in_run);
    reveal(run_listed);
    let b = choose|b: int|
        0 <= b < f.buffers@.len() && #[trigger] run_listed(f, s, b) && buffer_bytes(
            args,
            f.den(),
            BufferId(b as nat),
        ).contains(x);
    lemma_run_listed_in_longer_list(f, s, t, b);
}

/// **Tile lists with no common tile name disjoint bytes** (`lemma_no_clash_bytes`, for two plain
/// lists).
pub(crate) proof fn lemma_lists_apart(
    d: Deployment,
    q: nat,
    args: Args,
    f: FrameData,
    l1: Seq<usize>,
    l2: Seq<usize>,
    x: Addr,
)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        apart(l1, l2),
    ensures
        !(in_run(args, f, l1, x) && in_run(args, f, l2, x)),
{  /* reveals */
    reveal(has);
    reveal(in_run);
    reveal(run_listed);  /* reveals */
    reveal(apart);
    reveal(args_ok);
    reveal(FrameData::den);
    if in_run(args, f, l1, x) && in_run(args, f, l2, x) {
        let g = f.den();
        let b1 = choose|b: int|
            0 <= b < f.buffers@.len() && #[trigger] run_listed(f, l1, b) && buffer_bytes(
                args,
                g,
                BufferId(b as nat),
            ).contains(x);
        let b2 = choose|b: int|
            0 <= b < f.buffers@.len() && #[trigger] run_listed(f, l2, b) && buffer_bytes(
                args,
                g,
                BufferId(b as nat),
            ).contains(x);
        let (bx, by) = (f.buffers@[b1], f.buffers@[b2]);
        let (i1, i2) = (BufferId(b1 as nat), BufferId(b2 as nat));
        assert(g.buffers.contains_key(i1) && g.buffers.contains_key(i2));
        assert(g.buffers[i1] == bx.den() && g.buffers[i2] == by.den());
        if bx.alloc == by.alloc && bx.count > 0 && by.count > 0 && bx.first < by.first + by.count
            && by.first < bx.first + bx.count {
            let k = if bx.first < by.first {
                by.first as int
            } else {
                bx.first as int
            };
            assert(tile_no(f, b1, k) == tile_no(f, b2, k));
            assert(has(l1, tile_no(f, b1, k)));
            assert(has(l2, tile_no(f, b2, k)));
            let i = choose|i: int| 0 <= i < l1.len() && #[trigger] l1[i] == tile_no(f, b1, k);
            let i2x = choose|i: int| 0 <= i < l2.len() && #[trigger] l2[i] == tile_no(f, b2, k);
            assert(l1[i] == l2[i2x]);
        } else if g.buffers[i1].count == 0 {
            lemma_empty_run(args, g, i1);
        } else if g.buffers[i2].count == 0 {
            lemma_empty_run(args, g, i2);
        } else {
            assert(tiles_apart(g, i1, i2));
            lemma_tiles_disjoint(d, q, args, i1, i2);
        }
    }
}

/// **An event whose write tiles share none with a fact's listed tiles writes nothing the fact
/// reads**, at any memory where the event's int_pre holds.
proof fn lemma_event_misses(w: FactAt, e: EventData, wl: Seq<usize>)
    requires
        frame_den_ok(w),
        args_ok(w.dx.den(), w.q as nat, w.args),
        event_writes_ok(w.dx.plans@[w.q].frame, e, wl),
        assert_fits(w.dx.plans@[w.q].frame, w.fact),
        assert_listed(w.dx.plans@[w.q].frame, w.ts, w.fact),
        apart(wl, w.ts),
    ensures
        writes_disjoint_from_fact(e.den(), w.args, w.fact.den()),
{  /* reveals */
    reveal(assert_fits);
    reveal(cells_listed);
    reveal(ready);  /* reveals */
    reveal(apart);
    reveal(event_writes_ok);  /* reveals */
    reveal(args_ok);
    reveal(footprint);
    reveal(ints_hold);
    reveal(view_write_bytes);
    reveal(views_write_bytes);
    reveal(writes_disjoint_from_fact);
    reveal(EventData::den);
    let (d, q, args, f, fact, ts) = (
        w.dx.den(),
        w.q as nat,
        w.args,
        w.dx.plans@[w.q].frame,
        w.fact,
        w.ts,
    );
    lemma_frame_params(d, q, args, f);
    assert(ready(args, f));
    let c = e.den();
    assert forall|m1: Mem, m2: Mem| #[trigger]
        ints_hold(c.int_pre, m1, args) implies views_write_bytes(m1, args, c.writes).disjoint(
        #[trigger] footprint(m2, args, fact.den()),
    ) by {
        assert forall|x: Addr|
            !(views_write_bytes(m1, args, c.writes).contains(x) && footprint(
                m2,
                args,
                fact.den(),
            ).contains(x)) by {
            if views_write_bytes(m1, args, c.writes).contains(x) && footprint(
                m2,
                args,
                fact.den(),
            ).contains(x) {
                let k = choose|k: int|
                    0 <= k < c.writes.len() && #[trigger] view_write_bytes(
                        m1,
                        args,
                        c.writes[k],
                    ).contains(x);
                let v = e.writes@[k];
                assert(c.writes[k] == v.den());
                assert(write_view_ok(f, e.int_pre@, wl, v));
                if view_fits(f, v) && cells_listed(f, wl, v.write_units@) {
                    lemma_write_view(m1, args, f, wl, v, x);
                } else {
                    assert(c.int_pre == asserts_den(e.int_pre@));
                    lemma_write_view_pre(m1, args, f, wl, v, e.int_pre@, x);
                }
                lemma_assert_bytes(m2, args, f, ts, fact, x);
                lemma_lists_apart(d, q, args, f, wl, ts, x);
            }
        }
    }
}

// ---------------------------------------------------------------- Happens-before points forward
/// `(u1, j1)` comes before `(u2, j2)` in submission order.
spec fn lex_lt(u1: int, j1: int, u2: int, j2: int) -> bool {
    u1 < u2 || (u1 == u2 && j1 < j2)
}

/// Happens-before inside a plan points forward in submission order, and so does every declared
/// predecessor, whether or not the two events meet.
spec fn plans_fwd(d: Deployment) -> bool {
    &&& forall|q: nat, u2: int, j2: int, u: int, j: int|
        q < d.plans.len() && plan_event(d, q, u2, j2) && plan_event(d, q, u, j)
            && #[trigger] plan_hb(d, q, u2, j2, u, j) ==> lex_lt(u2, j2, u, j)
    &&& forall|q: nat, u: int, j: int, e: EventId|
        q < d.plans.len() && plan_event(d, q, u, j) && #[trigger] contract_of(
            d,
            q,
            u,
        ).events[j].preds.contains(e) ==> e.0 < j
}

/// Core's `plans_forward` (preds point backward, sync edges point forward) gives `plans_fwd`.
proof fn lemma_plans_fwd(d: Deployment)
    requires
        plans_forward(d),
        plans_have_contracts(d),
    ensures
        plans_fwd(d),
{  /* reveals */
    reveal(plans_forward);
    reveal(plans_have_contracts);
    assert forall|q: nat, u: int, j: int, e: EventId|
        q < d.plans.len() && plan_event(d, q, u, j) && #[trigger] contract_of(
            d,
            q,
            u,
        ).events[j].preds.contains(e) implies e.0 < j by {
        let c = d.plans[q as int].units[u].contract;
        assert(d.contracts.contains_key(c));
        let ps = contract_of(d, q, u).events[j].preds;
        let p = choose|p: int| 0 <= p < ps.len() && ps[p] == e;
        assert(d.contracts[c].events[j].preds[p].0 < j);
    }
    assert forall|q: nat, u2: int, j2: int, u: int, j: int|
        q < d.plans.len() && plan_event(d, q, u2, j2) && plan_event(d, q, u, j)
            && #[trigger] plan_hb(d, q, u2, j2, u, j) implies lex_lt(u2, j2, u, j) by {
        if u2 == u {
            assert(contract_of(d, q, u).events[j].preds.contains(EventId(j2 as nat)));
        } else {
            assert(d.plans[q as int].sync.contains((u2 as nat, u as nat)));
        }
    }
}

// ---------------------------------------------------------------- One int_pre fact
/// One integer fact `fact` read in plan `q` of the deployment data `dx`, with its listed tiles
/// `ts`, the pass's write lists `a` (one per unit) and the plan's arguments `args`: what every
/// no-writer lemma reads.
ghost struct FactAt {
    /// The deployment data.
    pub dx: DeploymentData,
    /// The plan.
    pub q: int,
    /// The pass's write lists, one per unit of plan `q`.
    pub a: Seq<Access>,
    /// The plan's arguments.
    pub args: Args,
    /// The fact.
    pub fact: AssertData,
    /// The fact's listed tiles.
    pub ts: Seq<usize>,
}

/// Plan `q`'s core frame is its data frame's.
spec fn frame_den_ok(w: FactAt) -> bool {
    &&& 0 <= w.q < w.dx.plans@.len()
    &&& w.q < w.dx.den().plans.len()
    &&& w.dx.den().plans[w.q].frame == w.dx.plans@[w.q].frame.den()
}

/// Plan `q` is one of `dx`, and each of its units names a listed contract. Then the core's terms
/// for the plan are those of the data (`lemma_den_terms`).
#[verifier::opaque]
pub open spec fn den_ok(dx: DeploymentData, q: int) -> bool {
    &&& 0 <= q < dx.plans@.len()
    &&& forall|u: int|
        0 <= u < dx.plans@[q].units@.len() ==> (#[trigger] dx.plans@[q].units@[u]).contract.0
            < dx.contracts@.len()
}

pub proof fn lemma_den_terms(dx: DeploymentData, q: int, u: int, j: int)
    requires
        den_ok(dx, q),
        0 <= u < dx.plans@[q].units@.len(),
    ensures
        ({
            let d = dx.den();
            let p = dx.plans@[q];
            let k = dx.contracts@[p.units@[u].contract.0 as int];
            &&& d.plans.len() == dx.plans@.len()
            &&& d.plans[q] == p.den()
            &&& d.plans[q].units.len() == p.units@.len()
            &&& d.plans[q].frame == p.frame.den()
            &&& contract_of(d, q as nat, u) == k.den()
            &&& contract_of(d, q as nat, u).events.len() == k.events@.len()
            &&& (0 <= j < k.events@.len() ==> contract_of(d, q as nat, u).events[j]
                == k.events@[j].den())
        }),
{
    reveal(den_ok);
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    let d = dx.den();
    let p = dx.plans@[q];
    let c = p.units@[u].contract;
    assert(d.plans[q] == p.den());
    assert(d.plans[q].units[u] == p.units@[u].den());
    assert(d.contracts.contains_key(ContractId(c.0 as nat)));
}

/// Two tile lists with no listed tile of `ts` written by unit `w` are apart.
proof fn lemma_unit_apart(a: Seq<Access>, w: int, ts: Seq<usize>)
    requires
        forall|k: int| 0 <= k < ts.len() ==> !#[trigger] writes(a, w, ts[k] as int),
    ensures
        apart(a[w].writes@, ts),
{  /* reveals */
    reveal(has);  /* reveals */
    reveal(apart);
    assert forall|i: int, k: int|
        0 <= i < a[w].writes@.len() && 0 <= k < ts.len() implies #[trigger] a[w].writes@[i]
        != #[trigger] ts[k] by {
        if a[w].writes@[i] == ts[k] {
            assert(has(a[w].writes@, ts[k] as int));
            assert(writes(a, w, ts[k] as int));
        }
    }
}

/// A unit that writes no listed tile of `ts` misses the fact, in every event.
proof fn lemma_unit_misses(w: FactAt, u3: int, j3: int)
    requires
        den_ok(w.dx, w.q),
        w.a.len() == w.dx.plans@[w.q].units@.len(),
        units_listed(w.dx.plans@[w.q], w.dx.contracts@, w.a),
        args_ok(w.dx.den(), w.q as nat, w.args),
        0 <= u3 < w.dx.plans@[w.q].units@.len(),
        0 <= j3 < w.dx.contracts@[w.dx.plans@[w.q].units@[u3].contract.0 as int].events@.len(),
        assert_fits(w.dx.plans@[w.q].frame, w.fact),
        assert_listed(w.dx.plans@[w.q].frame, w.ts, w.fact),
        forall|k: int| 0 <= k < w.ts.len() ==> !#[trigger] writes(w.a, u3, w.ts[k] as int),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{
    reveal(den_ok);
    let (dx, q, a, ts) = (w.dx, w.q, w.a, w.ts);
    let p = dx.plans@[q];
    let ks = dx.contracts@;
    lemma_den_terms(dx, q, u3, j3);
    let k3 = ks[p.units@[u3].contract.0 as int];
    lemma_unit_apart(a, u3, ts);
    assert(unit_event_listed(p, ks, a, u3, j3));
    lemma_event_misses(w, k3.events@[j3], a[u3].writes@);
}

/// An event that writes no listed tile of `ts` (through its own listing) misses the fact.
proof fn lemma_quiet_misses(w: FactAt, u3: int, j3: int)
    requires
        den_ok(w.dx, w.q),
        w.a.len() == w.dx.plans@[w.q].units@.len(),
        units_listed(w.dx.plans@[w.q], w.dx.contracts@, w.a),
        args_ok(w.dx.den(), w.q as nat, w.args),
        0 <= u3 < w.dx.plans@[w.q].units@.len(),
        0 <= j3 < w.dx.contracts@[w.dx.plans@[w.q].units@[u3].contract.0 as int].events@.len(),
        assert_fits(w.dx.plans@[w.q].frame, w.fact),
        assert_listed(w.dx.plans@[w.q].frame, w.ts, w.fact),
        event_quiet(
            w.dx.plans@[w.q].frame,
            w.dx.contracts@[w.dx.plans@[w.q].units@[u3].contract.0 as int],
            j3,
            w.ts,
        ),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{  /* reveals */
    reveal(den_ok);
    reveal(apart);
    reveal(args_ok);
    reveal(event_quiet);
    reveal(writes_disjoint_from_fact);
    let (dx, q, ts) = (w.dx, w.q, w.ts);
    let p = dx.plans@[q];
    let ks = dx.contracts@;
    lemma_den_terms(dx, q, u3, j3);
    let k3 = ks[p.units@[u3].contract.0 as int];
    let acc = choose|acc: Access| #[trigger]
        event_listed(p.frame, acc, k3.events@[j3]) && event_fits(p.frame, k3.events@[j3]) && apart(
            acc.writes@,
            ts,
        );
    lemma_listed_writes_ok(p.frame, acc, k3.events@[j3]);
    lemma_event_misses(w, k3.events@[j3], acc.writes@);
}

/// The pass's data result for an int_pre fact, opened (its tile list and its source's conditions).
proof fn lemma_src_elim(
    p: PlanData,
    ks: Seq<ContractData>,
    a: Seq<Access>,
    c: int,
    j: int,
    i: int,
) -> (ts: Seq<usize>)
    requires
        fact_src_data(p, ks, a, c, j, i),
    ensures
        fact_ok(p.frame, ts, ks[p.units@[c].contract.0 as int].events@[j].int_pre@[i]),
        src_reaches(p, ks, a, c, j, i, ts),
{
    reveal(fact_src_data);
    let f = ks[p.units@[c].contract.0 as int].events@[j].int_pre@[i];
    choose|ts: Seq<usize>| #[trigger] fact_ok(p.frame, ts, f) && src_reaches(p, ks, a, c, j, i, ts)
}

/// A declared predecessor is one in the data and in the core contract alike.
proof fn lemma_pred_den(dx: DeploymentData, q: int, u: int, e: int, j2: int)
    requires
        den_ok(dx, q),
        0 <= u < dx.plans@[q].units@.len(),
        0 <= e < dx.contracts@[dx.plans@[q].units@[u].contract.0 as int].events@.len(),
        0 <= j2,
    ensures
        is_predecessor(dx.contracts@[dx.plans@[q].units@[u].contract.0 as int], e, j2)
            <==> contract_of(dx.den(), q as nat, u).events[e].preds.contains(EventId(j2 as nat)),
{
    reveal(is_predecessor);
    reveal(EventData::den);
    lemma_den_terms(dx, q, u, e);
    let ps = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int].events@[e].preds@;
    let cs = contract_of(dx.den(), q as nat, u).events[e].preds;
    assert(cs.len() == ps.len());
    assert forall|i: int| 0 <= i < ps.len() implies #[trigger] cs[i] == EventId(ps[i] as nat) by {}
    if is_predecessor(dx.contracts@[dx.plans@[q].units@[u].contract.0 as int], e, j2) {
        let i = choose|i: int| 0 <= i < ps.len() && #[trigger] ps[i] == j2;
        assert(cs[i] == EventId(j2 as nat));
    }
    if cs.contains(EventId(j2 as nat)) {
        let i = choose|i: int| 0 <= i < cs.len() && cs[i] == EventId(j2 as nat);
        assert(ps[i] == j2);
    }
}

/// The common premises of the no-writer lemmas.
spec fn nw_premises(w: FactAt) -> bool {
    &&& den_ok(w.dx, w.q)
    &&& w.a.len() == w.dx.plans@[w.q].units@.len()
    &&& units_listed(w.dx.plans@[w.q], w.dx.contracts@, w.a)
    &&& plans_fwd(w.dx.den())
    &&& args_ok(w.dx.den(), w.q as nat, w.args)
    &&& assert_fits(w.dx.plans@[w.q].frame, w.fact)
    &&& assert_listed(w.dx.plans@[w.q].frame, w.ts, w.fact)
    &&& meet_facts(w.dx.den())
}

/// Event `se` of unit `su` states the fact as its int_post fact `g`.
spec fn post_states(w: FactAt, su: int, se: int, g: int) -> bool {
    &&& plan_event(w.dx.den(), w.q as nat, su, se)
    &&& 0 <= g < contract_of(w.dx.den(), w.q as nat, su).events[se].int_post.len()
    &&& contract_of(w.dx.den(), w.q as nat, su).events[se].int_post[g] == w.fact.den()
}

/// A writer that stores into no tile that the source accesses misses the fact: the source states
/// it, so it accesses the words of the fact, and the writer's list and the fact's, each cut to its
/// own buffers, have no common tile.
proof fn lemma_tile_apart_writer(w: FactAt, su: int, se: int, g: int, u3: int, j3: int)
    requires
        nw_premises(w),
        post_states(w, su, se, g),
        plan_event(w.dx.den(), w.q as nat, u3, j3),
        !stores_where_read(
            w.dx.den().plans[w.q].frame,
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            contract_of(w.dx.den(), w.q as nat, su).events[se],
        ),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{
    let (dx, q, a) = (w.dx, w.q, w.a);
    let (d, qn, p) = (dx.den(), q as nat, dx.plans@[q]);
    assert(0 <= q && q == qn as int && u3 < p.units@.len() && su < p.units@.len()) by {
        reveal(den_ok);
        reveal(PlanData::den);
        assert(d.plans[q] == p.den());
    }
    lemma_den_terms(dx, q, u3, j3);
    lemma_den_terms(dx, q, su, se);
    let e = dx.contracts@[p.units@[u3].contract.0 as int].events@[j3];
    let (c, src) = (e.den(), contract_of(d, qn, su).events[se]);
    let (f, of) = (p.frame, loaded(w.fact.den()));
    assert(event_on_devices(f.den(), c) && event_on_devices(f.den(), src)) by {
        assert(event_on_devices(d.plans[q].frame, contract_of(d, qn, u3).events[j3]));
        assert(event_on_devices(d.plans[q].frame, contract_of(d, qn, su).events[se]));
    }
    lemma_accesses_in(f.den(), c);
    lemma_accesses_in(f.den(), src);
    assert forall|b: BufferId| #[trigger] of(b) implies event_accesses(src, b) by {
        reveal(event_accesses);
        assert(fact_loads(src.int_post[g], b));
        assert(event_states(src, b));
    }
    lemma_no_store_met(f.den(), c, src, of);
    let (wl, ts) = (tiles_in(f, written(c), a[u3].writes@), tiles_in(f, of, w.ts));
    lemma_own_apart((d, qn, w.args, f), written(c), of, a[u3].writes@, w.ts);
    lemma_own_fact(f, of, w.ts, w.fact);
    assert(unit_event_listed(p, dx.contracts@, a, u3, j3));
    assert(event_writes_ok(f, e, wl)) by {
        reveal(event_writes_ok);
        assert forall|k: int| 0 <= k < e.writes@.len() implies #[trigger] write_view_ok(
            f,
            e.int_pre@,
            wl,
            e.writes@[k],
        ) by {
            assert(write_view_ok(f, e.int_pre@, a[u3].writes@, e.writes@[k]));
            lemma_own_written(f, e, a[u3].writes@, k);
        }
    }
    lemma_event_misses(FactAt { ts, ..w }, e, wl);
}

/// A writer that does not meet the source misses the fact the source states: on two cards by the
/// core's byte lemma, on one by their tiles.
proof fn lemma_apart_writer(w: FactAt, su: int, se: int, g: int, u3: int, j3: int)
    requires
        nw_premises(w),
        post_states(w, su, se, g),
        plan_event(w.dx.den(), w.q as nat, u3, j3),
        !events_meet(
            w.dx.den().plans[w.q].frame,
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            contract_of(w.dx.den(), w.q as nat, su).events[se],
        ),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{
    if share_card(
        contract_of(w.dx.den(), w.q as nat, u3).events[j3],
        contract_of(w.dx.den(), w.q as nat, su).events[se],
    ) {
        reveal(events_meet);
        lemma_tile_apart_writer(w, su, se, g, u3, j3);
    } else {
        reveal(args_ok);
        lemma_apart_pair(w.dx.den(), w.q as nat, (u3, j3), (su, se));
        lemma_apart_writes_miss(w.dx.den(), w.q as nat, (u3, j3), (su, se), w.args, g);
    }
}

/// One writer that may run between an entry source and its consumer misses the fact.
proof fn lemma_entry_writer(w: FactAt, u: int, j: int, x: nat, u3: int, j3: int)
    requires
        nw_premises(w),
        0 <= u < w.dx.plans@[w.q].units@.len(),
        0 <= j < w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@.len(),
        own_quiet(
            w.dx.plans@[w.q].frame,
            w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int],
            j,
            w.ts,
        ),
        quiet_entry(w.a, u, w.ts),
        plan_event(w.dx.den(), w.q as nat, u3, j3),
        may_run_between(w.dx.den(), w.q as nat, u3, j3, u, j, IntFactSource::Entry(x)),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{  /* reveals */
    reveal(den_ok);
    reveal(event_quiet);
    reveal(own_quiet);
    reveal(quiet_entry);
    reveal(writes_disjoint_from_fact);
    let (dx, q, ts) = (w.dx, w.q, w.ts);
    let d = dx.den();
    let qn = q as nat;
    lemma_den_terms(dx, q, u, j);
    assert(plan_event(d, qn, u, j));
    assert(plan_hb(d, qn, u3, j3, u, j));
    assert(lex_lt(u3, j3, u, j));
    lemma_den_terms(dx, q, u3, j3);
    if u3 < u {
        lemma_unit_misses(w, u3, j3);
    } else {
        assert(event_quiet(
            dx.plans@[q].frame,
            dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
            j3,
            ts,
        ));
        lemma_quiet_misses(w, u, j3);
    }
}

/// No writer between an entry source and its consumer.
proof fn lemma_entry_nwb(w: FactAt, u: int, j: int, x: nat)
    requires
        nw_premises(w),
        0 <= u < w.dx.plans@[w.q].units@.len(),
        0 <= j < w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@.len(),
        own_quiet(
            w.dx.plans@[w.q].frame,
            w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int],
            j,
            w.ts,
        ),
        quiet_entry(w.a, u, w.ts),
    ensures
        no_writer_between(
            w.dx.den(),
            w.q as nat,
            w.args,
            u,
            j,
            w.fact.den(),
            IntFactSource::Entry(x),
        ),
{  /* reveals */
    reveal(den_ok);
    reveal(no_writer_between);
    reveal(writes_disjoint_from_fact);
    let (dx, q, args, fact) = (w.dx, w.q, w.args, w.fact);
    assert forall|u3: int, j3: int|
        plan_event(dx.den(), q as nat, u3, j3) && #[trigger] may_run_between(
            dx.den(),
            q as nat,
            u3,
            j3,
            u,
            j,
            IntFactSource::Entry(x),
        ) implies writes_disjoint_from_fact(
        contract_of(dx.den(), q as nat, u3).events[j3],
        args,
        fact.den(),
    ) by {
        lemma_entry_writer(w, u, j, x, u3, j3);
    }
}

/// **An event of the source's unit that `preds` let run between the source and the reader misses
/// the fact**: it is neither the source nor one of its preds, and, when the reader is event
/// `reader` of that unit, neither the reader nor ordered after it. Said of `preds` alone, so it
/// covers every order of the unit's events that respects them.
proof fn lemma_src_unit_writer(w: FactAt, su: int, se: int, reader: Option<int>, j3: int)
    requires
        nw_premises(w),
        0 <= su < w.dx.plans@[w.q].units@.len(),
        0 <= se < w.dx.contracts@[w.dx.plans@[w.q].units@[su].contract.0 as int].events@.len(),
        0 <= j3 < w.dx.contracts@[w.dx.plans@[w.q].units@[su].contract.0 as int].events@.len(),
        j3 != se,
        !contract_of(w.dx.den(), w.q as nat, su).events[se].preds.contains(EventId(j3 as nat)),
        reader matches Some(j) ==> 0 <= j && j != j3 && !contract_of(
            w.dx.den(),
            w.q as nat,
            su,
        ).events[j3].preds.contains(EventId(j as nat)),
        src_unit_quiet(
            w.dx.plans@[w.q].frame,
            w.dx.contracts@[w.dx.plans@[w.q].units@[su].contract.0 as int],
            se,
            reader,
            w.ts,
        ),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, su).events[j3],
            w.args,
            w.fact.den(),
        ),
{
    let k2 = w.dx.contracts@[w.dx.plans@[w.q].units@[su].contract.0 as int];
    lemma_pred_den(w.dx, w.q, su, se, j3);
    if let Some(j) = reader {
        lemma_pred_den(w.dx, w.q, su, j3, j);
    }
    assert(event_quiet(w.dx.plans@[w.q].frame, k2, j3, w.ts)) by {
        reveal(src_unit_quiet);
        reveal(never_between);
        assert(!never_between(k2, se, reader, j3));
    }
    lemma_quiet_misses(w, su, j3);
}

/// A writer in another unit than the source's that meets the source, before the consumer and not
/// before the source, misses the fact.
proof fn lemma_other_writer(w: FactAt, u: int, su: int, se: int, u3: int, j3: int)
    requires
        nw_premises(w),
        0 <= u3 < u,
        u <= w.dx.plans@[w.q].units@.len(),
        u3 != su,
        0 <= su < w.dx.plans@[w.q].units@.len(),
        plan_event(w.dx.den(), w.q as nat, u3, j3),
        events_meet(
            w.dx.den().plans[w.q].frame,
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            contract_of(w.dx.den(), w.q as nat, su).events[se],
        ),
        !plan_hb(w.dx.den(), w.q as nat, u3, j3, su, se),
        quiet_or_spares(w.dx.plans@[w.q], w.dx.contracts@, w.a, u, su, w.ts, w.fact),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{
    reveal(den_ok);
    reveal(quiet_or_spares);
    let (dx, q, a, ts) = (w.dx, w.q, w.a, w.ts);
    reveal(PlanData::den);
    let d = dx.den();
    let p = dx.plans@[q];
    let qn = q as nat;
    lemma_den_terms(dx, q, u3, j3);
    assert(d.plans[q].sync == sync_den(p.units@));
    let k3 = dx.contracts@[p.units@[u3].contract.0 as int];
    if unit_spares_fact(p.frame, k3, w.fact) {
        assert(event_spares_always(p.frame, k3.events@[j3], w.fact.den())) by {
            reveal(unit_spares_fact);
        }
        lemma_event_spares_always((d, qn, w.args, p.frame), k3.events@[j3], w.fact.den());
        return;
    }
    assert forall|kk: int| 0 <= kk < ts.len() implies !#[trigger] writes(a, u3, ts[kk] as int) by {
        if writes(a, u3, ts[kk] as int) {
            assert(upto(p.units@, u3 as nat, su as nat));
            assert(d.plans[q].sync.contains((u3 as nat, su as nat)));
            assert(plan_hb(d, qn, u3, j3, su, se));
        }
    }
    lemma_unit_misses(w, u3, j3);
}

/// One writer that may run between post source `(su, se)` and its consumer misses the fact.
proof fn lemma_post_writer(w: FactAt, u: int, j: int, su: int, se: int, g: nat, w3: (int, int))
    requires
        nw_premises(w),
        post_states(w, su, se, g as int),
        0 <= u < w.dx.plans@[w.q].units@.len(),
        0 <= j < w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@.len(),
        post_reaches(w.dx.plans@[w.q], w.dx.contracts@, w.a, (u, j), (su, se), w.ts, w.fact),
        plan_event(w.dx.den(), w.q as nat, w3.0, w3.1),
        may_run_between(
            w.dx.den(),
            w.q as nat,
            w3.0,
            w3.1,
            u,
            j,
            IntFactSource::Post(su as nat, se as nat, g),
        ),
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, w3.0).events[w3.1],
            w.args,
            w.fact.den(),
        ),
{
    reveal(post_reaches);
    let (u3, j3) = w3;
    let (dx, q) = (w.dx, w.q);
    let d = dx.den();
    let qn = q as nat;
    assert(0 <= q) by {
        reveal(den_ok);
    }
    lemma_den_terms(dx, q, u, j);
    lemma_den_terms(dx, q, su, se);
    assert(plan_event(d, qn, u, j));
    assert(plan_hb(d, qn, u3, j3, u, j));
    assert(lex_lt(u3, j3, u, j));
    lemma_den_terms(dx, q, u3, j3);
    assert(!plan_hb(d, qn, u3, j3, su, se));
    if !events_meet(
        d.plans[q].frame,
        contract_of(d, qn, u3).events[j3],
        contract_of(d, qn, su).events[se],
    ) {
        lemma_apart_writer(w, su, se, g as int, u3, j3);
    } else if u3 == su {
        if su == u {
            // The reader is no predecessor of an event that runs before it.
            assert(!contract_of(d, qn, u).events[j3].preds.contains(EventId(j as nat)));
            lemma_src_unit_writer(w, su, se, Some(j), j3);
        } else {
            lemma_src_unit_writer(w, su, se, None, j3);
        }
    } else if u3 == u {
        reveal(own_quiet);
        assert(event_quiet(
            dx.plans@[q].frame,
            dx.contracts@[dx.plans@[q].units@[u].contract.0 as int],
            j3,
            w.ts,
        ));
        lemma_quiet_misses(w, u, j3);
    } else {
        lemma_other_writer(w, u, su, se, u3, j3);
    }
}

/// No writer between post source `(su, se)` and its consumer.
proof fn lemma_post_nwb(w: FactAt, u: int, j: int, su: int, se: int, g: nat)
    requires
        nw_premises(w),
        post_states(w, su, se, g as int),
        0 <= u < w.dx.plans@[w.q].units@.len(),
        0 <= j < w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@.len(),
        post_reaches(w.dx.plans@[w.q], w.dx.contracts@, w.a, (u, j), (su, se), w.ts, w.fact),
    ensures
        no_writer_between(
            w.dx.den(),
            w.q as nat,
            w.args,
            u,
            j,
            w.fact.den(),
            IntFactSource::Post(su as nat, se as nat, g),
        ),
{
    reveal(no_writer_between);
    let (dx, q, args, fact) = (w.dx, w.q, w.args, w.fact);
    assert forall|u3: int, j3: int|
        plan_event(dx.den(), q as nat, u3, j3) && #[trigger] may_run_between(
            dx.den(),
            q as nat,
            u3,
            j3,
            u,
            j,
            IntFactSource::Post(su as nat, se as nat, g),
        ) implies writes_disjoint_from_fact(
        contract_of(dx.den(), q as nat, u3).events[j3],
        args,
        fact.den(),
    ) by {
        lemma_post_writer(w, u, j, su, se, g, (u3, j3));
    }
}

/// The common premises of one int_pre fact's case lemmas: `w.fact` is int_pre fact `f` of event `j`
/// of unit `u`.
spec fn fact_case_premises(w: FactAt, u: int, j: int, f: int) -> bool {
    let k = w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int];
    &&& nw_premises(w)
    &&& 0 <= u < w.dx.plans@[w.q].units@.len()
    &&& 0 <= j < k.events@.len()
    &&& 0 <= f < k.events@[j].int_pre@.len()
    &&& w.fact == k.events@[j].int_pre@[f]
}

/// The source of an int_pre fact that holds at the plan's entry.
proof fn lemma_found_entry(w: FactAt, u: int, j: int, f: int, x: nat)
    requires
        fact_case_premises(w, u, j, f),
        (x as int) < w.dx.plans@[w.q].entry@.len(),
        w.dx.plans@[w.q].entry@[x as int].den()
            == w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@[j].int_pre@[f].den(),
        !(
        w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@[j].int_pre@[f].den() is Stores),
        own_quiet(
            w.dx.plans@[w.q].frame,
            w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int],
            j,
            w.ts,
        ),
        quiet_entry(w.a, u, w.ts),
    ensures
        int_fact_sourced(w.dx.den(), w.q as nat, w.args, u, j, f),
{  /* reveals */
    reveal(den_ok);
    reveal(int_fact_sourced);
    reveal(no_writer_between);
    let (dx, q, args, fact) = (w.dx, w.q, w.args, w.fact);
    reveal(PlanData::den);
    reveal(EventData::den);
    reveal(ContractData::den);
    let d = dx.den();
    let p = dx.plans@[q];
    let qn = q as nat;
    lemma_den_terms(dx, q, u, j);
    let fd = fact.den();
    assert(contract_of(d, qn, u).events[j].int_pre[f] == fd);
    let s = IntFactSource::Entry(x);
    assert(d.plans[q].entry == asserts_den(p.entry@));
    assert(d.plans[q].entry[x as int] == p.entry@[x as int].den());
    assert(int_fact_source_valid(d, qn, u, j, fd, s));
    lemma_entry_nwb(w, u, j, x);
    assert(int_fact_source_valid(d, qn, u, j, fd, s) && no_writer_between(
        d,
        qn,
        args,
        u,
        j,
        fd,
        s,
    ));
}

/// The source of an int_pre fact that follows from the parameter ranges: nothing may run between it
/// and its reader.
proof fn lemma_found_args(w: FactAt, u: int, j: int, f: int)
    requires
        fact_case_premises(w, u, j, f),
        args_fact_data(
            w.dx.plans@[w.q].frame,
            w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@[j].int_pre@[f],
        ),
    ensures
        int_fact_sourced(w.dx.den(), w.q as nat, w.args, u, j, f),
{  /* reveals */
    reveal(den_ok);
    reveal(int_fact_sourced);
    reveal(no_writer_between);
    reveal(PlanData::den);
    reveal(EventData::den);
    reveal(ContractData::den);
    let (dx, q, args, fact) = (w.dx, w.q, w.args, w.fact);
    let d = dx.den();
    let qn = q as nat;
    lemma_den_terms(dx, q, u, j);
    let fd = fact.den();
    assert(contract_of(d, qn, u).events[j].int_pre[f] == fd);
    assert(d.plans[q].frame == dx.plans@[q].frame.den());
    lemma_args_fact(d, qn, dx.plans@[q].frame, fact);
    let s = IntFactSource::Args;
    assert(int_fact_source_valid(d, qn, u, j, fd, s));
    assert(no_writer_between(d, qn, args, u, j, fd, s));
}

/// The source of an int_pre fact that event `(su, se)` leaves, in the reader's unit or an earlier
/// one.
proof fn lemma_found_post(w: FactAt, u: int, j: int, f: int, su: int, se: int, g: int)
    requires
        fact_case_premises(w, u, j, f),
        post_is(w.dx.contracts@[w.dx.plans@[w.q].units@[su].contract.0 as int], se, g, w.fact),
        post_reaches(w.dx.plans@[w.q], w.dx.contracts@, w.a, (u, j), (su, se), w.ts, w.fact),
    ensures
        int_fact_sourced(w.dx.den(), w.q as nat, w.args, u, j, f),
{
    reveal(int_fact_sourced);
    reveal(EventData::den);
    let (dx, q, args) = (w.dx, w.q, w.args);
    let d = dx.den();
    let qn = q as nat;
    let fd = w.fact.den();
    assert(0 <= q && 0 <= su <= u && 0 <= se
        < dx.contracts@[dx.plans@[q].units@[su].contract.0 as int].events@.len()) by {
        reveal(den_ok);
        reveal(post_reaches);
    }
    lemma_den_terms(dx, q, u, j);
    lemma_den_terms(dx, q, su, se);
    assert(contract_of(d, qn, u).events[j].int_pre[f] == fd);
    assert(plan_event(d, qn, su, se));
    assert(post_states(w, su, se, g));
    lemma_post_before(w, u, j, f, su, se, g);
    let s = IntFactSource::Post(su as nat, se as nat, g as nat);
    assert(int_fact_source_valid(d, qn, u, j, fd, s));
    lemma_post_nwb(w, u, j, su, se, g as nat);
    assert(int_fact_source_valid(d, qn, u, j, fd, s) && no_writer_between(
        d,
        qn,
        args,
        u,
        j,
        fd,
        s,
    ));
}

/// A post source that reaches its reader happens before it: the two meet, for they share a card and
/// the one leaves the fact `i` that the other asks, and the reader's `preds` in one unit, the
/// plan's sync else, order them.
proof fn lemma_post_before(w: FactAt, u: int, j: int, i: int, su: int, se: int, g: int)
    requires
        den_ok(w.dx, w.q),
        post_states(w, su, se, g),
        0 <= i < contract_of(w.dx.den(), w.q as nat, u).events[j].int_pre.len(),
        contract_of(w.dx.den(), w.q as nat, u).events[j].int_pre[i] == w.fact.den(),
        0 <= u < w.dx.plans@[w.q].units@.len(),
        0 <= j < w.dx.contracts@[w.dx.plans@[w.q].units@[u].contract.0 as int].events@.len(),
        post_reaches(w.dx.plans@[w.q], w.dx.contracts@, w.a, (u, j), (su, se), w.ts, w.fact),
    ensures
        plan_hb(w.dx.den(), w.q as nat, su, se, u, j),
{
    reveal(post_reaches);
    let (dx, q) = (w.dx, w.q);
    let us = dx.plans@[q].units@;
    assert(0 <= q) by {
        reveal(den_ok);
    }
    lemma_den_terms(dx, q, u, j);
    lemma_den_terms(dx, q, su, se);
    lemma_fact_meets(
        dx.den().plans[q].frame,
        contract_of(dx.den(), q as nat, su).events[se],
        contract_of(dx.den(), q as nat, u).events[j],
        g,
        i,
    );
    if su == u {
        lemma_pred_den(dx, q, u, j, se);
    } else {
        reveal(ordered);
        reveal(PlanData::den);
        assert(dx.den().plans[q].sync == sync_den(us));
        assert(dx.den().plans[q].sync.contains((su as nat, u as nat)));
    }
}

/// **The source of one int_pre fact, from the pass's data result.**
proof fn lemma_fact_found(
    dx: DeploymentData,
    q: int,
    a: Seq<Access>,
    args: Args,
    u: int,
    j: int,
    f: int,
)
    requires
        den_ok(dx, q),
        a.len() == dx.plans@[q].units@.len(),
        unit_src_data(dx.plans@[q], dx.contracts@, a, u),
        units_listed(dx.plans@[q], dx.contracts@, a),
        plans_fwd(dx.den()),
        meet_facts(dx.den()),
        args_ok(dx.den(), q as nat, args),
        plan_event(dx.den(), q as nat, u, j),
        0 <= f < contract_of(dx.den(), q as nat, u).events[j].int_pre.len(),
    ensures
        int_fact_sourced(dx.den(), q as nat, args, u, j, f),
{  /* reveals */
    reveal(den_ok);
    reveal(args_ok);
    reveal(src_reaches);
    reveal(int_fact_sourced);
    reveal(unit_src_data);
    reveal(PlanData::den);
    reveal(ContractData::den);
    reveal(EventData::den);
    let p = dx.plans@[q];
    let ks = dx.contracts@;
    lemma_den_terms(dx, q, u, j);
    let k = ks[p.units@[u].contract.0 as int];
    let fact = k.events@[j].int_pre@[f];
    assert(fact_src_data(p, ks, a, u, j, f));
    let ts = lemma_src_elim(p, ks, a, u, j, f);
    assert(!(fact is Stores));
    assert(unit_event_listed(p, ks, a, u, j));
    assert(assert_fits(p.frame, fact));
    let w = FactAt { dx, q, a, args, fact, ts };
    assert(fact_case_premises(w, u, j, f));
    match p.units@[u].int_srcs@[j].srcs@[f] {
        SrcData::Entry(x) => {
            lemma_found_entry(w, u, j, f, x as nat);
        },
        SrcData::Args => {
            lemma_found_args(w, u, j, f);
        },
        SrcData::Post { unit, event, index } => {
            lemma_found_post(w, u, j, f, unit as int, event as int, index as int);
        },
    }
}

// ---------------------------------------------------------------- Exit facts, and every plan
/// Every integer exit fact's words lie in the frame (checked with the exit lists).
spec fn exits_fit(p: PlanData) -> bool {
    forall|x: int|
        0 <= x < p.exit@.len() && !(#[trigger] p.exit@[x] is Stores) ==> assert_fits(
            p.frame,
            p.exit@[x],
        )
}

/// The pass's data result for an exit fact, opened.
proof fn lemma_exit_elim(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>, x: int) -> (ts: Seq<
    usize,
>)
    requires
        exit_src_data(p, ks, a, x),
    ensures
        ({
            let n = p.units@.len() as int;
            let f = p.exit@[x];
            &&& fact_ok(p.frame, ts, f)
            &&& match p.exit_srcs@[x] {
                SrcData::Entry(e) => (e as int) < p.entry@.len() && p.entry@[e as int].den()
                    == f.den() && !(f.den() is Stores) && quiet_entry(a, n, ts),
                SrcData::Args => false,
                SrcData::Post { unit, event, index } => {
                    let s = unit as int;
                    let k2 = ks[p.units@[s].contract.0 as int];
                    &&& s < n
                    &&& (p.units@[s].contract.0 as int) < ks.len()
                    &&& (event as int) < k2.events@.len()
                    &&& post_is(k2, event as int, index as int, f)
                    &&& quiet_post(p.units@, a, n, s, ts)
                    &&& src_unit_quiet(p.frame, k2, event as int, None, ts)
                },
            }
        }),
{  /* reveals */
    reveal(exit_src_data);
    reveal(quiet_entry);
    reveal(quiet_post);
    reveal(src_unit_quiet);
    let n = p.units@.len() as int;
    let f = p.exit@[x];
    choose|ts: Seq<usize>| #[trigger]
        fact_ok(p.frame, ts, f) && match p.exit_srcs@[x] {
            SrcData::Entry(e) => (e as int) < p.entry@.len() && p.entry@[e as int].den() == f.den()
                && !(f.den() is Stores) && quiet_entry(a, n, ts),
            SrcData::Args => false,
            SrcData::Post { unit, event, index } => {
                let s = unit as int;
                let k2 = ks[p.units@[s].contract.0 as int];
                &&& s < n
                &&& (p.units@[s].contract.0 as int) < ks.len()
                &&& (event as int) < k2.events@.len()
                &&& post_is(k2, event as int, index as int, f)
                &&& quiet_post(p.units@, a, n, s, ts)
                &&& src_unit_quiet(p.frame, k2, event as int, None, ts)
            },
        }
}

/// One event other than an exit fact's source and those before it misses the fact.
proof fn lemma_exit_writer(w: FactAt, s: IntFactSource, u3: int, j3: int)
    requires
        nw_premises(w),
        exit_fact_source_valid(w.dx.den(), w.q as nat, w.fact.den(), s),
        match s {
            IntFactSource::Entry(_) => quiet_entry(w.a, w.dx.plans@[w.q].units@.len() as int, w.ts),
            IntFactSource::Post(su, se, _) => (su as int) < w.dx.plans@[w.q].units@.len() && (
            se as int)
                < w.dx.contracts@[w.dx.plans@[w.q].units@[su as int].contract.0 as int].events@.len()
                && quiet_post(
                w.dx.plans@[w.q].units@,
                w.a,
                w.dx.plans@[w.q].units@.len() as int,
                su as int,
                w.ts,
            ) && src_unit_quiet(
                w.dx.plans@[w.q].frame,
                w.dx.contracts@[w.dx.plans@[w.q].units@[su as int].contract.0 as int],
                se as int,
                None,
                w.ts,
            ),
            IntFactSource::Args => false,
        },
        plan_event(w.dx.den(), w.q as nat, u3, j3),
        match s {
            IntFactSource::Entry(_) => true,
            IntFactSource::Post(u2, j2, _) => !(u3 == u2 && j3 == j2) && !plan_hb(
                w.dx.den(),
                w.q as nat,
                u3,
                j3,
                u2 as int,
                j2 as int,
            ),
            IntFactSource::Args => false,
        },
    ensures
        writes_disjoint_from_fact(
            contract_of(w.dx.den(), w.q as nat, u3).events[j3],
            w.args,
            w.fact.den(),
        ),
{  /* reveals */
    reveal(den_ok);
    reveal(quiet_entry);
    reveal(quiet_post);
    reveal(src_unit_quiet);
    reveal(writes_disjoint_from_fact);
    let (dx, q, a, ts) = (w.dx, w.q, w.a, w.ts);
    reveal(PlanData::den);
    let d = dx.den();
    let p = dx.plans@[q];
    let ks = dx.contracts@;
    let qn = q as nat;
    assert(d.plans[q] == p.den());
    assert(d.plans[q].sync == sync_den(p.units@));
    lemma_den_terms(dx, q, u3, j3);
    match s {
        IntFactSource::Args => {},
        IntFactSource::Entry(_) => {
            lemma_unit_misses(w, u3, j3);
        },
        IntFactSource::Post(su0, se0, g0) => {
            let (su, se) = (su0 as int, se0 as int);
            lemma_den_terms(dx, q, su, se);
            let k2 = ks[p.units@[su].contract.0 as int];
            if !events_meet(
                d.plans[q].frame,
                contract_of(d, qn, u3).events[j3],
                contract_of(d, qn, su).events[se],
            ) {
                assert(post_states(w, su, se, g0 as int));
                lemma_apart_writer(w, su, se, g0 as int, u3, j3);
            } else if u3 == su {
                assert(j3 != se);
                assert(!plan_hb(d, qn, u3, j3, su, se));
                lemma_src_unit_writer(w, su, se, None, j3);
            } else {
                assert forall|kk: int| 0 <= kk < ts.len() implies !#[trigger] writes(
                    a,
                    u3,
                    ts[kk] as int,
                ) by {
                    if writes(a, u3, ts[kk] as int) {
                        assert(upto(p.units@, u3 as nat, su as nat));
                        assert(d.plans[q].sync.contains((u3 as nat, su as nat)));
                        assert(plan_hb(d, qn, u3, j3, su, se));
                    }
                }
                lemma_unit_misses(w, u3, j3);
            }
        },
    }
}

/// No writer after an exit fact's source: every event other than the source and those before it
/// misses the fact.
proof fn lemma_exit_nwa(w: FactAt, s: IntFactSource)
    requires
        nw_premises(w),
        exit_fact_source_valid(w.dx.den(), w.q as nat, w.fact.den(), s),
        match s {
            IntFactSource::Entry(_) => quiet_entry(w.a, w.dx.plans@[w.q].units@.len() as int, w.ts),
            IntFactSource::Post(su, se, _) => (su as int) < w.dx.plans@[w.q].units@.len() && (
            se as int)
                < w.dx.contracts@[w.dx.plans@[w.q].units@[su as int].contract.0 as int].events@.len()
                && quiet_post(
                w.dx.plans@[w.q].units@,
                w.a,
                w.dx.plans@[w.q].units@.len() as int,
                su as int,
                w.ts,
            ) && src_unit_quiet(
                w.dx.plans@[w.q].frame,
                w.dx.contracts@[w.dx.plans@[w.q].units@[su as int].contract.0 as int],
                se as int,
                None,
                w.ts,
            ),
            IntFactSource::Args => false,
        },
    ensures
        no_writer_after(w.dx.den(), w.q as nat, w.args, w.fact.den(), s),
{  /* reveals */
    reveal(den_ok);
    reveal(no_writer_after);
    reveal(writes_disjoint_from_fact);
    let (dx, q, args, fact) = (w.dx, w.q, w.args, w.fact);
    assert forall|u3: int, j3: int| #[trigger]
        plan_event(dx.den(), q as nat, u3, j3) && match s {
            IntFactSource::Entry(_) => true,
            IntFactSource::Post(u2, j2, _) => !(u3 == u2 && j3 == j2) && !plan_hb(
                dx.den(),
                q as nat,
                u3,
                j3,
                u2 as int,
                j2 as int,
            ),
            IntFactSource::Args => false,
        } implies writes_disjoint_from_fact(
        contract_of(dx.den(), q as nat, u3).events[j3],
        args,
        fact.den(),
    ) by {
        lemma_exit_writer(w, s, u3, j3);
    }
}

/// **The source of one integer exit fact, from the pass's data result.**
proof fn lemma_exit_found(dx: DeploymentData, q: int, a: Seq<Access>, args: Args, x: int)
    requires
        den_ok(dx, q),
        a.len() == dx.plans@[q].units@.len(),
        exits_src_data(dx.plans@[q], dx.contracts@, a),
        exits_fit(dx.plans@[q]),
        units_listed(dx.plans@[q], dx.contracts@, a),
        plans_fwd(dx.den()),
        meet_facts(dx.den()),
        args_ok(dx.den(), q as nat, args),
        0 <= x < dx.den().plans[q].exit.len(),
        !(dx.den().plans[q].exit[x] is Stores),
    ensures
        exit_fact_sourced(dx.den(), q as nat, args, x),
{  /* reveals */
    reveal(den_ok);
    reveal(exit_src_data);
    reveal(exits_src_data);  /* reveals */
    reveal(args_ok);
    reveal(exit_fact_sourced);
    reveal(PlanData::den);
    reveal(EventData::den);
    reveal(ContractData::den);
    let d = dx.den();
    let p = dx.plans@[q];
    let ks = dx.contracts@;
    let qn = q as nat;
    assert(d.plans[q] == p.den());
    assert(d.plans[q].exit == asserts_den(p.exit@));
    let fact = p.exit@[x];
    let fd = fact.den();
    assert(d.plans[q].exit[x] == fd);
    assert(exit_src_data(p, ks, a, x));
    let ts = lemma_exit_elim(p, ks, a, x);
    assert(!(fact is Stores));
    assert(assert_fits(p.frame, fact));
    let w = FactAt { dx, q, a, args, fact, ts };
    assert(nw_premises(w));
    match p.exit_srcs@[x] {
        SrcData::Entry(e) => {
            let s = IntFactSource::Entry(e as nat);
            assert(d.plans[q].entry == asserts_den(p.entry@));
            assert(d.plans[q].entry[e as int] == p.entry@[e as int].den());
            assert(exit_fact_source_valid(d, qn, fd, s));
            lemma_exit_nwa(w, s);
        },
        SrcData::Args => {},
        SrcData::Post { unit, event, index } => {
            let s = IntFactSource::Post(unit as nat, event as nat, index as nat);
            lemma_den_terms(dx, q, unit as int, event as int);
            let k2 = ks[p.units@[unit as int].contract.0 as int];
            assert(plan_event(d, qn, unit as int, event as int));
            assert(contract_of(d, qn, unit as int).events[event as int].int_post == asserts_den(
                k2.events@[event as int].int_post@,
            ));
            assert(exit_fact_source_valid(d, qn, fd, s));
            lemma_exit_nwa(w, s);
        },
    }
}

/// The pass accepted plan `q` with tile lists `a`, and the assembly's facts hold.
spec fn plan_pass_ok(dx: DeploymentData, q: int, a: Seq<Access>) -> bool {
    &&& den_ok(dx, q)
    &&& a.len() == dx.plans@[q].units@.len()
    &&& forall|c: int|
        0 <= c < dx.plans@[q].units@.len() ==> #[trigger] unit_src_data(
            dx.plans@[q],
            dx.contracts@,
            a,
            c,
        )
    &&& exits_src_data(dx.plans@[q], dx.contracts@, a)
    &&& exits_fit(dx.plans@[q])
    &&& units_listed(dx.plans@[q], dx.contracts@, a)
}

/// **The integer forward pass gives `int_facts_sourced`**, the first conjunct of
/// `reaching_defs_ok`, for the deployment the data denotes.
proof fn lemma_int_pass_sound(dx: DeploymentData, acc: spec_fn(int) -> Seq<Access>)
    requires
        forall|q: int| 0 <= q < dx.plans@.len() ==> #[trigger] plan_pass_ok(dx, q, acc(q)),
        plans_fwd(dx.den()),
        meet_facts(dx.den()),
    ensures
        int_facts_sourced(dx.den()),
{  /* reveals */
    reveal(den_ok);
    reveal(args_ok);
    reveal(exit_fact_sourced);
    reveal(int_fact_sourced);
    reveal(int_facts_sourced);
    reveal(PlanData::den);
    let d = dx.den();
    assert forall|q: nat, args: Args, u: int, j: int, f: int|
        q < d.plans.len() && args_ok(d, q, args) && plan_event(d, q, u, j) && 0 <= f < contract_of(
            d,
            q,
            u,
        ).events[j].int_pre.len() implies #[trigger] int_fact_sourced(d, q, args, u, j, f) by {
        assert(plan_pass_ok(dx, q as int, acc(q as int)));
        lemma_den_terms(dx, q as int, u, j);
        lemma_fact_found(dx, q as int, acc(q as int), args, u, j, f);
    }
    assert forall|q: nat, args: Args, x: int|
        q < d.plans.len() && args_ok(d, q, args) && 0 <= x < d.plans[q as int].exit.len() && !(
        d.plans[q as int].exit[x] is Stores) implies #[trigger] exit_fact_sourced(
        d,
        q,
        args,
        x,
    ) by {
        assert(plan_pass_ok(dx, q as int, acc(q as int)));
        lemma_exit_found(dx, q as int, acc(q as int), args, x);
    }
}

// ---------------------------------------------------------------- The rule's check of the sources
/// Every event's int_pre facts fit the frame. The pass checks it of each fact (`list_assert`;
/// `lemma_pres_fit`).
spec fn units_pres_fit(p: PlanData, ks: Seq<ContractData>) -> bool {
    forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j < ks[p.units@[u].contract.0 as int].events@.len()
            ==> #[trigger] pres_fit(p.frame, ks[p.units@[u].contract.0 as int].events@[j])
}

proof fn lemma_units_listed(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>)
    requires
        units_written(p, ks, a),
        units_pres_fit(p, ks),
    ensures
        units_listed(p, ks, a),
{  /* reveals */
    reveal(event_writes_ok);
    reveal(units_written);
    assert forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j
            < ks[p.units@[u].contract.0 as int].events@.len() implies #[trigger] unit_event_listed(
        p,
        ks,
        a,
        u,
        j,
    ) by {
        assert(pres_fit(p.frame, ks[p.units@[u].contract.0 as int].events@[j]));
        assert(event_writes_ok(
            p.frame,
            ks[p.units@[u].contract.0 as int].events@[j],
            a[u].writes@,
        ));
    }
}

/// Every fact the pass accepted fits the frame, so every event's int_pre does.
proof fn lemma_pres_fit(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>)
    requires
        forall|c: int| 0 <= c < p.units@.len() ==> #[trigger] unit_src_data(p, ks, a, c),
    ensures
        units_pres_fit(p, ks),
{  /* reveals */
    reveal(fact_src_data);
    reveal(unit_src_data);
    assert forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j
            < ks[p.units@[u].contract.0 as int].events@.len() implies #[trigger] pres_fit(
        p.frame,
        ks[p.units@[u].contract.0 as int].events@[j],
    ) by {
        assert(unit_src_data(p, ks, a, u));
        let e = ks[p.units@[u].contract.0 as int].events@[j];
        assert forall|k: int| 0 <= k < e.int_pre@.len() implies assert_fits(
            p.frame,
            #[trigger] e.int_pre@[k],
        ) by {
            assert(fact_src_data(p, ks, a, u, j, k));
        }
    }
}

/// Every integer exit fact the pass accepted fits the frame.
proof fn lemma_exits_fit(p: PlanData, ks: Seq<ContractData>, a: Seq<Access>)
    requires
        exits_src_data(p, ks, a),
    ensures
        exits_fit(p),
{  /* reveals */
    reveal(exit_src_data);
    reveal(exits_src_data);
    reveal(AssertData::den);
    assert forall|x: int|
        0 <= x < p.exit@.len() && !(#[trigger] p.exit@[x] is Stores) implies assert_fits(
        p.frame,
        p.exit@[x],
    ) by {
        assert(!(p.exit@[x].den() is Stores));
        assert(exit_src_data(p, ks, a, x));
    }
}

/// Every plan's units name listed contracts, so the core's plans have their contracts.
proof fn lemma_have_contracts(dx: DeploymentData)
    requires
        forall|q: int| 0 <= q < dx.plans@.len() ==> #[trigger] den_ok(dx, q),
    ensures
        plans_have_contracts(dx.den()),
{
    reveal(den_ok);
    reveal(plans_have_contracts);
    reveal(PlanData::den);
    let d = dx.den();
    assert forall|q: int, u: int|
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() implies d.contracts.contains_key(
        #[trigger] d.plans[q].units[u].contract,
    ) by {
        assert(den_ok(dx, q));
        let p = dx.plans@[q];
        assert(d.plans[q] == p.den());
        assert(d.plans[q].units[u] == p.units@[u].den());
        assert(d.contracts.contains_key(ContractId(p.units@[u].contract.0 as nat)));
    }
}

/// A refusal of plan `q`'s pass, with the plan in its site.
fn in_plan(e: Refusal, q: usize) -> (r: Refusal) {
    match e {
        Refusal::Failed { rule, cause, site, values } => Refusal::Failed {
            rule,
            cause,
            site: Site {
                plan: Some(q as u64),
                unit: site.unit,
                contract: site.contract,
                buffer: site.buffer,
                port: site.port,
                node: site.node,
            },
            values,
        },
        other => other,
    }
}

/// A reaching-definitions refusal of plan `q` as a whole.
fn plan_refusal(cause: &'static str, q: usize, values: Vec<i64>) -> (r: Refusal) {
    in_plan(reach_refusal(cause, None, values), q)
}

/// The pass accepts plan `q`.
spec fn plan_passes(d: DeploymentData, q: int) -> bool {
    exists|a: Seq<Access>| plan_pass_ok(d, q, a)
}

/// The integer pass of plan `q`: the units wait only for earlier units (checked here on the
/// untrusted data), then the write lists (`collect_unit_writes`) and the forward pass
/// (`check_int_fact_sources`).
fn check_plan_src(d: &DeploymentData, lists: &EventTiles, q: usize, steps: &mut u64) -> (r: Result<
    (),
    Refusal,
>)
    requires
        q < d.plans@.len(),
        lists.are_of(d.plans@[q as int], d.contracts@),
        input_bounds_ok(*d),
    ensures
        r is Ok ==> plan_passes(*d, q as int),
{
    let p = &d.plans[q];
    if !check_waits_earlier(&p.units, steps) {
        return Err(plan_refusal("a unit waits for a later unit", q, refusal_number(q)));
    }
    proof {
        lemma_plan_bounded(*d, q as int);
        lemma_stream_cap_exec();
    }
    let a = match collect_unit_writes(p, &d.contracts, steps) {
        Ok(a) => a,
        Err(e) => {
            return Err(in_plan(e, q));
        },
    };
    proof {
        reveal(units_written);
    }
    if let Err(e) = check_int_fact_sources(p, &d.contracts, &a, p.streams as usize, lists, steps) {
        return Err(in_plan(e, q));
    }
    proof {
        lemma_plan_passes(*d, q as int, a@);
    }
    Ok(())
}

/// What the input bounds say of plan `q` alone, for its integer pass.
proof fn lemma_plan_bounded(d: DeploymentData, q: int)
    requires
        0 <= q < d.plans@.len(),
        input_bounds_ok(d),
    ensures
        den_ok(d, q),
        d.plans@[q].streams as nat <= stream_cap(),
        forall|u: nat|
            u < d.plans@[q].units@.len() ==> #[trigger] stream(d.plans@[q].units@, u)
                < d.plans@[q].streams,
        forall|u: int|
            0 <= u < d.plans@[q].units@.len() ==> (#[trigger] d.plans@[q].units@[u]).contract.0
                < d.contracts@.len(),
{
    reveal(den_ok);
    lemma_bounds_streams(d, q);
    assert forall|u: int| 0 <= u < d.plans@[q].units@.len() implies unit_in_range(
        d,
        d.plans@[q],
        u,
    ) by {
        lemma_bounds_unit(d, q, u);
    }
    assert forall|u: nat| u < d.plans@[q].units@.len() implies #[trigger] stream(
        d.plans@[q].units@,
        u,
    ) < d.plans@[q].streams by {
        assert(unit_in_range(d, d.plans@[q], u as int));
    }
    assert forall|u: int| 0 <= u < d.plans@[q].units@.len() implies (
    #[trigger] d.plans@[q].units@[u]).contract.0 < d.contracts@.len() by {
        assert(unit_in_range(d, d.plans@[q], u));
    }
}

/// What the lists and the pass of plan `q` said, put together.
proof fn lemma_plan_passes(d: DeploymentData, q: int, a: Seq<Access>)
    requires
        den_ok(d, q),
        units_written(d.plans@[q], d.contracts@, a),
        forall|c: int|
            0 <= c < d.plans@[q].units@.len() ==> #[trigger] unit_src_data(
                d.plans@[q],
                d.contracts@,
                a,
                c,
            ),
        exits_src_data(d.plans@[q], d.contracts@, a),
    ensures
        plan_passes(d, q),
{
    let (p, ks) = (d.plans@[q], d.contracts@);
    lemma_pres_fit(p, ks, a);
    lemma_units_listed(p, ks, a);
    lemma_exits_fit(p, ks, a);
    assert(a.len() == p.units@.len()) by {
        reveal(units_written);
    }
    assert(plan_pass_ok(d, q, a));
}

/// `check_plan_src`, asked of each plan.
struct PlanSources<'a> {
    d: &'a DeploymentData,
    /// What each event touches.
    lists: Arc<Vec<EventTiles>>,
}

impl PerPartCheck for PlanSources<'_> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        input_bounds_ok(*self.d) && plans_listed(*self.d, self.lists@)
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        plan_passes(*self.d, p)
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        proof {
            reveal(plans_listed);
        }
        check_plan_src(self.d, &self.lists[p], p, steps)
    }
}

/// Every plan's pass gives `int_facts_sourced` for the deployment.
proof fn lemma_all_pass(all: PlanSources<'_>, yeses: Seq<()>)
    requires
        all_answered(all, yeses),
        plans_forward(all.d.den()),
        meet_facts(all.d.den()),
    ensures
        int_facts_sourced(all.d.den()),
{
    let d = *all.d;
    let f = |k: int| choose|a: Seq<Access>| plan_pass_ok(d, k, a);
    assert forall|k: int| 0 <= k < d.plans@.len() implies #[trigger] plan_pass_ok(d, k, f(k)) by {
        reveal(all_answered);
        assert(all.answered(k, yeses[k]));
    }
    assert forall|k: int| 0 <= k < d.plans@.len() implies #[trigger] den_ok(d, k) by {
        assert(plan_pass_ok(d, k, f(k)));
    }
    lemma_have_contracts(d);
    lemma_plans_fwd(d.den());
    lemma_int_pass_sound(d, f);
}

/// **The sources are checked** (rule `ReachingDefs`, sources): every int_pre fact and every integer
/// exit fact has its verbatim source and no writer between, at every argument the frame admits.
/// `hands` ask it of the plans (`check_plan_src`). `plans_forward` is the `Order` rule's result;
/// the contract indices, the stream cap and each unit's stream are `InputBounds`'
/// (`input_bounds_ok`).
pub fn check_reaching_src<'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    lists: &Arc<Vec<EventTiles>>,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d) && plans_listed(*d, lists@),
        plans_forward(d.den()),
        meet_facts(d.den()),
    ensures
        r is Ok ==> int_facts_sourced(d.den()),
{
    let question = PlanSources { d, lists: Arc::clone(lists) };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    proof {
        lemma_all_pass(asked, _yeses@);
    }
    Ok(())
}

/// **A write view whose cells lie in tiles apart from `b`'s writes no byte of `b`**: view `i` of
/// event `e`, by a list `ws` of its cells' tiles, at a memory where the event's `int_pre` holds.
pub proof fn lemma_quiet_view(
    dx: DeploymentData,
    q: int,
    ei: (EventData, int),
    ws: Seq<usize>,
    tb: (Seq<usize>, int),
    args: Args,
    m: Mem,
)
    requires
        0 <= q < dx.plans@.len(),
        q < dx.den().plans.len(),
        dx.den().plans[q].frame == dx.plans@[q].frame.den(),
        args_ok(dx.den(), q as nat, args),
        0 <= tb.1 < dx.plans@[q].frame.buffers@.len(),
        run_listed(dx.plans@[q].frame, tb.0, tb.1),
        0 <= ei.1 < ei.0.writes@.len(),
        write_view_ok(dx.plans@[q].frame, ei.0.int_pre@, ws, ei.0.writes@[ei.1]) && apart(ws, tb.0),
        ints_hold(ei.0.den().int_pre, m, args),
    ensures
        view_write_bytes(m, args, ei.0.writes@[ei.1].den()).disjoint(
            buffer_bytes(args, dx.den().plans[q].frame, BufferId(tb.1 as nat)),
        ),
{
    reveal(ready);
    reveal(in_run);
    reveal(EventData::den);
    let (d, f, (ts, b), e, v) = (dx.den(), dx.plans@[q].frame, tb, ei.0, ei.0.writes@[ei.1]);
    lemma_frame_params(d, q as nat, args, f);
    assert(ready(args, f));
    let bb = buffer_bytes(args, d.plans[q].frame, BufferId(b as nat));
    assert forall|x: Addr| !(view_write_bytes(m, args, v.den()).contains(x) && bb.contains(x)) by {
        if view_write_bytes(m, args, v.den()).contains(x) && bb.contains(x) {
            if view_fits(f, v) && cells_listed(f, ws, v.write_units@) {
                lemma_write_view(m, args, f, ws, v, x);
            } else {
                assert(e.den().int_pre == asserts_den(e.int_pre@));
                lemma_write_view_pre(m, args, f, ws, v, e.int_pre@, x);
            }
            assert(in_run(args, f, ts, x));
            lemma_lists_apart(d, q as nat, args, f, ws, ts, x);
        }
    }
}

/// **A quiet event writes no byte of `b`** when `ts` lists `b`'s run, at a memory where its
/// `int_pre` holds.
pub proof fn lemma_quiet_misses_buffer(
    dx: DeploymentData,
    q: int,
    e: EventData,
    ts: Seq<usize>,
    b: int,
    args: Args,
    m: Mem,
)
    requires
        0 <= q < dx.plans@.len(),
        q < dx.den().plans.len(),
        dx.den().plans[q].frame == dx.plans@[q].frame.den(),
        args_ok(dx.den(), q as nat, args),
        0 <= b < dx.plans@[q].frame.buffers@.len(),
        run_listed(dx.plans@[q].frame, ts, b),
        exists|acc: Access| #[trigger]
            event_listed(dx.plans@[q].frame, acc, e) && event_fits(dx.plans@[q].frame, e) && apart(
                acc.writes@,
                ts,
            ),
        ints_hold(e.den().int_pre, m, args),
    ensures
        views_write_bytes(m, args, e.den().writes).disjoint(
            buffer_bytes(args, dx.den().plans[q].frame, BufferId(b as nat)),
        ),
{
    reveal(event_writes_ok);
    reveal(views_write_bytes);
    reveal(EventData::den);
    let (d, f) = (dx.den(), dx.plans@[q].frame);
    let acc = choose|acc: Access| #[trigger]
        event_listed(f, acc, e) && event_fits(f, e) && apart(acc.writes@, ts);
    lemma_listed_writes_ok(f, acc, e);
    let c = e.den();
    let bb = buffer_bytes(args, d.plans[q].frame, BufferId(b as nat));
    assert forall|x: Addr|
        !(views_write_bytes(m, args, c.writes).contains(x) && bb.contains(x)) by {
        if views_write_bytes(m, args, c.writes).contains(x) && bb.contains(x) {
            let i = choose|i: int|
                0 <= i < c.writes.len() && #[trigger] view_write_bytes(
                    m,
                    args,
                    c.writes[i],
                ).contains(x);
            assert(c.writes[i] == e.writes@[i].den());
            assert(write_view_ok(f, e.int_pre@, acc.writes@, e.writes@[i]));
            lemma_quiet_view(dx, q, (e, i), acc.writes@, (ts, b), args, m);
        }
    }
}

} // verus!
