//! The static bindings of every unit of every plan: `check_static_bindings` runs the unit check
//! (`unit::check_unit`) on each unit against the optimized graph's tables from
//! `derived::derive_expansions`, and `lemma_bindings_static` and `lemma_bodies_not_leaves` turn
//! that into the core's `bindings_static_ok` (every unit bound right at its entry and its index
//! words stable, at every admitted record) and `bodies_not_leaves` (every body node a computed
//! optimized-graph node). The cost is one unit check per unit.
use crate::bind_graph::*;
use crate::bindings::*;
use crate::more_facts::*;
use crate::pin_loads::*;
use coral_plan_analysis::guard_words::check_dims_below;
use coral_plan_analysis::start_facts::*;
use coral_plan_ir::facts::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::each_part::all_answered;
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_graph_rewrites::derived::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
#[cfg(verus_keep_ghost)]
use crate::window_read::last_members;
use crate::unit::*;
use crate::unit_sound::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use std::sync::Arc;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Why `check_static_bindings` refuses (a fixed phrase; its negative control asserts it).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_NO_CONTRACT: &'static str =
    "a unit names a contract past the deployment's contracts";

/// Why a unit that asks more facts than its first event is refused, where its ports pass by them.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_PIN_UNKNOWN: &'static str =
    "a word by which a pin finds its coordinate is not known to an event of the unit: a fact that another unit left does not make it so";

/// **What a unit may be asked by besides its first event's facts**: a contract that asks for them
/// behind the unit's own, and the facts of the unit's own events by which the words of its pins are
/// known.
pub struct MoreAsked {
    /// The unit's contract, whose first event asks for more.
    pub k: ContractData,
    /// What it asks for besides.
    pub more: Ghost<Seq<MemAssert>>,
    /// Facts that events of the unit itself ask, all of which hold where it starts.
    pub known: Vec<AssertData>,
}

impl MoreAsked {
    /// The same, for the statement of what passed.
    // verus-lint: allow(no-new-open-spec): three fields by another type
    pub open spec fn asked(self) -> AskedContract {
        AskedContract { k: self.k, more: self.more@, known: self.known@ }
    }

    /// Both lists hold where unit `u` of plan `q` starts, in every invocation that ran as its
    /// contracts say.
    #[verifier::opaque]
    pub open spec fn stands(self, d: DeploymentData, q: int, u: int) -> bool {
        let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
        &&& asks_more(k.den(), self.k.den(), self.more@)
        &&& asked_by(k.den(), asserts_den(self.known@))
        &&& there(d.den(), q as nat, u, self.more@) && there(
            d.den(),
            q as nat,
            u,
            asserts_den(self.known@),
        )
    }
}

/// Who says what more a unit may be asked by. It is asked of a unit that its first event's facts do
/// not carry, and of no other.
pub trait MoreFacts {
    /// The deployment it speaks of.
    spec fn of(&self) -> DeploymentData;

    /// What was checked of the deployment before, by which its answers stand.
    spec fn ready(&self) -> bool;

    /// What unit `u` of plan `q` may be asked by, if there is more; or why the unit can not be
    /// bound right.
    fn more(&self, q: usize, u: usize, steps: &mut u64) -> (r: Result<Option<MoreAsked>, Refusal>)
        requires
            self.ready(),
            q < self.of().plans@.len() && u < self.of().plans@[q as int].units@.len(),
            self.of().plans@[q as int].units@[u as int].contract.0 < self.of().contracts@.len(),
        ensures
            r matches Ok(Some(y)) ==> y.stands(self.of(), q as int, u as int),
    ;
}

/// Nothing more: each unit is asked by its first event's facts alone.
pub struct NoMore<'a> {
    /// The deployment.
    pub d: &'a DeploymentData,
}

impl MoreFacts for NoMore<'_> {
    open spec fn of(&self) -> DeploymentData {
        *self.d
    }

    open spec fn ready(&self) -> bool {
        true
    }

    fn more(&self, _q: usize, _u: usize, _steps: &mut u64) -> (r: Result<
        Option<MoreAsked>,
        Refusal,
    >) {
        Ok(None)
    }
}

/// The answers of one that others hold too: what it built for the units serves the checks behind
/// this one.
impl<M: MoreFacts> MoreFacts for Arc<M> {
    open spec fn of(&self) -> DeploymentData {
        (**self).of()
    }

    open spec fn ready(&self) -> bool {
        (**self).ready()
    }

    fn more(&self, q: usize, u: usize, steps: &mut u64) -> (r: Result<Option<MoreAsked>, Refusal>) {
        (**self).more(q, u, steps)
    }
}

/// The unit's parts, as data.
// verus-lint: allow(no-new-open-spec): two fields of the plan data by their places
pub open spec fn parts_of(d: DeploymentData, q: int, u: int) -> UnitParts {
    let x = d.plans@[q].units@[u];
    UnitParts { k: d.contracts@[x.contract.0 as int], b: x.binding }
}

/// The graph's tables and kinds that a unit is asked against.
// verus-lint: allow(no-new-open-spec): three values by one name
pub open spec fn tables_of(d: DeploymentData, ns: NodesData, t: LensData) -> (
    IMap<GraphNodeId, GraphNode>,
    IMap<OpId, OpKind>,
    LensData,
) {
    (ns.den(), kinds_den(d.reference_graph.kinds@), t)
}

/// Unit `u` of plan `q` passed the unit check in its plan's frame: by its own contract, or by facts
/// that hold where it starts besides those of its first event.
#[verifier::opaque]
pub open spec fn unit_bound(d: DeploymentData, ns: NodesData, t: LensData, q: int, u: int) -> bool {
    let (x, g) = (parts_of(d, q, u), tables_of(d, ns, t));
    &&& d.plans@[q].units@[u].contract.0 < d.contracts@.len()
    &&& unit_static_ok(g.0, g.1, g.2, d.plans@[q].frame, x.k, x.b) || exists|y: MoreAsked|
     #[trigger]
        y.stands(d, q, u) && passed_by(g, d.plans@[q].frame, x, y.asked())
}

/// Every unit of every plan passed the unit check.
#[verifier::opaque]
pub open spec fn units_bound(d: DeploymentData, ns: NodesData, t: LensData) -> bool {
    forall|q: int, u: int|
        #![trigger unit_bound(d, ns, t, q, u)]
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> unit_bound(d, ns, t, q, u)
}

/// What the unit check shows of unit `u` of plan `q` with no name of a record: its binding has the
/// contract's form, its operands follow the optimized graph's edges, and its member counts are
/// defined where it starts, in every invocation that ran as its contracts say.
#[verifier::opaque]
pub open spec fn unit_alone_ok(d: Deployment, q: nat, u: int) -> bool {
    let (k, b) = (contract_of(d, q, u), plan_unit(d, q, u).binding);
    &&& shape_ok(k, b) && graph_ok(optimized_graph(d).nodes, optimized_graph(d).kinds, k, b)
    &&& forall|st: PlanInvocation| #[trigger]
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
            && events_physical_ok(d, st) && events_int_pre(d, st) && st.plan == q && u
            < st.units.len() ==> unit_counted(k, b, st.args, entry(st.units[u]))
}

/// Every unit of every plan is `unit_alone_ok`.
#[verifier::opaque]
pub open spec fn units_alone_ok(d: Deployment) -> bool {
    forall|q: nat, u: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() ==> #[trigger] unit_alone_ok(
            d,
            q,
            u,
        )
}

fn unit_site(q: usize, u: usize, c: u64) -> (s: Site) {
    Site {
        plan: Some(q as u64),
        unit: Some(UnitIx(u as u64)),
        contract: Some(ContractIx(c)),
        buffer: None,
        port: None,
        node: None,
    }
}

/// Every word by which a pin of the contract finds its coordinate is one that a fact of `known`
/// consults.
fn check_pins_from(f: &FrameData, k: &ContractData, known: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> pins_from(*f, *k, known@),
{
    if !k.items.words.is_empty() || !check_dims_below(&k.items.linear, 0) {
        return false;
    }
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            forall|i: int|
                0 <= i < p ==> pin_from(
                    f.params@,
                    known@,
                    k.items.linear,
                    (#[trigger] k.inputs@[i]).pin,
                ),
        decreases k.inputs@.len() - p,
    {
        if !check_pin_from(f, k, known, &k.inputs[p].pin) {
            return false;
        }
        p += 1;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|i: int|
                0 <= i < o ==> pin_from(
                    f.params@,
                    known@,
                    k.items.linear,
                    (#[trigger] k.outputs@[i]).pin,
                ),
        decreases k.outputs@.len() - o,
    {
        if !check_pin_from(f, k, known, &k.outputs[o].pin) {
            return false;
        }
        o += 1;
    }
    proof {
        reveal(pins_from);
    }
    true
}

/// `pin_from` for one pin.
fn check_pin_from(
    f: &FrameData,
    k: &ContractData,
    known: &Vec<AssertData>,
    p: &Option<PinData>,
) -> (r: bool)
    ensures
        r ==> pin_from(f.params@, known@, k.items.linear, *p),
{
    match p {
        None => true,
        Some(c) => check_dims_below(&c.count, 0) && check_pin_loaded(
            &f.params,
            known,
            &k.items.linear,
            c,
        ),
    }
}

/// A refusal of the contract that asks for more: the unit's own was refused before it. Its last
/// value is how many facts the unit was asked by, its own and the others, so that a reader looks
/// for a missing one among all of them.
fn refused_twice(e: Refusal, es: &[EventData]) -> (r: Refusal) {
    match e {
        Refusal::Failed { rule, cause, site, values } => {
            let mut values = values;
            if !es.is_empty() {
                values.push(es[0].int_pre.len() as i64);
            }
            Refusal::Failed { rule, cause, site, values }
        },
        other => other,
    }
}

/// How many of its parts the unit has, by which units of one kind are told.
fn kind_of(k: &ContractData) -> UnitKind {
    UnitKind {
        inputs: k.inputs.len(),
        outputs: k.outputs.len(),
        body: k.body.len(),
        events: k.events.len(),
    }
}

fn is_among(all: &[UnitKind], x: UnitKind) -> bool {
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        let y = all[i];
        if y.inputs == x.inputs && y.outputs == x.outputs && y.body == x.body && y.events
            == x.events {
            return true;
        }
        i += 1;
    }
    false
}

/// The check of a unit by the further facts that hold where it starts: whether there are any, and
/// the unit is taken by them.
fn check_unit_by_more<M: MoreFacts>(
    t: &UnitTables,
    d: &DeploymentData,
    at: (usize, usize),
    more: &M,
    asked: &mut StartAnswers,
    steps: &mut u64,
) -> (r: Result<bool, Refusal>)
    requires
        more.of() == *d && more.ready() && at.0 < d.plans@.len() && at.1
            < d.plans@[at.0 as int].units@.len(),
        d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
        *t.kinds == d.reference_graph.kinds && *t.frame == d.plans@[at.0 as int].frame,
    ensures
        r matches Ok(true) ==> unit_bound(*d, *t.nodes, *t.lens, at.0 as int, at.1 as int),
{
    proof {
        reveal(unit_bound);
    }
    let (q, u) = at;
    let x = &d.plans[q].units[u];
    let c = x.contract.0;
    let n = d.contracts.len();
    assert(c < n);
    let k = &d.contracts[c as usize];
    let Some(y) = more.more(q, u, steps)? else {
        return Ok(false);
    };
    if let Err(e) = check_unit(t, &y.k, &x.binding, unit_site(q, u, c), asked, steps) {
        return Err(refused_twice(e, y.k.events.as_slice()));
    }
    if !check_pins_from(t.frame, k, &y.known) {
        return Err(
            Refusal::Failed {
                rule: Rule::Bindings,
                cause: CAUSE_PIN_UNKNOWN,
                site: unit_site(q, u, c),
                values: Vec::new(),
            },
        );
    }
    proof {
        assert(asks_more(k.den(), y.k.den(), y.more@) && asked_by(k.den(), asserts_den(y.known@)))
            by {
            reveal(MoreAsked::stands);
        }
        assert(passed_by(
            tables_of(*d, *t.nodes, *t.lens),
            *t.frame,
            parts_of(*d, q as int, u as int),
            y.asked(),
        ));
    }
    Ok(true)
}

/// One unit: by its own contract, and where that does not carry it by what `more` says besides
/// (`refused_twice`).
fn check_unit_by<M: MoreFacts>(
    t: &UnitTables,
    d: &DeploymentData,
    at: (usize, usize),
    more: &M,
    asked: &mut StartAnswers,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        more.of() == *d && more.ready() && at.0 < d.plans@.len() && at.1
            < d.plans@[at.0 as int].units@.len(),
        d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
        *t.kinds == d.reference_graph.kinds && *t.frame == d.plans@[at.0 as int].frame,
    ensures
        r is Ok ==> unit_bound(*d, *t.nodes, *t.lens, at.0 as int, at.1 as int),
{
    proof {
        reveal(unit_bound);
    }
    let (q, u) = at;
    let x = &d.plans[q].units[u];
    let c = x.contract.0;
    let n = d.contracts.len();
    assert(c < n);
    let k = &d.contracts[c as usize];
    let kind = kind_of(k);
    let hinted = is_among(asked.more_first.as_slice(), kind);
    if hinted {
        // A no is not the last word: the unit is asked in the usual order then, which names why it
        // is refused.
        if let Ok(true) = check_unit_by_more(t, d, at, more, asked, steps) {
            return Ok(());
        }
    }
    let first = match check_unit(t, k, &x.binding, unit_site(q, u, c), asked, steps) {
        Ok(()) => return Ok(()),
        Err(e) => e,
    };
    if !check_unit_by_more(t, d, at, more, asked, steps)? {
        return Err(first);
    }
    if !hinted {
        asked.more_first.push(kind);
    }
    Ok(())
}

/// `unit_bound`, asked of each plan. A plan's units keep what they asked among themselves
/// (`StartAnswers`), and no plan waits for another's answers: on the served plans that costs up to
/// a quarter more work, and the longest plan alone bounds the time.
struct PlanBindings<'a, M> {
    d: &'a DeploymentData,
    ns: Arc<NodesData>,
    t: Arc<LensData>,
    /// What more a unit may be asked by.
    more: M,
}

/// The unit check on every unit of plan `q`.
#[allow(clippy::vec_init_then_push, reason = "Verus has no vec! literal; the refusal values are built by push")]
fn check_plan_bindings<M: MoreFacts>(
    d: &DeploymentData,
    ns: &NodesData,
    t: &LensData,
    more: &M,
    q: usize,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        more.of() == *d && more.ready(),
        q < d.plans@.len(),
    ensures
        r is Ok ==> forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> #[trigger] unit_bound(
                *d,
                *ns,
                *t,
                q as int,
                u,
            ),
{
    let mut asked = StartAnswers::new();
    let p = &d.plans[q];
    let nu = p.units.len();
    let mut u: usize = 0;
    while u < nu
        invariant
            more.of() == *d && more.ready(),
            q < d.plans@.len(),
            *p == d.plans@[q as int],
            nu == p.units@.len(),
            u <= nu,
            forall|u2: int| 0 <= u2 < u ==> #[trigger] unit_bound(*d, *ns, *t, q as int, u2),
        decreases nu - u,
    {
        let x = &p.units[u];
        let c = x.contract.0;
        if c >= d.contracts.len() as u64 {
            let mut values: Vec<i64> = Vec::new();
            values.push(c as i64);
            return Err(
                Refusal::Failed {
                    rule: Rule::InputBounds,
                    cause: CAUSE_NO_CONTRACT,
                    site: unit_site(q, u, c),
                    values,
                },
            );
        }
        let tables = UnitTables {
            nodes: ns,
            kinds: &d.reference_graph.kinds,
            lens: t,
            frame: &p.frame,
        };
        check_unit_by(&tables, d, (q, u), more, &mut asked, steps)?;
        u += 1;
    }
    Ok(())
}

impl<M: MoreFacts> PerPartCheck for PlanBindings<'_, M> {
    type Output = ();

    type Error = Refusal;

    closed spec fn askable(&self) -> bool {
        self.more.of() == *self.d && self.more.ready()
    }

    closed spec fn parts(&self) -> int {
        self.d.plans@.len() as int
    }

    closed spec fn answered(&self, p: int, yes: ()) -> bool {
        forall|u: int|
            0 <= u < self.d.plans@[p].units@.len() ==> #[trigger] unit_bound(
                *self.d,
                *self.ns,
                *self.t,
                p,
                u,
            )
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<(), Refusal>) {
        check_plan_bindings(self.d, &self.ns, &self.t, &self.more, p, steps)
    }
}

/// What the two pointers hold: a proof takes no value out of an `Arc` itself.
spec fn held(ns: Arc<NodesData>, t: Arc<LensData>) -> (NodesData, LensData) {
    (*ns, *t)
}

/// Every plan's yes is `units_bound`.
proof fn lemma_all_bound<M: MoreFacts>(all: PlanBindings<'_, M>, yeses: Seq<()>)
    requires
        all_answered(all, yeses),
    ensures
        units_bound(*all.d, *all.ns, *all.t),
{
    reveal(units_bound);
    assert forall|q: int, u: int|
        #![trigger unit_bound(*all.d, *all.ns, *all.t, q, u)]
        0 <= q < all.d.plans@.len() && 0 <= u < all.d.plans@[q].units@.len() implies unit_bound(
        *all.d,
        *all.ns,
        *all.t,
        q,
        u,
    ) by {
        reveal(all_answered);
        assert(all.answered(q, yeses[q]));
    }
}

/// **The unit check on every unit of every plan.** `ns` and `t` are the optimized graph's nodes and
/// lengths (`derive_expansions`), `more` says what more a unit may be asked by, and `hands` ask the
/// plans. Refuses a unit whose contract index is past `d.contracts` (`InputBounds`,
/// `CAUSE_NO_CONTRACT`, values: the index), and otherwise the first unit `check_unit` refuses, with
/// its own rule, cause and port. Adds the unit checks' steps. On Ok it gives the core's three
/// clauses and `units_alone_ok` (the lemmas below): the tables must be `derive_expansions`' own
/// (`derive_ok`).
pub fn check_static_bindings<'a, M: MoreFacts + Send + Sync + 'a, H: CheckExecutor<'a>>(
    d: &'a DeploymentData,
    (ns, t): (&Arc<NodesData>, &Arc<LensData>),
    more: M,
    hands: &H,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        more.of() == *d && more.ready(),
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), **ns, **t),
    ensures
        r is Ok ==> bodies_not_leaves(d.den()) && bindings_static_ok(d.den())
            && plans_have_contracts(d.den()) && units_alone_ok(d.den()),
{
    let question = PlanBindings { d, ns: Arc::clone(ns), t: Arc::clone(t), more };
    let ghost asked = question;
    let _yeses = hands.every(question, d.plans.len(), steps)?;
    let ghost (rows, lens) = held(*ns, *t);
    proof {
        lemma_all_bound(asked, _yeses@);
        lemma_bindings_static(*d, rows, lens);
        lemma_bodies_not_leaves(*d, rows, lens);
        lemma_plans_have_contracts(*d, rows, lens);
        lemma_units_alone(*d, rows, lens);
    }
    Ok(())
}

/// The optimized graph of the deployment's data is the graph `derive_expansions` listed: its nodes,
/// its op kinds and its lengths.
pub proof fn lemma_optimized_graph_tables(d: DeploymentData, ns: NodesData, t: LensData)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), ns, t),
    ensures
        optimized_graph(d.den()).nodes == ns.den(),
        optimized_graph(d.den()).kinds == kinds_den(d.reference_graph.kinds@),
        lens_table(optimized_graph(d.den()), t),
{
    reveal(derive_ok);
    reveal(GraphData::den);
    assert(optimized_graph(d.den()) == derive(d.reference_graph.den(), cert_den(d.cert@)));
    assert(d.reference_graph.den().kinds =~= kinds_den(d.reference_graph.kinds@));
}

/// Unit `u` of plan `q` in the core's terms: its contract and binding are the data's.
pub proof fn lemma_unit_den(d: DeploymentData, q: int, u: int)
    requires
        0 <= q < d.plans@.len(),
        0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
    ensures
        q < d.den().plans.len(),
        u < d.den().plans[q].units.len(),
        contract_of(d.den(), q as nat, u)
            == d.contracts@[d.plans@[q].units@[u].contract.0 as int].den(),
        plan_unit(d.den(), q as nat, u).binding == d.plans@[q].units@[u].binding.den(),
        d.den().plans[q].frame == d.plans@[q].frame.den(),
        d.den().plans[q].units[u].binding == d.plans@[q].units@[u].binding.den(),
        d.den().contracts.contains_key(d.den().plans[q].units[u].contract),
{
    reveal(PlanData::den);
    let x = d.plans@[q].units@[u];
    assert(d.den().plans[q] == d.plans@[q].den());
    assert(d.den().plans[q].units[u] == x.den());
    assert(x.den().contract == ContractId(x.contract.0 as nat));
}

/// One unit at one admitted record: bound right at its entry, its index words stable.
proof fn lemma_bound_at(
    d: DeploymentData,
    ns: NodesData,
    t: LensData,
    w: EvaluationContext,
    st: PlanInvocation,
    u: int,
)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), ns, t),
        units_bound(d, ns, t),
        w.operator_graph == optimized_graph(d.den()),
        invocation_shape_ok(d.den(), st),
        invocation_args_ok(d.den(), st),
        invocation_names_ok(w, d.den(), st),
        int_entry_holds(d.den(), st) && events_physical_ok(d.den(), st) && events_int_pre(
            d.den(),
            st,
        ),
        0 <= u < st.units.len(),
        all_int_pre(contract_of(d.den(), st.plan, u), st.units[u]),
    ensures
        binding_ok(
            w,
            contract_of(d.den(), st.plan, u),
            plan_unit(d.den(), st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
        ),
        words_stable(
            contract_of(d.den(), st.plan, u),
            plan_unit(d.den(), st.plan, u).binding,
            st.units[u],
        ),
{
    let dd = d.den();
    lemma_optimized_graph_tables(d, ns, t);
    let q = st.plan as int;
    lemma_plan_lens(d, q);
    let x = d.plans@[q].units@[u];
    reveal(units_bound);
    assert(unit_bound(d, ns, t, q, u));
    reveal(unit_bound);
    lemma_unit_den(d, q, u);
    let (parts, g) = (parts_of(d, q, u), tables_of(d, ns, t));
    let f = d.plans@[q].frame;
    if unit_static_ok(g.0, g.1, g.2, f, parts.k, parts.b) {
        lemma_unit_sound(w, dd, t, f, parts, st, u);
    } else {
        let y = choose|y: MoreAsked| #[trigger]
            y.stands(d, q, u) && passed_by(g, f, parts, y.asked());
        reveal(MoreAsked::stands);
        lemma_there(dd, st, u, y.more@);
        lemma_there(dd, st, u, asserts_den(y.known@));
        lemma_unit_sound_by(w, dd, (t, f), parts, y.asked(), st, u);
    }
}

/// **The unit checks give the core's static bindings.**
pub proof fn lemma_bindings_static(d: DeploymentData, ns: NodesData, t: LensData)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), ns, t),
        units_bound(d, ns, t),
    ensures
        bindings_static_ok(d.den()),
{
    let dd = d.den();
    assert forall|w: EvaluationContext, st: PlanInvocation, u: int|
        #![trigger invocation_names_ok(w, dd, st), st.units[u]]
        w.operator_graph == optimized_graph(dd) && step_graph_wf(w.step_graph)
            && invocation_shape_ok(dd, st) && invocation_args_ok(dd, st) && invocation_names_ok(
            w,
            dd,
            st,
        ) && int_entry_holds(dd, st) && events_physical_ok(dd, st) && events_int_pre(dd, st) && 0
            <= u < st.units.len() && all_int_pre(contract_of(dd, st.plan, u), st.units[u]) implies {
        &&& binding_ok(
            w,
            contract_of(dd, st.plan, u),
            plan_unit(dd, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
        )
        &&& words_stable(
            contract_of(dd, st.plan, u),
            plan_unit(dd, st.plan, u).binding,
            st.units[u],
        )
    } by {
        lemma_bound_at(d, ns, t, w, st, u);
    }
}

/// The core's plan and unit counts are the data's.
proof fn lemma_plan_lens(d: DeploymentData, q: int)
    ensures
        d.den().plans.len() == d.plans@.len(),
        0 <= q < d.plans@.len() ==> d.den().plans[q].units.len() == d.plans@[q].units@.len(),
{
    reveal(PlanData::den);
}

/// The unit's binding has the form of its own contract, and its operands follow the optimized
/// graph's edges, whatever it was asked by.
proof fn lemma_unit_formed(d: DeploymentData, ns: NodesData, t: LensData, q: int, u: int)
    requires
        unit_bound(d, ns, t, q, u),
    ensures
        shape_ok(parts_of(d, q, u).k.den(), parts_of(d, q, u).b.den()),
        graph_ok(
            ns.den(),
            kinds_den(d.reference_graph.kinds@),
            parts_of(d, q, u).k.den(),
            parts_of(d, q, u).b.den(),
        ),
{
    reveal(unit_bound);
    reveal(unit_static_ok);
    let (x, g) = (parts_of(d, q, u), tables_of(d, ns, t));
    let f = d.plans@[q].frame;
    if !unit_static_ok(g.0, g.1, g.2, f, x.k, x.b) {
        let y = choose|y: MoreAsked| #[trigger] y.stands(d, q, u) && passed_by(g, f, x, y.asked());
        lemma_form_back(g.0, g.1, x.k.den(), y.k.den(), x.b.den());
    }
}

/// **The unit checks give the core's body clause**: every body node a unit binds is a computed
/// optimized-graph node (`graph_ok` inside the unit check).
pub proof fn lemma_bodies_not_leaves(d: DeploymentData, ns: NodesData, t: LensData)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), ns, t),
        units_bound(d, ns, t),
    ensures
        bodies_not_leaves(d.den()),
{
    let dd = d.den();
    lemma_optimized_graph_tables(d, ns, t);
    reveal(units_bound);
    reveal(unit_bound);
    assert forall|q: int, u: int, bi: int|
        #![trigger dd.plans[q].units[u].binding.body_nodes[bi]]
        0 <= q < dd.plans.len() && 0 <= u < dd.plans[q].units.len() && 0 <= bi < contract_of(
            dd,
            q as nat,
            u,
        ).body.len() implies {
        let n = dd.plans[q].units[u].binding.body_nodes[bi];
        &&& optimized_graph(dd).nodes.contains_key(n)
        &&& optimized_graph(dd).kinds.contains_key(optimized_graph(dd).nodes[n].op)
        &&& !(optimized_graph(dd).kinds[optimized_graph(dd).nodes[n].op] is ClientInput)
        &&& !(optimized_graph(dd).kinds[optimized_graph(dd).nodes[n].op] is Weight)
    } by {
        lemma_plan_lens(d, q);
        let x = d.plans@[q].units@[u];
        assert(unit_bound(d, ns, t, q, u));
        lemma_unit_den(d, q, u);
        let (k, b) = (d.contracts@[x.contract.0 as int], x.binding);
        lemma_unit_formed(d, ns, t, q, u);
        reveal(graph_ok);
        reveal(body_ok);
        assert(graph_ok(ns.den(), kinds_den(d.reference_graph.kinds@), k.den(), b.den()));
        assert(body_ok(ns.den(), kinds_den(d.reference_graph.kinds@), k.den(), b.den(), bi));
    }
}

/// **Every unit names a contract the deployment has** (`plans_have_contracts`), from the same pass:
/// a unit whose contract index is past `d.contracts` is refused before its unit check.
pub proof fn lemma_plans_have_contracts(d: DeploymentData, ns: NodesData, t: LensData)
    requires
        units_bound(d, ns, t),
    ensures
        plans_have_contracts(d.den()),
{
    let dd = d.den();
    reveal(units_bound);
    assert forall|q: int, u: int|
        0 <= q < dd.plans.len() && 0 <= u
            < dd.plans[q].units.len() implies dd.contracts.contains_key(
        #[trigger] dd.plans[q].units[u].contract,
    ) by {
        lemma_plan_lens(d, q);
        assert(unit_bound(d, ns, t, q, u));
        reveal(unit_bound);
        lemma_unit_den(d, q, u);
    }
}

/// The member counts of a unit that passed with more facts than its own (`passed_by`), at a memory
/// where they hold too. The two contracts count the same members, and the same check gives them.
proof fn lemma_members_counted_by(
    d: Deployment,
    q: nat,
    g: (IMap<GraphNodeId, GraphNode>, IMap<OpId, OpKind>, LensData),
    f: FrameData,
    x: UnitParts,
    y: AskedContract,
    at: (Args, Mem),
)
    requires
        passed_by(g, f, x, y) && d.plans[q as int].frame == f.den() && args_ok(d, q, at.0),
        ints_hold(x.k.den().events[0].int_pre, at.1, at.0) && ints_hold(y.more, at.1, at.0),
    ensures
        unit_counted(x.k.den(), x.b.den(), at.0, at.1),
{
    let (args, m) = at;
    let (k, k2) = (x.k.den(), y.k.den());
    lemma_ints_joined(k.events[0].int_pre, y.more, m, args);
    lemma_members_counted(d, q, g, f, UnitParts { k: y.k, b: x.b }, args, m);
    lemma_counts_same(k, k2);
    reveal(same_kernel);
    reveal(unit_counted);
    assert(k2.inputs == k.inputs && item_count(m, args, k2) == item_count(m, args, k));
}

/// **The unit checks give `units_alone_ok`**, from the same pass.
proof fn lemma_units_alone(d: DeploymentData, ns: NodesData, t: LensData)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), ns, t),
        units_bound(d, ns, t),
    ensures
        units_alone_ok(d.den()),
{
    let dd = d.den();
    lemma_optimized_graph_tables(d, ns, t);
    reveal(units_alone_ok);
    assert forall|q: nat, u: int|
        q < dd.plans.len() && 0 <= u
            < dd.plans[q as int].units.len() implies #[trigger] unit_alone_ok(dd, q, u) by {
        lemma_plan_lens(d, q as int);
        assert(unit_bound(d, ns, t, q as int, u)) by {
            reveal(units_bound);
        }
        assert(d.plans@[q as int].units@[u].contract.0 < d.contracts@.len()) by {
            reveal(unit_bound);
        }
        lemma_unit_den(d, q as int, u);
        let (f, parts) = (d.plans@[q as int].frame, parts_of(d, q as int, u));
        let (k, g) = (contract_of(dd, q, u), tables_of(d, ns, t));
        lemma_unit_formed(d, ns, t, q as int, u);
        assert forall|st: PlanInvocation| #[trigger]
            invocation_shape_ok(dd, st) && invocation_args_ok(dd, st) && int_entry_holds(dd, st)
                && events_physical_ok(dd, st) && events_int_pre(dd, st) && st.plan == q && u
                < st.units.len() implies unit_counted(
            k,
            parts.b.den(),
            st.args,
            entry(st.units[u]),
        ) by {
            let (args, m) = (st.args, entry(st.units[u]));
            assert(args_ok(dd, q, args) && (k.events.len() > 0 ==> ints_hold(
                k.events[0].int_pre,
                m,
                args,
            ))) by {
                if k.events.len() > 0 {
                    assert(ints_hold(k.events[0].int_pre, st.units[u].events[0].m0, args));
                }
            }
            reveal(unit_bound);
            if unit_static_ok(g.0, g.1, g.2, f, parts.k, parts.b) {
                lemma_members_counted(dd, q, g, f, parts, args, m);
            } else {
                let y = choose|y: MoreAsked| #[trigger]
                    y.stands(d, q as int, u) && passed_by(g, f, parts, y.asked());
                assert(there(dd, q, u, y.more@)) by {
                    reveal(MoreAsked::stands);
                }
                lemma_there(dd, st, u, y.more@);
                lemma_members_counted_by(dd, q, g, f, parts, y.asked(), (args, m));
            }
        }
        reveal(unit_alone_ok);
    }
}

/// Unit `u` of plan `q` has its contract's form and follows the optimized graph's edges.
pub proof fn lemma_unit_form(d: Deployment, q: nat, u: int)
    requires
        units_alone_ok(d),
        q < d.plans.len(),
        0 <= u < d.plans[q as int].units.len(),
    ensures
        shape_ok(contract_of(d, q, u), plan_unit(d, q, u).binding),
        graph_ok(
            optimized_graph(d).nodes,
            optimized_graph(d).kinds,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
        ),
{
    reveal(units_alone_ok);
    assert(unit_alone_ok(d, q, u));
    reveal(unit_alone_ok);
}

/// Every member count of unit `u` is defined where the unit starts, in an invocation that ran as
/// its contracts say. A proof of `invocation_names_ok` can use this, for none of those premises
/// names a step.
pub proof fn lemma_unit_members(d: Deployment, st: PlanInvocation, u: int)
    requires
        units_alone_ok(d) && 0 <= u < st.units.len(),
        invocation_shape_ok(d, st) && invocation_args_ok(d, st) && int_entry_holds(d, st)
            && events_physical_ok(d, st) && events_int_pre(d, st),
    ensures
        ({
            let (k, m) = (contract_of(d, st.plan, u), entry(st.units[u]));
            &&& forall|i: int, p: int|
                0 <= i < item_count(m, st.args, k) && 0 <= p < k.inputs.len()
                    ==> #[trigger] members_defined(m, st.args, k.inputs[p], i)
            &&& forall|i: int, p: int|
                0 <= i < item_count(m, st.args, k) && 0 <= p < k.inputs.len()
                    ==> #[trigger] last_members(
                    m,
                    st.args,
                    k.inputs[p],
                    plan_unit(d, st.plan, u).binding.inputs[p],
                    i,
                )
        }),
{
    let q = st.plan;
    assert(q < d.plans.len() && u < d.plans[q as int].units.len());
    reveal(units_alone_ok);
    assert(unit_alone_ok(d, q, u));
    reveal(unit_alone_ok);
    assert(unit_counted(
        contract_of(d, q, u),
        plan_unit(d, q, u).binding,
        st.args,
        entry(st.units[u]),
    ));
    reveal(unit_counted);
}

} // verus!
