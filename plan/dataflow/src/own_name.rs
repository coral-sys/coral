//! Two names of one value: the row a step writes and the position it has in its request.
//!
//! A step stores the keys and values of its row `t` under the name `(-2, t)`: row `t` of this
//! step's record. Attention reads them back, and the next step's facts state them, under `(s, j)`:
//! position `j` of request `s`. The table of names is the run's, and nothing in a plan's data ties
//! the two. The run's own rule does (`execution::plan_verifier::invocation_names_ok`): the members
//! of an attention item are exactly the steps in the graph's window
//! (`execution::kernel_contract::members_exact`), and a window that starts at 0 ends with the
//! item's own step. So the last member of row `t`, which is named by the row's own position, is the
//! step that `t` names (`lemma_row_named`). A read through a window counts otherwise and ends at
//! the same step (`own_name_slid`). A read of the row's whole group does not end there: the unit's
//! query says the row's place then (`place_name`).
use coral_plan_ir::facts::*;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::lemma_const_at;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_points::*;
#[cfg(verus_keep_ghost)]
use crate::reach_values::{lemma_events_ran, link_at, link_holds, links_ok, mem_at};
use crate::reach_values::{NameLink, NameLinkData};
use coral_plan_units::read_check::*;
use coral_plan_units::bind_graph::node_at;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_graph_rewrites::derived::{LensData, NodesData};
#[cfg(verus_keep_ghost)]
use coral_graph_rewrites::derived::derive_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::static_bindings::lemma_optimized_graph_tables;
use crate::own_name_extended::*;
use crate::own_name_slid::check_port_links_in_window;
use crate::place_link::port_links_place;
#[cfg(verus_keep_ghost)]
use crate::place_name::lemma_place_links;
#[cfg(verus_keep_ghost)]
use crate::own_name_slid::lemma_window_links_at_unit;
use crate::values_src::contract_at;
#[cfg(verus_keep_ghost)]
use crate::values_src::{contracts_named, lemma_unit_den};
use coral_plan_units::unit_sound::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry; // `paged_read` has another one
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::{Env, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Coordinate `d`, as a term without words.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn dim_term(d: nat) -> Affine {
    Affine { linear: dims_lin(0, seq![(1, d)]), words: Seq::empty() }
}

/// The constant `c`, as a term without words.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn const_term(c: int) -> Affine {
    Affine { linear: lin_c(c), words: Seq::empty() }
}

/// What a link's check reads besides the plan: `ns` lists the derived graph's nodes, and the plan
/// data keep their bounds.
#[verifier::opaque]
pub open spec fn links_ready(d: DeploymentData, ns: NodesData) -> bool {
    optimized_graph(d.den()).nodes == ns.den() && input_bounds_ok(d)
}

/// `derive_expansions` lists the derived graph's nodes, and Rule::InputBounds gives the bounds.
pub proof fn lemma_links_ready(d: DeploymentData, ns: NodesData, t: LensData)
    requires
        derive_ok(d.reference_graph.den(), cert_den(d.cert@), ns, t),
        input_bounds_ok(d),
    ensures
        links_ready(d, ns),
{
    reveal(links_ready);
    lemma_optimized_graph_tables(d, ns, t);
}

/// The window takes each step from the reader's own step on back.
// verus-lint: allow(no-new-open-spec): two equations over a window
pub open spec fn from_own_step(w: DepWindow) -> bool {
    w.lo == 0 && w.pick is Each
}

/// The unit reads the pool as attention does, so that its last member is the row's own: its items
/// are named `(-2, t)`; port `p` is the paged read `x`, named `(s, j)` with `s` the row's request;
/// and argument `a` of body node `bi` reads that port over a window that starts at the item's own
/// step. Or `x` is the port with what the argument reads after it, the unit's own values up to the
/// row's, whose window may take the row's group too (`own_name_extended`). Every position has a row
/// of its own (`x.ends` is `None`): the last member of a read of blocks is the step that ends the
/// last closed block, and that is the row's own step only at a row that closes one.
#[verifier::opaque]
pub open spec fn reads_own(
    ns: IMap<GraphNodeId, GraphNode>,
    k: KernelContract,
    b: Binding,
    x: ReadForm,
    at: (int, int, int),
) -> bool {
    let (p, bi, a) = at;
    &&& b.item_group == const_term(-2) && b.item_index == dim_term(0)
    &&& 0 <= p < k.inputs.len() && x.ends is None
    &&& b.inputs[p].group == dim_term(3) && b.inputs[p].index == dim_term(1) && b.inputs[p].pin
        == k.inputs[p].pin
    &&& 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
    &&& ({
        ||| reads_up_to_row(k, x, at) && goes_on_to_own(ns[b.body_nodes[bi]].inputs[a].window)
        ||| x.port(k.inputs[p], k.items) && k.body[bi].args[a] == Operand::Input(p as nat)
            && from_own_step(ns[b.body_nodes[bi]].inputs[a].window)
    })
}

/// Row `t`'s name in the step's record, and its name by request `s` and its position there, are
/// keys of one step.
// verus-lint: allow(no-new-open-spec): the statement callers match on
pub open spec fn row_named(m: Mem, args: Args, names: Names, x: ReadForm, t: int, s: int) -> bool {
    let (row, pos) = (
        ItemKey { group: -2, index: t },
        ItemKey { group: s, index: x.own(m, args, t, s) - 1 },
    );
    names.contains_key(row) && names.contains_key(pos) && names[row] == names[pos]
}

/// Row `t` has a request, and `row_named` holds for it.
#[verifier::opaque]
pub open spec fn has_name(m: Mem, args: Args, names: Names, x: ReadForm, t: int) -> bool {
    exists|s: int| #[trigger] row_named(m, args, names, x, t, s) && x.request_of(m, args, t, s)
}

/// The last member of a window that starts at the item's own step is that step.
pub(crate) proof fn lemma_window_last(d: StepGraph, s: StepId, w: DepWindow)
    requires
        from_own_step(w),
        window_steps(d, s, w).len() >= 1,
    ensures
        window_steps(d, s, w).last() == s,
{
    let ws = window_steps(d, s, w);
    reveal_with_fuel(ancestor, 1);
    assert(ws[ws.len() - 1] == ancestor(d, s, w.edge, 0).unwrap());
}

/// **The last member of an item is the item's own step**, where the graph's window starts at 0.
pub proof fn lemma_last_member(h: Here, i: int, at: (int, int, int))
    requires
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, i, at.1, at.2),
        h.k.body[at.1].args[at.2] == Operand::Input(at.0 as nat),
        0 <= at.0,
        from_own_step(h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window),
        member_count(h.m, h.args, h.k.inputs[at.0], i) >= 1,
    ensures
        item_step(h.m, h.args, h.names, h.b, i) is Some,
        member_id(
            h.m,
            h.args,
            h.names,
            h.b.inputs[at.0],
            i,
            member_count(h.m, h.args, h.k.inputs[at.0], i) - 1,
        ) matches Some(id) && Some(id.step) == item_step(h.m, h.args, h.names, h.b, i),
{
    let (p, bi, a) = at;
    let s = item_step(h.m, h.args, h.names, h.b, i)->Some_0;
    let gi = h.w.operator_graph.nodes[h.b.body_nodes[bi]].inputs[a];
    let ws = window_steps(h.w.step_graph, s, gi.window);
    lemma_window_last(h.w.step_graph, s, gi.window);
    assert(member_id(h.m, h.args, h.names, h.b.inputs[p], i, ws.len() - 1) == Some(
        ValueId { step: ws[ws.len() - 1], node: gi.source },
    ));
}

/// The key of a member of the paged read: its request and its position.
pub(crate) proof fn lemma_member_key(m: Mem, args: Args, x: ReadForm, t: int, j: int)
    requires
        pinned_at(m, args, x.pin(), t) is Some,
    ensures
        pin_eval(m, args, pinned(x.pin()), seq![t, j], dim_term(3)) == pinned_at(
            m,
            args,
            x.pin(),
            t,
        ),
        pin_eval(m, args, pinned(x.pin()), seq![t, j], dim_term(1)) == Some(j),
{
    let s = pinned_at(m, args, x.pin(), t)->Some_0;
    let pt = pin_point(t, j, s);
    lemma_pinned(x.pin());
    reveal(pin_eval);
    reveal(affine_pinned);
    reveal(linear_pinned);
    lemma_dims_one(args, pt, 0, 1, 3);
    lemma_dims_one(args, pt, 0, 1, 1);
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 3)]));
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 1)]));
}

/// The key of an item: `(-2, t)`.
pub(crate) proof fn lemma_item_key(m: Mem, args: Args, t: int)
    ensures
        eval_affine(m, args, seq![t], const_term(-2)) == Some(-2int),
        eval_affine(m, args, seq![t], dim_term(0)) == Some(t),
{
    lemma_const_at(args, seq![t], -2);
    lemma_dims_one(args, seq![t], 0, 1, 0);
    lemma_no_words(m, args, seq![t], lin_c(-2));
    lemma_no_words(m, args, seq![t], dims_lin(0, seq![(1, 0)]));
}

/// **`(-2, t)` and `(s, position of t)` name one step**, for every row `t` of the step and its
/// request `s`.
pub proof fn lemma_row_named(h: Here, x: ReadForm, at: (int, int, int), t: int) -> (s: int)
    requires
        reads_own(h.w.operator_graph.nodes, h.k, h.b, x, at),
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2),
        x.held(h.m, h.args),
        0 <= t < x.live(h.args),
    ensures
        x.request_of(h.m, h.args, t, s),
        row_named(h.m, h.args, h.names, x, t, s),
{
    reveal(reads_own);
    let (m, args, p) = (h.m, h.args, at.0);
    let s = lemma_read_count(m, args, x, t);
    let n = x.own(m, args, t, s);
    if reads_up_to_row(h.k, x, at) && goes_on_to_own(
        h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window,
    ) {
        lemma_last_extended(h, x, at, t, s);
    } else {
        lemma_port_parts(x, h.k.inputs[p], h.k.items);
        assert(member_count(m, args, h.k.inputs[p], t) == n);
        lemma_last_member(h, t, at);
    }
    lemma_member_key(m, args, x, t, n - 1);
    lemma_item_key(m, args, t);
    s
}

/// The unit's items are the live rows.
pub(crate) proof fn lemma_live_items(h: Here, x: ReadForm, p: Port)
    requires
        x.port(p, h.k.items),
        x.held(h.m, h.args),
    ensures
        h.n() == x.live(h.args),
{
    reveal(ReadForm::port);
    lemma_held_params(h.m, h.args, x);
    lemma_param_at(h.args, Seq::empty(), 1, x.token_count_param as nat);
    lemma_no_words(h.m, h.args, Seq::empty(), scaled_param(1, x.token_count_param));
}

/// A run's unit whose plan data is `k` in a plan with frame `f`.
// verus-lint: allow(no-new-open-spec): the premises of the lemma below, named
pub open spec fn runs_unit(
    d: Deployment,
    st: PlanInvocation,
    u: int,
    k: ContractData,
    f: FrameData,
) -> bool {
    &&& 0 <= u < st.units.len() && contract_of(d, st.plan, u) == k.den() && k.events@.len() > 0
    &&& d.plans[st.plan as int].frame == f.den()
}

/// The paged read's facts hold at the unit's entry, in every run the rule of values admits.
pub(crate) proof fn lemma_held_at_unit(
    r: (EvaluationContext, PlanInvocation, Env),
    d: Deployment,
    u: int,
    x: ReadForm,
    kf: (ContractData, FrameData),
)
    requires
        reach_premises(d, r.0, r.1, r.2),
        reaching_defs_int_ok(d),
        runs_unit(d, r.1, u, kf.0, kf.1),
        x.facts(entry_facts(kf.0.events@), kf.1.params@),
    ensures
        x.held(entry(r.1.units[u]), r.1.args),
{
    let ((w, st, env), (k, f)) = (r, kf);
    lemma_events_ran(w, d, st, env);
    let e = k.events@[0];
    assert(contract_of(d, st.plan, u).events[0] == e.den() && contract_of(
        d,
        st.plan,
        u,
    ).events.len() == k.events@.len()) by {
        reveal(ContractData::den);
    }
    assert(e.den().int_pre =~= asserts_den(entry_facts(k.events@))) by {
        reveal(EventData::den);
    }
    assert(st.units[u].events.len() == k.events@.len());
    assert(ints_hold(e.den().int_pre, st.units[u].events[0].m0, st.args));
    lemma_frame_params(d, st.plan, st.args, f);
    lemma_read_held(entry(st.units[u]), st.args, x, entry_facts(k.events@), f.params@);
}

/// **At an attention unit of any run, each row's two names are one step.**
pub proof fn lemma_rows_named(
    r: (EvaluationContext, PlanInvocation, Env),
    d: Deployment,
    u: int,
    x: ReadForm,
    at: (int, int, int),
    kf: (ContractData, FrameData),
)
    requires
        reach_premises(d, r.0, r.1, r.2),
        reaching_defs_int_ok(d),
        runs_unit(d, r.1, u, kf.0, kf.1),
        x.facts(entry_facts(kf.0.events@), kf.1.params@),
        reads_own(
            r.0.operator_graph.nodes,
            contract_of(d, r.1.plan, u),
            plan_unit(d, r.1.plan, u).binding,
            x,
            at,
        ),
    ensures
        x.held(entry(r.1.units[u]), r.1.args),
        forall|t: int|
            0 <= t < x.live(r.1.args) ==> #[trigger] has_name(
                entry(r.1.units[u]),
                r.1.args,
                r.1.names,
                x,
                t,
            ),
{
    let (w, st, env) = r;
    lemma_held_at_unit(r, d, u, x, kf);
    let h = here(w, d, st, u);
    assert(h.m == entry(st.units[u]) && h.args == st.args && h.names == st.names);
    assert forall|t: int| 0 <= t < x.live(st.args) implies #[trigger] has_name(
        entry(st.units[u]),
        st.args,
        st.names,
        x,
        t,
    ) by {
        assert(members_exact(w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2)) by {
            reveal(reads_own);
            if reads_up_to_row(h.k, x, at) {
                lemma_extended_items(h, x, at);
            } else {
                lemma_live_items(h, x, h.k.inputs[at.0]);
            }
        }
        let s = lemma_row_named(h, x, at, t);
        assert(row_named(h.m, h.args, h.names, x, t, s));
        reveal(has_name);
    }
}

// ---------------------------------------------------------------- The link the value rule reads
/// The two keys of row `t` of request `s`, at the point `(t, s)` where `s` holds `t`: `(-2, t)`,
/// and `s` with the row's position `t + len[s] - T[s+1]`. The bounds and guards keep only live
/// rows, each at its own request: the link says nothing of a row past the live count.
// verus-lint: allow(no-new-open-spec): the link, compared whole
#[verifier::opaque]
pub open spec fn served_link(x: ReadForm) -> NameLink {
    let starts = |more: int| table(x.r.b, more, 1);
    NameLink {
        bounds: seq![scaled_param(1, x.token_count_param), scaled_param(1, x.r.s)],
        guards: seq![
            Affine { linear: dims_lin(0, seq![(1, 0)]), words: seq![(-1int, starts(0))] },
            Affine { linear: dims_lin(-1, seq![(-1, 0)]), words: seq![(1int, starts(1))] },
        ],
        from: (const_term(-2), dim_term(0)),
        to: (
            dim_term(1),
            Affine {
                linear: dims_lin(0, seq![(1, 0)]),
                words: seq![(1int, table(x.lens, 0, 1)), (-1int, starts(1))],
            },
        ),
    }
}

/// A point of the link is a live row and one of the step's requests.
proof fn lemma_link_box(m: Mem, args: Args, x: ReadForm, pt: Point)
    requires
        x.held(m, args),
        in_box(args, pt, 2, served_link(x).bounds),
    ensures
        pt.len() == 2,
        0 <= pt[0] < x.live(args) && 0 <= pt[1] < x.requests(args),
{
    reveal(served_link);
    let l = served_link(x);
    lemma_held_params(m, args, x);
    lemma_param_at(args, pt, 1, x.token_count_param as nat);
    lemma_param_at(args, pt, 1, x.r.s as nat);
    assert(eval_linear(args, pt, l.bounds[0]) == Some(x.live(args)));
    assert(eval_linear(args, pt, l.bounds[1]) == Some(x.requests(args)));
}

/// Where the link's guards hold, `s` is `t`'s request.
pub(crate) proof fn lemma_link_request(m: Mem, args: Args, x: ReadForm, pt: Point)
    requires
        x.held(m, args),
        in_box(args, pt, 2, served_link(x).bounds),
        guards_hold(m, args, pt, served_link(x).guards),
    ensures
        pt.len() == 2,
        0 <= pt[0] < x.live(args) && 0 <= pt[1] < x.requests(args),
        x.request_of(m, args, pt[0], pt[1]),
{
    hide(eval_affine);
    hide(word_value);
    lemma_link_box(m, args, x, pt);
    reveal(served_link);
    let l = served_link(x);
    lemma_token_guard(m, args, pt, 0, 1, -1, table(x.r.b, 0, 1));
    lemma_token_guard(m, args, pt, -1, -1, 1, table(x.r.b, 1, 1));
    lemma_table_at(m, args, pt, x.r.b, 0, 1);
    lemma_table_at(m, args, pt, x.r.b, 1, 1);
    lemma_guard_at(m, args, pt, l.guards, 0);
    lemma_guard_at(m, args, pt, l.guards, 1);
    // Each guard as it is read, and each entry as `request_of` names it.
    let (t, s) = (pt[0], pt[1]);
    assert(l.guards[0] == (Affine {
        linear: dims_lin(0, seq![(1, 0)]),
        words: seq![(-1int, table(x.r.b, 0, 1))],
    }));
    assert(l.guards[1] == (Affine {
        linear: dims_lin(-1, seq![(-1, 0)]),
        words: seq![(1int, table(x.r.b, 1, 1))],
    }));
    assert(s + 0 == s);
    assert(coral_plan_units::paged_read::entry(m, args, x.r.b, s) matches Some(a) && a <= t);
    assert(coral_plan_units::paged_read::entry(m, args, x.r.b, s + 1) matches Some(z) && t < z);
}

/// The link's second key at `(t, s)` is `s` and the row's own position.
pub(crate) proof fn lemma_link_keys(m: Mem, args: Args, x: ReadForm, pt: Point)
    requires
        x.held(m, args),
        pt.len() == 2,
        0 <= pt[1] < x.requests(args),
    ensures
        eval_affine(m, args, pt, const_term(-2)) == Some(-2int),
        eval_affine(m, args, pt, dim_term(0)) == Some(pt[0]),
        eval_affine(m, args, pt, dim_term(1)) == Some(pt[1]),
        eval_affine(m, args, pt, served_link(x).to.1) == Some(x.own(m, args, pt[0], pt[1]) - 1),
{
    hide(word_value);
    reveal(served_link);
    lemma_const_at(args, pt, -2);
    lemma_dims_one(args, pt, 0, 1, 0);
    lemma_dims_one(args, pt, 0, 1, 1);
    lemma_no_words(m, args, pt, lin_c(-2));
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 0)]));
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 1)]));
    lemma_length(m, args, x, pt[1]);
    lemma_table_at(m, args, pt, x.lens, 0, 1);
    lemma_table_at(m, args, pt, x.r.b, 1, 1);
    lemma_two_words(
        m,
        args,
        pt,
        dims_lin(0, seq![(1, 0)]),
        (1, -1),
        (table(x.lens, 0, 1), table(x.r.b, 1, 1)),
    );
}

/// Where every live row has its name, the link holds.
pub(crate) proof fn lemma_served_link(m: Mem, args: Args, names: Names, x: ReadForm)
    requires
        x.held(m, args),
        forall|t: int| 0 <= t < x.live(args) ==> #[trigger] has_name(m, args, names, x, t),
    ensures
        link_holds(served_link(x), m, args, names),
{
    reveal(served_link);
    let l = served_link(x);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, l.bounds.len(), l.bounds) && guards_hold(
            m,
            args,
            pt,
            l.guards,
        ) implies link_at(l, m, args, names, pt) by {
        lemma_link_request(m, args, x, pt);
        lemma_link_keys(m, args, x, pt);
        let (t, s) = (pt[0], pt[1]);
        assert(has_name(m, args, names, x, t));
        reveal(has_name);
        let s2 = choose|s2: int| #[trigger]
            row_named(m, args, names, x, t, s2) && x.request_of(m, args, t, s2);
        lemma_one_request(m, args, x, t, s, s2);
        reveal(link_at);
    }
    reveal(link_holds);
}

/// **The link holds at an attention unit of every record of the plan.**
pub proof fn lemma_links_at_unit(
    d: Deployment,
    q: nat,
    u: int,
    x: ReadForm,
    at: (int, int, int),
    kf: (ContractData, FrameData),
)
    requires
        reaching_defs_int_ok(d),
        0 <= u < d.plans[q as int].units.len(),
        contract_of(d, q, u) == kf.0.den() && kf.0.events@.len() > 0,
        d.plans[q as int].frame == kf.1.den(),
        x.facts(entry_facts(kf.0.events@), kf.1.params@),
        reads_own(
            optimized_graph(d).nodes,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            x,
            at,
        ),
    ensures
        links_ok(d, q, u, served_link(x)),
{
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies link_holds(
        served_link(x),
        mem_at(st, u),
        st.args,
        st.names,
    ) by {
        lemma_rows_named((w, st, env), d, u, x, at, kf);
        lemma_served_link(entry(st.units[u]), st.args, st.names, x);
        reveal(mem_at);
    }
    reveal(links_ok);
}

// ---------------------------------------------------------------- The check
pub(crate) fn const_is(a: &AffineData, c: i64) -> (r: bool)
    ensures
        r ==> a.den() == const_term(c as int),
{
    if !a.words.is_empty() || !check_is_constant_linear(&a.linear, c as i128) {
        return false;
    }
    assert(a.den().words =~= Seq::empty());
    true
}

pub(crate) fn dim_is(a: &AffineData, d: u64) -> (r: bool)
    ensures
        r ==> a.den() == dim_term(d as nat),
{
    if !a.words.is_empty() || !dim_term_is(&a.linear, 0, 1, d) {
        return false;
    }
    assert(a.den().words =~= Seq::empty());
    true
}

/// `c + k * t + kw * T[s + more]`, at the point `(t, s)`.
fn start_guard_is(a: &AffineData, ck: (i64, i64), kw: i64, b: TableAt, more: i64) -> (r: bool)
    ensures
        r ==> a.den() == (Affine {
            linear: dims_lin(ck.0 as int, seq![(ck.1 as int, 0)]),
            words: seq![(kw as int, table(b, more as int, 1))],
        }),
{
    if a.words.len() != 1 || a.words[0].0 != kw || !table_is(&a.words[0].1, b, more, 1)
        || !dim_term_is(&a.linear, ck.0, ck.1, 0) {
        return false;
    }
    assert(a.den().words =~= seq![(kw as int, table(b, more as int, 1))]);
    true
}

/// `l` is the link of the read `x`.
pub(crate) fn link_is(l: &NameLinkData, x: &PagedReadData) -> (r: bool)
    ensures
        r ==> l.den() == served_link(x.form()),
{
    if l.bounds.len() != 2 || l.guards.len() != 2 {
        return false;
    }
    match (param_of(&l.bounds[0]), param_of(&l.bounds[1])) {
        (Some(n), Some(s)) if n == x.token_count_param && s == x.s => {},
        _ => return false,
    }
    let to = &l.to.1;
    if !start_guard_is(&l.guards[0], (0, 1), -1, x.b, 0) || !start_guard_is(
        &l.guards[1],
        (-1, -1),
        1,
        x.b,
        1,
    ) || !const_is(&l.from.0, -2) || !dim_is(&l.from.1, 0) || !dim_is(&l.to.0, 1) || to.words.len()
        != 2 || to.words[0].0 != 1 || to.words[1].0 != -1 || !dim_term_is(&to.linear, 0, 1, 0)
        || !table_is(&to.words[0].1, x.lens, 0, 1) || !table_is(&to.words[1].1, x.b, 1, 1) {
        return false;
    }
    proof {
        reveal(served_link);
        let y = served_link(x.form());
        assert(l.den().bounds =~= y.bounds);
        assert(l.den().guards =~= y.guards);
        assert(to.den().words =~= y.to.1.words);
        assert(to.den() == y.to.1);
    }
    true
}

/// An argument of a body node that is port `p`, over a window that starts at the item's own step.
pub(crate) fn own_arg(
    ns: &NodesData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    steps: &mut u64,
) -> (r: Option<(usize, usize)>)
    ensures
        r matches Some((bi, a)) ==> bi < k.den().body.len() && a
            < k.den().body[bi as int].args.len() && k.den().body[bi as int].args[a as int]
            == Operand::Input(p as nat) && from_own_step(
            ns.den()[b.den().body_nodes[bi as int]].inputs[a as int].window,
        ),
{
    proof {
        reveal(ContractData::den);
    }
    let mut bi: usize = 0;
    // No invariant: each return proves its facts from the operation it stands at.
    while bi < k.body.len() && bi < b.body_nodes.len()
        decreases k.body@.len() - bi,
    {
        if let Some(n) = node_at(ns, &b.body_nodes[bi]) {
            let args = &k.body[bi].args;
            let mut a: usize = 0;
            while a < args.len() && a < n.inputs.len()
                invariant
                    bi < k.body@.len() && bi < b.body_nodes@.len(),
                    args == &k.body@[bi as int].args,
                    n.den() == ns.den()[b.body_nodes@[bi as int].den()],
                decreases args@.len() - a,
            {
                proof {
                    reveal(ContractData::den);
                }
                *steps = steps.saturating_add(1);
                if n.inputs[a].lo == 0 && n.inputs[a].pick.is_each()
                    && matches!(args[a], OperandData::Input(x) if x == p as u64) {
                    assert(k.den().body[bi as int] == k.body@[bi as int].den());
                    assert(k.den().body[bi as int].args[a as int] == args@[a as int].den());
                    assert(n.den().inputs[a as int] == n.inputs@[a as int].den());
                    assert(b.den().body_nodes[bi as int] == b.body_nodes@[bi as int].den());
                    return Some((bi, a));
                }
                a += 1;
            }
        }
        bi += 1;
    }
    None
}

/// The unit's items are named `(-2, t)`, and port `p`'s members `(s, j)` at the request that the
/// port's pin finds.
// verus-lint: allow(no-new-open-spec): the names' half of `reads_own`, on the plan data
pub open spec fn names_own(k: ContractData, b: BindingData, p: int) -> bool {
    &&& b.item_group.den() == const_term(-2) && b.item_index.den() == dim_term(0)
    &&& b.inputs@[p].group.den() == dim_term(3) && b.inputs@[p].index.den() == dim_term(1)
    &&& b.inputs@[p].den().pin == k.inputs@[p].den().pin
}

pub(crate) fn check_names_own(k: &ContractData, b: &BindingData, p: usize) -> (r: bool)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
    ensures
        r ==> names_own(*k, *b, p as int),
{
    let (q, t) = (&k.inputs[p], &b.inputs[p]);
    let same = match (&q.pin, &t.pin) {
        (Some(y), Some(z)) => q.view.guards.len() == 5 && q.view.bounds.len() == 6 && pin_is(
            y,
            &q.view,
        ) && pin_is(z, &q.view),
        _ => false,
    };
    same && const_is(&b.item_group, -2) && dim_is(&b.item_index, 0) && dim_is(&t.group, 3)
        && dim_is(&t.index, 1)
}

/// `reads_own`, from what the check finds in the plan data.
proof fn lemma_reads_own(
    ns: IMap<GraphNodeId, GraphNode>,
    k: ContractData,
    b: BindingData,
    x: ReadForm,
    at: (int, int, int),
)
    requires
        0 <= at.0 < k.inputs@.len() && at.0 < b.inputs@.len(),
        names_own(k, b, at.0),
        x.ends is None,
        x.port(k.inputs@[at.0].den(), k.items.den()),
        0 <= at.1 < k.den().body.len() && 0 <= at.2 < k.den().body[at.1].args.len(),
        k.den().body[at.1].args[at.2] == Operand::Input(at.0 as nat),
        from_own_step(ns[b.den().body_nodes[at.1]].inputs[at.2].window),
    ensures
        reads_own(ns, k.den(), b.den(), x, at),
{
    let p = at.0;
    assert(k.den().inputs.len() == k.inputs@.len() && k.den().inputs[p] == k.inputs@[p].den()
        && k.den().items == k.items.den()) by {
        reveal(ContractData::den);
    }
    assert(b.den().inputs[p] == b.inputs@[p].den());
    reveal(reads_own);
}

/// Port `p` of the unit reads the pool as attention does and `l` is its link: the read's form, and
/// the body node and argument that read it.
fn port_links(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    f: &FrameData,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: Option<(PagedReadData, (usize, usize))>)
    requires
        p < kb.0.inputs@.len() && p < kb.1.inputs@.len(),
        kb.0.events@.len() > 0,
    ensures
        r matches Some((x, at)) ==> {
            &&& l.den() == served_link(x.form()) && x.form().facts(
                entry_facts(kb.0.events@),
                f.params@,
            )
            &&& reads_own(
                ns.den(),
                kb.0.den(),
                kb.1.den(),
                x.form(),
                (p as int, at.0 as int, at.1 as int),
            )
        },
{
    let (k, b) = kb;
    let pre = &k.events[0].int_pre;
    if let Some((x, (bi, a))) = find_read_up_to_row(ns, kb, p, pre, &f.params, steps) {
        if x.ends.is_some() || !check_names_own(k, b, p) || !link_is(l, &x) {
            return None;
        }
        proof {
            reveal(ContractData::den);
            assert(b.den().inputs[p as int] == b.inputs@[p as int].den());
            reveal(reads_own);
        }
        return Some((x, (bi, a)));
    }
    let x = match find_read(&k.inputs[p], &k.items, pre, &f.params, steps) {
        Ok(x) => x,
        Err(_) => return None,
    };
    if x.ends.is_some() || !check_names_own(k, b, p) || !link_is(l, &x) {
        return None;
    }
    let (bi, a) = own_arg(ns, k, b, p, steps)?;
    proof {
        lemma_reads_own(ns.den(), *k, *b, x.form(), (p as int, bi as int, a as int));
    }
    Some((x, (bi, a)))
}

/// **The check of a name link before an attention unit**, sound (`links_ok`): unit `c` reads the
/// pool as attention does, whole, behind a window or with the reader's whole group, and `l` is that
/// read's link. `ns` lists the optimized graph's nodes.
pub fn link_at_unit_x(
    d: &DeploymentData,
    ns: &NodesData,
    q: usize,
    c: usize,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len(),
        c < d.plans@[q as int].units@.len(),
        contracts_named(*d, q as int),
        links_ready(*d, *ns),
    ensures
        r && reaching_defs_int_ok(d.den()) ==> links_ok(d.den(), q as nat, c as int, l.den()),
{
    let u = &d.plans[q].units[c];
    let (k, b, f) = (contract_at(d, q, c), &u.binding, &d.plans[q].frame);
    if k.events.is_empty() {
        return false;
    }
    proof {
        lemma_unit_den(*d, q as nat, c as int);
    }
    let mut p: usize = 0;
    while p < k.inputs.len() && p < b.inputs.len()
        invariant
            q < d.plans@.len(),
            c < d.plans@[q as int].units@.len(),
            *u == d.plans@[q as int].units@[c as int],
            *b == u.binding && *f == d.plans@[q as int].frame,
            k.events@.len() > 0,
            links_ready(*d, *ns),
            contract_of(d.den(), q as nat, c as int) == k.den() && plan_unit(
                d.den(),
                q as nat,
                c as int,
            ).binding == b.den(),
            d.den().plans[q as int].units.len() == d.plans@[q as int].units@.len()
                && d.den().plans[q as int].frame == f.den(),
        decreases k.inputs@.len() - p,
    {
        if let Some((x, at)) = port_links(ns, (k, b), p, f, l, steps) {
            proof {
                if reaching_defs_int_ok(d.den()) {
                    let y = (p as int, at.0 as int, at.1 as int);
                    reveal(links_ready);
                    lemma_links_at_unit(d.den(), q as nat, c as int, x.form(), y, (*k, *f));
                }
            }
            return true;
        }
        if let Some((x, at)) = check_port_links_in_window(ns, (k, b), p, f, l, steps) {
            proof {
                if reaching_defs_int_ok(d.den()) {
                    reveal(links_ready);
                    lemma_window_links_at_unit(
                        d.den(),
                        q as nat,
                        c as int,
                        x@,
                        (p as int, at.0 as int, at.1 as int),
                        (*k, *f),
                    );
                }
            }
            return true;
        }
        if let Some((x, w, at)) = port_links_place(ns, (k, b), p, f, l, steps) {
            proof {
                if reaching_defs_int_ok(d.den()) {
                    reveal(links_ready);
                    lemma_place_links(
                        d.den(),
                        q as nat,
                        c as int,
                        (x.form(), w),
                        (p as int, at.0 as int, at.1 as int),
                        (*k, *f),
                    );
                }
            }
            return true;
        }
        p += 1;
    }
    false
}

} // verus!
