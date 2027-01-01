//! The two names of a row, at a read through a window.
//!
//! `own_name` ties the name `(-2, t)` of token row `t` to its request and position by the last
//! member of the row's attention item, which is the item's own step. Behind a window member `j` is
//! position `low[t] + j`, and a row has `own - low[t]` members, for `own` its position plus one
//! (`coral-plan-units`' `lemma_window_read_count`). So the last member is again the row's own
//! position, and the link is the one of the whole read.
//!
//! A unit that stores the step's rows itself has no port that ends at the row, and an operand goes
//! on from the port up to there (`own_name_extended`). The two together are the same read, so the
//! same is said of them.
use crate::own_name::*;
use crate::own_name_extended::*;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_aff_w1;
#[cfg(verus_keep_ghost)]
use crate::reach_values::{lemma_events_ran, links_ok, mem_at};
use crate::reach_values::NameLinkData;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_check::*;
use coral_plan_units::read_points::*;
use coral_plan_units::window_read_check::{find_window_read, WindowReadData};
use coral_plan_units::window_read::*;
use coral_plan_units::unit_sound::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::entry; // `paged_read` has another one
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::{Env, EvaluationContext};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The unit reads the pool through a window, and its last member is the row's own: its items are
/// named `(-2, t)`; port `p` is the read `x`, whose members are named by the row's request and
/// position; and argument `a` of body node `bi` reads that port over a window that starts at the
/// item's own step. Or `x` is the port with what the argument reads after it, the unit's own values
/// up to the row's, whose window may take the row's group too (`own_name_extended`).
#[verifier::opaque]
pub open spec fn reads_own_slid(
    ns: IMap<GraphNodeId, GraphNode>,
    k: KernelContract,
    b: Binding,
    x: WindowReadForm,
    at: (int, int, int),
) -> bool {
    let (p, bi, a) = at;
    &&& b.item_group == const_term(-2) && b.item_index == dim_term(0)
    &&& 0 <= p < k.inputs.len() && b.inputs[p].group == dim_term(3)
    &&& 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
    &&& ({
        ||| reads_slid_up_to_row(k, b, x, at) && goes_on_to_own(
            ns[b.body_nodes[bi]].inputs[a].window,
        )
        ||| x.port(k.inputs[p], b.inputs[p], k.items) && k.body[bi].args[a] == Operand::Input(
            p as nat,
        ) && from_own_step(ns[b.body_nodes[bi]].inputs[a].window)
    })
}

/// The key of a member: its request, and the row's first position plus the member's number.
pub(crate) proof fn lemma_window_member_key(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    t: int,
    j: int,
    y: int,
)
    requires
        pinned_at(m, args, x.f.pin(), t) is Some,
        coral_plan_units::paged_read::entry(m, args, x.low, t) == Some(y),
    ensures
        pin_eval(m, args, pinned(x.f.pin()), seq![t, j], dim_term(3)) == pinned_at(
            m,
            args,
            x.f.pin(),
            t,
        ),
        pin_eval(m, args, pinned(x.f.pin()), seq![t, j], x.position()) == Some(y + j),
{
    let pt = pin_point(t, j, pinned_at(m, args, x.f.pin(), t)->Some_0);
    let low = table(x.low, 0, 0);
    lemma_pinned(x.f.pin());
    lemma_dims_one(args, pt, 0, 1, 3);
    lemma_dims_one(args, pt, 0, 1, 1);
    lemma_no_words(m, args, pt, dims_lin(0, seq![(1, 3)]));
    lemma_table_at(m, args, pt, x.low, 0, 0);
    lemma_aff_w1(m, args, pt, dims_lin(0, seq![(1, 1)]), (1, low));
    assert(x.position().words =~= seq![(1int, low)]);
    assert(affine_pinned(dim_term(3), 2) && affine_pinned(x.position(), 2)) by {
        reveal(affine_pinned);
        reveal(linear_pinned);
        assert(x.position().words[0].1 == low);
    }
    reveal(pin_eval);
}

/// What `lemma_slid_row_named` reads of the unit: its two names, the port's count and pin, and the
/// operand over a window that starts at the item's own step.
proof fn lemma_slid_parts(
    ns: IMap<GraphNodeId, GraphNode>,
    k: KernelContract,
    b: Binding,
    x: WindowReadForm,
    at: (int, int, int),
)
    requires
        reads_own_slid(ns, k, b, x, at),
    ensures
        b.item_group == const_term(-2) && b.item_index == dim_term(0) && b.inputs[at.0].group
            == dim_term(3) && b.inputs[at.0].index == x.position(),
        b.inputs[at.0].pin == pinned(x.f.pin()),
        0 <= at.0 && x.window >= 1,
        reads_slid_up_to_row(k, b, x, at) && goes_on_to_own(
            ns[b.body_nodes[at.1]].inputs[at.2].window,
        ) || k.inputs[at.0].members == x.count() && k.inputs[at.0].pin == pinned(x.f.pin())
            && k.body[at.1].args[at.2] == Operand::Input(at.0 as nat) && from_own_step(
            ns[b.body_nodes[at.1]].inputs[at.2].window,
        ),
{
    reveal(reads_own_slid);
    reveal(reads_slid_up_to_row);
    reveal(WindowReadForm::port);
}

/// Row `t`'s request `r.0` and the number `r.1` of its members: they end at the row's own position.
pub(crate) proof fn lemma_window_members(m: Mem, args: Args, x: WindowReadForm, t: int) -> (r: (
    int,
    int,
))
    requires
        x.held(m, args),
        x.window >= 1,
        0 <= t < x.f.live(args),
    ensures
        x.f.request_of(m, args, t, r.0) && pinned_at(m, args, x.f.pin(), t) == Some(r.0),
        r.1 >= 1 && pin_eval(m, args, pinned(x.f.pin()), seq![t], x.count()) == Some(r.1),
        coral_plan_units::paged_read::entry(m, args, x.low, t) == Some(
            x.f.own(m, args, t, r.0) - r.1,
        ),
{
    let s = lemma_window_read_count(m, args, x, t);
    lemma_words_there(m, args, x, t, s);
    (s, x.f.own(m, args, t, s) - x.low_of(m, args, t))
}

/// A row's own step and the step that a member names are one step under two keys.
proof fn lemma_keys_of_one_step(
    m: Mem,
    args: Args,
    names: Names,
    b: Binding,
    target: TargetName,
    at: (int, int),
    key: ItemKey,
)
    requires
        eval_affine(m, args, seq![at.0], b.item_group) == Some(-2int) && eval_affine(
            m,
            args,
            seq![at.0],
            b.item_index,
        ) == Some(at.0),
        pin_eval(m, args, target.pin, seq![at.0, at.1], target.group) == Some(key.group),
        pin_eval(m, args, target.pin, seq![at.0, at.1], target.index) == Some(key.index),
        item_step(m, args, names, b, at.0) is Some,
        member_id(m, args, names, target, at.0, at.1) matches Some(id) && Some(id.step)
            == item_step(m, args, names, b, at.0),
    ensures
        names.contains_key(ItemKey { group: -2, index: at.0 }) && names.contains_key(key) && names[(
        ItemKey { group: -2, index: at.0 })] == names[key],
{
}

/// The key that the last member of row `t` names, by its two terms.
proof fn lemma_slid_last_key(
    m: Mem,
    args: Args,
    x: WindowReadForm,
    target: TargetName,
    t: int,
    n: int,
    y: int,
)
    requires
        target.group == dim_term(3) && target.index == x.position() && target.pin == pinned(
            x.f.pin(),
        ),
        pinned_at(m, args, x.f.pin(), t) is Some,
        coral_plan_units::paged_read::entry(m, args, x.low, t) == Some(y),
    ensures
        pin_eval(m, args, target.pin, seq![t, n - 1], target.group) == pinned_at(
            m,
            args,
            x.f.pin(),
            t,
        ),
        pin_eval(m, args, target.pin, seq![t, n - 1], target.index) == Some(y + n - 1),
{
    lemma_window_member_key(m, args, x, t, n - 1, y);
}

/// The last member of row `t` is of the row's own step.
proof fn lemma_slid_last_step(h: Here, at: (int, int, int), t: int, n: int)
    requires
        0 <= at.0 && h.k.body[at.1].args[at.2] == Operand::Input(at.0 as nat),
        from_own_step(h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window),
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2),
        n >= 1 && pin_eval(h.m, h.args, h.k.inputs[at.0].pin, seq![t], h.k.inputs[at.0].members)
            == Some(n),
    ensures
        item_step(h.m, h.args, h.names, h.b, t) is Some,
        member_id(h.m, h.args, h.names, h.b.inputs[at.0], t, n - 1) matches Some(id) && Some(
            id.step,
        ) == item_step(h.m, h.args, h.names, h.b, t),
{
    assert(member_count(h.m, h.args, h.k.inputs[at.0], t) == n);
    lemma_last_member(h, t, at);
}

/// The last of row `t`'s `r.1` members, which end at the row's own position, is the row's own step.
proof fn lemma_slid_last_named(
    h: Here,
    x: WindowReadForm,
    at: (int, int, int),
    t: int,
    r: (int, int),
)
    requires
        h.b.item_group == const_term(-2) && h.b.item_index == dim_term(0) && h.b.inputs[at.0].group
            == dim_term(3) && h.b.inputs[at.0].index == x.position(),
        h.b.inputs[at.0].pin == pinned(x.f.pin()),
        item_step(h.m, h.args, h.names, h.b, t) is Some,
        member_id(h.m, h.args, h.names, h.b.inputs[at.0], t, r.1 - 1) matches Some(id) && Some(
            id.step,
        ) == item_step(h.m, h.args, h.names, h.b, t),
        pinned_at(h.m, h.args, x.f.pin(), t) == Some(r.0),
        coral_plan_units::paged_read::entry(h.m, h.args, x.low, t) == Some(
            x.f.own(h.m, h.args, t, r.0) - r.1,
        ),
    ensures
        row_named(h.m, h.args, h.names, x.f, t, r.0),
{
    let (s, n) = r;
    let own = x.f.own(h.m, h.args, t, s);
    let (target, key) = (h.b.inputs[at.0], ItemKey { group: s, index: own - 1 });
    assert(pin_eval(h.m, h.args, target.pin, seq![t, n - 1], target.group) == Some(key.group)
        && pin_eval(h.m, h.args, target.pin, seq![t, n - 1], target.index) == Some(key.index)) by {
        lemma_slid_last_key(h.m, h.args, x, target, t, n, own - n);
    }
    assert(eval_affine(h.m, h.args, seq![t], h.b.item_group) == Some(-2int) && eval_affine(
        h.m,
        h.args,
        seq![t],
        h.b.item_index,
    ) == Some(t)) by {
        lemma_item_key(h.m, h.args, t);
    }
    lemma_keys_of_one_step(h.m, h.args, h.names, h.b, target, (t, n - 1), key);
}

/// **`(-2, t)` and `(s, position of t)` name one step** at a read through a window, for every row
/// `t` of the step and its request `s`.
pub proof fn lemma_slid_row_named(h: Here, x: WindowReadForm, at: (int, int, int), t: int) -> (s:
    int)
    requires
        reads_own_slid(h.w.operator_graph.nodes, h.k, h.b, x, at),
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2),
        x.held(h.m, h.args),
        0 <= t < x.f.live(h.args),
    ensures
        x.f.request_of(h.m, h.args, t, s),
        row_named(h.m, h.args, h.names, x.f, t, s),
{
    lemma_slid_parts(h.w.operator_graph.nodes, h.k, h.b, x, at);
    let r = lemma_window_members(h.m, h.args, x, t);
    if reads_slid_up_to_row(h.k, h.b, x, at) && goes_on_to_own(
        h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window,
    ) {
        lemma_last_slid_extended(h, x, at, t, r.1);
    } else {
        lemma_slid_last_step(h, at, t, r.1);
    }
    lemma_slid_last_named(h, x, at, t, r);
    r.0
}

/// The unit's items are the live rows.
proof fn lemma_slid_live_items(h: Here, x: WindowReadForm, at: (int, int, int))
    requires
        reads_own_slid(h.w.operator_graph.nodes, h.k, h.b, x, at),
        x.held(h.m, h.args),
    ensures
        h.n() == x.f.live(h.args),
{
    reveal(reads_own_slid);
    reveal(reads_slid_up_to_row);
    reveal(WindowReadForm::port);
    reveal(WindowReadForm::shape);
    reveal(WindowReadForm::held);
    lemma_held_params(h.m, h.args, x.f);
    lemma_param_at(h.args, Seq::empty(), 1, x.f.token_count_param as nat);
    lemma_no_words(h.m, h.args, Seq::empty(), scaled_param(1, x.f.token_count_param));
}

/// The read's facts hold at the unit's entry, in every run that the rule of values admits.
pub(crate) proof fn lemma_window_held_at_unit(
    r: (EvaluationContext, PlanInvocation, Env),
    d: Deployment,
    u: int,
    x: WindowReadForm,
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
    lemma_window_read_held(entry(st.units[u]), st.args, x, entry_facts(k.events@), f.params@);
}

/// **The link holds at a unit that reads through a window, in every record of the plan.**
pub proof fn lemma_window_links_at_unit(
    d: Deployment,
    q: nat,
    u: int,
    x: WindowReadForm,
    at: (int, int, int),
    kf: (ContractData, FrameData),
)
    requires
        reaching_defs_int_ok(d),
        0 <= u < d.plans[q as int].units.len(),
        contract_of(d, q, u) == kf.0.den() && kf.0.events@.len() > 0,
        d.plans[q as int].frame == kf.1.den(),
        x.facts(entry_facts(kf.0.events@), kf.1.params@),
        reads_own_slid(
            optimized_graph(d).nodes,
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            x,
            at,
        ),
    ensures
        links_ok(d, q, u, served_link(x.f)),
{
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && st.plan == q implies crate::reach_values::link_holds(
        served_link(x.f),
        mem_at(st, u),
        st.args,
        st.names,
    ) by {
        lemma_window_held_at_unit((w, st, env), d, u, x, kf);
        let h = here(w, d, st, u);
        assert(h.m == entry(st.units[u]) && h.args == st.args && h.names == st.names);
        assert(x.f.held(h.m, h.args)) by {
            reveal(WindowReadForm::held);
        }
        assert forall|t: int| 0 <= t < x.f.live(st.args) implies #[trigger] has_name(
            h.m,
            h.args,
            h.names,
            x.f,
            t,
        ) by {
            lemma_slid_live_items(h, x, at);
            assert(members_exact(w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2)) by {
                reveal(reads_own_slid);
            }
            let s = lemma_slid_row_named(h, x, at, t);
            assert(row_named(h.m, h.args, h.names, x.f, t, s));
            reveal(has_name);
        }
        lemma_served_link(h.m, h.args, h.names, x.f);
        reveal(mem_at);
    }
    reveal(links_ok);
}

// ---------------------------------------------------------------- The check
/// `reads_own_slid`, from what the check finds in the plan data.
proof fn lemma_reads_own_slid(
    ns: IMap<GraphNodeId, GraphNode>,
    k: ContractData,
    b: BindingData,
    x: WindowReadForm,
    at: (int, int, int),
)
    requires
        0 <= at.0 < k.inputs@.len() && at.0 < b.inputs@.len(),
        b.item_group.den() == const_term(-2) && b.item_index.den() == dim_term(0)
            && b.inputs@[at.0].group.den() == dim_term(3),
        0 <= at.1 < k.den().body.len() && 0 <= at.2 < k.den().body[at.1].args.len(),
        reads_slid_up_to_row(k.den(), b.den(), x, at) && goes_on_to_own(
            ns[b.den().body_nodes[at.1]].inputs[at.2].window,
        ) || x.port(k.inputs@[at.0].den(), b.inputs@[at.0].den(), k.items.den())
            && k.den().body[at.1].args[at.2] == Operand::Input(at.0 as nat) && from_own_step(
            ns[b.den().body_nodes[at.1]].inputs[at.2].window,
        ),
    ensures
        reads_own_slid(ns, k.den(), b.den(), x, at),
{
    let p = at.0;
    assert(k.den().inputs.len() == k.inputs@.len() && k.den().inputs[p] == k.inputs@[p].den()
        && k.den().items == k.items.den()) by {
        reveal(ContractData::den);
    }
    assert(b.den().inputs[p] == b.inputs@[p].den());
    reveal(reads_own_slid);
}

/// Port `p` of the unit is read through a window, alone or with what an argument reads after it:
/// the read, how many requests its facts cover, the longest length, and the body node and argument
/// that read it.
fn find_own_slid_read(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    f: &FrameData,
    steps: &mut u64,
) -> (r: Option<SlidReadAt>)
    requires
        p < kb.0.inputs@.len() && p < kb.1.inputs@.len(),
        kb.0.events@.len() > 0,
    ensures
        r matches Some((y, nl, (bi, a))) ==> {
            let x = y.form(nl.0 as int, nl.1 as int);
            let at = (p as int, bi as int, a as int);
            &&& x.facts(entry_facts(kb.0.events@), f.params@)
            &&& bi < kb.0.den().body.len() && a < kb.0.den().body[bi as int].args.len()
            &&& reads_slid_up_to_row(kb.0.den(), kb.1.den(), x, at) && goes_on_to_own(
                ns.den()[kb.1.den().body_nodes[bi as int]].inputs[a as int].window,
            ) || x.port(
                kb.0.inputs@[p as int].den(),
                kb.1.inputs@[p as int].den(),
                kb.0.items.den(),
            ) && kb.0.den().body[bi as int].args[a as int] == Operand::Input(p as nat)
                && from_own_step(ns.den()[kb.1.den().body_nodes[bi as int]].inputs[a as int].window)
        },
{
    let (k, b) = kb;
    let pre = &k.events[0].int_pre;
    if let Some(x) = find_slid_read_up_to_row(ns, kb, p, pre, &f.params, steps) {
        return Some(x);
    }
    let port = &k.inputs[p];
    let (y, n, l) = match find_window_read(port, &b.inputs[p], &k.items, pre, &f.params, steps) {
        Ok(y) => y,
        Err(_) => return None,
    };
    let at = own_arg(ns, k, b, p, steps)?;
    Some((y, (n, l), at))
}

/// The form of a read through a window, and the item and argument that read it.
type WindowFormAt = (Ghost<WindowReadForm>, (usize, usize));

/// Port `p` of the unit is a read through a window and `l` is its link: the read's form, and the
/// body node and argument that read it.
pub(crate) fn check_port_links_in_window(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    f: &FrameData,
    l: &NameLinkData,
    steps: &mut u64,
) -> (r: Option<WindowFormAt>)
    requires
        p < kb.0.inputs@.len() && p < kb.1.inputs@.len(),
        kb.0.events@.len() > 0,
    ensures
        r matches Some((x, at)) ==> {
            &&& l.den() == served_link(x@.f) && x@.facts(entry_facts(kb.0.events@), f.params@)
            &&& reads_own_slid(
                ns.den(),
                kb.0.den(),
                kb.1.den(),
                x@,
                (p as int, at.0 as int, at.1 as int),
            )
        },
{
    let (k, b) = kb;
    let (y, (n, longest), (bi, a)) = find_own_slid_read(ns, kb, p, f, steps)?;
    let whole = PagedReadData {
        b: y.b,
        lens: y.lens,
        s: y.s,
        token_count_param: y.token_count_param,
        pp: y.pp,
        l: longest,
        e: y.e,
        c: y.c,
        n,
        ends: None,
    };
    if !const_is(&b.item_group, -2) || !dim_is(&b.item_index, 0) || !dim_is(&b.inputs[p].group, 3)
        || !link_is(l, &whole) {
        return None;
    }
    let ghost x = y.form(n as int, longest as int);
    proof {
        assert(whole.form() == x.f);
        lemma_reads_own_slid(ns.den(), *k, *b, x, (p as int, bi as int, a as int));
    }
    Some((Ghost(x), (bi, a)))
}

} // verus!
