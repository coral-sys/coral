//! **A token's two names at a unit that stores the step's rows itself.** Such a unit has no port
//! that ends at the token: its port of the pool has the positions of the request from before the
//! step (`coral-plan-units`' `before_record_port`), and an operand goes on from it with the values
//! that the unit computes for the step's tokens, up to the token's own (`Operand::Extended`).
//!
//! The run's rule names all members of the operand by the port's target, those too that the port
//! does not show (`execution::kernel_contract::extended_members_exact`), and they are the graph's
//! window. So the last one, which is named by the request and the token's own position, is the step
//! that `(-2, t)` names, as at a port that ends there (`own_name`). The count says which member is
//! the last: one less, and it is the step before.
//!
//! The port is checked as the read that ends at the token itself (`up_to_row`): the same view with
//! the guard on the position moved to the token's own, by the words that the port has. Whole, that
//! read is a `ReadForm` (`reads_up_to_row`). Through a window it is a `WindowReadForm`
//! (`reads_slid_up_to_row`): the port has one word more, the first position that the token reads,
//! and member `j` is named by that word plus `j`. The last member is the token's own step in both,
//! and `own_name_slid` says of the second which position that is.
//!
//! **What the read is read off is the port's third guard, and not its count.** The guard says up to
//! where the port has members, `len[r] - T[r + 1] + T[r] - 1 - j`, and `- low[t]` behind a window.
//! The count is that sum too, or a word of the host in its place, where a row far into the step has
//! none of the old positions left and the sum is below 0 (`before_record_port` says which counts a
//! port may have). The operand's count is a sum in both cases, and the last member is named by it
//! alone. So what the host's word says is not asked here.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::manual_map,
    reason = "the explicit match is what the proof reads; Option::map takes a closure Verus does not specify"
)]
use crate::own_name::*;
use crate::values_pieces::{copy_affine, copy_affines, copy_linear, slice_view};
use coral_graph_ir::data::*;
use coral_graph_rewrites::derived::NodesData;
use coral_plan_analysis::ranges::Ivl;
use coral_plan_ir::data::*;
use coral_plan_units::bind_graph::node_at;
use coral_plan_units::before_record::*;
use coral_plan_units::key_forms::*;
use coral_plan_units::paged_read::*;
use coral_plan_units::read_check::*;
use coral_plan_units::read_points::*;
use coral_plan_units::unit_sound::*;
use coral_plan_units::window_read::WindowReadForm;
use coral_plan_units::window_read_check::{find_window_read, WindowReadData};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::EvaluationContext;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The window of an operand that goes on with the unit's own values: it takes the token's own step
/// and those before it, and the token's group with them or not, but not the ends of blocks alone.
/// Of a group the run's rule says itself that the token's step is the last
/// (`execution::kernel_contract::extended_members_exact`).
// verus-lint: allow(no-new-open-spec): two clauses over a window
pub open spec fn goes_on_to_own(w: DepWindow) -> bool {
    w.lo == 0 && !(w.pick is Ends)
}

/// The count of the positions up to the token's own, by the words of the guard that ends port `p`
/// (`up_to_token`, which reads the words alone).
// verus-lint: allow(no-new-open-spec): the count that the operand is compared with, one application
pub open spec fn count_to_own(p: Port) -> Affine {
    up_to_token(p.view.guards[2])
}

/// Port `p`, which has the positions from before the step, as the read that ends at the token
/// itself.
#[verifier::opaque]
pub open spec fn up_to_row(p: Port) -> Port {
    let count = count_to_own(p);
    Port {
        view: View {
            guards: p.view.guards.update(
                2,
                Affine { linear: dims_lin(0, seq![(1, 0), (-1, 1)]), words: count.words },
            ),
            ..p.view
        },
        members: count,
        zero: Seq::empty(),
        mirror: None,
        pin: p.pin,
    }
}

/// Argument `at.2` of body node `at.1` goes on from port `at.0` with the unit's own values, up to
/// the token's own position; and the port, read up to there, is the paged read `x`.
#[verifier::opaque]
pub open spec fn reads_up_to_row(k: KernelContract, x: ReadForm, at: (int, int, int)) -> bool {
    &&& before_record_port(k.inputs[at.0])
    &&& x.port(up_to_row(k.inputs[at.0]), k.items)
    &&& k.body[at.1].args[at.2] matches Operand::Extended { init, count, .. } && init == at.0
        && count == count_to_own(k.inputs[at.0])
}

/// `reads_up_to_row` of a port that has the positions from the first one that the token reads on:
/// the port, read up to the token's own position and with its name, is the read through a window
/// `x`.
#[verifier::opaque]
pub open spec fn reads_slid_up_to_row(
    k: KernelContract,
    b: Binding,
    x: WindowReadForm,
    at: (int, int, int),
) -> bool {
    &&& before_record_port(k.inputs[at.0])
    &&& x.port(up_to_row(k.inputs[at.0]), b.inputs[at.0], k.items)
    &&& k.body[at.1].args[at.2] matches Operand::Extended { init, count, .. } && init == at.0
        && count == count_to_own(k.inputs[at.0])
}

/// The unit's items are the live rows.
pub(crate) proof fn lemma_extended_items(h: Here, x: ReadForm, at: (int, int, int))
    requires
        reads_up_to_row(h.k, x, at),
        x.held(h.m, h.args),
    ensures
        h.n() == x.live(h.args),
{
    reveal(reads_up_to_row);
    lemma_live_items(h, x, up_to_row(h.k.inputs[at.0]));
}

/// What the read says of the operand: its count at item `t`, and the port's pin.
proof fn lemma_extended_count(h: Here, x: ReadForm, at: (int, int, int), t: int)
    requires
        reads_up_to_row(h.k, x, at),
        0 <= at.0,
    ensures
        h.k.inputs[at.0].pin == pinned(x.pin()),
        h.k.body[at.1].args[at.2] matches Operand::Extended { init, count, .. } && init == at.0
            && carry_eval(h.m, h.args, h.k, init, count, t) == pin_eval(
            h.m,
            h.args,
            pinned(x.pin()),
            seq![t],
            x.count(),
        ),
{
    reveal(reads_up_to_row);
    reveal(up_to_row);
    reveal(carry_eval);
    lemma_port_parts(x, up_to_row(h.k.inputs[at.0]), h.k.items);
}

/// `lemma_extended_count` of a read through a window.
proof fn lemma_slid_extended_count(h: Here, x: WindowReadForm, at: (int, int, int), t: int)
    requires
        reads_slid_up_to_row(h.k, h.b, x, at),
        0 <= at.0,
    ensures
        h.k.inputs[at.0].pin == pinned(x.f.pin()) && h.b.inputs[at.0].pin == pinned(x.f.pin()),
        h.k.body[at.1].args[at.2] matches Operand::Extended { init, count, .. } && init == at.0
            && carry_eval(h.m, h.args, h.k, init, count, t) == pin_eval(
            h.m,
            h.args,
            pinned(x.f.pin()),
            seq![t],
            x.count(),
        ),
{
    reveal(reads_slid_up_to_row);
    reveal(up_to_row);
    reveal(carry_eval);
    reveal(WindowReadForm::port);
}

/// The last of the `n` members of the operand `o`, which goes on, is the step of the item `x`: by
/// the graph's window, or over a group by the run's rule. How many of them the port shows is not
/// asked: the run's rule names them all by the port's target.
proof fn lemma_ends_at_item(
    w: EvaluationContext,
    gi: Input,
    k: KernelContract,
    b: Binding,
    x: ItemContext,
    o: Operand,
    n: int,
)
    requires
        extended_members_exact(w, gi, k, b, x, o),
        carry_eval(x.m, x.args, k, o->Extended_init, o->count, x.i) == Some(n) && n >= 1,
        goes_on_to_own(gi.window),
    ensures
        member_id(x.m, x.args, x.names, b.inputs[o->Extended_init as int], x.i, n - 1) == Some(
            ValueId { step: x.s, node: gi.source },
        ),
{
    reveal(extended_members_exact);
    if !(gi.window.pick is Group) {
        lemma_window_last(w.step_graph, x.s, gi.window);
    }
}

/// The last of the `n` members of an extended operand is the item's own step, where the graph's
/// window starts at 0: by the window, or over a group by the run's rule.
proof fn lemma_last_goes_on(h: Here, i: int, at: (int, int, int), n: int)
    requires
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, i, at.1, at.2),
        h.k.body[at.1].args[at.2] matches Operand::Extended { init, count, .. } && init == at.0
            && carry_eval(h.m, h.args, h.k, init, count, i) == Some(n),
        goes_on_to_own(h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window),
        n >= 1,
    ensures
        member_id(h.m, h.args, h.names, h.b.inputs[at.0], i, n - 1) matches Some(id) && Some(
            id.step,
        ) == item_step(h.m, h.args, h.names, h.b, i),
{
    let gi = h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2];
    let o = h.k.body[at.1].args[at.2];
    if o is Extended {
        let s = item_step(h.m, h.args, h.names, h.b, i)->Some_0;
        let x = ItemContext { args: h.args, names: h.names, m: h.m, i, s };
        lemma_ends_at_item(h.w, gi, h.k, h.b, x, o, n);
    }
}

/// **The last member of the operand is the token's own step, and it is named by the token's request
/// `s` and its position there.**
pub(crate) proof fn lemma_last_extended(h: Here, x: ReadForm, at: (int, int, int), t: int, s: int)
    requires
        reads_up_to_row(h.k, x, at),
        x.ends is None,
        0 <= at.0,
        goes_on_to_own(h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window),
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2),
        pin_eval(h.m, h.args, pinned(x.pin()), seq![t], x.count()) == Some(
            x.own(h.m, h.args, t, s),
        ),
        x.own(h.m, h.args, t, s) >= 1,
    ensures
        h.k.inputs[at.0].pin == pinned(x.pin()),
        member_id(
            h.m,
            h.args,
            h.names,
            h.b.inputs[at.0],
            t,
            x.own(h.m, h.args, t, s) - 1,
        ) matches Some(id) && Some(id.step) == item_step(h.m, h.args, h.names, h.b, t),
{
    lemma_extended_count(h, x, at, t);
    lemma_last_goes_on(h, t, at, x.own(h.m, h.args, t, s));
}

/// `lemma_last_extended` of a read through a window, for the number `n` of the row's members: the
/// last is the token's own step.
pub(crate) proof fn lemma_last_slid_extended(
    h: Here,
    x: WindowReadForm,
    at: (int, int, int),
    t: int,
    n: int,
)
    requires
        reads_slid_up_to_row(h.k, h.b, x, at),
        0 <= at.0,
        goes_on_to_own(h.w.operator_graph.nodes[h.b.body_nodes[at.1]].inputs[at.2].window),
        members_exact(h.w, h.k, h.b, h.args, h.names, h.m, t, at.1, at.2),
        n >= 1 && pin_eval(h.m, h.args, pinned(x.f.pin()), seq![t], x.count()) == Some(n),
    ensures
        item_step(h.m, h.args, h.names, h.b, t) is Some,
        member_id(h.m, h.args, h.names, h.b.inputs[at.0], t, n - 1) matches Some(id) && Some(
            id.step,
        ) == item_step(h.m, h.args, h.names, h.b, t),
{
    lemma_slid_extended_count(h, x, at, t);
    lemma_last_goes_on(h, t, at, n);
}

// ---------------------------------------------------------------- The check
/// `linear` with the words of a count before the step but for the third, the pin's.
fn without_first_token(before: &AffineData, linear: LinearData) -> (r: AffineData)
    requires
        before.words@.len() >= 3,
    ensures
        r.den() == (Affine { linear: linear.den(), words: before.den().words.remove(2) }),
{
    let same = copy_affine(before);
    assert(same.den().words.len() == same.words@.len() && before.den().words.len()
        == before.words@.len());
    let ghost all = same;
    let mut words = same.words;
    let _pins = words.remove(2);
    let r = AffineData { linear, words };
    assert(r.den().words =~= all.den().words.remove(2));
    r
}

/// The data of `up_to_row`.
fn up_to_row_data(p: &PortData) -> (r: PortData)
    requires
        p.view.guards@.len() >= 3,
        p.view.guards@[2].words@.len() >= 3,
        p.pin is Some,
    ensures
        r.den() == up_to_row(p.den()),
{
    let room = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Dim(0)), (-1, VarData::Dim(1))],
        stride_terms: Vec::new(),
    };
    let one = LinearData {
        constant: 1,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    let ghost (g, c) = (room.den(), one.den());
    proof {
        assert(g.terms =~= dims_lin(0, seq![(1, 0), (-1, 1)]).terms);
        assert(g.stride_terms =~= Seq::empty());
        assert(c.terms =~= dims_lin(1, seq![(1, 0)]).terms);
        assert(c.stride_terms =~= Seq::empty());
    }
    let end = &p.view.guards[2];
    assert(end.den() == p.den().view.guards[2]) by {
        reveal(ViewData::den);
    }
    let mut view = slice_view(&p.view, None);
    assert(view.guards@.len() == p.view.guards@.len() && affines_den(view.guards@) == affines_den(
        p.view.guards@,
    )) by {
        reveal(ViewData::den);
        assert(view.den().guards.len() == p.view.den().guards.len());
    }
    let ghost whole = view;
    view.guards.set(2, without_first_token(end, room));
    let pin = match &p.pin {
        Some(y) => Some(PinData { guards: copy_affines(&y.guards), count: copy_linear(&y.count) }),
        None => None,
    };
    let r = PortData {
        view,
        members: without_first_token(end, one),
        zero: Vec::new(),
        mirror: None,
        pin,
    };
    proof {
        reveal(up_to_row);
        reveal(ViewData::den);
        let want = up_to_row(p.den());
        assert(whole.den() == p.view.den());
        assert(affines_den(r.view.guards@) =~= want.view.guards);
        assert(r.den().zero =~= want.zero);
        assert(r.den().members == want.members);
    }
    r
}

/// An argument of a body node that goes on from port `p` up to the token's own position, over a
/// window that starts at the item's own step, and the item's group with it or not.
fn own_arg_up_to_row(
    ns: &NodesData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    steps: &mut u64,
) -> (r: Option<(usize, usize)>)
    requires
        p < k.inputs@.len() && k.inputs@[p as int].view.guards@.len() >= 3,
    ensures
        r matches Some((bi, a)) ==> bi < k.den().body.len() && a
            < k.den().body[bi as int].args.len() && (
        k.den().body[bi as int].args[a as int] matches Operand::Extended { init, count, .. } && init
            == p && count == count_to_own(k.den().inputs[p as int])) && goes_on_to_own(
            ns.den()[b.den().body_nodes[bi as int]].inputs[a as int].window,
        ),
{
    proof {
        reveal(ContractData::den);
    }
    let end = &k.inputs[p].view.guards[2];
    assert(end.den() == k.den().inputs[p as int].view.guards[2]) by {
        reveal(ViewData::den);
        assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
    }
    let mut bi: usize = 0;
    // No invariant: each return proves its facts from the operation it stands at.
    while bi < k.body.len() && bi < b.body_nodes.len()
        invariant
            p < k.inputs@.len(),
            end.den() == k.den().inputs[p as int].view.guards[2],
        decreases k.body@.len() - bi,
    {
        if let Some(n) = node_at(ns, &b.body_nodes[bi]) {
            let args = &k.body[bi].args;
            let mut a: usize = 0;
            while a < args.len() && a < n.inputs.len()
                invariant
                    p < k.inputs@.len(),
                    end.den() == k.den().inputs[p as int].view.guards[2],
                    bi < k.body@.len() && bi < b.body_nodes@.len(),
                    args == &k.body@[bi as int].args,
                    n.den() == ns.den()[b.body_nodes@[bi as int].den()],
                decreases args@.len() - a,
            {
                *steps = steps.saturating_add(1);
                if let OperandData::Extended { init, count, .. } = &args[a] {
                    if n.inputs[a].lo == 0 && !matches!(n.inputs[a].pick, PickData::Ends(_))
                        && *init == p as u64 && check_up_to_token(count, end) {
                        proof {
                            reveal(ContractData::den);
                            assert(k.den().inputs[p as int] == k.inputs@[p as int].den());
                            assert(k.den().body[bi as int] == k.body@[bi as int].den());
                            assert(k.den().body[bi as int].args[a as int] == args@[a as int].den());
                            assert(n.den().inputs[a as int] == n.inputs@[a as int].den());
                            assert(b.den().body_nodes[bi as int] == b.body_nodes@[bi as int].den());
                        }
                        return Some((bi, a));
                    }
                }
                a += 1;
            }
        }
        bi += 1;
    }
    None
}

/// **Port `p` has the positions from before the step, and an argument goes on from it up to the
/// token's own**: the read of the pool that the two are together, by the facts `pre`, and the
/// argument.
pub(crate) fn find_read_up_to_row(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Option<(PagedReadData, (usize, usize))>)
    requires
        p < kb.0.inputs@.len(),
    ensures
        r matches Some((x, (bi, a))) ==> {
            &&& x.form().facts(pre@, ps@)
            &&& bi < kb.0.den().body.len() && a < kb.0.den().body[bi as int].args.len()
            &&& reads_up_to_row(kb.0.den(), x.form(), (p as int, bi as int, a as int))
            &&& goes_on_to_own(ns.den()[kb.1.den().body_nodes[bi as int]].inputs[a as int].window)
        },
{
    let (k, b) = kb;
    let port = &k.inputs[p];
    if port.view.guards.len() != 5 || port.view.guards[2].words.len() != 3 || port.pin.is_none()
        || !check_before_record_port(port) {
        return None;
    }
    let (bi, a) = own_arg_up_to_row(ns, k, b, p, steps)?;
    let whole = up_to_row_data(port);
    let x = match find_read(&whole, &k.items, pre, ps, steps) {
        Ok(x) => x,
        Err(_) => return None,
    };
    proof {
        assert(k.den().inputs[p as int] == port.den() && k.den().items == k.items.den()) by {
            reveal(ContractData::den);
        }
        reveal(reads_up_to_row);
    }
    Some((x, (bi, a)))
}

/// A read through a window: the read, how many requests with the longest length, and the body node
/// and argument that read it.
pub(crate) type SlidReadAt = (WindowReadData, (i64, i64), (usize, usize));

/// `find_read_up_to_row` of a port behind a window: the read through a window that the port and
/// what the argument reads after it are together, how many requests its facts cover, the longest
/// length, and the argument.
pub(crate) fn find_slid_read_up_to_row(
    ns: &NodesData,
    kb: (&ContractData, &BindingData),
    p: usize,
    pre: &Vec<AssertData>,
    ps: &Vec<Ivl>,
    steps: &mut u64,
) -> (r: Option<SlidReadAt>)
    requires
        p < kb.0.inputs@.len() && p < kb.1.inputs@.len(),
    ensures
        r matches Some((y, nl, (bi, a))) ==> {
            let x = y.form(nl.0 as int, nl.1 as int);
            &&& x.facts(pre@, ps@)
            &&& bi < kb.0.den().body.len() && a < kb.0.den().body[bi as int].args.len()
            &&& reads_slid_up_to_row(kb.0.den(), kb.1.den(), x, (p as int, bi as int, a as int))
            &&& goes_on_to_own(ns.den()[kb.1.den().body_nodes[bi as int]].inputs[a as int].window)
        },
{
    let (k, b) = kb;
    let port = &k.inputs[p];
    if port.view.guards.len() != 6 || port.view.guards[2].words.len() != 4 || port.pin.is_none()
        || !check_before_record_port(port) {
        return None;
    }
    let (bi, a) = own_arg_up_to_row(ns, k, b, p, steps)?;
    let whole = up_to_row_data(port);
    let (y, n, l) = match find_window_read(&whole, &b.inputs[p], &k.items, pre, ps, steps) {
        Ok(y) => y,
        Err(_) => return None,
    };
    proof {
        assert(k.den().inputs[p as int] == port.den() && k.den().items == k.items.den()) by {
            reveal(ContractData::den);
        }
        assert(b.den().inputs[p as int] == b.inputs@[p as int].den());
        reveal(reads_slid_up_to_row);
    }
    Some((y, (n, l), (bi, a)))
}

} // verus!
