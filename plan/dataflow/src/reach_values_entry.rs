//! Reaching definitions, value half: producers come first for a port read from the plan's entry
//! facts.
//!
//! A record may read node `n` of the step before and compute node `n` of this step (a carried
//! state: a recurrent or convolution state, a block of a diffusion round). Such a port fails
//! `port_nodes_before`, since a later unit names its node, yet no unit of the record defines what
//! it reads: the port reads an entry fact verbatim, through guards and a key that load no word, so
//! every member it names is named by that entry fact (coverage gives each member a point of the
//! view), and `entry_fresh` says no unit of the record defines a value the entry names.
//!
//! A record may also pick: item `t` reads entry `w[t]` of a kept table, and names it by that word
//! (the output of the step before, read from the sampler's own buffer, while a later unit of this
//! record computes the same node). The port reads no fact verbatim, and its word may be written by
//! this record. But the entry fact names every entry `i` of its box `(g, i)`, by a key that loads
//! no word, and the port's own guards say `0 <= w[t] < bound` of that box, so the member
//! `(g, w[t])` is one the entry names (`port_picked`). This is about names alone, like the other
//! forms: that the entry read still holds its value is the source check's (`values_src`: no unit
//! before the reader writes the fact's tiles).
//!
//! Such a record may also find the value by words of its own: a state in a slot, which the entry
//! fact finds by the words of the inbox and the port by their copy on the device. The port is no
//! fact verbatim, but the source check derives its read from the entry fact: one piece, with the
//! facts that the two copies are equal (`port_from_entry`). Its name may load a word too, and may
//! read the pinned coordinate: the member and the point that stores it are compared in one memory,
//! the reader's own. That alone says that the fact names every member the port has. Suppose it did
//! not name one: without that value every entry fact still holds, so the port's read holds too, and
//! a read that holds has every value it names.
//!
//! `ports_ordered` takes any form per port; `lemma_prod_ok_entry` gives `prod_ok` from it, with
//! coverage from the bindings check (`bindings_static_ok`) and each unit's `int_pre` from the
//! integer half (`reaching_defs_int_ok`).
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::coverage::lemma_linear_prefix;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_pick::lemma_affine_prefix;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{
    binding_ok_opaque, lemma_bok_pin_in, lemma_target_member,
};
use crate::reach_values::*;
use crate::reach_values_order::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms that read only leading
// coordinates
/// Every coordinate a linear term reads is below `n`.
#[verifier::opaque]
pub open spec fn dims_below(l: Linear, n: nat) -> bool {
    &&& forall|k: int|
        0 <= k < l.terms.len() ==> match #[trigger] l.terms[k].1 {
            Var::Dim(dd) => dd.0 < n,
            Var::Param(_) => true,
            Var::ItemDiv(_) | Var::ItemMod(_) => 1 <= n,
        }
    &&& forall|k: int| 0 <= k < l.stride_terms.len() ==> (#[trigger] l.stride_terms[k]).0.0 < n
}

/// Two points agree on their first `n` coordinates.
#[verifier::opaque]
pub open spec fn agree_below(p1: Point, p2: Point, n: nat) -> bool {
    &&& p1.len() >= n
    &&& p2.len() >= n
    &&& forall|dd: int| 0 <= dd < n ==> #[trigger] p1[dd] == p2[dd]
}

proof fn lemma_terms_agree(args: Args, p1: Point, p2: Point, ts: Seq<(int, Var)>, nd: nat, n: nat)
    requires
        agree_below(p1, p2, nd),
        forall|k: int|
            0 <= k < ts.len() ==> match #[trigger] ts[k].1 {
                Var::Dim(dd) => dd.0 < nd,
                Var::Param(_) => true,
                Var::ItemDiv(_) | Var::ItemMod(_) => 1 <= nd,
            },
        n <= ts.len(),
    ensures
        sum_terms(args, p1, ts, n) == sum_terms(args, p2, ts, n),
    decreases n,
{
    reveal(agree_below);
    if n > 0 {
        lemma_terms_agree(args, p1, p2, ts, nd, (n - 1) as nat);
        let v = ts[n - 1].1;
        match v {
            Var::Dim(dd) => {
                assert(dd.0 < nd);
                assert(p1[dd.0 as int] == p2[dd.0 as int]);
            },
            Var::Param(_) => {},
            Var::ItemDiv(_) | Var::ItemMod(_) => {
                assert(p1[0] == p2[0]);
            },
        }
        assert(var_val(args, p1, v) == var_val(args, p2, v));
    }
}

proof fn lemma_strides_agree(
    args: Args,
    p1: Point,
    p2: Point,
    ss: Seq<(DimId, ParamId)>,
    nd: nat,
    n: nat,
)
    requires
        agree_below(p1, p2, nd),
        forall|k: int| 0 <= k < ss.len() ==> (#[trigger] ss[k]).0.0 < nd,
        n <= ss.len(),
    ensures
        sum_strides(args, p1, ss, n) == sum_strides(args, p2, ss, n),
    decreases n,
{
    reveal(agree_below);
    if n > 0 {
        lemma_strides_agree(args, p1, p2, ss, nd, (n - 1) as nat);
        let dd = ss[n - 1].0;
        assert(dd.0 < nd);
        assert(p1[dd.0 as int] == p2[dd.0 as int]);
        assert(var_val(args, p1, Var::Dim(dd)) == var_val(args, p2, Var::Dim(dd)));
    }
}

/// A linear term reading only the first `nd` coordinates has one value at two points that agree on
/// them.
pub proof fn lemma_linear_agree(args: Args, p1: Point, p2: Point, l: Linear, nd: nat)
    requires
        dims_below(l, nd),
        agree_below(p1, p2, nd),
    ensures
        eval_linear(args, p1, l) == eval_linear(args, p2, l),
{
    reveal(dims_below);
    reveal(agree_below);
    lemma_terms_agree(args, p1, p2, l.terms, nd, l.terms.len());
    lemma_strides_agree(args, p1, p2, l.stride_terms, nd, l.stride_terms.len());
}

/// An affine term with no index word has one value in every memory, at two points that agree on
/// what it reads.
pub proof fn lemma_affine_plain(
    m1: Mem,
    m2: Mem,
    args: Args,
    p1: Point,
    p2: Point,
    a: Affine,
    nd: nat,
)
    requires
        a.words.len() == 0,
        dims_below(a.linear, nd),
        agree_below(p1, p2, nd),
    ensures
        eval_affine(m1, args, p1, a) == eval_affine(m2, args, p2, a),
{
    reveal(dims_below);
    reveal(agree_below);
    lemma_linear_agree(args, p1, p2, a.linear, nd);
    reveal_with_fuel(sum_words, 1);
}

/// An affine term with no index word has one value in every memory, at one point.
pub proof fn lemma_affine_mem(m1: Mem, m2: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m1, args, pt, a) == eval_affine(m2, args, pt, a),
{
    reveal_with_fuel(sum_words, 1);
}

// ---------------------------------------------------------------- A port whose source is a body
// output ---------------------------------------------------------------- A port whose source is
// the entry
proof fn lemma_terms_some(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        sum_terms(args, pt, ts, n) is Some,
    ensures
        forall|k: int|
            0 <= k < n ==> match #[trigger] ts[k].1 {
                Var::Dim(dd) => dd.0 < pt.len(),
                Var::Param(_) => true,
                Var::ItemDiv(_) | Var::ItemMod(_) => 1 <= pt.len(),
            },
    decreases n,
{
    if n > 0 {
        lemma_terms_some(args, pt, ts, (n - 1) as nat);
        assert(var_val(args, pt, ts[n - 1].1) is Some);
    }
}

proof fn lemma_strides_some(args: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        n <= ss.len(),
        sum_strides(args, pt, ss, n) is Some,
    ensures
        forall|k: int| 0 <= k < n ==> (#[trigger] ss[k]).0.0 < pt.len(),
    decreases n,
{
    if n > 0 {
        lemma_strides_some(args, pt, ss, (n - 1) as nat);
        assert(var_val(args, pt, Var::Dim(ss[n - 1].0)) is Some);
    }
}

/// A linear term that evaluates at `pt` reads only coordinates of `pt`.
pub proof fn lemma_some_dims(args: Args, pt: Point, l: Linear)
    requires
        eval_linear(args, pt, l) is Some,
    ensures
        dims_below(l, pt.len()),
{
    reveal(dims_below);
    lemma_terms_some(args, pt, l.terms, l.terms.len());
    lemma_strides_some(args, pt, l.stride_terms, l.stride_terms.len());
}

/// Guards that read no index word hold alike in every memory.
proof fn lemma_guards_mem(m1: Mem, m2: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        forall|k: int| 0 <= k < gs.len() ==> (#[trigger] gs[k]).words.len() == 0,
        guards_hold(m1, args, pt, gs),
    ensures
        guards_hold(m2, args, pt, gs),
{
    assert forall|k: int|
        #![trigger eval_affine(m2, args, pt, gs[k])]
        0 <= k < gs.len() implies match eval_affine(m2, args, pt, gs[k]) {
        Some(g) => g >= 0,
        None => false,
    } by {
        lemma_affine_mem(m1, m2, args, pt, gs[k]);
        assert(match eval_affine(m1, args, pt, gs[k]) {
            Some(g) => g >= 0,
            None => false,
        });
    }
}

/// A `Stores` that holds stores at each of its guarded points.
pub(crate) proof fn lemma_holds_at(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    vt: (View, TargetName),
    env: Env,
    pt: Point,
)
    requires
        holds(cx, m, args, names, MemAssert::Stores { view: vt.0, target: vt.1 }, env),
        in_box(args, pt, vt.0.rank, vt.0.bounds),
        guards_hold(m, args, pt, vt.0.guards),
    ensures
        stores_at(cx, m, args, names, vt.0, vt.1, env, pt),
{
    let (v, t) = (vt.0, vt.1);
    let a = MemAssert::Stores { view: v, target: t };
    if let MemAssert::Stores { view, target } = a {
        assert(holds(cx, m, args, names, a, env));
        assert(in_box(args, pt, view.rank, view.bounds) && guards_hold(m, args, pt, view.guards));
        assert(stores_at(cx, m, args, names, view, target, env, pt));
    }
}

/// A key term that evaluates at `[i, j]` and reads no word has the same value at any point
/// extending it, in any memory.
proof fn lemma_key_eq(m: Mem, m0: Mem, args: Args, a: Affine, i: int, j: int, pt: Point)
    requires
        eval_affine(m, args, seq![i, j], a) is Some,
        a.words.len() == 0,
        pt.len() >= 2,
        pt[0] == i,
        pt[1] == j,
    ensures
        eval_affine(m0, args, pt, a) == eval_affine(m, args, seq![i, j], a),
{
    reveal(agree_below);
    reveal_with_fuel(sum_words, 1);
    lemma_some_dims(args, seq![i, j], a.linear);
    lemma_affine_plain(m, m0, args, seq![i, j], pt, a, 2);
}

/// A point extending `[i, j]` names member `(i, j)`'s value, in any memory, when the target's key
/// reads no word.
proof fn lemma_names_same(
    m: Mem,
    m0: Mem,
    args: Args,
    names: Names,
    t: TargetName,
    pt: Point,
    id: ValueId,
)
    requires
        pt.len() >= 2,
        member_id(m, args, names, t, pt[0], pt[1]) == Some(id),
        t.pin.get() is None,
        t.group.words.len() == 0,
        t.index.words.len() == 0,
        target_id(m0, args, names, t, pt) is Some,
    ensures
        match target_id(m0, args, names, t, pt) {
            Some((tid, _e)) => tid == id,
            None => false,
        },
{
    lemma_key_eq(m, m0, args, t.group, pt[0], pt[1], pt);
    lemma_key_eq(m, m0, args, t.index, pt[0], pt[1], pt);
}

proof fn lemma_entry_names_intro(d: Deployment, st: PlanInvocation, x: int, pt: Point, id: ValueId)
    requires
        0 <= x < d.plans[st.plan as int].entry.len(),
        d.plans[st.plan as int].entry[x] is Stores,
        in_box(
            st.args,
            pt,
            d.plans[st.plan as int].entry[x]->Stores_view.rank,
            d.plans[st.plan as int].entry[x]->Stores_view.bounds,
        ),
        guards_hold(
            invocation_entry(st),
            st.args,
            pt,
            d.plans[st.plan as int].entry[x]->Stores_view.guards,
        ),
        match target_id(
            invocation_entry(st),
            st.args,
            st.names,
            d.plans[st.plan as int].entry[x]->Stores_target,
            pt,
        ) {
            Some((tid, _e)) => tid == id,
            None => false,
        },
    ensures
        value_named_at_entry(d, st, id),
{
}

// ---------------------------------------------------------------- The form
/// Input `p` of unit `u` reads an entry fact verbatim, through guards and a key that load no word.
#[verifier::opaque]
pub open spec fn port_entry(d: Deployment, q: nat, u: int, p: int) -> bool {
    let v = contract_of(d, q, u).inputs[p].view;
    let t = plan_unit(d, q, u).binding.inputs[p];
    &&& exists|x: nat| #[trigger] val_src_ok(d, q, u, in_stores(d, q, u, p), ValSrc::Entry(x))
    &&& forall|k: int| 0 <= k < v.guards.len() ==> (#[trigger] v.guards[k]).words.len() == 0
    &&& t.pin.get() is None
    &&& t.group.words.len() == 0
    &&& t.index.words.len() == 0
}

/// `b - 1 - w`: not negative exactly where the word `w` is below `b`.
#[verifier::opaque]
pub open spec fn below(b: Linear, w: Word) -> Affine {
    Affine { linear: Linear { constant: b.constant - 1, ..b }, words: seq![(-1int, w)] }
}

/// Entry fact `a` names each entry `i` of its box `(g, i)`, for a group `g` of the arguments alone,
/// at the point `[i, 0, ..]`: it has no guard, its first bound reads the arguments alone, and every
/// other bound is a positive constant.
#[verifier::opaque]
pub open spec fn names_entries(a: MemAssert) -> bool {
    a matches MemAssert::Stores { view, target } && {
        &&& view.guards.len() == 0
        &&& 1 <= view.rank && view.bounds.len() == view.rank
        &&& linear_dims_below(view.bounds[0], 0)
        &&& forall|k: int|
            1 <= k < view.rank ==> 1 <= (#[trigger] view.bounds[k]).constant && view.bounds[k]
                == lin_c(view.bounds[k].constant)
        &&& target.pin.get() is None
        &&& target.group.words.len() == 0 && linear_dims_below(target.group.linear, 0)
        &&& target.index == Affine { linear: q_lin(0), words: Seq::empty() }
    }
}

/// The read `(v, t)` picks an entry of `a` by the word `w`: it names the fact's node and group, its
/// index is `w` and no more, and its own guards keep `w` inside the fact's box.
#[verifier::opaque]
pub open spec fn picks_entry(a: MemAssert, v: View, t: TargetName, w: Word) -> bool {
    a matches MemAssert::Stores { view, target } && {
        &&& t.node == target.node && t.group == target.group
        &&& t.pin.get() is None
        &&& t.index == one_word(0, 1, w) && affine_dims_below(t.index, 2)
        &&& v.guards.contains(one_word(0, 1, w))
        &&& v.guards.contains(below(view.bounds[0], w))
    }
}

/// Input `p` of unit `u` picks an entry of an entry fact, by a word its own guards keep inside the
/// fact's box.
#[verifier::opaque]
pub open spec fn port_picked(d: Deployment, q: nat, u: int, p: int) -> bool {
    exists|x: int, w: Word|
        0 <= x < d.plans[q as int].entry.len() && names_entries(d.plans[q as int].entry[x])
            && #[trigger] picks_entry(
            d.plans[q as int].entry[x],
            contract_of(d, q, u).inputs[p].view,
            plan_unit(d, q, u).binding.inputs[p],
            w,
        )
}

/// **Input `p` of unit `u` is derived from an entry fact**: at every argument the plan admits, the
/// read is one piece whose source is an entry fact (`piece_ok`: no unit before the reader writes
/// what the fact reads, its words included, and the facts that the piece carries hold there). The
/// guards and the member's key may load words, and the key may be pinned. Each fact that the piece
/// carries is an entry fact or is left by a unit of this same record, and nobody writes its words
/// before the reader. A row whose guard does not hold has no member, so nothing is said of it: a
/// request without a state.
#[verifier::opaque]
pub open spec fn port_from_entry(d: Deployment, q: nat, u: int, p: int) -> bool {
    forall|args: Args| #[trigger]
        args_ok(d, q, args) ==> exists|pc: ValPiece| #[trigger]
            piece_ok(d, q, args, u, in_stores(d, q, u, p), pc) && pc.0 is Entry
}

/// Input `p` of unit `u` never has a member: at every argument the plan admits, every memory and
/// every item, its member count is at most 0. A port with no member reads nothing, so it needs no
/// source (`producers_first` asks only of the members a port has).
#[verifier::opaque]
pub open spec fn port_empty(d: Deployment, q: nat, u: int, p: int) -> bool {
    forall|m: Mem, args: Args, i: int|
        #![trigger member_count(m, args, contract_of(d, q, u).inputs[p], i)]
        args_ok(d, q, args) ==> member_count(m, args, contract_of(d, q, u).inputs[p], i) <= 0
}

/// Input `p` of unit `u` is in order: no later unit names its node, it reads an entry fact, it
/// picks an entry of one, it is derived from one, or it never has a member.
#[verifier::opaque]
pub open spec fn port_ordered(d: Deployment, q: nat, u: int, p: int) -> bool {
    port_nodes_before(d, q, u, p) || port_entry(d, q, u, p) || port_picked(d, q, u, p)
        || port_from_entry(d, q, u, p) || port_empty(d, q, u, p)
}

/// Every input port of every plan is in order.
#[verifier::opaque]
pub open spec fn ports_ordered(d: Deployment) -> bool {
    forall|q: nat, u: int, p: int|
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= p < contract_of(
            d,
            q,
            u,
        ).inputs.len() ==> #[trigger] port_ordered(d, q, u, p)
}

/// `nodes_ordered` is the case of no entry-read port.
pub proof fn lemma_nodes_ports(d: Deployment)
    requires
        nodes_ordered(d),
    ensures
        ports_ordered(d),
{
    reveal(nodes_ordered);
    reveal(ports_ordered);
    reveal(port_ordered);
}

/// Where an entry-read port is read: unit `u`'s port `p`, sourced at entry fact `x`, item `i`,
/// member `j`, value `id`.
pub struct EntryRead {
    /// The reading unit.
    pub u: int,
    /// The input port of `u`.
    pub p: int,
    /// The entry fact the port is sourced at.
    pub x: nat,
    /// The item.
    pub i: int,
    /// The member within item `i`.
    pub j: int,
    /// The value the member names.
    pub id: ValueId,
}

/// A member of an entry-read port is named by the entry fact at the step's entry.
proof fn lemma_entry_member_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    r: EntryRead,
)
    requires
        entry_holds(w.codecs, d, st, env),
        0 <= r.u < st.units.len(),
        0 <= r.p < contract_of(d, st.plan, r.u).inputs.len(),
        coverage_ok(
            w,
            contract_of(d, st.plan, r.u),
            plan_unit(d, st.plan, r.u).binding,
            st.args,
            st.names,
            entry(st.units[r.u]),
        ),
        val_src_ok(d, st.plan, r.u, in_stores(d, st.plan, r.u, r.p), ValSrc::Entry(r.x)),
        port_entry(d, st.plan, r.u, r.p),
        0 <= r.i < item_count(entry(st.units[r.u]), st.args, contract_of(d, st.plan, r.u)),
        0 <= r.j < member_count(
            entry(st.units[r.u]),
            st.args,
            contract_of(d, st.plan, r.u).inputs[r.p],
            r.i,
        ),
        member_id(
            entry(st.units[r.u]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.u).binding.inputs[r.p],
            r.i,
            r.j,
        ) == Some(r.id),
    ensures
        value_named_at_entry(d, st, r.id),
{
    reveal(port_entry);
    reveal(in_stores);
    reveal(val_src_ok);
    let (u, p, x, i, j, id) = (r.u, r.p, r.x, r.i, r.j, r.id);
    let (q, args, m, m0) = (st.plan, st.args, entry(st.units[u]), invocation_entry(st));
    let (k, b) = (contract_of(d, q, u), plan_unit(d, q, u).binding);
    let v = k.inputs[p].view;
    let t = b.inputs[p];
    let a = d.plans[q as int].entry[x as int];
    assert(a == MemAssert::Stores { view: v, target: t });
    assert(cover_ports(w, k, b, args, st.names, m));
    assert(member_len(args, v, i, j) > 0);
    assert(has_point(m, args, v, i, j, 0));
    let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, i, j, 0, pt);
    lemma_guards_mem(m, m0, args, pt, v.guards);
    reveal(entry_holds);
    assert(holds(w.codecs, m0, args, st.names, a, env));
    lemma_holds_at(w.codecs, m0, args, st.names, (v, t), env, pt);
    assert(target_id(m0, args, st.names, t, pt) is Some);
    lemma_names_same(m, m0, args, st.names, t, pt, id);
    lemma_entry_names_intro(d, st, x as int, pt, id);
}

// ---------------------------------------------------------------- A picked entry
/// Entry `y` of a fact of rank `n`: the point `[y, 0, ..]`.
#[verifier::opaque]
spec fn entry_point(y: int, n: nat) -> Point {
    Seq::new(
        n,
        |k: int|
            if k == 0 {
                y
            } else {
                0
            },
    )
}

/// A picking read at one point: the entry fact, the port's view and target, the word and the point.
struct PickAt {
    /// The entry fact.
    a: MemAssert,
    /// The port's view.
    v: View,
    /// The port's target.
    t: TargetName,
    /// The word that picks the entry.
    w: Word,
    /// The point of the port's view.
    pt: Point,
}

impl PickAt {
    /// The fact names its entries, and the read picks one.
    spec fn ok(self) -> bool {
        names_entries(self.a) && picks_entry(self.a, self.v, self.t, self.w)
    }
}

/// `a` is `b` with a constant one less, so where one has a value the other has, one less.
proof fn lemma_one_less(args: Args, pt: Point, a: Linear, b: Linear)
    requires
        a.terms == b.terms && a.stride_terms == b.stride_terms && a.constant == b.constant - 1,
    ensures
        eval_linear(args, pt, a) == match eval_linear(args, pt, b) {
            Some(n) => Some(n - 1),
            None => None::<int>,
        },
{
}

/// The sum of the one term `-w`.
proof fn lemma_minus_word(m: Mem, args: Args, pt: Point, w: Word)
    ensures
        sum_words(m, args, pt, seq![(-1int, w)], 1) == match word_value(m, args, pt, w) {
            Some(y) => Some(-y),
            None => None::<int>,
        },
{
    let ws = seq![(-1int, w)];
    reveal_with_fuel(sum_words, 2);
    assert(ws[0] == (-1int, w));
}

/// `b - 1 - w` evaluates through the bound and the word.
proof fn lemma_below_term(m: Mem, args: Args, pt: Point, b: Linear, w: Word)
    requires
        eval_affine(m, args, pt, below(b, w)) is Some,
    ensures
        eval_linear(args, pt, b) matches Some(n) && word_value(m, args, pt, w) matches Some(y)
            && eval_affine(m, args, pt, below(b, w)) == Some(n - 1 - y),
{
    let a = below(b, w);
    assert(a.words == seq![(-1int, w)] && a.words.len() == 1 && a.linear.terms == b.terms
        && a.linear.stride_terms == b.stride_terms && a.linear.constant == b.constant - 1) by {
        reveal(below);
    }
    lemma_one_less(args, pt, a.linear, b);
    lemma_minus_word(m, args, pt, w);
}

/// Where a picking read's guards hold, its word is an entry of the fact's box.
proof fn lemma_pick_inside(m: Mem, args: Args, r: PickAt) -> (y: int)
    requires
        r.ok(),
        guards_hold(m, args, r.pt, r.v.guards),
    ensures
        word_value(m, args, r.pt, r.w) == Some(y),
        r.a matches MemAssert::Stores { view, target } && in_box(
            args,
            entry_point(y, view.rank),
            view.rank,
            view.bounds,
        ),
{
    reveal(names_entries);
    reveal(picks_entry);
    reveal(entry_point);
    let gs = r.v.guards;
    let (lo, hi) = (one_word(0, 1, r.w), below(r.a->Stores_view.bounds[0], r.w));
    let k1 = choose|k: int| 0 <= k < gs.len() && gs[k] == lo;
    let k2 = choose|k: int| 0 <= k < gs.len() && gs[k] == hi;
    assert(eval_affine(m, args, r.pt, gs[k1]) is Some && eval_affine(
        m,
        args,
        r.pt,
        gs[k2],
    ) is Some);
    lemma_word_term(m, args, r.pt, 0, 1, r.w);
    lemma_below_term(m, args, r.pt, r.a->Stores_view.bounds[0], r.w);
    let y = word_value(m, args, r.pt, r.w)->Some_0;
    let (v, p0) = (r.a->Stores_view, entry_point(y, r.a->Stores_view.rank));
    lemma_linear_prefix(args, p0, r.pt, v.bounds[0], 0);
    assert forall|k: int|
        #![trigger eval_linear(args, p0, v.bounds[k])]
        0 <= k < v.rank implies match eval_linear(args, p0, v.bounds[k]) {
        Some(b) => 0 <= p0[k] < b,
        None => false,
    } by {
        if k >= 1 {
            let c = v.bounds[k].constant;
            assert(v.bounds[k] == lin_c(c));
            reveal_with_fuel(sum_terms, 1);
            reveal_with_fuel(sum_strides, 1);
        }
    }
    y
}

/// The index of a picking read's name is the word's value `y`.
proof fn lemma_pick_index(m: Mem, args: Args, r: PickAt, y: int)
    requires
        r.ok(),
        r.pt.len() >= 2,
        word_value(m, args, r.pt, r.w) == Some(y),
    ensures
        eval_affine(m, args, seq![r.pt[0], r.pt[1]], r.t.index) == Some(y),
{
    assert(r.t.index == one_word(0, 1, r.w) && affine_dims_below(r.t.index, 2)) by {
        reveal(picks_entry);
    }
    lemma_affine_prefix(m, args, r.pt, seq![r.pt[0], r.pt[1]], r.t.index, 2);
    lemma_word_term(m, args, r.pt, 0, 1, r.w);
}

/// Entry `y` of a fact that names its entries has the index `y`.
proof fn lemma_entry_index(m: Mem, args: Args, a: MemAssert, y: int)
    requires
        names_entries(a),
    ensures
        eval_affine(m, args, entry_point(y, a->Stores_view.rank), a->Stores_target.index) == Some(
            y,
        ),
{
    reveal(names_entries);
    reveal(entry_point);
    reveal_with_fuel(sum_words, 1);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
}

/// The group of a picking read's name and of any entry of the fact: one term of the arguments
/// alone.
proof fn lemma_pick_group(ms: (Mem, Mem), args: Args, r: PickAt, pt: Point, p0: Point)
    requires
        r.ok(),
    ensures
        eval_affine(ms.0, args, pt, r.t.group) == eval_affine(
            ms.1,
            args,
            p0,
            r.a->Stores_target.group,
        ),
        r.t.node == r.a->Stores_target.node,
        r.t.pin.get() is None,
{
    reveal(names_entries);
    reveal(picks_entry);
    lemma_linear_prefix(args, p0, pt, r.t.group.linear, 0);
    reveal_with_fuel(sum_words, 1);
}

/// Two targets of one node whose group and index have one value name one value.
proof fn lemma_same_key(
    ms: (Mem, Mem),
    args: Args,
    names: Names,
    ts: (TargetName, TargetName),
    ij: (int, int),
    p0: Point,
    id: ValueId,
)
    requires
        ts.0.pin.get() is None,
        ts.0.node == ts.1.node,
        eval_affine(ms.0, args, seq![ij.0, ij.1], ts.0.group) == eval_affine(
            ms.1,
            args,
            p0,
            ts.1.group,
        ),
        eval_affine(ms.0, args, seq![ij.0, ij.1], ts.0.index) == eval_affine(
            ms.1,
            args,
            p0,
            ts.1.index,
        ),
        member_id(ms.0, args, names, ts.0, ij.0, ij.1) == Some(id),
        target_id(ms.1, args, names, ts.1, p0) is Some,
    ensures
        target_id(ms.1, args, names, ts.1, p0) matches Some((tid, _e)) && tid == id,
{
}

/// A picking read's node and group are those of the entry its word points at, and it has no pin.
proof fn lemma_pick_key_group(ms: (Mem, Mem), args: Args, r: PickAt, y: int)
    requires
        r.ok(),
        r.pt.len() >= 2,
        word_value(ms.0, args, r.pt, r.w) == Some(y),
    ensures
        r.t.node == r.a->Stores_target.node,
        r.t.pin.get() is None,
        eval_affine(ms.0, args, seq![r.pt[0], r.pt[1]], r.t.group) == eval_affine(
            ms.1,
            args,
            entry_point(y, r.a->Stores_view.rank),
            r.a->Stores_target.group,
        ),
{
    lemma_pick_group(ms, args, r, seq![r.pt[0], r.pt[1]], entry_point(y, r.a->Stores_view.rank));
}

/// A picking read's index is that of the entry its word points at.
proof fn lemma_pick_key_index(ms: (Mem, Mem), args: Args, r: PickAt, y: int)
    requires
        r.ok(),
        r.pt.len() >= 2,
        word_value(ms.0, args, r.pt, r.w) == Some(y),
    ensures
        eval_affine(ms.0, args, seq![r.pt[0], r.pt[1]], r.t.index) == eval_affine(
            ms.1,
            args,
            entry_point(y, r.a->Stores_view.rank),
            r.a->Stores_target.index,
        ),
{
    lemma_pick_index(ms.0, args, r, y);
    lemma_entry_index(ms.1, args, r.a, y);
}

/// A picking read's name and the entry its word points at have one key.
proof fn lemma_pick_key(ms: (Mem, Mem), args: Args, r: PickAt, y: int)
    requires
        r.ok(),
        r.pt.len() >= 2,
        word_value(ms.0, args, r.pt, r.w) == Some(y),
    ensures
        r.t.node == r.a->Stores_target.node,
        r.t.pin.get() is None,
        eval_affine(ms.0, args, seq![r.pt[0], r.pt[1]], r.t.group) == eval_affine(
            ms.1,
            args,
            entry_point(y, r.a->Stores_view.rank),
            r.a->Stores_target.group,
        ),
        eval_affine(ms.0, args, seq![r.pt[0], r.pt[1]], r.t.index) == eval_affine(
            ms.1,
            args,
            entry_point(y, r.a->Stores_view.rank),
            r.a->Stores_target.index,
        ),
{
    lemma_pick_key_group(ms, args, r, y);
    lemma_pick_key_index(ms, args, r, y);
}

/// A member of a port that picks an entry is named by the entry fact at the step's entry.
proof fn lemma_picked_member_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    r: MemberRead,
)
    requires
        entry_holds(w.codecs, d, st, env),
        0 <= r.unit < st.units.len(),
        0 <= r.port < contract_of(d, st.plan, r.unit).inputs.len(),
        coverage_ok(
            w,
            contract_of(d, st.plan, r.unit),
            plan_unit(d, st.plan, r.unit).binding,
            st.args,
            st.names,
            entry(st.units[r.unit]),
        ),
        port_picked(d, st.plan, r.unit, r.port),
        0 <= r.item < item_count(entry(st.units[r.unit]), st.args, contract_of(d, st.plan, r.unit)),
        0 <= r.member < member_count(
            entry(st.units[r.unit]),
            st.args,
            contract_of(d, st.plan, r.unit).inputs[r.port],
            r.item,
        ),
        member_id(
            entry(st.units[r.unit]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.unit).binding.inputs[r.port],
            r.item,
            r.member,
        ) == Some(r.id),
    ensures
        value_named_at_entry(d, st, r.id),
{
    reveal(port_picked);
    let (q, args, m, m0) = (st.plan, st.args, entry(st.units[r.unit]), invocation_entry(st));
    let (k, b) = (contract_of(d, q, r.unit), plan_unit(d, q, r.unit).binding);
    let (v, t) = (k.inputs[r.port].view, b.inputs[r.port]);
    let es = d.plans[q as int].entry;
    let (x, wd) = choose|x: int, wd: Word|
        0 <= x < es.len() && names_entries(es[x]) && #[trigger] picks_entry(es[x], v, t, wd);
    let a = es[x];
    assert(cover_ports(w, k, b, args, st.names, m));
    assert(member_len(args, v, r.item, r.member) > 0);
    assert(has_point(m, args, v, r.item, r.member, 0));
    let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, r.item, r.member, 0, pt);
    let at = PickAt { a, v, t, w: wd, pt };
    let y = lemma_pick_inside(m, args, at);
    let (fv, ft) = (a->Stores_view, a->Stores_target);
    let p0 = entry_point(y, fv.rank);
    assert(a is Stores && fv.guards.len() == 0) by {
        reveal(names_entries);
    }
    assert(guards_hold(m0, args, p0, fv.guards));
    reveal(entry_holds);
    assert(holds(w.codecs, m0, args, st.names, a, env));
    lemma_holds_at(w.codecs, m0, args, st.names, (fv, ft), env, p0);
    lemma_pick_key((m, m0), args, at, y);
    lemma_same_key((m, m0), args, st.names, (t, ft), (r.item, r.member), p0, r.id);
    lemma_entry_names_intro(d, st, x, p0, r.id);
}

// ---------------------------------------------------------------- A port derived from an entry
// fact
/// Every entry fact holds without a value that none of them names.
pub(crate) proof fn lemma_entry_without(
    cx: CodecEnv,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    id: ValueId,
)
    requires
        entry_holds(cx, d, st, env),
        !value_named_at_entry(d, st, id),
    ensures
        entry_holds(cx, d, st, env.remove(id)),
{
    let (es, m, less) = (d.plans[st.plan as int].entry, invocation_entry(st), env.remove(id));
    assert forall|x: int| 0 <= x < es.len() implies holds(
        cx,
        m,
        st.args,
        st.names,
        #[trigger] es[x],
        less,
    ) by {
        assert(holds(cx, m, st.args, st.names, es[x], env));
        if let MemAssert::Stores { view, target } = es[x] {
            assert forall|pt: Point| #[trigger]
                in_box(st.args, pt, view.rank, view.bounds) implies guards_defined(
                m,
                st.args,
                pt,
                view.guards,
            ) && (guards_hold(m, st.args, pt, view.guards) ==> stores_at(
                cx,
                m,
                st.args,
                st.names,
                view,
                target,
                less,
                pt,
            )) by {
                if guards_hold(m, st.args, pt, view.guards) {
                    lemma_holds_at(cx, m, st.args, st.names, (view, target), env, pt);
                    let named = target_id(m, st.args, st.names, target, pt)->Some_0.0;
                    if named == id {
                        lemma_entry_names_intro(d, st, x, pt, id);
                    }
                    assert(less.contains_key(named) && less[named] == env[named]);
                }
            }
        }
    }
}

/// A member that a bound port reads has a point of the port's view that names it, at the same
/// memory: coverage gives the point, and the pin's guards stand in the view, so the point's pinned
/// coordinate is the one that the member's name reads.
proof fn lemma_member_point(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    r: MemberRead,
) -> (pt: Point)
    requires
        binding_ok(w, k, b, args, names, m),
        0 <= r.port < k.inputs.len(),
        0 <= r.item < item_count(m, args, k),
        0 <= r.member < member_count(m, args, k.inputs[r.port], r.item),
        member_id(m, args, names, b.inputs[r.port], r.item, r.member) == Some(r.id),
    ensures
        at_ije(m, args, k.inputs[r.port].view, r.item, r.member, 0, pt),
        target_id(m, args, names, b.inputs[r.port], pt) matches Some((tid, _e)) && tid == r.id,
{
    let v = k.inputs[r.port].view;
    assert(cover_ports(w, k, b, args, names, m));
    assert(member_len(args, v, r.item, r.member) > 0);
    assert(has_point(m, args, v, r.item, r.member, 0));
    let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, r.item, r.member, 0, pt);
    assert(binding_ok_opaque(w, k, b, args, names, m)) by {
        reveal(binding_ok_opaque);
    }
    lemma_bok_pin_in(w, k, b, args, names, m, r.port, pt);
    lemma_target_member(m, args, names, b.inputs[r.port], pt);
    pt
}

/// A member of a port that is derived from an entry fact is named by an entry fact at the step's
/// entry.
proof fn lemma_derived_member_named(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    r: MemberRead,
)
    requires
        reach_premises(d, w, st, env),
        reaching_defs_int_ok(d),
        0 <= r.unit < st.units.len(),
        0 <= r.port < contract_of(d, st.plan, r.unit).inputs.len(),
        binding_ok(
            w,
            contract_of(d, st.plan, r.unit),
            plan_unit(d, st.plan, r.unit).binding,
            st.args,
            st.names,
            entry(st.units[r.unit]),
        ),
        port_from_entry(d, st.plan, r.unit, r.port),
        0 <= r.item < item_count(entry(st.units[r.unit]), st.args, contract_of(d, st.plan, r.unit)),
        0 <= r.member < member_count(
            entry(st.units[r.unit]),
            st.args,
            contract_of(d, st.plan, r.unit).inputs[r.port],
            r.item,
        ),
        member_id(
            entry(st.units[r.unit]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.unit).binding.inputs[r.port],
            r.item,
            r.member,
        ) == Some(r.id),
    ensures
        value_named_at_entry(d, st, r.id),
{
    if !value_named_at_entry(d, st, r.id) {
        let (q, args, m) = (st.plan, st.args, entry(st.units[r.unit]));
        let (k, b) = (contract_of(d, q, r.unit), plan_unit(d, q, r.unit).binding);
        let (v, t) = (k.inputs[r.port].view, b.inputs[r.port]);
        let a = in_stores(d, q, r.unit, r.port);
        let less = env.remove(r.id);
        lemma_events_ran(w, d, st, env);
        lemma_entry_without(w.codecs, d, st, env, r.id);
        assert(args_ok(d, q, args)) by {
            reveal(invocation_args_ok);
        }
        reveal(port_from_entry);
        let pc = choose|pc: ValPiece| #[trigger]
            piece_ok(d, q, args, r.unit, a, pc) && pc.0 is Entry;
        lemma_piece(CarryRec { cx: w.codecs, env: less, d, st }, a, pc, r.unit);
        assert(mem_at(st, r.unit) == m) by {
            reveal(mem_at);
        }
        assert(a == MemAssert::Stores { view: v, target: t }) by {
            reveal(in_stores);
        }
        let pt = lemma_member_point(w, k, b, args, st.names, m, r);
        lemma_holds_at(w.codecs, m, args, st.names, (v, t), less, pt);
        assert(!less.contains_key(r.id));
    }
}

/// The premises and the integer half give every event of unit `u` its `int_pre`.
proof fn lemma_all_int_pre(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    u: int,
)
    requires
        reach_premises(d, w, st, env),
        reaching_defs_int_ok(d),
        0 <= u < st.units.len(),
    ensures
        all_int_pre(contract_of(d, st.plan, u), st.units[u]),
{
    lemma_events_ran(w, d, st, env);
    let k = contract_of(d, st.plan, u);
    reveal(invocation_framed);
    reveal(meets_frame);
    assert(meets_frame(k, w.codecs, st.units[u]));
    assert(st.units[u].args == st.args);
    assert forall|j: int| 0 <= j < k.events.len() implies ints_hold(
        #[trigger] k.events[j].int_pre,
        st.units[u].events[j].m0,
        st.units[u].args,
    ) by {
        assert(ints_hold(
            contract_of(d, st.plan, u).events[j].int_pre,
            st.units[u].events[j].m0,
            st.args,
        ));
    }
}

/// The premises of `lemma_entry_member_fresh`, one opaque name: kept closed, so the solver opens
/// the record's premises only where the proof needs them (and a vacuity probe on the lemma ends
/// fast).
#[verifier::opaque]
spec fn entry_member_pre(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    r: MemberRead,
    u2: int,
) -> bool {
    &&& reach_premises(d, w, st, env)
    &&& reaching_defs_int_ok(d)
    &&& bindings_static_ok(d)
    &&& port_entry(d, st.plan, r.unit, r.port) || port_picked(d, st.plan, r.unit, r.port)
        || port_from_entry(d, st.plan, r.unit, r.port)
    &&& 0 <= r.unit < st.units.len()
    &&& 0 <= u2 < st.units.len()
    &&& 0 <= r.port < contract_of(d, st.plan, r.unit).inputs.len()
    &&& 0 <= r.item < item_count(entry(st.units[r.unit]), st.args, contract_of(d, st.plan, r.unit))
    &&& 0 <= r.member < member_count(
        entry(st.units[r.unit]),
        st.args,
        contract_of(d, st.plan, r.unit).inputs[r.port],
        r.item,
    )
    &&& member_id(
        entry(st.units[r.unit]),
        st.args,
        st.names,
        plan_unit(d, st.plan, r.unit).binding.inputs[r.port],
        r.item,
        r.member,
    ) == Some(r.id)
}

/// One member read through a port that reads an entry fact, picks an entry of one, or is derived
/// from one: no unit of the record defines it.
proof fn lemma_entry_member_fresh(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    r: MemberRead,
    u2: int,
)
    requires
        entry_member_pre(w, d, st, env, r, u2),
    ensures
        !defines(
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            st.units[u2],
            st.names,
            r.id,
        ),
{
    reveal(entry_member_pre);
    let q = st.plan;
    lemma_all_int_pre(w, d, st, env, r.unit);
    lemma_events_ran(w, d, st, env);
    assert(binding_ok(
        w,
        contract_of(d, q, r.unit),
        plan_unit(d, q, r.unit).binding,
        st.args,
        st.names,
        entry(st.units[r.unit]),
    ));
    if port_picked(d, q, r.unit, r.port) {
        lemma_picked_member_named(w, d, st, env, r);
    } else if port_from_entry(d, q, r.unit, r.port) {
        lemma_derived_member_named(w, d, st, env, r);
    } else {
        reveal(port_entry);
        let x = choose|x: nat| #[trigger]
            val_src_ok(d, q, r.unit, in_stores(d, q, r.unit, r.port), ValSrc::Entry(x));
        lemma_entry_member_named(
            w,
            d,
            st,
            env,
            EntryRead { u: r.unit, p: r.port, x, i: r.item, j: r.member, id: r.id },
        );
    }
    assert(entry_fresh(d, st));
}

/// The record premises, the integer half and the bindings check, under one name.
#[verifier::opaque]
pub open spec fn record_ok(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
) -> bool {
    reach_premises(d, w, st, env) && reaching_defs_int_ok(d) && bindings_static_ok(d)
}

/// One member read through an ordered port: every unit defining it comes first.
proof fn lemma_member_ordered(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
    r: MemberRead,
    u2: int,
)
    requires
        record_ok(w, d, st, env),
        port_ordered(d, st.plan, r.unit, r.port),
        0 <= r.unit < st.units.len(),
        0 <= u2 < st.units.len(),
        0 <= r.port < contract_of(d, st.plan, r.unit).inputs.len(),
        0 <= r.item < item_count(entry(st.units[r.unit]), st.args, contract_of(d, st.plan, r.unit)),
        0 <= r.member < member_count(
            entry(st.units[r.unit]),
            st.args,
            contract_of(d, st.plan, r.unit).inputs[r.port],
            r.item,
        ),
        member_id(
            entry(st.units[r.unit]),
            st.args,
            st.names,
            plan_unit(d, st.plan, r.unit).binding.inputs[r.port],
            r.item,
            r.member,
        ) == Some(r.id),
        defines(
            contract_of(d, st.plan, u2),
            plan_unit(d, st.plan, u2).binding,
            st.units[u2],
            st.names,
            r.id,
        ),
    ensures
        u2 < r.unit,
{
    reveal(record_ok);
    reveal(port_ordered);
    if port_entry(d, st.plan, r.unit, r.port) || port_picked(d, st.plan, r.unit, r.port)
        || port_from_entry(d, st.plan, r.unit, r.port) {
        reveal(entry_member_pre);
        lemma_entry_member_fresh(w, d, st, env, r, u2);
    } else if port_empty(d, st.plan, r.unit, r.port) {
        // A port with no member has no member `j` to read: the record's arguments are admitted, so
        // its count is <= 0.
        reveal(port_empty);
        reveal(invocation_args_ok);
        assert(args_ok(d, st.plan, st.args));
        assert(member_count(
            entry(st.units[r.unit]),
            st.args,
            contract_of(d, st.plan, r.unit).inputs[r.port],
            r.item,
        ) <= 0);
    } else {
        assert(st.units.len() == d.plans[st.plan as int].units.len());
        lemma_member_first(d, st, r, u2);
    }
}

/// **Producers first** for a record whose plan meets `ports_ordered`.
proof fn lemma_producers_first_entry(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    env: Env,
)
    requires
        record_ok(w, d, st, env),
        ports_ordered(d),
    ensures
        producers_first(d, st),
{
    reveal(ports_ordered);
    let q = st.plan;
    assert forall|u: int, u2: int, p: int, i: int, j: int, id: ValueId|
        0 <= u < st.units.len() && 0 <= u2 < st.units.len() && 0 <= i < item_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, q, u),
        ) && 0 <= p < contract_of(d, q, u).inputs.len() && 0 <= j < member_count(
            entry(st.units[u]),
            st.args,
            contract_of(d, q, u).inputs[p],
            i,
        ) && #[trigger] member_id(
            entry(st.units[u]),
            st.args,
            st.names,
            plan_unit(d, q, u).binding.inputs[p],
            i,
            j,
        ) == Some(id) && #[trigger] defines(
            contract_of(d, q, u2),
            plan_unit(d, q, u2).binding,
            st.units[u2],
            st.names,
            id,
        ) implies u2 < u by {
        assert(port_ordered(d, q, u, p)) by {
            reveal(record_ok);
            assert(st.units.len() == d.plans[q as int].units.len());
        }
        lemma_member_ordered(
            w,
            d,
            st,
            env,
            MemberRead { unit: u, port: p, item: i, member: j, id },
            u2,
        );
    }
}

/// **Producers first**, for every record the premises admit, from `ports_ordered`, the bindings
/// check (coverage) and the integer half (each unit's `int_pre`).
pub proof fn lemma_prod_ok_entry(d: Deployment)
    requires
        ports_ordered(d),
        bindings_static_ok(d),
        reaching_defs_int_ok(d),
    ensures
        prod_ok(d),
{
    reveal(prod_ok);
    assert forall|w: EvaluationContext, st: PlanInvocation, env: Env| #[trigger]
        reach_premises(d, w, st, env) && entry_fresh(d, st) implies producers_first(d, st) by {
        assert(record_ok(w, d, st, env)) by {
            reveal(record_ok);
        }
        lemma_producers_first_entry(w, d, st, env);
    }
}

} // verus!
