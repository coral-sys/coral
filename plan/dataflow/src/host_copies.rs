//! **What a copy back finds in the host's memory, a copy out left there** (`copies_whole`): of each
//! value of a store, and of each page that the copy out took.
//!
//! A plan that copies back finds each value in a buffer of the host, and names its rows by its
//! record's numbers. A plan that copies out leaves the same values in buffers of its own, under
//! numbers of its own. Which record left what is the session's to say. That the two facts say one
//! value, in one place of the piece, whatever the numbers, is the plans' (`same_copied_value`), and
//! so is that no value is left out: a page or a state that is offloaded without one layer would be
//! restored with an old one. Each plan has a buffer for each piece of a page, and the pieces of the
//! one are those of the other, one for one and as long (`one_for_one`): which slot of the host's
//! memory a piece has is again the session's to say.
//!
//! The two plans are of one store where they have a value in common. A plan out that no plan back
//! meets is held to nothing: what it leaves is read by nobody.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use crate::page_copies::by_param_x;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{by_param, param, sum_of, CopyAt};
#[cfg(verus_keep_ghost)]
use crate::kept_state_check::{is_plain, lemma_plain};
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::named_by;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_lin0;
use crate::recurrent_state_copies::find_name_params;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::on_host;
use crate::kept_stated::check_on_host;
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, linear_eq};
use coral_plan_analysis::ranges::*;
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: a plan that copies out does not leave, for each page that it takes, each value that a
/// plan which copies back finds (`values` = the plan out, the plan back's entry fact, and the
/// parameters that name the page).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_COPY_PART: &'static str =
    "a plan copies a page or a state out to the host and leaves a value out that a plan which copies back finds there";

// ---------------------------------------------------------------- The two facts are one
/// The parameters by which a record that copies names the rows of its page.
#[derive(Clone, Copy)]
pub struct CopyPositionParams {
    /// The batched request whose page it is.
    pub row: u64,
    /// The position in the request of the page's first row.
    pub first: u64,
    /// The page of the GPU's buffer, where the fact finds its cells by it.
    pub device_unit: Option<u64>,
}

impl CopyPositionParams {
    /// The record has these numbers.
    // verus-lint: allow(no-new-open-spec): three lookups, which the session shows of its record
    pub open spec fn params_are_there(self, args: Args) -> bool {
        &&& args.ints.contains_key(ParamId(self.row as nat)) && args.ints.contains_key(
            ParamId(self.first as nat),
        )
        &&& self.device_unit matches Some(p) ==> args.ints.contains_key(ParamId(p as nat))
    }

    /// The key of row `i` of the page.
    // verus-lint: allow(no-new-open-spec): one pair of numbers
    pub open spec fn key(self, args: Args, i: int) -> ItemKey {
        ItemKey {
            group: args.ints[ParamId(self.row as nat)],
            index: args.ints[ParamId(self.first as nat)] + i,
        }
    }
}

/// The fact names the step of row `r` of its page by the batched request and the position `r` after
/// the page's first.
#[verifier::opaque]
pub open spec fn names_by(t: TargetName, k: CopyPositionParams) -> bool {
    &&& t.group.linear == sum_of(0, seq![(1int, param(k.row))]) && t.group.words.len() == 0
    &&& t.index.linear == sum_of(0, seq![(1int, param(k.first)), (1int, Var::Dim(DimId(0)))])
        && t.index.words.len() == 0
}

/// Each bound is a number, whatever the record.
#[verifier::opaque]
pub open spec fn numbers(bounds: Seq<Linear>) -> bool {
    forall|b: int|
        0 <= b < bounds.len() ==> (#[trigger] bounds[b]).terms.len() == 0
            && bounds[b].stride_terms.len() == 0
}

/// Term `l` reads no parameter: at each point of `n` coordinates it has one value, whatever the
/// record.
#[verifier::opaque]
pub open spec fn same_for_all(l: Linear, n: nat) -> bool {
    forall|x: Args, y: Args, p: Point|
        p.len() == n ==> #[trigger] eval_linear(x, p, l) == #[trigger] eval_linear(y, p, l)
}

/// The offset `a` of the one record is the offset `e` of the other at each point, though each finds
/// its own by numbers of its own.
#[verifier::opaque]
pub open spec fn same_offsets(a: Linear, e: Linear, ke: CopyPositionParams, n: nat) -> bool {
    forall|x: Args, y: Args, p: Point|
        p.len() == n && ke.params_are_there(y) ==> (#[trigger] eval_linear(x, p, a)) is Some
            && eval_linear(x, p, a) == #[trigger] eval_linear(y, p, e)
}

/// **Fact `e` says at its end what fact `a` finds at its start**: the same value in one page, row
/// by row, or one state, whatever the numbers of the two records.
#[verifier::opaque]
pub open spec fn same_copied_value(
    a: MemAssert,
    e: MemAssert,
    ka: CopyPositionParams,
    ke: CopyPositionParams,
) -> bool {
    a matches MemAssert::Stores { view: v, target: t } && e matches MemAssert::Stores {
        view: w,
        target: s,
    } && {
        &&& 0 < v.rank && v.rank == w.rank && v.bounds == w.bounds && v.bounds.len() == v.rank
            && numbers(v.bounds) && v.guards.len() == 0 && w.guards.len() == 0
        &&& v.codec == w.codec && v.lane == w.lane && same_for_all(v.lane, v.rank)
        &&& t.node == s.node && t.element == s.element && t.element.words.len() == 0
            && same_for_all(t.element.linear, v.rank)
        &&& v.cells.len() == 1 && w.cells.len() == 1 && v.cells[0].dtype == w.cells[0].dtype
        &&& v.cells[0].offset.words.len() == 0 && w.cells[0].offset.words.len() == 0
            && same_offsets(v.cells[0].offset.linear, w.cells[0].offset.linear, ke, v.rank)
        &&& names_by(t, ka) && names_by(s, ke)
    }
}

// ---------------------------------------------------------------- The statement
/// Fact `a` of plan `q` is about a value that a copy finds or leaves in the host's memory: it names
/// its row by a parameter.
#[verifier::opaque]
pub open spec fn host_cache_fact(d: DeploymentData, q: int, a: AssertData) -> bool {
    by_param(a) && (a matches AssertData::Stores { view, .. } && view.cells@.len() > 0 && on_host(
        d,
        q,
        view.cells@[0].buffer.0,
    ))
}

/// It names its rows by the parameters `n`.
#[verifier::opaque]
pub open spec fn positions_named_by(a: MemAssert, n: (u64, u64)) -> bool {
    a matches MemAssert::Stores { target, .. } && names_by(
        target,
        CopyPositionParams { row: n.0, first: n.1, device_unit: None },
    )
}

/// The bytes of buffer `x` of plan `q`, where it is an allocation of its own of a length that the
/// plan says.
#[verifier::opaque]
pub open spec fn length_of(d: DeploymentData, q: int, x: u64) -> Option<int> {
    let f = d.plans@[q].frame;
    if x < f.buffers@.len() && f.buffers@[x as int].alloc < f.allocs@.len()
        && f.buffers@[x as int].first == 0 {
        let ts = f.allocs@[f.buffers@[x as int].alloc as int].tiles@;
        if ts.len() == 1 && f.buffers@[x as int].count == 1 && ts[0].terms@.len() == 0
            && ts[0].stride_terms@.len() == 0 && 0 <= ts[0].constant {
            Some(ts[0].constant as int)
        } else {
            None
        }
    } else {
        None
    }
}

/// The buffer of the fact's first cell.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn buffer_of(a: AssertData) -> u64 {
    a->Stores_view.cells@[0].buffer.0
}

/// **All that the fact reads lies in the first `bytes` bytes of its buffer**, and it speaks of an
/// element at each point: whatever the record.
#[verifier::opaque]
pub open spec fn in_piece(a: MemAssert, bytes: int) -> bool {
    a matches MemAssert::Stores { view: v, target: t } && forall|args: Args, p: Point| #[trigger]
        in_box(args, p, v.rank, v.bounds) ==> (eval_linear(
            args,
            p,
            v.cells[0].offset.linear,
        ) matches Some(o) && 0 <= o && o + v.cells[0].dtype.width <= bytes) && eval_linear(
            args,
            p,
            t.element.linear,
        ) is Some
}

/// The pairs (buffer of the plan back, buffer of the plan out) that hold the same piece are one for
/// one: no buffer stands in two different pairs.
#[verifier::opaque]
pub open spec fn one_for_one(m: Seq<(u64, u64)>) -> bool {
    forall|i: int, j: int|
        0 <= i < m.len() && 0 <= j < m.len() ==> ((#[trigger] m[i]).0 == (#[trigger] m[j]).0) == (
        m[i].1 == m[j].1)
}

/// **Plan `bo.1` leaves what fact `a` of plan `bo.0` finds, of the page that it names by `n`**: at
/// the same place of a piece as long, in the buffer that `m` pairs with the fact's. The number that
/// its fact has beside the page's names is one that each of its records has.
#[verifier::opaque]
pub open spec fn leaves_host_value(
    d: DeploymentData,
    bo: (int, int),
    a: AssertData,
    n: (u64, u64),
    m: Seq<(u64, u64)>,
) -> bool {
    exists|y: int, ka: CopyPositionParams, ke: CopyPositionParams|
        0 <= y < d.plans@[bo.1].exit@.len() && ke.row == n.0 && ke.first == n.1 && (
        ke.device_unit matches Some(p) ==> p < d.plans@[bo.1].frame.params@.len())
            && #[trigger] same_copied_value(a.den(), d.plans@[bo.1].exit@[y].den(), ka, ke)
            && m.contains((buffer_of(a), buffer_of(d.plans@[bo.1].exit@[y]))) && in_piece(
            a.den(),
            length_of(d, bo.0, buffer_of(a))->Some_0,
        ) && length_of(d, bo.0, buffer_of(a)) is Some && length_of(d, bo.0, buffer_of(a))
            == length_of(d, bo.1, buffer_of(d.plans@[bo.1].exit@[y]))
}

/// It leaves the whole page: each offloaded value that plan `b` finds, piece for piece.
#[verifier::opaque]
pub open spec fn leaves_host_page(d: DeploymentData, b: int, o: int, n: (u64, u64)) -> bool {
    exists|m: Seq<(u64, u64)>| #[trigger] one_for_one(m) && page_by(d, b, o, n, m)
}

/// By the pairs `m`.
#[verifier::opaque]
pub open spec fn page_by(
    d: DeploymentData,
    b: int,
    o: int,
    n: (u64, u64),
    m: Seq<(u64, u64)>,
) -> bool {
    forall|x: int|
        0 <= x < d.plans@[b].entry@.len() && host_cache_fact(d, b, #[trigger] d.plans@[b].entry@[x])
            ==> leaves_host_value(d, (b, o), d.plans@[b].entry@[x], n, m)
}

/// Some offloaded value that plan `b` finds, plan `o` leaves for some page: they are of one store.
#[verifier::opaque]
pub open spec fn one_value(d: DeploymentData, b: int, o: int, xy: (int, int)) -> bool {
    &&& 0 <= xy.0 < d.plans@[b].entry@.len() && 0 <= xy.1 < d.plans@[o].exit@.len()
    &&& host_cache_fact(d, b, d.plans@[b].entry@[xy.0]) && host_cache_fact(
        d,
        o,
        d.plans@[o].exit@[xy.1],
    )
    &&& d.plans@[b].entry@[xy.0]->Stores_target.node.den()
        == d.plans@[o].exit@[xy.1]->Stores_target.node.den()
}

/// Plan `o` leaves each offloaded value that plan `b` finds, of each page that it says anything of.
#[verifier::opaque]
pub open spec fn leaves_all(d: DeploymentData, b: int, o: int) -> bool {
    forall|y: int, n: (u64, u64)|
        0 <= y < d.plans@[o].exit@.len() && host_cache_fact(d, o, d.plans@[o].exit@[y])
            && #[trigger] positions_named_by(d.plans@[o].exit@[y].den(), n) ==> leaves_host_page(
            d,
            b,
            o,
            n,
        )
}

/// **What a plan that copies out takes, it takes whole**: for each plan that copies back of the
/// same store.
#[verifier::opaque]
pub open spec fn copies_whole(d: DeploymentData) -> bool {
    forall|b: int, o: int, xy: (int, int)|
        0 <= b < d.plans@.len() && 0 <= o < d.plans@.len() && #[trigger] one_value(d, b, o, xy)
            ==> leaves_all(d, b, o)
}

// ---------------------------------------------------------------- Terms
/// The term reads coordinates below `n` and nothing else.
#[verifier::opaque]
spec fn plain_dims(l: Linear, n: nat) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> ((#[trigger] l.terms[t]).1 matches Var::Dim(d) && d.0 < n)
}

/// Its sum is there and is one, whatever the record.
proof fn lemma_dims_alike(l: Linear, n: nat, x: Args, y: Args, p: Point, k: nat)
    requires
        plain_dims(l, n) && p.len() == n && k <= l.terms.len(),
    ensures
        sum_terms(x, p, l.terms, k) is Some && sum_terms(x, p, l.terms, k) == sum_terms(
            y,
            p,
            l.terms,
            k,
        ),
    decreases k,
{
    if k > 0 {
        lemma_dims_alike(l, n, x, y, p, (k - 1) as nat);
        reveal(plain_dims);
        assert(l.terms[k - 1].1 matches Var::Dim(d) && d.0 < n);
    }
}

/// So is its value.
proof fn lemma_plain_value(l: Linear, n: nat, x: Args, y: Args, p: Point)
    requires
        plain_dims(l, n) && p.len() == n,
    ensures
        eval_linear(x, p, l) is Some && eval_linear(x, p, l) == eval_linear(y, p, l),
{
    lemma_dims_alike(l, n, x, y, p, l.terms.len());
    reveal(plain_dims);
    assert(sum_strides(x, p, l.stride_terms, 0) == Some(0int) && sum_strides(
        y,
        p,
        l.stride_terms,
        0,
    ) == Some(0int));
}

/// The term reads no parameter.
proof fn lemma_plain_for_all(l: Linear, n: nat)
    requires
        plain_dims(l, n),
    ensures
        same_for_all(l, n),
{
    assert forall|x: Args, y: Args, p: Point| p.len() == n implies #[trigger] eval_linear(x, p, l)
        == #[trigger] eval_linear(y, p, l) by {
        lemma_plain_value(l, n, x, y, p);
    }
    reveal(same_for_all);
}

/// `e` is `a`, and after it a multiple of parameter `device_unit` and its opposite, or nothing.
spec fn turned_back(a: Linear, e: Linear, device_unit: Option<u64>) -> bool {
    e.constant == a.constant && e.stride_terms.len() == 0 && match device_unit {
        Some(p) => exists|c: int|
            e.terms == #[trigger] a.terms.push((c, param(p))).push((-c, param(p))),
        None => e.terms == a.terms,
    }
}

/// The multiple and its opposite cancel.
proof fn lemma_turned_back(a: Linear, e: Linear, ke: CopyPositionParams, n: nat)
    requires
        plain_dims(a, n) && turned_back(a, e, ke.device_unit),
    ensures
        same_offsets(a, e, ke, n),
{
    assert forall|x: Args, y: Args, p: Point| p.len() == n && ke.params_are_there(y) implies (
    #[trigger] eval_linear(x, p, a)) is Some && eval_linear(x, p, a) == #[trigger] eval_linear(
        y,
        p,
        e,
    ) by {
        lemma_plain_value(a, n, x, y, p);
        assert(sum_strides(y, p, e.stride_terms, 0) == Some(0int) && sum_strides(
            y,
            p,
            a.stride_terms,
            0,
        ) == Some(0int)) by {
            reveal(plain_dims);
        }
        assert(a.stride_terms.len() == 0) by {
            reveal(plain_dims);
        }
        match ke.device_unit {
            Some(q) => {
                let c = choose|c: int|
                    e.terms == #[trigger] a.terms.push((c, param(q))).push((-c, param(q)));
                lemma_opposites(y, p, a.terms, c, q);
            },
            None => {},
        }
    }
    reveal(same_offsets);
}

/// The sum of the two is nothing.
proof fn lemma_opposites(y: Args, p: Point, ts: Seq<(int, Var)>, c: int, q: u64)
    requires
        y.ints.contains_key(ParamId(q as nat)) && sum_terms(y, p, ts, ts.len()) is Some,
    ensures
        ({
            let us = ts.push((c, param(q))).push((-c, param(q)));
            sum_terms(y, p, us, us.len()) == sum_terms(y, p, ts, ts.len())
        }),
{
    let (one, two) = ((c, param(q)), (-c, param(q)));
    let (us, vs, n) = (ts.push(one), ts.push(one).push(two), ts.len());
    let g = y.ints[ParamId(q as nat)];
    crate::recurrent_state_copies::lemma_sum_front(y, p, ts, one, n);
    crate::recurrent_state_copies::lemma_sum_front(y, p, us, two, n + 1);
    let s = sum_terms(y, p, ts, n)->Some_0;
    assert(us[n as int] == one && var_val(y, p, one.1) == Some(g) && var_val(y, p, two.1) == Some(
        g,
    ));
    crate::page_copies::lemma_sum_step(y, p, us, n + 1, s, g);
    assert(vs[n as int + 1] == two);
    crate::page_copies::lemma_sum_step(y, p, vs, n + 2, s + c * g, g);
    vstd::arithmetic::mul::lemma_mul_unary_negation(c, g);
}

/// `plain_dims`, decided.
fn check_plain_dims(l: &LinearData, n: u64) -> (r: bool)
    ensures
        r ==> plain_dims(l.den(), n as nat),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int|
                0 <= i < t ==> ((#[trigger] l.den().terms[i]).1 matches Var::Dim(d) && d.0 < n),
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Dim(d) if d < n => {},
            _ => return false,
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(plain_dims);
    }
    true
}

/// The parameter whose multiple and opposite stand after `a` in `e`: `Some(None)`, there is none.
fn find_opposite_unit_param(a: &LinearData, e: &LinearData) -> (r: Option<Option<u64>>)
    ensures
        r matches Some(device_unit) ==> turned_back(a.den(), e.den(), device_unit),
{
    if linear_eq(a, e) && e.stride_terms.is_empty() {
        return Some(None);
    }
    let n = a.terms.len();
    if e.constant != a.constant || !e.stride_terms.is_empty() || e.terms.len() < 2 || e.terms.len()
        - 2 != n {
        return None;
    }
    let (p, q) = match (&e.terms[n].1, &e.terms[n + 1].1) {
        (VarData::Param(p), VarData::Param(q)) => (p.0, q.0),
        _ => return None,
    };
    let (c, m) = (e.terms[n].0, e.terms[n + 1].0);
    if p != q || c == i64::MIN || m != -c {
        return None;
    }
    let front = LinearData {
        constant: a.constant,
        terms: crate::recurrent_state_copies::front_of(&e.terms, n),
        stride_terms: Vec::new(),
    };
    let bare = LinearData {
        constant: a.constant,
        terms: crate::recurrent_state_copies::front_of(&a.terms, n),
        stride_terms: Vec::new(),
    };
    if !linear_eq(&front, &bare) {
        return None;
    }
    proof {
        let (us, vs) = (
            a.den().terms.push((c as int, param(p))).push((-c as int, param(p))),
            e.den().terms,
        );
        assert(vs.len() == us.len());
        assert forall|i: int| 0 <= i < us.len() implies #[trigger] vs[i] == us[i] by {
            assert(vs[i] == (e.terms@[i].0 as int, e.terms@[i].1.den()));
            if i < n {
                assert(front.den().terms[i] == bare.den().terms[i]);
                assert(front.terms@[i] == e.terms@[i] && bare.terms@[i] == a.terms@[i]);
                assert(a.den().terms[i] == (a.terms@[i].0 as int, a.terms@[i].1.den()));
            }
        }
        assert(vs =~= us);
    }
    Some(Some(p))
}

// ---------------------------------------------------------------- Two facts
/// The parameters that name the rows of the fact.
pub fn position_params_x(a: &AssertData) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some(n) ==> positions_named_by(a.den(), n),
{
    let t = match a {
        AssertData::Stores { target, .. } => target,
        _ => return None,
    };
    let n = find_name_params(t)?;
    proof {
        assert(named_by(*t, CopyAt { device_unit: 0, row: n.0, first: n.1 }));
        reveal(AssertData::den);
        reveal(names_by);
        reveal(positions_named_by);
    }
    Some(n)
}

/// The fact has one name.
pub(crate) proof fn lemma_positions_named_once(a: MemAssert, m: (u64, u64), n: (u64, u64))
    requires
        positions_named_by(a, m) && positions_named_by(a, n),
    ensures
        m == n,
{
    reveal(positions_named_by);
    reveal(names_by);
    let t = a->Stores_target;
    assert(t.group.linear.terms[0].1 == param(m.0) && t.group.linear.terms[0].1 == param(n.0));
    assert(t.index.linear.terms[0].1 == param(m.1) && t.index.linear.terms[0].1 == param(n.1));
}

/// Each bound of the box is a number, and the two boxes are one.
fn check_same_numbers(v: &Vec<LinearData>, w: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> linears_den(v@) == linears_den(w@) && numbers(linears_den(v@)),
{
    if v.len() != w.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < v.len()
        invariant
            v@.len() == w@.len() && i <= v@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] v@[j]).den() == w@[j].den() && v@[j].terms@.len() == 0
                    && v@[j].stride_terms@.len() == 0,
        decreases v@.len() - i,
    {
        if !v[i].terms.is_empty() || !v[i].stride_terms.is_empty() || !linear_eq(&v[i], &w[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(linears_den(v@) =~= linears_den(w@));
        reveal(numbers);
    }
    true
}

/// `same_copied_value` of what a plan back finds and a plan out, which has so many `params`, leaves
/// under the names `n`.
fn check_same_copied_value(a: &AssertData, e: &AssertData, n: (u64, u64), params: usize) -> (r:
    bool)
    ensures
        r ==> exists|ka: CopyPositionParams, ke: CopyPositionParams|
            ke.row == n.0 && ke.first == n.1 && (ke.device_unit matches Some(p) ==> p < params)
                && #[trigger] same_copied_value(a.den(), e.den(), ka, ke),
{
    let (v, t, w, s) = match (a, e) {
        (AssertData::Stores { view: v, target: t }, AssertData::Stores { view: w, target: s }) => (
            v,
            t,
            w,
            s,
        ),
        _ => return false,
    };
    if !node_eq(&t.node, &s.node) {
        return false;
    }
    let (ka, ke) = match (position_params_x(a), position_params_x(e)) {
        (Some(ka), Some(ke)) => (ka, ke),
        _ => return false,
    };
    if ke.0 != n.0 || ke.1 != n.1 {
        return false;
    }
    if v.rank == 0 || v.rank != w.rank || v.bounds.len() as u64 != v.rank || !check_same_numbers(
        &v.bounds,
        &w.bounds,
    ) || !v.guards.is_empty() || !w.guards.is_empty() {
        return false;
    }
    if v.codec != w.codec || !linear_eq(&v.lane, &w.lane) || !check_plain_dims(&v.lane, v.rank) {
        return false;
    }
    if !affine_eq(&t.element, &s.element) || !t.element.words.is_empty() || !check_plain_dims(
        &t.element.linear,
        v.rank,
    ) {
        return false;
    }
    if v.cells.len() != 1 || w.cells.len() != 1 || v.cells[0].width != w.cells[0].width
        || !v.cells[0].offset.words.is_empty() || !w.cells[0].offset.words.is_empty() {
        return false;
    }
    let (x, y) = (&v.cells[0].offset.linear, &w.cells[0].offset.linear);
    if !check_plain_dims(x, v.rank) {
        return false;
    }
    let device_unit = match find_opposite_unit_param(x, y) {
        Some(device_unit) => device_unit,
        None => return false,
    };
    if let Some(p) = device_unit {
        if p >= params as u64 {
            return false;
        }
    }
    proof {
        let (ka, ke) = (
            CopyPositionParams { row: ka.0, first: ka.1, device_unit: None },
            CopyPositionParams { row: ke.0, first: ke.1, device_unit },
        );
        lemma_same_copied_value(*a, *e, ka, ke);
        assert(ke.row == n.0 && ke.first == n.1 && same_copied_value(a.den(), e.den(), ka, ke));
    }
    true
}

/// What the comparisons say, in the form's words.
proof fn lemma_same_copied_value(
    a: AssertData,
    e: AssertData,
    ka: CopyPositionParams,
    ke: CopyPositionParams,
)
    requires
        positions_named_by(a.den(), (ka.row, ka.first)) && positions_named_by(
            e.den(),
            (ke.row, ke.first),
        ),
        a matches AssertData::Stores { view: v, target: t } && e matches AssertData::Stores {
            view: w,
            target: s,
        } && {
            &&& 0 < v.rank && v.rank == w.rank && v.bounds@.len() == v.rank && linears_den(
                v.bounds@,
            ) == linears_den(w.bounds@) && numbers(linears_den(v.bounds@))
            &&& v.guards@.len() == 0 && w.guards@.len() == 0 && v.codec == w.codec && v.lane.den()
                == w.lane.den() && plain_dims(v.lane.den(), v.rank as nat)
            &&& t.node.den() == s.node.den() && t.element.den() == s.element.den()
                && t.element.words@.len() == 0 && plain_dims(t.element.linear.den(), v.rank as nat)
            &&& v.cells@.len() == 1 && w.cells@.len() == 1 && v.cells@[0].width == w.cells@[0].width
                && v.cells@[0].offset.words@.len() == 0 && w.cells@[0].offset.words@.len() == 0
            &&& plain_dims(v.cells@[0].offset.linear.den(), v.rank as nat) && turned_back(
                v.cells@[0].offset.linear.den(),
                w.cells@[0].offset.linear.den(),
                ke.device_unit,
            )
        },
    ensures
        same_copied_value(a.den(), e.den(), ka, ke),
{
    let (v, t, w, s) = (a->Stores_view, a->Stores_target, e->Stores_view, e->Stores_target);
    let n = v.rank as nat;
    lemma_plain_for_all(v.lane.den(), n);
    lemma_plain_for_all(t.element.linear.den(), n);
    lemma_turned_back(v.cells@[0].offset.linear.den(), w.cells@[0].offset.linear.den(), ke, n);
    assert(names_by(t.den(), ka) && names_by(s.den(), ke)) by {
        reveal(AssertData::den);
        reveal(positions_named_by);
        reveal(names_by);
    }
    reveal(AssertData::den);
    reveal(ViewData::den);
    lemma_view_parts(v);
    lemma_view_parts(w);
    assert(cells_den(v.cells@)[0] == v.cells@[0].den() && cells_den(w.cells@)[0]
        == w.cells@[0].den());
    reveal(same_copied_value);
}

// ---------------------------------------------------------------- Two plans
/// Where the list has the number.
proof fn lemma_number_on(l: Seq<usize>, y: int) -> (i: int)
    requires
        exists|i: int| 0 <= i < l.len() && #[trigger] l[i] == y,
    ensures
        0 <= i < l.len() && l[i] == y,
{
    choose|i: int| 0 <= i < l.len() && #[trigger] l[i] == y
}

/// Where the list has the page's name.
proof fn lemma_name_on(l: Seq<(u64, u64)>, n: (u64, u64)) -> (i: int)
    requires
        l.contains(n),
    ensures
        0 <= i < l.len() && l[i] == n,
{
    choose|i: int| 0 <= i < l.len() && l[i] == n
}

/// `host_cache_fact`, decided.
pub fn host_cache_fact_x(d: &DeploymentData, q: usize, a: &AssertData) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r == host_cache_fact(*d, q as int, *a),
{
    proof {
        reveal(host_cache_fact);
    }
    match a {
        AssertData::Stores { view, .. } => by_param_x(a) && !view.cells.is_empty() && check_on_host(
            d,
            q,
            view.cells[0].buffer.0,
        ),
        _ => false,
    }
}

/// The facts about offloaded values of `xs`, which plan `q` has at one end.
pub fn host_cache_facts(d: &DeploymentData, q: usize, xs: &Vec<AssertData>, steps: &mut u64) -> (l:
    Vec<usize>)
    requires
        q < d.plans@.len(),
    ensures
        forall|i: int|
            0 <= i < l@.len() ==> #[trigger] l@[i] < xs@.len() && host_cache_fact(
                *d,
                q as int,
                xs@[l@[i] as int],
            ),
        forall|x: int|
            0 <= x < xs@.len() && host_cache_fact(*d, q as int, #[trigger] xs@[x]) ==> exists|
                i: int,
            |
                0 <= i < l@.len() && #[trigger] l@[i] == x,
{
    count(steps, xs.len() as u64);
    let mut l: Vec<usize> = Vec::new();
    let mut x: usize = 0;
    while x < xs.len()
        invariant
            q < d.plans@.len() && x <= xs@.len(),
            forall|i: int|
                0 <= i < l@.len() ==> #[trigger] l@[i] < xs@.len() && host_cache_fact(
                    *d,
                    q as int,
                    xs@[l@[i] as int],
                ),
            forall|y: int|
                0 <= y < x && host_cache_fact(*d, q as int, #[trigger] xs@[y]) ==> exists|i: int|
                    0 <= i < l@.len() && #[trigger] l@[i] == y,
        decreases xs@.len() - x,
    {
        if host_cache_fact_x(d, q, &xs[x]) {
            let ghost before = l@;
            l.push(x);
            proof {
                assert(l@[before.len() as int] == x);
                assert forall|y: int|
                    0 <= y < x + 1 && host_cache_fact(
                        *d,
                        q as int,
                        #[trigger] xs@[y],
                    ) implies exists|i: int| 0 <= i < l@.len() && #[trigger] l@[i] == y by {
                    if y < x {
                        let i = lemma_number_on(before, y);
                        assert(l@[i] == y);
                    }
                }
            }
        }
        x += 1;
    }
    l
}

/// Whether the two plans have a value in common.
fn check_plans_share_value(
    d: &DeploymentData,
    bo: (usize, usize),
    fs: (&[usize], &[usize]),
    steps: &mut u64,
) -> (r: bool)
    requires
        bo.0 < d.plans@.len() && bo.1 < d.plans@.len(),
        listed(*d, bo.0 as int, facts_at(*d, bo.0 as int, false), fs.0@) && listed(
            *d,
            bo.1 as int,
            facts_at(*d, bo.1 as int, true),
            fs.1@,
        ),
    ensures
        !r ==> !copies_meet(*d, bo.0 as int, bo.1 as int),
{
    proof {
        lemma_found_listed(*d, bo.0 as int, fs.0@);
        lemma_left_listed(*d, bo.1 as int, fs.1@);
    }
    let (es, ls) = (&d.plans[bo.0].entry, &d.plans[bo.1].exit);
    let mut i: usize = 0;
    while i < fs.0.len()
        invariant
            bo.0 < d.plans@.len() && bo.1 < d.plans@.len() && *es == d.plans@[bo.0 as int].entry
                && *ls == d.plans@[bo.1 as int].exit && i <= fs.0@.len(),
            forall|k: int| 0 <= k < fs.0@.len() ==> #[trigger] fs.0@[k] < es@.len(),
            forall|k: int| 0 <= k < fs.1@.len() ==> #[trigger] fs.1@[k] < ls@.len(),
            forall|k: int, m: int|
                0 <= k < i && 0 <= m < fs.1@.len() ==> !one_value(
                    *d,
                    bo.0 as int,
                    bo.1 as int,
                    (#[trigger] fs.0@[k] as int, #[trigger] fs.1@[m] as int),
                ),
        decreases fs.0@.len() - i,
    {
        let x = fs.0[i];
        count(steps, fs.1.len() as u64);
        let mut j: usize = 0;
        while j < fs.1.len()
            invariant
                bo.0 < d.plans@.len() && bo.1 < d.plans@.len() && *es == d.plans@[bo.0 as int].entry
                    && *ls == d.plans@[bo.1 as int].exit && j <= fs.1@.len(),
                i < fs.0@.len() && x == fs.0@[i as int] && x < es@.len(),
                forall|k: int| 0 <= k < fs.1@.len() ==> #[trigger] fs.1@[k] < ls@.len(),
                forall|m: int|
                    0 <= m < j ==> !one_value(
                        *d,
                        bo.0 as int,
                        bo.1 as int,
                        (x as int, #[trigger] fs.1@[m] as int),
                    ),
            decreases fs.1@.len() - j,
        {
            proof {
                reveal(one_value);
                reveal(host_cache_fact);
            }
            if let (AssertData::Stores { target: t, .. }, AssertData::Stores { target: s, .. }) = (
                &es[x],
                &ls[fs.1[j]],
            ) {
                if node_eq(&t.node, &s.node) {
                    return true;
                }
            }
            j += 1;
        }
        i += 1;
    }
    proof {
        reveal(copies_meet);
        assert forall|xy: (int, int)| !#[trigger] one_value(*d, bo.0 as int, bo.1 as int, xy) by {
            if one_value(*d, bo.0 as int, bo.1 as int, xy) {
                reveal(one_value);
                let k = lemma_number_on(fs.0@, xy.0);
                let m = lemma_number_on(fs.1@, xy.1);
                assert(!one_value(
                    *d,
                    bo.0 as int,
                    bo.1 as int,
                    (fs.0@[k] as int, fs.1@[m] as int),
                ));
            }
        }
    }
    false
}

/// `length_of`, computed.
fn compute_length(d: &DeploymentData, q: usize, x: u64) -> (r: Option<i64>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(n) ==> length_of(*d, q as int, x) == Some(n as int),
{
    proof {
        reveal(length_of);
    }
    let f = &d.plans[q].frame;
    if x >= f.buffers.len() as u64 || f.buffers[x as usize].alloc >= f.allocs.len() as u64 {
        return None;
    }
    let b = &f.buffers[x as usize];
    let ts = &f.allocs[b.alloc as usize].tiles;
    if b.first != 0 || b.count != 1 || ts.len() != 1 || !ts[0].terms.is_empty()
        || !ts[0].stride_terms.is_empty() || ts[0].constant < 0 {
        return None;
    }
    Some(ts[0].constant)
}

/// Every bound is a number above 0, and `ds` are the ranges of the coordinates.
#[verifier::opaque]
spec fn all_ranged(bs: Seq<LinearData>, ds: Seq<Ivl>) -> bool {
    ds.len() <= bs.len() && forall|i: int|
        0 <= i < ds.len() ==> is_plain(#[trigger] bs[i]) && ds[i] == (
            0i64,
            (bs[i].constant - 1) as i64,
        )
}

/// A point of the box is in the ranges.
proof fn lemma_point_ranged(v: ViewData, ds: Seq<Ivl>, args: Args, p: Point)
    requires
        all_ranged(v.bounds@, ds) && ds.len() == v.bounds@.len() && in_box(
            args,
            p,
            v.rank as nat,
            linears_den(v.bounds@),
        ),
    ensures
        in_ranges(args, p, Seq::<Ivl>::empty(), ds) && p.len() == v.rank,
{
    reveal(all_ranged);
    reveal(in_ranges);
    reveal(params_in);
    let bs = linears_den(v.bounds@);
    assert(bs.len() == v.bounds@.len());
    assert forall|i: int| 0 <= i < ds.len() implies within(#[trigger] p[i], ds[i]) by {
        let b = v.bounds@[i];
        assert(bs[i] == b.den());
        lemma_plain(b);
        lemma_lin0(args, p, b.constant as int);
        assert(eval_linear(args, p, bs[i]) == Some(b.constant as int));
    }
}

/// `in_piece`, decided.
fn check_in_piece(a: &AssertData, bytes: i64) -> (r: bool)
    ensures
        r ==> in_piece(a.den(), bytes as int),
{
    let (v, t) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return false,
    };
    if v.cells.len() != 1 || v.bounds.len() as u64 != v.rank || !check_plain_dims(
        &t.element.linear,
        v.rank,
    ) {
        return false;
    }
    let mut ds: Vec<Ivl> = Vec::new();
    proof {
        reveal(all_ranged);
    }
    while ds.len() < v.bounds.len()
        invariant
            all_ranged(v.bounds@, ds@),
        decreases v.bounds@.len() - ds@.len(),
    {
        let b = &v.bounds[ds.len()];
        if b.constant <= 0 || !b.terms.is_empty() || !b.stride_terms.is_empty() {
            return false;
        }
        let d: Ivl = (0, b.constant - 1);
        ds.push(d);
        proof {
            reveal(all_ranged);
        }
    }
    let none: Vec<Ivl> = Vec::new();
    let (l, w) = (&v.cells[0].offset.linear, v.cells[0].width);
    let s = match linear_range(l, &none, &ds) {
        Some(s) => s,
        None => return false,
    };
    if s.0 < 0 || s.1 < 0 || w > i64::MAX as u64 || s.1 > bytes || bytes - s.1 < w as i64 {
        return false;
    }
    proof {
        assert(none@ =~= Seq::<Ivl>::empty());
        reveal(AssertData::den);
        reveal(ViewData::den);
        lemma_view_parts(*v);
        let (vd, td) = (v.den(), t.den());
        assert(cells_den(v.cells@)[0] == v.cells@[0].den());
        assert forall|args: Args, p: Point| #[trigger] in_box(args, p, vd.rank, vd.bounds) implies (
        eval_linear(args, p, vd.cells[0].offset.linear) matches Some(o) && 0 <= o && o
            + vd.cells[0].dtype.width <= bytes) && eval_linear(
            args,
            p,
            td.element.linear,
        ) is Some by {
            lemma_point_ranged(*v, ds@, args, p);
            assert(val_in(eval_linear(args, p, l.den()), s));
            lemma_plain_value(t.element.linear.den(), v.rank as nat, args, args, p);
        }
        reveal(in_piece);
    }
    true
}

/// The buffer of the fact's first cell.
fn first_cell_buffer(a: &AssertData) -> (r: Option<u64>)
    ensures
        r matches Some(b) ==> b == buffer_of(*a),
{
    match a {
        AssertData::Stores { view, .. } if !view.cells.is_empty() => Some(view.cells[0].buffer.0),
        _ => None,
    }
}

/// Puts the pair on the list, if no other pair has one of the two.
fn pair_up(m: &mut Vec<(u64, u64)>, x: (u64, u64)) -> (r: bool)
    requires
        one_for_one(old(m)@),
    ensures
        one_for_one(final(m)@) && old(m)@.is_prefix_of(final(m)@),
        r ==> final(m)@.contains(x),
{
    let ghost before = m@;
    let mut i: usize = 0;
    while i < m.len()
        invariant
            m@ == before && before == old(m)@ && one_for_one(before) && i <= m@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] m@[j]).0 != x.0 && m@[j].1 != x.1,
        decreases m@.len() - i,
    {
        if m[i].0 == x.0 || m[i].1 == x.1 {
            let r = m[i].0 == x.0 && m[i].1 == x.1;
            assert(r ==> m@[i as int] == x);
            return r;
        }
        i += 1;
    }
    m.push(x);
    proof {
        reveal(one_for_one);
        assert(m@[before.len() as int] == x);
        assert forall|i: int, j: int| 0 <= i < m@.len() && 0 <= j < m@.len() implies ((
        #[trigger] m@[i]).0 == (#[trigger] m@[j]).0) == (m@[i].1 == m@[j].1) by {
            if i < before.len() {
                assert(m@[i] == before[i]);
            }
            if j < before.len() {
                assert(m@[j] == before[j]);
            }
        }
    }
    true
}

/// A longer list has the pair too.
proof fn lemma_left_grows(
    d: DeploymentData,
    bo: (int, int),
    a: AssertData,
    n: (u64, u64),
    m: Seq<(u64, u64)>,
    k: Seq<(u64, u64)>,
)
    requires
        leaves_host_value(d, bo, a, n, m) && m.is_prefix_of(k),
    ensures
        leaves_host_value(d, bo, a, n, k),
{
    reveal(leaves_host_value);
    let (y, ka, ke) = choose|y: int, ka: CopyPositionParams, ke: CopyPositionParams|
        0 <= y < d.plans@[bo.1].exit@.len() && ke.row == n.0 && ke.first == n.1 && (
        ke.device_unit matches Some(p) ==> p < d.plans@[bo.1].frame.params@.len())
            && #[trigger] same_copied_value(a.den(), d.plans@[bo.1].exit@[y].den(), ka, ke)
            && m.contains((buffer_of(a), buffer_of(d.plans@[bo.1].exit@[y]))) && in_piece(
            a.den(),
            length_of(d, bo.0, buffer_of(a))->Some_0,
        ) && length_of(d, bo.0, buffer_of(a)) is Some && length_of(d, bo.0, buffer_of(a))
            == length_of(d, bo.1, buffer_of(d.plans@[bo.1].exit@[y]));
    let x = (buffer_of(a), buffer_of(d.plans@[bo.1].exit@[y]));
    let i = choose|i: int| 0 <= i < m.len() && m[i] == x;
    assert(k[i] == x);
}

/// Where among the facts about offloaded values `l` of plan `bo.1` the one stands that leaves what
/// `a` finds of page `n`, looked for from place `from` on: a plan's facts stand page by page, so
/// the next one is the one.
fn find_left_host_value(
    d: &DeploymentData,
    bo: (usize, usize),
    lf: (&[usize], usize),
    a: &AssertData,
    n: (u64, u64),
    m: &mut Vec<(u64, u64)>,
    steps: &mut u64,
) -> (r: Option<usize>)
    requires
        bo.0 < d.plans@.len() && bo.1 < d.plans@.len() && forall|k: int|
            0 <= k < lf.0@.len() ==> #[trigger] lf.0@[k] < d.plans@[bo.1 as int].exit@.len(),
        one_for_one(old(m)@),
    ensures
        one_for_one(final(m)@) && old(m)@.is_prefix_of(final(m)@),
        r matches Some(at) ==> at < lf.0@.len() && at < usize::MAX && leaves_host_value(
            *d,
            (bo.0 as int, bo.1 as int),
            *a,
            n,
            final(m)@,
        ),
{
    let (l, from) = lf;
    let o = bo.1;
    let bytes = compute_length(d, bo.0, first_cell_buffer(a)?)?;
    if !check_in_piece(a, bytes) {
        return None;
    }
    let len = l.len();
    let start = if from < len {
        from
    } else {
        0
    };
    let mut k: usize = 0;
    while k < len
        invariant
            len == l@.len() && start <= len && k <= len && (0 < len ==> start < len),
            o == bo.1 && bo.0 < d.plans@.len() && o < d.plans@.len() && forall|k: int|
                0 <= k < l@.len() ==> #[trigger] l@[k] < d.plans@[o as int].exit@.len(),
            in_piece(a.den(), bytes as int) && l@ == lf.0@ && m@ == old(m)@ && one_for_one(m@)
                && length_of(*d, bo.0 as int, buffer_of(*a)) == Some(bytes as int),
        decreases len - k,
    {
        count(steps, 1);
        let at = if k < len - start {
            start + k
        } else {
            k - (len - start)
        };
        let e = &d.plans[o].exit[l[at]];
        if check_same_copied_value(a, e, n, d.plans[o].frame.params.len()) {
            // The first fact about the value says where it lies. Another one does not mend it.
            let (x, y) = (first_cell_buffer(a)?, first_cell_buffer(e)?);
            if compute_length(d, o, y)? != bytes || !pair_up(m, (x, y)) {
                return None;
            }
            proof {
                reveal(leaves_host_value);
            }
            return Some(at);
        }
        k += 1;
    }
    None
}

/// The names of the pages that plan `o`'s facts about offloaded values `l` say, each once. `None`:
/// one of them has no such name.
fn pages_named(d: &DeploymentData, o: usize, l: &[usize], steps: &mut u64) -> (r: Option<
    Vec<(u64, u64)>,
>)
    requires
        o < d.plans@.len() && forall|k: int|
            0 <= k < l@.len() ==> #[trigger] l@[k] < d.plans@[o as int].exit@.len(),
    ensures
        r matches Some(ns) ==> forall|k: int, n: (u64, u64)|
            0 <= k < l@.len() && #[trigger] positions_named_by(
                d.plans@[o as int].exit@[#[trigger] l@[k] as int].den(),
                n,
            ) ==> ns@.contains(n),
{
    count(steps, l.len() as u64);
    let mut ns: Vec<(u64, u64)> = Vec::new();
    let mut k: usize = 0;
    while k < l.len()
        invariant
            o < d.plans@.len() && k <= l@.len() && forall|k: int|
                0 <= k < l@.len() ==> #[trigger] l@[k] < d.plans@[o as int].exit@.len(),
            forall|j: int, n: (u64, u64)|
                0 <= j < k && #[trigger] positions_named_by(
                    d.plans@[o as int].exit@[#[trigger] l@[j] as int].den(),
                    n,
                ) ==> ns@.contains(n),
        decreases l@.len() - k,
    {
        let e = &d.plans[o].exit[l[k]];
        let n = position_params_x(e)?;
        let ghost before = ns@;
        // The facts of a page stand together, so the last name is the one to look at.
        let last = !ns.is_empty() && ns[ns.len() - 1].0 == n.0 && ns[ns.len() - 1].1 == n.1;
        if !last {
            ns.push(n);
        }
        proof {
            assert(ns@.contains(n)) by {
                assert(ns@[ns@.len() - 1] == n);
            }
            assert forall|j: int, m: (u64, u64)|
                0 <= j < k + 1 && #[trigger] positions_named_by(
                    d.plans@[o as int].exit@[#[trigger] l@[j] as int].den(),
                    m,
                ) implies ns@.contains(m) by {
                if j < k {
                    assert(before.contains(m));
                    let i = lemma_name_on(before, m);
                    assert(ns@[i] == m);
                } else {
                    lemma_positions_named_once(e.den(), n, m);
                }
            }
        }
        k += 1;
    }
    Some(ns)
}

/// Plan `bo.1` leaves each offloaded value that plan `bo.0` finds, of each page that it names; or
/// the first that it does not: the entry fact, and the page's names.
fn check_leaves_all(
    d: &DeploymentData,
    bo: (usize, usize),
    fs: (&[usize], &[usize]),
    steps: &mut u64,
) -> (r: Result<(), Vec<i64>>)
    requires
        bo.0 < d.plans@.len() && bo.1 < d.plans@.len(),
        listed(*d, bo.0 as int, facts_at(*d, bo.0 as int, false), fs.0@) && listed(
            *d,
            bo.1 as int,
            facts_at(*d, bo.1 as int, true),
            fs.1@,
        ),
    ensures
        r is Ok ==> leaves_all(*d, bo.0 as int, bo.1 as int),
{
    proof {
        lemma_found_listed(*d, bo.0 as int, fs.0@);
        lemma_left_listed(*d, bo.1 as int, fs.1@);
    }
    let (b, o) = bo;
    let ns = match pages_named(d, o, fs.1, steps) {
        Some(ns) => ns,
        None => return Err(vec![]),
    };
    let mut from: usize = 0;
    let mut k: usize = 0;
    while k < ns.len()
        invariant
            b == bo.0 && o == bo.1 && b < d.plans@.len() && o < d.plans@.len() && k <= ns@.len(),
            forall|i: int|
                0 <= i < fs.0@.len() ==> #[trigger] fs.0@[i] < d.plans@[b as int].entry@.len(),
            forall|i: int|
                0 <= i < fs.1@.len() ==> #[trigger] fs.1@[i] < d.plans@[o as int].exit@.len(),
            forall|x: int|
                0 <= x < d.plans@[b as int].entry@.len() && host_cache_fact(
                    *d,
                    b as int,
                    #[trigger] d.plans@[b as int].entry@[x],
                ) ==> exists|i: int| 0 <= i < fs.0@.len() && #[trigger] fs.0@[i] == x,
            forall|j: int|
                0 <= j < k ==> leaves_host_page(*d, b as int, o as int, #[trigger] ns@[j]),
        decreases ns@.len() - k,
    {
        let (next, m) = find_left_page(d, bo, fs, ns[k], from, steps)?;
        assert(leaves_host_page(*d, b as int, o as int, ns@[k as int])) by {
            reveal(leaves_host_page);
            assert(one_for_one(m@) && page_by(*d, b as int, o as int, ns@[k as int], m@));
        }
        from = next;
        k += 1;
    }
    proof {
        assert forall|y: int, n: (u64, u64)|
            0 <= y < d.plans@[o as int].exit@.len() && host_cache_fact(
                *d,
                o as int,
                d.plans@[o as int].exit@[y],
            ) && #[trigger] positions_named_by(
                d.plans@[o as int].exit@[y].den(),
                n,
            ) implies leaves_host_page(*d, b as int, o as int, n) by {
            let i = lemma_number_on(fs.1@, y);
            assert(positions_named_by(d.plans@[o as int].exit@[fs.1@[i] as int].den(), n));
            assert(ns@.contains(n));
            let j = lemma_name_on(ns@, n);
            assert(leaves_host_page(*d, b as int, o as int, ns@[j]));
        }
        reveal(leaves_all);
    }
    Ok(())
}

/// Where the next page's facts begin, and which buffers hold the same pieces of this one.
type PageLeft = (usize, Vec<(u64, u64)>);

/// One page.
fn find_left_page(
    d: &DeploymentData,
    bo: (usize, usize),
    fs: (&[usize], &[usize]),
    n: (u64, u64),
    start: usize,
    steps: &mut u64,
) -> (r: Result<PageLeft, Vec<i64>>)
    requires
        bo.0 < d.plans@.len() && bo.1 < d.plans@.len(),
        forall|i: int|
            0 <= i < fs.0@.len() ==> #[trigger] fs.0@[i] < d.plans@[bo.0 as int].entry@.len(),
        forall|i: int|
            0 <= i < fs.1@.len() ==> #[trigger] fs.1@[i] < d.plans@[bo.1 as int].exit@.len(),
        forall|x: int|
            0 <= x < d.plans@[bo.0 as int].entry@.len() && host_cache_fact(
                *d,
                bo.0 as int,
                #[trigger] d.plans@[bo.0 as int].entry@[x],
            ) ==> exists|i: int| 0 <= i < fs.0@.len() && #[trigger] fs.0@[i] == x,
    ensures
        r matches Ok(x) ==> one_for_one(x.1@) && page_by(*d, bo.0 as int, bo.1 as int, n, x.1@),
{
    let mut m: Vec<(u64, u64)> = Vec::new();
    proof {
        reveal(one_for_one);
    }
    let (mut from, mut i): (usize, usize) = (start, 0);
    while i < fs.0.len()
        invariant
            bo.0 < d.plans@.len() && bo.1 < d.plans@.len() && i <= fs.0@.len() && one_for_one(m@),
            forall|i: int|
                0 <= i < fs.0@.len() ==> #[trigger] fs.0@[i] < d.plans@[bo.0 as int].entry@.len(),
            forall|i: int|
                0 <= i < fs.1@.len() ==> #[trigger] fs.1@[i] < d.plans@[bo.1 as int].exit@.len(),
            forall|j: int|
                0 <= j < i ==> leaves_host_value(
                    *d,
                    (bo.0 as int, bo.1 as int),
                    d.plans@[bo.0 as int].entry@[#[trigger] fs.0@[j] as int],
                    n,
                    m@,
                ),
        decreases fs.0@.len() - i,
    {
        let x = fs.0[i];
        let ghost before = m@;
        match find_left_host_value(d, bo, (fs.1, from), &d.plans[bo.0].entry[x], n, &mut m, steps) {
            Some(at) => from = at + 1,
            None => return Err(vec![x as i64, n.0 as i64, n.1 as i64]),
        }
        assert forall|j: int| 0 <= j < i + 1 implies leaves_host_value(
            *d,
            (bo.0 as int, bo.1 as int),
            d.plans@[bo.0 as int].entry@[#[trigger] fs.0@[j] as int],
            n,
            m@,
        ) by {
            if j < i {
                lemma_left_grows(
                    *d,
                    (bo.0 as int, bo.1 as int),
                    d.plans@[bo.0 as int].entry@[fs.0@[j] as int],
                    n,
                    before,
                    m@,
                );
            }
        }
        i += 1;
    }
    proof {
        assert(page_by(*d, bo.0 as int, bo.1 as int, n, m@)) by {
            reveal(page_by);
            assert forall|x: int|
                0 <= x < d.plans@[bo.0 as int].entry@.len() && host_cache_fact(
                    *d,
                    bo.0 as int,
                    #[trigger] d.plans@[bo.0 as int].entry@[x],
                ) implies leaves_host_value(
                *d,
                (bo.0 as int, bo.1 as int),
                d.plans@[bo.0 as int].entry@[x],
                n,
                m@,
            ) by {
                let i = lemma_number_on(fs.0@, x);
                assert(leaves_host_value(
                    *d,
                    (bo.0 as int, bo.1 as int),
                    d.plans@[bo.0 as int].entry@[fs.0@[i] as int],
                    n,
                    m@,
                ));
            }
        }
    }
    Ok((from, m))
}

/// The facts about offloaded values of every plan, at one end.
fn host_cache_facts_of_plans(d: &DeploymentData, last: bool, steps: &mut u64) -> (r: Ragged<usize>)
    ensures
        r@.len() == d.plans@.len() && forall|p: int|
            0 <= p < d.plans@.len() ==> #[trigger] listed(*d, p, facts_at(*d, p, last), r@[p]),
{
    let mut r: Ragged<usize> = Ragged::with_capacity(d.plans.len(), 0);
    while r.rows() < d.plans.len()
        invariant
            r@.len() <= d.plans@.len() && forall|p: int|
                0 <= p < r@.len() ==> #[trigger] listed(*d, p, facts_at(*d, p, last), r@[p]),
        decreases d.plans@.len() - r@.len(),
    {
        let p = r.rows();
        let l = host_cache_facts(
            d,
            p,
            if last {
                &d.plans[p].exit
            } else {
                &d.plans[p].entry
            },
            steps,
        );
        assert(listed(*d, p as int, facts_at(*d, p as int, last), l@)) by {
            reveal(listed);
        }
        r.append_row(l);
    }
    r
}

/// What plan `p` says at its end (`last`) or its start.
spec fn facts_at(d: DeploymentData, p: int, last: bool) -> Seq<AssertData> {
    if last {
        d.plans@[p].exit@
    } else {
        d.plans@[p].entry@
    }
}

/// `l` are the facts about offloaded values of plan `p` among `xs`.
#[verifier::opaque]
spec fn listed(d: DeploymentData, p: int, xs: Seq<AssertData>, l: Seq<usize>) -> bool {
    &&& forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] < xs.len()
    &&& forall|x: int|
        0 <= x < xs.len() && host_cache_fact(d, p, #[trigger] xs[x]) ==> exists|i: int|
            0 <= i < l.len() && #[trigger] l[i] == x
}

/// The list at a plan's start.
proof fn lemma_found_listed(d: DeploymentData, p: int, l: Seq<usize>)
    requires
        0 <= p < d.plans@.len() && listed(d, p, facts_at(d, p, false), l),
    ensures
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] < d.plans@[p].entry@.len(),
        forall|x: int|
            0 <= x < d.plans@[p].entry@.len() && host_cache_fact(
                d,
                p,
                #[trigger] d.plans@[p].entry@[x],
            ) ==> exists|i: int| 0 <= i < l.len() && #[trigger] l[i] == x,
{
    reveal(listed);
}

/// And at its end.
proof fn lemma_left_listed(d: DeploymentData, p: int, l: Seq<usize>)
    requires
        0 <= p < d.plans@.len() && listed(d, p, facts_at(d, p, true), l),
    ensures
        forall|i: int| 0 <= i < l.len() ==> #[trigger] l[i] < d.plans@[p].exit@.len(),
        forall|x: int|
            0 <= x < d.plans@[p].exit@.len() && host_cache_fact(
                d,
                p,
                #[trigger] d.plans@[p].exit@[x],
            ) ==> exists|i: int| 0 <= i < l.len() && #[trigger] l[i] == x,
{
    reveal(listed);
}

/// **`copies_whole`, decided**, or the refusal of the first plan out that leaves a value out. A
/// deployment that copies nothing pays one look at each fact.
pub fn check_copies_whole(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> copies_whole(*d),
{
    let (found, left) = (
        host_cache_facts_of_plans(d, false, steps),
        host_cache_facts_of_plans(d, true, steps),
    );
    let mut b: usize = 0;
    while b < d.plans.len()
        invariant
            b <= d.plans@.len() && found@.len() == d.plans@.len() && left@.len() == d.plans@.len(),
            forall|p: int|
                0 <= p < d.plans@.len() ==> #[trigger] listed(
                    *d,
                    p,
                    facts_at(*d, p, false),
                    found@[p],
                ),
            forall|p: int|
                0 <= p < d.plans@.len() ==> #[trigger] listed(
                    *d,
                    p,
                    facts_at(*d, p, true),
                    left@[p],
                ),
            forall|c: int, o: int, xy: (int, int)|
                0 <= c < b && 0 <= o < d.plans@.len() && #[trigger] one_value(*d, c, o, xy)
                    ==> leaves_all(*d, c, o),
        decreases d.plans@.len() - b,
    {
        let mut o: usize = 0;
        while o < d.plans.len()
            invariant
                b < d.plans@.len() && o <= d.plans@.len() && found@.len() == d.plans@.len()
                    && left@.len() == d.plans@.len(),
                forall|p: int|
                    0 <= p < d.plans@.len() ==> #[trigger] listed(
                        *d,
                        p,
                        facts_at(*d, p, false),
                        found@[p],
                    ),
                forall|p: int|
                    0 <= p < d.plans@.len() ==> #[trigger] listed(
                        *d,
                        p,
                        facts_at(*d, p, true),
                        left@[p],
                    ),
                forall|q: int, xy: (int, int)|
                    0 <= q < o && #[trigger] one_value(*d, b as int, q, xy) ==> leaves_all(
                        *d,
                        b as int,
                        q,
                    ),
            decreases d.plans@.len() - o,
        {
            assert(listed(*d, b as int, facts_at(*d, b as int, false), found@[b as int]) && listed(
                *d,
                o as int,
                facts_at(*d, o as int, true),
                left@[o as int],
            ));
            let fs = (found.row(b), left.row(o));
            assert(fs.0@ == found@[b as int] && fs.1@ == left@[o as int]);
            let met = check_plans_share_value(d, (b, o), fs, steps);
            if met {
                match check_leaves_all(d, (b, o), fs, steps) {
                    Ok(()) => {
                        assert(leaves_all(*d, b as int, o as int));
                    },
                    Err(at) => {
                        let mut values = at;
                        values.insert(0, o as i64);
                        let site = Site {
                            plan: Some(b as u64),
                            unit: None,
                            contract: None,
                            buffer: None,
                            port: None,
                            node: None,
                        };
                        return Err(
                            Refusal::Failed {
                                rule: Rule::ReachingDefs,
                                cause: CAUSE_COPY_PART,
                                site,
                                values,
                            },
                        );
                    },
                }
            } else {
                assert(!copies_meet(*d, b as int, o as int));
                proof {
                    reveal(copies_meet);
                }
            }
            assert(forall|xy: (int, int)| #[trigger]
                one_value(*d, b as int, o as int, xy) ==> leaves_all(*d, b as int, o as int));
            o += 1;
        }
        b += 1;
    }
    proof {
        reveal(copies_whole);
    }
    Ok(())
}

// ---------------------------------------------------------------- For a record that copies back
/// Some exit fact about an offloaded value, of plan `o`, names its rows by `n`: the plan copies the
/// page of these numbers out.
#[verifier::opaque]
pub open spec fn names_page(d: DeploymentData, o: int, n: (u64, u64)) -> bool {
    exists|y: int|
        0 <= y < d.plans@[o].exit@.len() && host_cache_fact(d, o, d.plans@[o].exit@[y])
            && #[trigger] positions_named_by(d.plans@[o].exit@[y].den(), n)
}

/// The two plans have a value in common, so they are of one store.
#[verifier::opaque]
pub open spec fn copies_meet(d: DeploymentData, b: int, o: int) -> bool {
    exists|xy: (int, int)| #[trigger] one_value(d, b, o, xy)
}

/// **The pairs (buffer of plan `b`, buffer of plan `o`) that hold the same piece of the page `n`
/// that plan `o` took** (`page_by`). `None`: plan `o` leaves a value of that page out, or the
/// buffers do not pair one for one.
pub fn page_pairs(d: &DeploymentData, b: usize, o: usize, n: (u64, u64), steps: &mut u64) -> (r:
    Option<Vec<(u64, u64)>>)
    requires
        b < d.plans@.len() && o < d.plans@.len(),
    ensures
        r matches Some(m) ==> one_for_one(m@) && page_by(*d, b as int, o as int, n, m@),
{
    let found = host_cache_facts(d, b, &d.plans[b].entry, steps);
    let left = host_cache_facts(d, o, &d.plans[o].exit, steps);
    let fs = (found.as_slice(), left.as_slice());
    proof {
        assert(fs.0@ == found@ && fs.1@ == left@);
        let (entry, exit) = (d.plans@[b as int].entry@, d.plans@[o as int].exit@);
        assert forall|i: int| 0 <= i < fs.0@.len() implies #[trigger] fs.0@[i] < entry.len() by {
            assert(found@[i] < entry.len());
        }
        assert forall|i: int| 0 <= i < fs.1@.len() implies #[trigger] fs.1@[i] < exit.len() by {
            assert(left@[i] < exit.len());
        }
        assert forall|x: int|
            0 <= x < entry.len() && host_cache_fact(
                *d,
                b as int,
                #[trigger] entry[x],
            ) implies exists|i: int| 0 <= i < fs.0@.len() && #[trigger] fs.0@[i] == x by {
            let i = lemma_number_on(found@, x);
            assert(fs.0@[i] == x);
        }
    }
    match find_left_page(d, (b, o), fs, n, 0, steps) {
        Ok((_, m)) => Some(m),
        Err(_) => None,
    }
}

/// Whether plan `o` copies the page of these numbers out.
pub fn names_page_x(d: &DeploymentData, o: usize, n: (u64, u64), steps: &mut u64) -> (r: bool)
    requires
        o < d.plans@.len(),
    ensures
        r ==> names_page(*d, o as int, n),
{
    let xs = &d.plans[o].exit;
    count(steps, xs.len() as u64);
    let mut y: usize = 0;
    while y < xs.len()
        invariant
            o < d.plans@.len() && *xs == d.plans@[o as int].exit && y <= xs@.len(),
        decreases xs@.len() - y,
    {
        if host_cache_fact_x(d, o, &xs[y]) {
            if let Some(m) = position_params_x(&xs[y]) {
                if m.0 == n.0 && m.1 == n.1 {
                    proof {
                        reveal(names_page);
                        assert(positions_named_by(d.plans@[o as int].exit@[y as int].den(), n));
                    }
                    return true;
                }
            }
        }
        y += 1;
    }
    false
}

/// Whether the two plans have a value in common.
pub fn copies_meet_x(d: &DeploymentData, b: usize, o: usize, steps: &mut u64) -> (r: bool)
    requires
        b < d.plans@.len() && o < d.plans@.len(),
    ensures
        r ==> copies_meet(*d, b as int, o as int),
{
    let (es, ls) = (&d.plans[b].entry, &d.plans[o].exit);
    let mut x: usize = 0;
    while x < es.len()
        invariant
            b < d.plans@.len() && o < d.plans@.len() && *es == d.plans@[b as int].entry && *ls
                == d.plans@[o as int].exit && x <= es@.len(),
        decreases es@.len() - x,
    {
        if host_cache_fact_x(d, b, &es[x]) {
            count(steps, ls.len() as u64);
            let mut y: usize = 0;
            while y < ls.len()
                invariant
                    b < d.plans@.len() && o < d.plans@.len() && *es == d.plans@[b as int].entry
                        && *ls == d.plans@[o as int].exit && x < es@.len() && y <= ls@.len(),
                    host_cache_fact(*d, b as int, es@[x as int]),
                decreases ls@.len() - y,
            {
                if let (
                    AssertData::Stores { target: t, .. },
                    AssertData::Stores { target: s, .. },
                ) = (&es[x], &ls[y]) {
                    if node_eq(&t.node, &s.node) && host_cache_fact_x(d, o, &ls[y]) {
                        proof {
                            assert(one_value(*d, b as int, o as int, (x as int, y as int))) by {
                                reveal(one_value);
                            }
                            reveal(copies_meet);
                        }
                        return true;
                    }
                }
                y += 1;
            }
        }
        x += 1;
    }
    false
}

} // verus!
