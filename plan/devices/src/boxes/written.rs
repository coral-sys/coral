//! **A box that a kernel writes lies in what its event declares as written** (`box_written`). The
//! rest of the plan's checks trust the declared writes: that no two units write one byte at once is
//! said of them, and not of a box.
//!
//! The check looks for one view of the event's writes and one write unit of it that has the box's
//! elements: the same buffer, the element's bytes, the box's start where every coordinate is 0, and
//! for each size of the box a coordinate of its own that moves by the size's step and goes as far.
//! So it is sound and not exact. Refused, though a contract could cover them: a view with a guard
//! or with a bound that reads a coordinate, and a stride that changes with a size of the plan (the
//! stride terms of the unit's offset are not read: the output map of a kernel whose rows lie apart
//! needs them). A box that only several views cover together is cut first (`parts.rs`), and one
//! whose last stride changes since the size before it does is folded (`folded.rs`).
use crate::boxes::folded::check_product_within;
use crate::boxes::steps::*;
use crate::boxes::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::room::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statement
/// The bytes of box `k` from byte `off` of buffer `n` on are among `bytes`, at one launch that
/// passes `all`.
// verus-lint: allow(no-new-open-spec): the box's bytes at one launch, a subset
pub open spec fn box_among(
    k: TensorBoxSpec,
    all: Seq<ArgData>,
    n: int,
    off: Linear,
    args: Args,
    bytes: ISet<Addr>,
) -> bool {
    box_at(k, numbers_of(args, all)) matches Some(b) && (eval_linear(
        args,
        Seq::empty(),
        off,
    ) matches Some(o) && box_bytes(addr_plus(args.base[BufferId(n as nat)], o), b).subset_of(bytes))
}

/// **At every size of the plan and in every memory where the integer facts of event `e` hold, the
/// bytes of box `k` from byte `off` of buffer `n` on are among those that `e` declares as
/// written.**
#[verifier::opaque]
pub open spec fn box_written(
    f: FrameData,
    k: TensorBoxSpec,
    all: Seq<ArgData>,
    e: EventData,
    n: int,
    off: Linear,
) -> bool {
    forall|args: Args, m: Mem|
        #![trigger params_in(args, f.params@), ints_hold(e.den().int_pre, m, args)]
        params_in(args, f.params@) && args.base.contains_key(BufferId(n as nat)) && ints_hold(
            e.den().int_pre,
            m,
            args,
        ) ==> box_among(k, all, n, off, args, views_write_bytes(m, args, e.den().writes))
}

/// The same of the one view `v`, in every memory.
#[verifier::opaque]
spec fn view_covers(
    f: FrameData,
    k: TensorBoxSpec,
    all: Seq<ArgData>,
    v: View,
    n: int,
    off: Linear,
) -> bool {
    forall|args: Args, m: Mem|
        params_in(args, f.params@) && args.base.contains_key(BufferId(n as nat))
            ==> #[trigger] box_among(k, all, n, off, args, view_write_bytes(m, args, v))
}

// ---------------------------------------------------------------- A linear form at two points
/// Each variable of the first `n` terms is a parameter or a coordinate below `rank`.
spec fn plain_terms(ts: Seq<(int, Var)>, rank: nat, n: nat) -> bool {
    forall|i: int|
        0 <= i < n ==> ((#[trigger] ts[i]).1 is Param || (ts[i].1 matches Var::Dim(d) && d.0
            < rank))
}

/// How much the first `n` terms grow with coordinate `c`.
spec fn factor(ts: Seq<(int, Var)>, c: int, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        factor(ts, c, (n - 1) as nat) + if ts[n - 1].1 == Var::Dim(DimId(c as nat)) {
            ts[n - 1].0
        } else {
            0
        }
    }
}

/// One coordinate changes, and the sum by its factor times the change.
proof fn lemma_moved(args: Args, pt: Point, ts: Seq<(int, Var)>, c: int, x: int, n: nat)
    requires
        0 <= c < pt.len(),
        n <= ts.len(),
        plain_terms(ts, pt.len(), n),
        sum_terms(args, pt, ts, n) is Some,
    ensures
        sum_terms(args, pt.update(c, x), ts, n) == Some(
            sum_terms(args, pt, ts, n)->Some_0 + factor(ts, c, n) * (x - pt[c]),
        ),
    decreases n,
{
    if n > 0 {
        let (h, w) = ((n - 1) as nat, x - pt[c]);
        lemma_moved(args, pt, ts, c, x, h);
        let (g, v) = (ts[n - 1].0, ts[n - 1].1);
        assert(v is Param || (v matches Var::Dim(d) && d.0 < pt.len()));
        if v == Var::Dim(DimId(c as nat)) {
            lemma_mul_is_distributive_add_other_way(w, factor(ts, c, h), g);
            lemma_mul_is_distributive_sub(g, x, pt[c]);
        } else if v is Dim {
            assert(v->Dim_0.0 != c);
        }
    }
}

/// A sum that has a value where there are no coordinates has it everywhere.
proof fn lemma_anywhere(args: Args, l: Linear, pt: Point)
    requires
        eval_linear(args, Seq::empty(), l) is Some,
    ensures
        eval_linear(args, pt, l) == eval_linear(args, Seq::empty(), l),
{
    lemma_terms_anywhere(args, pt, l.terms, l.terms.len());
    lemma_strides_anywhere(args, pt, l.stride_terms, l.stride_terms.len());
}

proof fn lemma_terms_anywhere(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        sum_terms(args, Seq::empty(), ts, n) is Some,
    ensures
        sum_terms(args, pt, ts, n) == sum_terms(args, Seq::empty(), ts, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_anywhere(args, pt, ts, (n - 1) as nat);
        assert(ts[n - 1].1 is Param);
    }
}

proof fn lemma_strides_anywhere(args: Args, pt: Point, ss: Seq<(DimId, ParamId)>, n: nat)
    requires
        n <= ss.len(),
        sum_strides(args, Seq::empty(), ss, n) is Some,
    ensures
        n == 0,
        sum_strides(args, pt, ss, n) == sum_strides(args, Seq::empty(), ss, n),
{
    if n > 0 {
        assert(var_val(args, Seq::empty(), Var::Dim(ss[n - 1].0)) is None);
    }
}

// ---------------------------------------------------------------- What the check has found
/// The coordinate that size `i` of the box is matched with.
type Places = Seq<Option<u64>>;

/// The point whose every coordinate is 0.
spec fn no_steps(rank: nat) -> Point {
    Seq::new(rank, |c: int| 0int)
}

/// The point where the matched coordinates have the indices of the first `n` sizes, and every other
/// one is 0.
spec fn point_of(rank: nat, to: Places, ix: Seq<int>, n: nat) -> Point
    decreases n,
{
    if n == 0 {
        no_steps(rank)
    } else {
        match to[n - 1] {
            Some(c) => point_of(rank, to, ix, (n - 1) as nat).update(c as int, ix[n - 1]),
            None => point_of(rank, to, ix, (n - 1) as nat),
        }
    }
}

/// Each size has a coordinate of its own below `rank`, or none.
spec fn own_places(to: Places, rank: nat) -> bool {
    &&& forall|i: int| 0 <= i < to.len() ==> (#[trigger] to[i] matches Some(c) ==> c < rank)
    &&& forall|i: int, j: int|
        0 <= i < j < to.len() && #[trigger] to[i] is Some && #[trigger] to[j] is Some ==> to[i]
            != to[j]
}

/// A size with a coordinate moves by the size's step along it, in the terms `ts`; one without is 1.
spec fn steps_match(b: BoxAt, to: Places, ts: Seq<(int, Var)>) -> bool {
    forall|i: int|
        0 <= i < to.len() ==> match #[trigger] to[i] {
            Some(c) => factor(ts, c as int, ts.len()) == step_of(b, i),
            None => b.dims[i] <= 1,
        }
}

/// A coordinate of that point is 0, or the index of the size that it is matched with.
proof fn lemma_point_of(rank: nat, to: Places, ix: Seq<int>, n: nat, c: int)
    requires
        own_places(to, rank),
        n <= to.len(),
        0 <= c < rank <= u64::MAX,
    ensures
        point_of(rank, to, ix, n).len() == rank,
        point_of(rank, to, ix, n)[c] == 0 || exists|i: int|
            0 <= i < n && #[trigger] to[i] == Some(c as u64) && point_of(rank, to, ix, n)[c]
                == ix[i],
        (forall|i: int| 0 <= i < n ==> #[trigger] to[i] != Some(c as u64)) ==> point_of(
            rank,
            to,
            ix,
            n,
        )[c] == 0,
    decreases n,
{
    if n > 0 {
        lemma_point_of(rank, to, ix, (n - 1) as nat, c);
        assert(to[n - 1] matches Some(p) ==> p < rank);
    }
}

/// The unit's offset there is its offset at 0 and the element's place in the box.
proof fn lemma_unit_at(
    args: Args,
    b: BoxAt,
    ts: Seq<(int, Var)>,
    rank: nat,
    to: Places,
    ix: Seq<int>,
    n: nat,
)
    requires
        own_places(to, rank),
        steps_match(b, to, ts),
        rank <= u64::MAX,
        box_index(b, ix),
        to.len() == b.dims.len(),
        n <= to.len(),
        plain_terms(ts, rank, ts.len()),
        sum_terms(args, point_of(rank, to, ix, 0), ts, ts.len()) is Some,
    ensures
        sum_terms(args, point_of(rank, to, ix, n), ts, ts.len()) == Some(
            sum_terms(args, point_of(rank, to, ix, 0), ts, ts.len())->Some_0 + place(b, ix, n),
        ),
    decreases n,
{
    reveal(box_index);
    if n > 0 {
        let h = (n - 1) as nat;
        lemma_unit_at(args, b, ts, rank, to, ix, h);
        let pt = point_of(rank, to, ix, h);
        match to[n - 1] {
            Some(c) => {
                lemma_point_of(rank, to, ix, h, c as int);
                assert forall|i: int| 0 <= i < h implies #[trigger] to[i] != Some(c) by {
                    assert(to[i] is Some && to[n - 1] is Some ==> to[i] != to[n - 1]);
                }
                lemma_moved(args, pt, ts, c as int, ix[n - 1], ts.len());
                lemma_mul_is_commutative(ix[n - 1], step_of(b, n - 1));
                assert(point_of(rank, to, ix, n) == pt.update(c as int, ix[n - 1]));
                assert(pt[c as int] == 0 && factor(ts, c as int, ts.len()) == step_of(b, n - 1));
            },
            None => {
                assert(ix[n - 1] == 0);
                vstd::arithmetic::mul::lemma_mul_basics(step_of(b, n - 1));
                assert(ix[n - 1] * step_of(b, n - 1) == 0);
                assert(point_of(rank, to, ix, n) == pt);
            },
        }
        assert(place(b, ix, n) == place(b, ix, h) + ix[n - 1] * step_of(b, n - 1));
    }
}

// ---------------------------------------------------------------- The unit's offset where every
// coordinate is 0
/// `l` without the terms of its coordinates.
fn drop_coordinates(l: &LinearData) -> (r: LinearData)
    ensures
        r.stride_terms@.len() == 0 && r.constant == l.constant,
        forall|args: Args, rank: nat|
            plain_terms(l.den().terms, rank, l.den().terms.len()) ==> #[trigger] sum_terms(
                args,
                no_steps(rank),
                l.den().terms,
                l.den().terms.len(),
            ) == sum_terms(args, Seq::empty(), r.den().terms, r.den().terms.len()),
{
    let ghost ts = l.den().terms;
    let mut out = LinearData { constant: l.constant, terms: Vec::new(), stride_terms: Vec::new() };
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            ts == l.den().terms && ts.len() == l.terms@.len(),
            out.constant == l.constant && out.stride_terms@.len() == 0,
            forall|args: Args, rank: nat|
                plain_terms(ts, rank, ts.len()) ==> #[trigger] sum_terms(
                    args,
                    no_steps(rank),
                    ts,
                    i as nat,
                ) == sum_terms(args, Seq::empty(), out.den().terms, out.terms@.len()),
        decreases l.terms@.len() - i,
    {
        let ghost (old_out, old_ts) = (out, out.den().terms);
        assert(ts[i as int] == (l.terms@[i as int].0 as int, l.terms@[i as int].1.den()));
        if let VarData::Param(ParamIx(p)) = &l.terms[i].1 {
            let t = (l.terms[i].0, VarData::Param(ParamIx(*p)));
            out.terms.push(t);
            assert(out.den().terms =~= old_ts.push((t.0 as int, t.1.den())));
        }
        assert forall|args: Args, rank: nat|
            plain_terms(ts, rank, ts.len()) implies #[trigger] sum_terms(
            args,
            no_steps(rank),
            ts,
            (i + 1) as nat,
        ) == sum_terms(args, Seq::empty(), out.den().terms, out.terms@.len()) by {
            let z = no_steps(rank);
            assert(sum_terms(args, z, ts, i as nat) == sum_terms(
                args,
                Seq::empty(),
                old_ts,
                old_ts.len(),
            ));
            assert(ts[i as int].1 is Param || (ts[i as int].1 matches Var::Dim(d) && d.0 < rank));
            if ts[i as int].1 is Param {
                lemma_pushed(args, Seq::empty(), old_ts, out.den().terms.last(), old_ts.len());
            } else {
                assert(z[ts[i as int].1->Dim_0.0 as int] == 0);
                lemma_mul_by_zero_is_zero(ts[i as int].0);
            }
        }
        i += 1;
    }
    out
}

/// A term after the first `n` changes nothing of their sum.
proof fn lemma_pushed(args: Args, pt: Point, ts: Seq<(int, Var)>, t: (int, Var), n: nat)
    requires
        n <= ts.len(),
    ensures
        sum_terms(args, pt, ts.push(t), n) == sum_terms(args, pt, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_pushed(args, pt, ts, t, (n - 1) as nat);
        assert(ts.push(t)[n - 1] == ts[n - 1]);
    }
}

/// `lo` is at most `hi` at every size of the plan, and both have values.
#[verifier::opaque]
pub(crate) open spec fn never_above(f: FrameData, lo: Linear, hi: Linear) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (eval_linear(args, Seq::empty(), lo) matches Some(a)
            && eval_linear(args, Seq::empty(), hi) matches Some(b) && a <= b)
}

/// `times` such `lo` are.
#[verifier::opaque]
pub(crate) open spec fn times_never_above(
    f: FrameData,
    times: int,
    lo: Linear,
    hi: Linear,
) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (eval_linear(args, Seq::empty(), lo) matches Some(a)
            && eval_linear(args, Seq::empty(), hi) matches Some(b) && times * a <= b)
}

/// `times_never_above`, soundly: the terms that both have cancel first.
pub(crate) fn check_times_never_above(
    f: &FrameData,
    times: i64,
    lo: &LinearData,
    hi: &LinearData,
) -> (r: bool)
    requires
        times >= 0,
    ensures
        r ==> times_never_above(*f, times as int, lo.den(), hi.den()),
{
    let mut left = zero_room(f.params.len());
    let ghost none = left;
    if !add_linear(&mut left, hi, 1, &f.params) {
        return false;
    }
    if !add_linear(&mut left, lo, -times, &f.params) || !room_left(&left, &f.params) {
        return false;
    }
    proof {
        reveal(times_never_above);
        reveal(grown);
        assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (eval_linear(
            args,
            Seq::empty(),
            lo.den(),
        ) matches Some(a) && eval_linear(args, Seq::empty(), hi.den()) matches Some(b) && times * a
            <= b) by {
            assert(none.val(args) == 0);
            assert(left.val(args) >= 0);
            lemma_mul_unary_negation(
                times as int,
                eval_linear(args, Seq::empty(), lo.den())->Some_0,
            );
        }
    }
    true
}

/// `never_above`, soundly.
pub(crate) fn check_never_above(f: &FrameData, lo: &LinearData, hi: &LinearData) -> (r: bool)
    ensures
        r ==> never_above(*f, lo.den(), hi.den()),
{
    let r = check_times_never_above(f, 1, lo, hi);
    proof {
        reveal(never_above);
        reveal(times_never_above);
    }
    r
}

// ---------------------------------------------------------------- The check
/// The factor of coordinate `c` in `l`; `None` when it passes 64 bits.
fn find_coordinate_factor(l: &LinearData, c: u64) -> (r: Option<i64>)
    ensures
        r matches Some(x) ==> x as int == factor(l.den().terms, c as int, l.den().terms.len()),
{
    let mut out: i64 = 0;
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && l.den().terms.len() == l.terms@.len(),
            out as int == factor(l.den().terms, c as int, i as nat),
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        if let VarData::Dim(d) = &l.terms[i].1 {
            if *d == c {
                out = out.checked_add(l.terms[i].0)?;
            }
        }
        i += 1;
    }
    Some(out)
}

/// `plain_terms` of all of `l`, which has no strides.
fn check_plain_terms(l: &LinearData, rank: u64) -> (r: bool)
    ensures
        r ==> l.den().stride_terms.len() == 0 && plain_terms(
            l.den().terms,
            rank as nat,
            l.den().terms.len(),
        ),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len() && l.den().terms.len() == l.terms@.len(),
            plain_terms(l.den().terms, rank as nat, i as nat),
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        match &l.terms[i].1 {
            VarData::Param(_) => {},
            VarData::Dim(d) => if *d >= rank {
                return false;
            },
            _ => return false,
        }
        i += 1;
    }
    true
}

/// A box of a launch, where it starts, and what is known of its sizes.
#[derive(Clone, Copy)]
pub(crate) struct Placed<'a> {
    /// The plan's frame.
    pub frame: &'a FrameData,
    /// The box.
    pub spec: &'a TensorBoxSpec,
    /// The launch's arguments.
    pub arguments: &'a [ArgData],
    /// What is known of it.
    pub facts: &'a Sides,
    /// The buffer that it starts in.
    pub buffer: u64,
    /// The byte of the buffer.
    pub offset: &'a LinearData,
    /// Its last size is the product of two that were folded (`folded.rs`).
    pub folded: bool,
}

impl<'a> Placed<'a> {
    /// What is known holds, of each size.
    pub(crate) open spec fn known(self) -> bool {
        &&& self.spec.dims@.len() == self.facts.dims@.len() == self.facts.steps@.len()
        &&& sides_hold(*self.frame, *self.spec, self.arguments@, *self.facts)
    }

    /// The box at one launch.
    pub(crate) open spec fn at(self, args: Args) -> Option<BoxAt> {
        box_at(*self.spec, numbers_of(args, self.arguments@))
    }
}

/// Size `i` of the box is at most `bound`, at every size of the plan.
#[verifier::opaque]
pub(crate) open spec fn size_within(p: Placed, i: int, bound: Linear) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, p.frame.params@) ==> (p.at(args) matches Some(b) && eval_linear(
            args,
            Seq::empty(),
            bound,
        ) matches Some(v) && b.dims[i] <= v)
}

/// `size_within`, soundly: the largest size is at most the lowest bound, or the size is a number of
/// the launch, or in a folded box a fixed number of times one, and the bound is never below it.
fn check_size_within(p: &Placed, i: usize, bound: &LinearData) -> (r: bool)
    requires
        p.known() && i < p.spec.dims@.len(),
    ensures
        r ==> size_within(*p, i as int, bound.den()),
{
    if p.facts.dims[i].hi <= i64::MAX as u64 && check_always_in_range(
        p.frame,
        bound,
        p.facts.dims[i].hi as i64,
        i64::MAX,
    ) {
        proof {
            reveal(size_within);
            reveal(sides_hold);
            reveal(sides_say);
            reveal(always_in);
            assert forall|args: Args| #[trigger] params_in(args, p.frame.params@) implies (p.at(
                args,
            ) matches Some(b) && eval_linear(args, Seq::empty(), bound.den()) matches Some(v)
                && b.dims[i as int] <= v) by {
                let b = p.at(args)->Some_0;
                assert(p.facts.dims@[i as int].says(b.dims[i as int]));
            }
        }
        return true;
    }
    let q = p.spec.dims[i] as usize;
    if q >= p.spec.size_expressions.len() {
        return false;
    }
    let SizeExpr::Arg(c) = p.spec.size_expressions[q] else {
        return p.folded && check_product_within(p, i, bound);
    };
    if c as usize >= p.arguments.len() {
        return false;
    }
    let ArgData::Scalar { value: size, .. } = &p.arguments[c as usize] else {
        return false;
    };
    if !check_never_above(p.frame, &size.linear, bound) {
        return false;
    }
    proof {
        reveal(size_within);
        reveal(sides_hold);
        reveal(never_above);
        assert forall|args: Args| #[trigger] params_in(args, p.frame.params@) implies (p.at(
            args,
        ) matches Some(b) && eval_linear(args, Seq::empty(), bound.den()) matches Some(v)
            && b.dims[i as int] <= v) by {
            lemma_carried(p.spec.size_expressions@, numbers_of(args, p.arguments@), q as int, c);
        }
    }
    true
}

/// Whether coordinate `c` is among `to`.
fn check_coordinate_taken(to: &[Option<u64>], c: u64) -> (r: bool)
    ensures
        r == exists|i: int| 0 <= i < to@.len() && #[trigger] to@[i] == Some(c),
{
    let mut i: usize = 0;
    while i < to.len()
        invariant
            i <= to@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] to@[j] != Some(c),
        decreases to@.len() - i,
    {
        if let Some(d) = to[i] {
            if d == c {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// A size of the box that is not always 1 has a coordinate, which moves by its step and goes as
/// far.
spec fn place_fits(p: Placed, v: ViewData, l: Linear, to: Option<u64>, i: int) -> bool {
    match to {
        Some(c) => {
            &&& c < v.bounds@.len()
            &&& p.facts.steps@[i].lo == p.facts.steps@[i].hi && factor(
                l.terms,
                c as int,
                l.terms.len(),
            ) == p.facts.steps@[i].lo
            &&& size_within(p, i, v.bounds@[c as int].den())
        },
        None => p.facts.dims@[i].hi <= 1,
    }
}

/// A coordinate of its own for size `i` of the box, among those that `to` has not taken.
fn match_size_coordinate(
    p: &Placed,
    v: &ViewData,
    l: &LinearData,
    to: &[Option<u64>],
    i: usize,
    steps: &mut u64,
) -> (r: Option<Option<u64>>)
    requires
        p.known() && i < p.spec.dims@.len(),
    ensures
        r matches Some(c) ==> place_fits(*p, *v, l.den(), c, i as int) && (c is Some ==> forall|
            j: int,
        |
            0 <= j < to@.len() ==> #[trigger] to@[j] != c),
{
    if p.facts.dims[i].hi <= 1 {
        return Some(None);
    }
    let s = p.facts.steps[i];
    if s.lo != s.hi || s.lo > i64::MAX as u64 {
        return None;
    }
    let mut c: usize = 0;
    while c < v.bounds.len()
        invariant
            c <= v.bounds@.len(),
            p.known() && i < p.spec.dims@.len(),
            s == p.facts.steps@[i as int] && s.lo == s.hi && s.lo <= i64::MAX,
        decreases v.bounds@.len() - c,
    {
        coral_graph_ir::steps::count(steps, 1);
        let moves = match find_coordinate_factor(l, c as u64) {
            Some(y) => y == s.lo as i64,
            None => false,
        };
        if !check_coordinate_taken(to, c as u64) && moves && check_size_within(p, i, &v.bounds[c]) {
            return Some(Some(c as u64));
        }
        c += 1;
    }
    None
}

/// A coordinate for each size.
fn match_box_coordinates(p: &Placed, v: &ViewData, l: &LinearData, steps: &mut u64) -> (r: Option<
    Vec<Option<u64>>,
>)
    requires
        p.known(),
    ensures
        r matches Some(to) ==> to@.len() == p.spec.dims@.len() && own_places(to@, v.bounds@.len())
            && forall|i: int|
            0 <= i < to@.len() ==> place_fits(*p, *v, l.den(), #[trigger] to@[i], i),
{
    let mut to: Vec<Option<u64>> = Vec::new();
    while to.len() < p.spec.dims.len()
        invariant
            p.known() && to@.len() <= p.spec.dims@.len(),
            own_places(to@, v.bounds@.len()),
            forall|i: int| 0 <= i < to@.len() ==> place_fits(*p, *v, l.den(), #[trigger] to@[i], i),
        decreases p.spec.dims@.len() - to@.len(),
    {
        let n = to.len();
        let c = match_size_coordinate(p, v, l, to.as_slice(), n, steps)?;
        to.push(c);
    }
    Some(to)
}

/// Every bound of `v` has a value without a coordinate, and is at least 1 where no size of the box
/// has the coordinate: else the view has no point, and writes nothing.
#[verifier::opaque]
spec fn has_points(f: FrameData, v: ViewData, to: Places) -> bool {
    forall|args: Args, c: int|
        #![trigger params_in(args, f.params@), v.bounds@[c]]
        params_in(args, f.params@) && 0 <= c < v.bounds@.len() ==> (exists|i: int|
            0 <= i < to.len() && #[trigger] to[i] == Some(c as u64)) || (eval_linear(
            args,
            Seq::empty(),
            v.bounds@[c].den(),
        ) matches Some(x) && x >= 1)
}

/// `has_points`, soundly.
fn check_has_points(f: &FrameData, v: &ViewData, to: &[Option<u64>]) -> (r: bool)
    ensures
        r ==> has_points(*f, *v, to@),
{
    let mut c: usize = 0;
    while c < v.bounds.len()
        invariant
            c <= v.bounds@.len(),
            forall|j: int|
                0 <= j < c ==> (exists|i: int|
                    0 <= i < to@.len() && #[trigger] to@[i] == Some(j as u64)) || always_in(
                    *f,
                    (#[trigger] v.bounds@[j]).den(),
                    1,
                    i64::MAX as int,
                ),
        decreases v.bounds@.len() - c,
    {
        if !check_coordinate_taken(to, c as u64) && !check_always_in_range(
            f,
            &v.bounds[c],
            1,
            i64::MAX,
        ) {
            return false;
        }
        c += 1;
    }
    proof {
        reveal(has_points);
        reveal(always_in);
    }
    true
}

/// What the check has shown of view `v` and its write unit `u`.
#[verifier::opaque]
spec fn unit_fits(p: Placed, v: ViewData, u: CellData, to: Places) -> bool {
    let (l, rank) = (u.offset.linear.den(), v.bounds@.len());
    &&& v.guards@.len() == 0 && v.rank == rank && has_points(*p.frame, v, to)
    &&& u.buffer.0 == p.buffer && u.width == p.spec.element_bytes && u.offset.words@.len() == 0
    &&& l.stride_terms.len() == 0 && plain_terms(l.terms, rank, l.terms.len())
    &&& to.len() == p.facts.dims@.len() == p.facts.steps@.len() && own_places(to, rank)
    &&& forall|i: int| 0 <= i < to.len() ==> place_fits(p, v, l, #[trigger] to[i], i)
    &&& forall|args: Args| #[trigger]
        params_in(args, p.frame.params@) ==> eval_linear(args, no_steps(rank), l) is Some
            && eval_linear(args, no_steps(rank), l) == eval_linear(
            args,
            Seq::empty(),
            p.offset.den(),
        )
}

/// The point of an element of the box is one of the view.
proof fn lemma_in_view(p: Placed, v: ViewData, u: CellData, to: Places, args: Args, ix: Seq<int>)
    requires
        p.known() && unit_fits(p, v, u, to),
        params_in(args, p.frame.params@),
        p.at(args) matches Some(b) && box_index(b, ix),
    ensures
        in_box(
            args,
            point_of(v.rank as nat, to, ix, to.len()),
            v.rank as nat,
            linears_den(v.bounds@),
        ),
{
    reveal(unit_fits);
    reveal(box_index);
    reveal(has_points);
    reveal(sides_hold);
    reveal(sides_say);
    let (b, rank) = (p.at(args)->Some_0, v.bounds@.len());
    let (pt, bs) = (point_of(rank, to, ix, to.len()), linears_den(v.bounds@));
    assert(b.dims.len() == to.len());
    if rank == 0 {
        lemma_no_places(to, ix, to.len());
    }
    assert forall|c: int| 0 <= c < rank implies pt.len() == rank && (#[trigger] eval_linear(
        args,
        pt,
        bs[c],
    ) matches Some(y) && 0 <= pt[c] < y) by {
        lemma_point_of(rank, to, ix, to.len(), c);
        let l = v.bounds@[c].den();
        if exists|i: int| 0 <= i < to.len() && #[trigger] to[i] == Some(c as u64) {
            let i = choose|i: int| 0 <= i < to.len() && #[trigger] to[i] == Some(c as u64);
            assert(place_fits(p, v, u.offset.linear.den(), to[i], i));
            assert(size_within(p, i, l));
            reveal(size_within);
            lemma_anywhere(args, l, pt);
            if pt[c] != 0 {
                let j = choose|j: int|
                    0 <= j < to.len() && #[trigger] to[j] == Some(c as u64) && pt[c] == ix[j];
                assert(i == j) by {
                    assert(i < j ==> to[i] != to[j]);
                    assert(j < i ==> to[j] != to[i]);
                }
            }
            assert(0 <= ix[i] < b.dims[i]);
        } else {
            assert(eval_linear(args, Seq::empty(), l) is Some);
            lemma_anywhere(args, l, pt);
        }
    }
    if rank > 0 {
        assert(eval_linear(args, pt, bs[0]) is Some);
    }
}

/// Without coordinates no size has one.
proof fn lemma_no_places(to: Places, ix: Seq<int>, n: nat)
    requires
        own_places(to, 0),
        n <= to.len(),
    ensures
        point_of(0, to, ix, n).len() == 0,
    decreases n,
{
    if n > 0 {
        lemma_no_places(to, ix, (n - 1) as nat);
        assert(to[n - 1] matches Some(c) ==> c < 0);
    }
}

/// The unit has the element's bytes there.
proof fn lemma_element(p: Placed, v: ViewData, u: CellData, to: Places, args: Args, ix: Seq<int>)
    requires
        p.known() && unit_fits(p, v, u, to),
        params_in(args, p.frame.params@),
        p.at(args) matches Some(b) && box_index(b, ix),
    ensures
        eval_linear(args, Seq::empty(), p.offset.den()) matches Some(o) && eval_linear(
            args,
            point_of(v.rank as nat, to, ix, to.len()),
            u.offset.linear.den(),
        ) == Some(o + place(p.at(args)->Some_0, ix, to.len())),
{
    reveal(unit_fits);
    reveal(sides_hold);
    reveal(sides_say);
    let (b, l, rank) = (p.at(args)->Some_0, u.offset.linear.den(), v.bounds@.len());
    assert(steps_match(b, to, l.terms)) by {
        assert forall|i: int| 0 <= i < to.len() implies match #[trigger] to[i] {
            Some(c) => factor(l.terms, c as int, l.terms.len()) == step_of(b, i),
            None => b.dims[i] <= 1,
        } by {
            assert(place_fits(p, v, l, to[i], i));
            assert(p.facts.dims@[i].says(b.dims[i]) && p.facts.steps@[i].says(step_of(b, i)));
        }
    }
    assert(point_of(rank, to, ix, 0) == no_steps(rank));
    lemma_unit_at(args, b, l.terms, rank, to, ix, to.len());
}

/// **What the check has shown puts the box into the view's writes.**
proof fn lemma_view_covers(p: Placed, v: ViewData, w: int)
    requires
        p.known(),
        0 <= w < v.write_units@.len(),
        exists|to: Places| #[trigger] unit_fits(p, v, v.write_units@[w], to),
    ensures
        view_covers(*p.frame, *p.spec, p.arguments@, v.den(), p.buffer as int, p.offset.den()),
{
    reveal(view_covers);
    let u = v.write_units@[w];
    let to = choose|to: Places| #[trigger] unit_fits(p, v, u, to);
    let off = p.offset.den();
    assert forall|args: Args, m: Mem|
        params_in(args, p.frame.params@) && args.base.contains_key(
            BufferId(p.buffer as nat),
        ) implies #[trigger] box_among(
        *p.spec,
        p.arguments@,
        p.buffer as int,
        off,
        args,
        view_write_bytes(m, args, v.den()),
    ) by {
        assert(p.at(args) is Some && p.at(args)->Some_0.dims.len() == to.len()) by {
            reveal(sides_hold);
            reveal(sides_say);
            reveal(unit_fits);
        }
        assert(eval_linear(args, Seq::empty(), p.offset.den()) is Some) by {
            reveal(unit_fits);
        }
        let b = p.at(args)->Some_0;
        let base = addr_plus(
            args.base[BufferId(p.buffer as nat)],
            eval_linear(args, Seq::empty(), p.offset.den())->Some_0,
        );
        assert forall|y: Addr| #[trigger] box_bytes(base, b).contains(y) implies view_write_bytes(
            m,
            args,
            v.den(),
        ).contains(y) by {
            reveal(box_bytes);
            let ix = choose|ix: Seq<int>| #[trigger]
                box_index(b, ix) && base.offset + place(b, ix, b.dims.len()) <= y.offset
                    < base.offset + place(b, ix, b.dims.len()) + b.element_bytes;
            let pt = point_of(v.rank as nat, to, ix, to.len());
            lemma_in_view(p, v, u, to, args, ix);
            lemma_element(p, v, u, to, args, ix);
            lemma_point_writes(p, v, w, to, (args, m, pt), y);
        }
    }
}

/// A byte of the unit at a point of the view is one that the view writes.
proof fn lemma_point_writes(
    p: Placed,
    v: ViewData,
    w: int,
    to: Places,
    at: (Args, Mem, Point),
    y: Addr,
)
    requires
        ({
            let (args, m, pt) = at;
            &&& args.base.contains_key(BufferId(p.buffer as nat)) && y.device == args.base[BufferId(
                p.buffer as nat,
            )].device
            &&& in_box(args, pt, v.rank as nat, linears_den(v.bounds@))
            &&& eval_linear(args, pt, v.write_units@[w].offset.linear.den()) matches Some(o)
                && args.base[BufferId(p.buffer as nat)].offset + o <= y.offset < args.base[BufferId(
                p.buffer as nat,
            )].offset + o + p.spec.element_bytes
        }),
        0 <= w < v.write_units@.len(),
        unit_fits(p, v, v.write_units@[w], to),
    ensures
        view_write_bytes(at.1, at.0, v.den()).contains(y),
{
    let (args, m, pt) = at;
    reveal(unit_fits);
    reveal(ViewData::den);
    let c = v.den().write_units[w];
    assert(c == v.write_units@[w].den());
    assert(c.offset.words.len() == 0);
    assert(sum_words(m, args, pt, c.offset.words, 0) == Some(0int));
    assert(cell_bytes(m, args, pt, c).contains(y));
    assert(v.den().guards.len() == 0);
    assert(point_ok(m, args, v.den(), pt));
    assert(cells_bytes(m, args, pt, v.den().write_units).contains(y));
}

/// Whether write unit `u` of view `v` has the elements of the box.
fn check_write_unit_covers_box(p: &Placed, v: &ViewData, u: &CellData, steps: &mut u64) -> (r: bool)
    requires
        p.known(),
    ensures
        r ==> exists|to: Places| #[trigger] unit_fits(*p, *v, *u, to),
{
    let rank = v.bounds.len();
    if !v.guards.is_empty() || v.rank != rank as u64 || u.buffer.0 != p.buffer || u.width
        != p.spec.element_bytes || !u.offset.words.is_empty() {
        return false;
    }
    let l = &u.offset.linear;
    if !check_plain_terms(l, v.rank) {
        return false;
    }
    let zero = drop_coordinates(l);
    if !check_never_above(p.frame, &zero, p.offset) || !check_never_above(
        p.frame,
        p.offset,
        &zero,
    ) {
        return false;
    }
    let Some(to) = match_box_coordinates(p, v, l, steps) else {
        return false;
    };
    if !check_has_points(p.frame, v, to.as_slice()) {
        return false;
    }
    assert(unit_fits(*p, *v, *u, to@)) by {
        reveal(unit_fits);
        assert forall|args: Args| #[trigger] params_in(args, p.frame.params@) implies eval_linear(
            args,
            no_steps(rank as nat),
            l.den(),
        ) is Some && eval_linear(args, no_steps(rank as nat), l.den()) == eval_linear(
            args,
            Seq::empty(),
            p.offset.den(),
        ) by {
            reveal(never_above);
            let z = no_steps(rank as nat);
            assert(sum_terms(args, z, l.den().terms, l.den().terms.len()) == sum_terms(
                args,
                Seq::empty(),
                zero.den().terms,
                zero.den().terms.len(),
            ));
            assert(sum_strides(args, z, l.den().stride_terms, 0) == Some(0int));
            assert(sum_strides(args, Seq::empty(), zero.den().stride_terms, 0) == Some(0int));
        }
    }
    true
}

/// **Whether the writes of event `e` are shown to cover the box**: one write unit of one view does.
pub(crate) fn check_box_written(p: &Placed, e: &EventData, steps: &mut u64) -> (r: bool)
    requires
        p.known(),
    ensures
        r ==> box_written(*p.frame, *p.spec, p.arguments@, *e, p.buffer as int, p.offset.den()),
{
    let mut i: usize = 0;
    while i < e.writes.len()
        invariant
            i <= e.writes@.len(),
            p.known(),
        decreases e.writes@.len() - i,
    {
        let v = &e.writes[i];
        let mut w: usize = 0;
        while w < v.write_units.len()
            invariant
                i < e.writes@.len() && v == &e.writes@[i as int],
                w <= v.write_units@.len(),
                p.known(),
            decreases v.write_units@.len() - w,
        {
            coral_graph_ir::steps::count(steps, 1);
            if check_write_unit_covers_box(p, v, &v.write_units[w], steps) {
                proof {
                    lemma_view_covers(*p, *v, w as int);
                    lemma_event_covers(*p, *e, i as int);
                }
                return true;
            }
            w += 1;
        }
        i += 1;
    }
    false
}

/// A view that covers the box is one of the event's.
proof fn lemma_event_covers(p: Placed, e: EventData, i: int)
    requires
        0 <= i < e.writes@.len(),
        view_covers(
            *p.frame,
            *p.spec,
            p.arguments@,
            e.writes@[i].den(),
            p.buffer as int,
            p.offset.den(),
        ),
    ensures
        box_written(*p.frame, *p.spec, p.arguments@, e, p.buffer as int, p.offset.den()),
{
    reveal(box_written);
    reveal(view_covers);
    reveal(EventData::den);
    let v = e.writes@[i].den();
    assert(e.den().writes[i] == v);
    let off = p.offset.den();
    assert forall|args: Args, m: Mem|
        #![trigger params_in(args, p.frame.params@), ints_hold(e.den().int_pre, m, args)]
        params_in(args, p.frame.params@) && args.base.contains_key(BufferId(p.buffer as nat))
            && ints_hold(e.den().int_pre, m, args) implies box_among(
        *p.spec,
        p.arguments@,
        p.buffer as int,
        off,
        args,
        views_write_bytes(m, args, e.den().writes),
    ) by {
        assert(box_among(
            *p.spec,
            p.arguments@,
            p.buffer as int,
            off,
            args,
            view_write_bytes(m, args, v),
        ));
        assert forall|y: Addr| #[trigger]
            view_write_bytes(m, args, v).contains(y) implies views_write_bytes(
            m,
            args,
            e.den().writes,
        ).contains(y) by {
            assert(view_write_bytes(m, args, e.den().writes[i]).contains(y));
        }
    }
}

} // verus!
