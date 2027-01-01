//! **That no item is without a member at a port**, by a count that is a sum of words
//! (`check_never_empty`): the plan checker's own question whether the count can be 0, or a fact
//! that says it of just the count's places (`moved_facts`). If neither has an answer, both are
//! asked once more in two halves, by a word that the count takes away: a window that starts at the
//! request's first position, and one that starts behind it and is full.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::moved_facts::*;
#[cfg(verus_keep_ghost)]
use super::ports::const_affine;
use coral_plan_analysis::copies::copy_affines;
use coral_plan_analysis::overlap::*;
use coral_plan_analysis::ranges::*;
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::{
    kernel_contract::prefixes::{lemma_linear_prefix, prefix_of},
    memory::lemma_pinned_at,
};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The port with another count in the place of its own.
pub open spec fn counted_by(q: Port, n: Affine) -> Port {
    Port { members: n, ..q }
}

/// Where the facts of the contract hold, no item has 0 members at port `q`.
pub open spec fn never_empty(k: KernelContract, ps: Seq<Ivl>, q: Port) -> bool {
    forall|m: Mem, args: Args, i: int|
        params_in(args, ps) && ints_hold(k.events[0].int_pre, m, args) && 0 <= i < item_count(
            m,
            args,
            k,
        ) && #[trigger] members_defined(m, args, q, i) ==> member_count(m, args, q, i) >= 1
}

/// The constant term.
fn const_data(c: i64) -> (a: AffineData)
    ensures
        a.den() == const_affine(c as int) && a.words@.len() == 0,
{
    let a = AffineData {
        linear: LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    assert(a.den().linear.terms =~= Seq::empty());
    assert(a.den().linear.stride_terms =~= Seq::empty());
    assert(a.den().words =~= Seq::empty());
    a
}

/// The points at which the count of an item is read: the item, and with a pin the coordinate that
/// it fixes.
fn count_points(k: &ContractData, q: &PortData) -> (b: (Vec<LinearData>, Vec<AffineData>))
    ensures
        q.pin is None ==> linears_den(b.0@) == seq![k.items.linear.den()] && affines_den(b.1@)
            == Seq::<Affine>::empty(),
        q.pin matches Some(c) ==> linears_den(b.0@) == seq![
            k.items.linear.den(),
            lin_c(1),
            lin_c(1),
            c.count.den(),
        ] && affines_den(b.1@) == affines_den(c.guards@),
{
    let mut bounds: Vec<LinearData> = Vec::new();
    bounds.push(copy_linear(&k.items.linear));
    let Some(c) = &q.pin else {
        let none: Vec<AffineData> = Vec::new();
        assert(linears_den(bounds@) =~= seq![k.items.linear.den()]);
        assert(affines_den(none@) =~= Seq::<Affine>::empty());
        return (bounds, none);
    };
    bounds.push(const_data(1).linear);
    bounds.push(const_data(1).linear);
    bounds.push(copy_linear(&c.count));
    let guards = copy_affines(&c.guards);
    assert(linears_den(bounds@) =~= seq![k.items.linear.den(), lin_c(1), lin_c(1), c.count.den()]);
    (bounds, guards)
}

/// The count of port `q`, as places: one at each point at which an item's count is read.
spec fn count_access(k: KernelContract, q: Port) -> Access {
    let (bounds, guards) = match q.pin.get() {
        None => (seq![k.items.linear], Seq::<Affine>::empty()),
        Some(c) => (seq![k.items.linear, lin_c(1), lin_c(1), c.count], c.guards),
    };
    Access { bounds, guards, at: q.members, factor: 1, by: 0, width: 1 }
}

/// Its places where the term `g` is not negative too.
spec fn count_where(k: KernelContract, q: Port, g: Affine) -> Access {
    Access { guards: count_access(k, q).guards.push(g), ..count_access(k, q) }
}

/// Not negative where the word is at most 0.
spec fn at_most_0(w: Word) -> Affine {
    Affine { linear: lin_c(0), words: seq![(-1int, w)] }
}

/// Not negative where the word is at least 1.
spec fn at_least_1(w: Word) -> Affine {
    Affine { linear: lin_c(-1), words: seq![(1int, w)] }
}

/// The place 0, once.
spec fn zero_access() -> Access {
    Access {
        bounds: Seq::empty(),
        guards: Seq::empty(),
        at: const_affine(0),
        factor: 1,
        by: 0,
        width: 1,
    }
}

/// The point at which the count of item `i` is read is one of `count_access`, without a pin.
proof fn lemma_count_plain(m: Mem, args: Args, k: KernelContract, q: Port, i: int)
    requires
        k.items.words.len() == 0 && 0 <= i < item_count(m, args, k) && q.pin.get() is None,
    ensures
        counts(m, args, count_access(k, q), seq![i]),
{
    let (none, pt, a): (Point, Point, Access) = (Seq::empty(), seq![i], count_access(k, q));
    reveal_with_fuel(sum_words, 1);
    assert(prefix_of(none, pt));
    lemma_linear_prefix(args, none, pt, k.items.linear);
    assert(in_box(args, pt, a.bounds.len(), a.bounds));
}

/// The same with a pin: the point has the coordinate that the pin fixes.
proof fn lemma_count_pinned(m: Mem, args: Args, k: KernelContract, q: Port, i: int)
    requires
        k.items.words.len() == 0 && 0 <= i < item_count(m, args, k),
        q.pin.get() is Some && pinned_at(m, args, q.pin.get()->0, i) is Some,
    ensures
        counts(
            m,
            args,
            count_access(k, q),
            pin_point(i, 0, pinned_at(m, args, q.pin.get()->0, i)->0),
        ),
{
    let u = q.pin.get()->0;
    let x = pinned_at(m, args, u, i)->0;
    let (none, pt, a): (Point, Point, Access) = (
        Seq::empty(),
        pin_point(i, 0, x),
        count_access(k, q),
    );
    lemma_pinned_at(m, args, u, i, x);
    assert(pin_hit(m, args, u, i, x));
    assert(eval_linear(args, none, k.items.linear) matches Some(n) && 0 <= i < n) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert(prefix_of(none, pt));
    lemma_linear_prefix(args, none, pt, k.items.linear);
    lemma_linear_prefix(args, none, pt, u.count);
    lemma_const_at(args, pt, 1);
    let bs = a.bounds;
    assert(bs.len() == 4 && bs[0] == k.items.linear && bs[1] == lin_c(1) && bs[2] == lin_c(1)
        && bs[3] == u.count);
    assert(in_box(args, pt, 4, bs)) by {
        assert forall|d: int|
            #![trigger eval_linear(args, pt, bs[d])]
            0 <= d < 4 implies match eval_linear(args, pt, bs[d]) {
            Some(b) => 0 <= pt[d] < b,
            None => false,
        } by {
            assert(d == 0 || d == 1 || d == 2 || d == 3);
        }
    }
}

/// **Shown of the places `a` of a count: it is not 0 there.** The places never meet the place 0, or
/// a fact says of just these places that the count is above 0.
spec fn above_0(ps: Seq<Ivl>, pre: Seq<AssertData>, a: Access) -> bool {
    meet_only(ps, pre, a, zero_access(), Meeting::Never) || exists|j: int|
        0 <= j < pre.len() && says_above_0((#[trigger] pre[j]).den(), a)
}

/// Then it is not 0 at any of them.
proof fn lemma_not_zero(
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    a: Access,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        a.factor == 1 && a.by == 0 && a.width == 1 && above_0(ps, pre, a),
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args) && counts(m, args, a, pt),
    ensures
        eval_affine(m, args, pt, a.at) != Some(0int),
{
    let (z, none): (Access, Point) = (zero_access(), Seq::empty());
    if !meet_only(ps, pre, a, z, Meeting::Never) {
        let j = choose|j: int| 0 <= j < pre.len() && says_above_0((#[trigger] pre[j]).den(), a);
        assert(asserts_den(pre)[j] == pre[j].den());
        assert(fact_holds(m, args, pre[j].den()));
        lemma_says_above_0(m, args, pre[j].den(), a, pt);
    } else if eval_affine(m, args, pt, a.at) == Some(0int) {
        assert(counts(m, args, z, none));
        assert(first_byte(m, args, z, none) == Some(0int)) by {
            reveal_with_fuel(sum_words, 1);
            lemma_const_at(args, none, 0);
        }
        assert(share(m, args, a, pt, z, none));
        reveal(meet_only);
        assert(may_meet(m, args, Meeting::Never, pt, none));
    }
}

/// A term with a value has one of each of its words.
proof fn lemma_word_there(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat, x: int)
    requires
        sum_words(m, args, pt, ws, n) is Some && 0 <= x < n,
    ensures
        word_value(m, args, pt, ws[x].1) is Some,
    decreases n,
{
    if x < n - 1 {
        lemma_word_there(m, args, pt, ws, (n - 1) as nat, x);
    }
}

/// A word with a value is at most 0 or at least 1, so a point counts in one of the two halves.
proof fn lemma_split(m: Mem, args: Args, k: KernelContract, q: Port, pt: Point, w: Word)
    requires
        counts(m, args, count_access(k, q), pt) && word_value(m, args, pt, w) is Some,
    ensures
        counts(m, args, count_where(k, q, at_most_0(w)), pt) || counts(
            m,
            args,
            count_where(k, q, at_least_1(w)),
            pt,
        ),
{
    let (gs, v) = (count_access(k, q).guards, word_value(m, args, pt, w)->0);
    let g = if v <= 0 {
        at_most_0(w)
    } else {
        at_least_1(w)
    };
    reveal_with_fuel(sum_words, 2);
    lemma_const_at(args, pt, 0);
    lemma_const_at(args, pt, -1);
    assert(eval_affine(m, args, pt, g) matches Some(y) && y >= 0) by {
        assert(g.words.len() == 1 && g.words[0].1 == w);
        assert(-1 * v == -v && 1 * v == v);
    }
    assert(guards_hold(m, args, pt, gs.push(g))) by {
        assert forall|x: int|
            #![trigger eval_affine(m, args, pt, gs.push(g)[x])]
            0 <= x < gs.push(g).len() implies match eval_affine(m, args, pt, gs.push(g)[x]) {
            Some(y) => y >= 0,
            None => false,
        } by {
            if x < gs.len() {
                assert(gs.push(g)[x] == gs[x]);
                assert(eval_affine(m, args, pt, gs[x]) is Some);
            }
        }
    }
}

/// **Shown of the count of port `q`: it is nowhere 0.** Either at all its places at once, or in two
/// halves by one of its words `x`: where that is at most 0, and where it is at least 1. So a window
/// that starts at the request's first position is one half, and one that starts behind it, and is
/// full, the other.
spec fn nowhere_0(k: KernelContract, ps: Seq<Ivl>, pre: Seq<AssertData>, q: Port) -> bool {
    let ws = q.members.words;
    above_0(ps, pre, count_access(k, q)) || exists|x: int|
        0 <= x < ws.len() && above_0(ps, pre, count_where(k, q, at_most_0((#[trigger] ws[x]).1)))
            && above_0(ps, pre, count_where(k, q, at_least_1(ws[x].1)))
}

/// Then it is not 0 where it is read.
proof fn lemma_nowhere_0(
    k: KernelContract,
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    q: Port,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        nowhere_0(k, ps, pre, q),
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args),
        counts(m, args, count_access(k, q), pt),
    ensures
        eval_affine(m, args, pt, q.members) != Some(0int),
{
    let (a, ws) = (count_access(k, q), q.members.words);
    if above_0(ps, pre, a) {
        lemma_not_zero(ps, pre, a, m, args, pt);
    } else if eval_affine(m, args, pt, q.members) is Some {
        let x = choose|x: int|
            0 <= x < ws.len() && above_0(
                ps,
                pre,
                count_where(k, q, at_most_0((#[trigger] ws[x]).1)),
            ) && above_0(ps, pre, count_where(k, q, at_least_1(ws[x].1)));
        let (low, high) = (
            count_where(k, q, at_most_0(ws[x].1)),
            count_where(k, q, at_least_1(ws[x].1)),
        );
        lemma_word_there(m, args, pt, ws, ws.len(), x);
        lemma_split(m, args, k, q, pt, ws[x].1);
        if counts(m, args, low, pt) {
            lemma_not_zero(ps, pre, low, m, args, pt);
        } else {
            lemma_not_zero(ps, pre, high, m, args, pt);
        }
    }
}

/// **A count that is nowhere 0 is at least 1.**
proof fn lemma_never_empty(k: KernelContract, ps: Seq<Ivl>, pre: Seq<AssertData>, q: Port)
    requires
        k.items.words.len() == 0 && k.events[0].int_pre == asserts_den(pre),
        nowhere_0(k, ps, pre, q),
    ensures
        never_empty(k, ps, q),
{
    assert forall|m: Mem, args: Args, i: int|
        params_in(args, ps) && ints_hold(k.events[0].int_pre, m, args) && 0 <= i < item_count(
            m,
            args,
            k,
        ) && #[trigger] members_defined(m, args, q, i) implies member_count(m, args, q, i) >= 1 by {
        if let Some(u) = q.pin.get() {
            lemma_count_pinned(m, args, k, q, i);
            lemma_nowhere_0(k, ps, pre, q, m, args, pin_point(i, 0, pinned_at(m, args, u, i)->0));
        } else {
            lemma_count_plain(m, args, k, q, i);
            lemma_nowhere_0(k, ps, pre, q, m, args, seq![i]);
        }
    }
}

/// `by * w + c`.
fn word_data(w: &WordData, by: i64, c: i64) -> (a: AffineData)
    ensures
        a.den() == (Affine { linear: lin_c(c as int), words: seq![(by as int, w.den())] }),
{
    let mut a = const_data(c);
    let word = WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind };
    a.words.push((by, word));
    assert(a.den().words =~= seq![(by as int, w.den())]);
    assert(a.den().linear == lin_c(c as int));
    a
}

/// `above_0`, of the places of the count `n` where the guards `gs` hold.
fn check_above_0(
    params: &Vec<Ivl>,
    pre: &Vec<&AssertData>,
    n: &AffineData,
    bounds: &Vec<LinearData>,
    gs: &Vec<AffineData>,
) -> (r: bool)
    ensures
        r ==> above_0(
            params@,
            listed(pre@),
            Access {
                bounds: linears_den(bounds@),
                guards: affines_den(gs@),
                at: n.den(),
                factor: 1,
                by: 0,
                width: 1,
            },
        ),
{
    let zero = const_data(0);
    let (none, no_guard): (Vec<LinearData>, Vec<AffineData>) = (Vec::new(), Vec::new());
    let a = AccessRef { bounds, guards: gs, at: n, factor: 1, by: 0, width: 1 };
    let z = AccessRef { bounds: &none, guards: &no_guard, at: &zero, factor: 1, by: 0, width: 1 };
    proof {
        assert(linears_den(none@) =~= Seq::empty() && affines_den(no_guard@) =~= Seq::empty());
        assert(z.den() == zero_access());
    }
    let ghost c = a.den();
    proof {
        assert(c.bounds == linears_den(bounds@) && c.guards == affines_den(gs@) && c.at == n.den());
        assert(c.factor == 1 && c.by == 0 && c.width == 1);
    }
    let mut j: usize = 0;
    while j < pre.len()
        invariant
            c.bounds == linears_den(bounds@) && c.guards == affines_den(gs@) && c.at == n.den(),
            c.factor == 1 && c.by == 0 && c.width == 1,
        decreases pre@.len() - j,
    {
        if check_says_above_0(pre[j], bounds, gs, n, Ghost(c)) {
            assert(listed(pre@)[j as int] == *pre@[j as int]);
            return true;
        }
        j += 1;
    }
    let mut steps: u64 = 0;
    check_meet_only(params, pre, a, z, MeetingRef::Never, &mut steps)
}

/// Whether no item has 0 members at port `p` by the count `n`: the plan checker's own question
/// about sums of words, and if that has no answer, once for each half by a word that the count
/// takes away.
pub(super) fn check_never_empty(
    k: &ContractData,
    params: &Vec<Ivl>,
    p: usize,
    n: &AffineData,
) -> (r: bool)
    requires
        k.events@.len() >= 1 && p < k.inputs@.len(),
    ensures
        r ==> never_empty(k.den(), params@, counted_by(k.den().inputs[p as int], n.den())),
{
    if !k.items.words.is_empty() {
        return false;
    }
    let q = &k.inputs[p];
    let (bounds, guards) = count_points(k, q);
    let pre = refs_of(&k.events[0].int_pre);
    let ghost (kd, by) = (k.den(), counted_by(q.den(), n.den()));
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert(kd.inputs[p as int] == q.den() && kd.items == k.items.den());
        assert(kd.events[0].int_pre =~= asserts_den(k.events@[0].int_pre@));
        assert(kd.items.words =~= Seq::empty());
        lemma_no_pin();
        if q.pin is Some {
            lemma_pinned(q.pin->0.den());
        }
        assert(linears_den(bounds@) =~= count_access(kd, by).bounds);
        assert(affines_den(guards@) =~= count_access(kd, by).guards);
    }
    if check_above_0(params, &pre, n, &bounds, &guards) {
        proof {
            lemma_never_empty(kd, params@, k.events@[0].int_pre@, by);
        }
        return true;
    }
    let mut x: usize = 0;
    while x < n.words.len()
        invariant
            x <= n.words@.len() && p < k.inputs@.len() && k.events@.len() >= 1,
            kd == k.den() && by == counted_by(kd.inputs[p as int], n.den()),
            kd.items.words.len() == 0 && kd.events[0].int_pre == asserts_den(k.events@[0].int_pre@),
            listed(pre@) == k.events@[0].int_pre@,
            linears_den(bounds@) == count_access(kd, by).bounds,
            affines_den(guards@) == count_access(kd, by).guards,
        decreases n.words@.len() - x,
    {
        let w = &n.words[x];
        if w.0 < 0 {
            let (mut low, mut high) = (copy_affines(&guards), copy_affines(&guards));
            low.push(word_data(&w.1, -1, 0));
            high.push(word_data(&w.1, 1, -1));
            proof {
                let gs = affines_den(guards@);
                assert(by.members == n.den() && n.den().words[x as int].1 == w.1.den());
                assert(affines_den(low@) =~= gs.push(at_most_0(w.1.den())));
                assert(affines_den(high@) =~= gs.push(at_least_1(w.1.den())));
            }
            if check_above_0(params, &pre, n, &bounds, &low) && check_above_0(
                params,
                &pre,
                n,
                &bounds,
                &high,
            ) {
                proof {
                    let ws = by.members.words;
                    assert(ws[x as int].1 == w.1.den());
                    assert(nowhere_0(kd, params@, k.events@[0].int_pre@, by));
                    lemma_never_empty(kd, params@, k.events@[0].int_pre@, by);
                }
                return true;
            }
        }
        x += 1;
    }
    false
}

/// Whether an item has no member hangs on the count and on the pin alone.
pub(super) proof fn lemma_never_empty_same(k: KernelContract, ps: Seq<Ivl>, q: Port, r: Port)
    requires
        never_empty(k, ps, q) && q.pin == r.pin && q.members == r.members,
    ensures
        never_empty(k, ps, r),
{
    assert forall|m: Mem, args: Args, i: int|
        params_in(args, ps) && ints_hold(k.events[0].int_pre, m, args) && 0 <= i < item_count(
            m,
            args,
            k,
        ) && #[trigger] members_defined(m, args, r, i) implies member_count(m, args, r, i) >= 1 by {
        assert(members_defined(m, args, q, i));
        assert(member_count(m, args, q, i) >= 1);
    }
}

} // verus!
