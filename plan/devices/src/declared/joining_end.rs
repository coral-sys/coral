//! The join of all parts against the contract that a plan has ([`check_joined`]).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
use super::buffer_lists::*;
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
use super::goes_on_forms::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_joined::sources_own;
#[cfg(verus_keep_ghost)]
use super::joined::*;
use super::join_refusals::*;
use super::joining::*;
use super::joining_next::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- Two of a kind, compared
fn check_same_pin(a: &Option<PinData>, b: &Option<PinData>) -> (r: bool)
    ensures
        r ==> opt_pin(*a) == opt_pin(*b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => affines_eq(&x.guards, &y.guards) && linear_eq(&x.count, &y.count),
        _ => false,
    }
}

fn check_same_number(a: &Option<u64>, b: &Option<u64>) -> (r: bool)
    ensures
        r == (*a == *b),
{
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => *x == *y,
        _ => false,
    }
}

fn check_same_port(a: &PortHeld<'_>, b: &PortData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    let (a, of) = match a {
        PortHeld::Own(a, of) => (a, of),
        PortHeld::Before(q, fs) => return check_before(q, fs, b),
    };
    check_same_number(of, &b.mirror) && view_eq(&a.view, &b.view) && affine_eq(
        &a.members,
        &b.members,
    ) && affines_eq(&a.zero, &b.zero) && check_same_pin(&a.pin, &b.pin)
}

fn check_same_operand(a: &Taken<'_>, b: &OperandData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    match (a, b) {
        (Taken::Input(x), OperandData::Input(y)) => *x == *y,
        (Taken::Body(x), OperandData::Body(y)) => *x == *y,
        (
            Taken::Carry { init, body, cont },
            OperandData::Carry { init: i, body: b, cont: c },
        ) => *init == *i && *body == *b && affine_eq(cont, c),
        (
            Taken::Extended { init, body, count, of },
            OperandData::Extended { init: i, body: b, count: c, own },
        ) => *init == *i && *body == *b && affine_eq(count, c) && check_own(of.0, of.1, own),
        _ => false,
    }
}

fn check_same_node(a: &NodeHeld<'_>, b: &BodyNodeData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    if a.node.op != b.op || !affine_eq(&a.node.len, &b.len) || a.args.len() != b.args.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < b.args.len()
        invariant
            i <= b.args@.len() && a.args@.len() == b.args@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] a.args@[j]).den() == b.args@[j].den(),
        decreases b.args@.len() - i,
    {
        if !check_same_operand(&a.args[i], &b.args[i]) {
            return false;
        }
        i += 1;
    }
    assert(a.den().args =~= b.den().args);
    true
}

fn check_same_output(a: &OutputHeld<'_>, b: &OutputData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    view_eq(&a.output.view, &b.view) && check_same_operand(&a.source, &b.source) && affines_eq(
        &a.output.live,
        &b.live,
    ) && check_same_pin(&a.output.pin, &b.pin)
}

fn check_same_arg(a: &ArgData, b: &ArgData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    match (a, b) {
        (ArgData::Ptr { buffer: x, offset: o }, ArgData::Ptr { buffer: y, offset: p }) => x.0 == y.0
            && affine_eq(o, p),
        (ArgData::Scalar { value: x, width: v }, ArgData::Scalar { value: y, width: w }) => *v == *w
            && affine_eq(x, y),
        (ArgData::Null, ArgData::Null) => true,
        _ => false,
    }
}

// ---------------------------------------------------------------- Without what lies inside
/// Whether `v` lies in a buffer that a plan of `buffers` has not.
fn check_lies_inside(buffers: u64, v: &ViewData) -> (r: bool)
    ensures
        r == lies_inside(buffers as nat, v.den()),
{
    let mut at: Vec<u64> = Vec::new();
    put_places(v, &mut at);
    let r = all_below(&at, buffers);
    proof {
        if r {
            assert forall|b: BufferId|
                b.0 >= buffers && #[trigger] lies_in(v.den(), b) implies false by {
                assert(lists(at@, b));
            }
        } else {
            let b = lemma_not_below(at@, buffers);
            assert(lies_in(v.den(), b));
        }
    }
    !r
}

/// Two views of the same places lie inside alike.
proof fn lemma_same_inside(buffers: nat, v: View, w: View)
    requires
        v.cells == w.cells && v.write_units == w.write_units,
    ensures
        lies_inside(buffers, v) == lies_inside(buffers, w),
{
    if lies_inside(buffers, v) {
        let b = choose|b: BufferId| b.0 >= buffers && #[trigger] lies_in(v, b);
        assert(lies_in(w, b));
    }
    if lies_inside(buffers, w) {
        let b = choose|b: BufferId| b.0 >= buffers && #[trigger] lies_in(w, b);
        assert(lies_in(v, b));
    }
}

/// Whether `v` lies with all its places or with none in buffers that a plan of `buffers` has not.
fn check_on_one_side(buffers: u64, v: &ViewData) -> (r: bool)
    ensures
        r ==> on_one_side(buffers as nat, v.den()),
{
    if !check_lies_inside(buffers, v) {
        return true;
    }
    let mut at: Vec<u64> = Vec::new();
    put_places(v, &mut at);
    let r = none_below(&at, buffers);
    proof {
        if r {
            assert forall|b: BufferId| #[trigger] lies_in(v.den(), b) implies b.0 >= buffers by {
                assert(lists(at@, b));
            }
        }
    }
    r
}

/// Whether each thing that the join `j` stores does.
fn check_stores_on_one_side(buffers: u64, j: &Joining<'_>) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < event(j.den()).writes.len() ==> on_one_side(
                buffers as nat,
                #[trigger] event(j.den()).writes[i],
            ),
        r ==> forall|o: int|
            0 <= o < j.den().outputs.len() ==> on_one_side(
                buffers as nat,
                (#[trigger] j.den().outputs[o]).view,
            ),
{
    let ghost d = j.den();
    let mut i: usize = 0;
    while i < j.writes.len()
        invariant
            d == j.den() && i <= j.writes@.len(),
            forall|m: int|
                0 <= m < i ==> on_one_side(buffers as nat, #[trigger] event(d).writes[m]),
        decreases j.writes@.len() - i,
    {
        assert(event(d).writes[i as int] == j.writes@[i as int].den());
        if !check_on_one_side(buffers, j.writes[i]) {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < j.outputs.len()
        invariant
            d == j.den() && i <= j.outputs@.len(),
            forall|m: int|
                0 <= m < i ==> on_one_side(buffers as nat, (#[trigger] d.outputs[m]).view),
        decreases j.outputs@.len() - i,
    {
        assert(d.outputs[i as int] == j.outputs@[i as int].den());
        if !check_on_one_side(buffers, &j.outputs[i].output.view) {
            return false;
        }
        i += 1;
    }
    assert(event(d).writes.len() == j.writes@.len() && d.outputs.len() == j.outputs@.len());
    true
}

/// `only_handed_on` of the join `j`, or why not.
fn check_only_handed_on(buffers: u64, j: &Joining<'_>) -> (r: Result<(), &'static str>)
    requires
        j.right(),
    ensures
        r is Ok ==> only_handed_on(buffers as nat, j.den()),
{
    let ghost d = j.den();
    let mut i: usize = 0;
    while i < j.reads.len()
        invariant
            d == j.den() && i <= j.reads@.len(),
            forall|m: int|
                0 <= m < i ==> !lies_inside(buffers as nat, #[trigger] event(d).reads[m]),
        decreases j.reads@.len() - i,
    {
        assert(event(d).reads[i as int] == j.reads@[i as int].den());
        if check_lies_inside(buffers, j.reads[i]) {
            return Err(reads_inside());
        }
        i += 1;
    }
    i = 0;
    while i < j.inputs.len()
        invariant
            d == j.den() && i <= j.inputs@.len(),
            forall|m: int|
                0 <= m < i ==> !lies_inside(buffers as nat, (#[trigger] d.inputs[m]).view),
        decreases j.inputs@.len() - i,
    {
        assert(d.inputs[i as int] == j.inputs@[i as int].den());
        let q = match j.inputs[i] {
            PortHeld::Own(q, _) | PortHeld::Before(q, _) => q,
        };
        proof {
            // The cut changes the guards of a port alone.
            lemma_same_inside(buffers as nat, d.inputs[i as int].view, q.view.den());
        }
        if check_lies_inside(buffers, &q.view) {
            return Err(reads_inside());
        }
        i += 1;
    }
    assert(event(d).reads.len() == j.reads@.len() && d.inputs.len() == j.inputs@.len());
    if !all_below(&j.by, buffers) || !all_below(&j.asked, buffers) {
        return Err(reads_inside());
    }
    if !check_stores_on_one_side(buffers, j) {
        return Err(half_inside());
    }
    Ok(())
}

/// One argument more: a pointer that is there already is not named again.
proof fn lemma_once_more(s: Seq<ArgSlot>, x: ArgSlot)
    ensures
        once(s.push(x)) == if x is Ptr && once(s).contains(x) {
            once(s)
        } else {
            once(s).push(x)
        },
{
    assert(s.push(x).drop_last() =~= s);
    assert(s.push(x).last() == x);
}

/// Where the list has `x`.
proof fn lemma_found(s: Seq<ArgSlot>, x: ArgSlot) -> (k: int)
    requires
        s.contains(x),
    ensures
        0 <= k < s.len() && s[k] == x,
{
    choose|k: int| 0 <= k < s.len() && s[k] == x
}

/// Whether `x` is a pointer that the first `n` of `to` have.
fn check_named(x: &ArgData, to: &Vec<ArgData>, n: usize) -> (r: bool)
    requires
        n <= to@.len(),
    ensures
        r == (x.den() is Ptr && to@.map_values(|a: ArgData| a.den()).take(n as int).contains(
            x.den(),
        )),
{
    match x {
        ArgData::Ptr { .. } => {},
        _ => return false,
    }
    let ghost all = to@.map_values(|a: ArgData| a.den());
    let mut m: usize = 0;
    while m < n
        invariant
            m <= n <= to@.len() && all == to@.map_values(|a: ArgData| a.den()),
            x.den() is Ptr,
            forall|k: int| 0 <= k < m ==> #[trigger] all[k] != x.den(),
        decreases n - m,
    {
        assert(all[m as int] == to@[m as int].den());
        if check_same_arg(x, &to[m]) {
            assert(all.take(n as int)[m as int] == x.den());
            return true;
        }
        m += 1;
    }
    proof {
        let first = all.take(n as int);
        if first.contains(x.den()) {
            let k = lemma_found(first, x.den());
            assert(all[k] == x.den());
        }
    }
    false
}

/// The arguments `to` are those of `from` that stay, each pointer once.
fn check_args_stay(buffers: u64, from: &Vec<&ArgData>, to: &Vec<ArgData>) -> (r: bool)
    ensures
        r ==> to@.map_values(|a: ArgData| a.den()) == once(
            sift(
                from@.map_values(|a: &ArgData| a.den()),
                |x: ArgSlot| stays(buffers as nat, x),
                from@.len(),
            ),
        ),
{
    let ghost (s, keep) = (
        from@.map_values(|a: &ArgData| a.den()),
        |x: ArgSlot| stays(buffers as nat, x),
    );
    let ghost all = to@.map_values(|a: ArgData| a.den());
    let (mut i, mut n): (usize, usize) = (0, 0);
    assert(all.take(0) =~= once(sift(s, keep, 0)));
    while i < from.len()
        invariant
            s == from@.map_values(|a: &ArgData| a.den()) && all == to@.map_values(
                |a: ArgData| a.den(),
            ),
            keep == (|x: ArgSlot| stays(buffers as nat, x)),
            i <= from@.len() && n <= to@.len(),
            all.take(n as int) == once(sift(s, keep, i as nat)),
        decreases from@.len() - i,
    {
        assert(s[i as int] == from@[i as int].den());
        let here = match from[i] {
            ArgData::Ptr { buffer, .. } => buffer.0 < buffers,
            _ => true,
        };
        if here {
            proof {
                lemma_once_more(sift(s, keep, i as nat), s[i as int]);
            }
            if !check_named(from[i], to, n) {
                if n >= to.len() || !check_same_arg(from[i], &to[n]) {
                    return false;
                }
                assert(all.take(n + 1) =~= all.take(n as int).push(to@[n as int].den()));
                n += 1;
            }
        }
        i += 1;
    }
    assert(all.take(all.len() as int) =~= all);
    n == to.len()
}

/// The writes `to` are those of `from` that lie in the plan.
fn check_writes_stay(buffers: u64, from: &Vec<&ViewData>, to: &Vec<ViewData>) -> (r: bool)
    ensures
        r ==> views_den(to@) == sift(
            from@.map_values(|v: &ViewData| v.den()),
            |v: View| !lies_inside(buffers as nat, v),
            from@.len(),
        ),
{
    let ghost (s, keep) = (
        from@.map_values(|v: &ViewData| v.den()),
        |v: View| !lies_inside(buffers as nat, v),
    );
    let ghost all = views_den(to@);
    let (mut i, mut n): (usize, usize) = (0, 0);
    while i < from.len()
        invariant
            s == from@.map_values(|v: &ViewData| v.den()) && all == views_den(to@),
            keep == (|v: View| !lies_inside(buffers as nat, v)),
            i <= from@.len() && n <= to@.len(),
            all.take(n as int) == sift(s, keep, i as nat),
        decreases from@.len() - i,
    {
        assert(s[i as int] == from@[i as int].den());
        if !check_lies_inside(buffers, from[i]) {
            if n >= to.len() || !view_eq(from[i], &to[n]) {
                return false;
            }
            assert(all.take(n + 1) =~= all.take(n as int).push(to@[n as int].den()));
            n += 1;
        }
        i += 1;
    }
    assert(all.take(all.len() as int) =~= all);
    n == to.len()
}

/// `a` has a word in a buffer that a plan of `buffers` buffers has not.
spec fn word_inside(buffers: nat, a: Affine) -> bool {
    exists|b: BufferId| b.0 >= buffers && #[trigger] affine_uses_buffer(a, b)
}

/// `word_inside`, decided.
fn is_word_inside(buffers: u64, a: &AffineData) -> (r: bool)
    ensures
        r == word_inside(buffers as nat, a.den()),
{
    let ghost d = a.den();
    assert(d.words.len() == a.words@.len());
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() && d == a.den() && d.words.len() == a.words@.len(),
            forall|m: int| 0 <= m < i ==> (#[trigger] d.words[m]).1.buffer.0 < buffers,
        decreases a.words@.len() - i,
    {
        assert(d.words[i as int].1.buffer.0 == a.words@[i as int].1.buffer.0 as nat);
        if a.words[i].1.buffer.0 >= buffers {
            assert(affine_uses_buffer(d, d.words[i as int].1.buffer));
            return true;
        }
        i += 1;
    }
    false
}

/// One of `s` has such a word.
spec fn one_inside(buffers: nat, s: Seq<Affine>) -> bool {
    exists|i: int| 0 <= i < s.len() && word_inside(buffers, #[trigger] s[i])
}

/// `one_inside`, decided.
fn is_one_inside(buffers: u64, all: &Vec<AffineData>) -> (r: bool)
    ensures
        r == one_inside(buffers as nat, affines_den(all@)),
{
    let ghost s = affines_den(all@);
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len() && s == affines_den(all@),
            forall|m: int| 0 <= m < i ==> !word_inside(buffers as nat, #[trigger] s[m]),
        decreases all@.len() - i,
    {
        assert(s[i as int] == all@[i as int].den());
        if is_word_inside(buffers, &all[i]) {
            return true;
        }
        i += 1;
    }
    false
}

/// A guard with such a word speaks of the buffer of the word.
proof fn lemma_one_inside(buffers: nat, s: Seq<Affine>) -> (b: BufferId)
    requires
        one_inside(buffers, s),
    ensures
        b.0 >= buffers && exists|i: int| 0 <= i < s.len() && affine_uses_buffer(#[trigger] s[i], b),
{
    let i = choose|i: int| 0 <= i < s.len() && word_inside(buffers, #[trigger] s[i]);
    choose|b: BufferId| b.0 >= buffers && #[trigger] affine_uses_buffer(s[i], b)
}

/// `b` is such a buffer, and a guard of `s` has a word there.
proof fn lemma_guard_inside(buffers: nat, s: Seq<Affine>, b: BufferId)
    requires
        b.0 >= buffers && exists|i: int| 0 <= i < s.len() && affine_uses_buffer(#[trigger] s[i], b),
    ensures
        one_inside(buffers, s),
{
    let i = choose|i: int| 0 <= i < s.len() && affine_uses_buffer(#[trigger] s[i], b);
    assert(word_inside(buffers, s[i]));
}

/// A fact speaks of the words of its terms and of its guards.
proof fn lemma_speaks(n: nat, f: MemAssert)
    ensures
        speaks_inside(n, f) == match f {
            MemAssert::Stores { .. } => speaks_inside(n, f),
            MemAssert::AllHold { guards, conclusion, .. } => word_inside(n, conclusion)
                || one_inside(n, guards),
            MemAssert::Distinct { guards, value, .. } => word_inside(n, value) || one_inside(
                n,
                guards,
            ),
            MemAssert::Apart { left, right } => word_inside(n, left.value) || word_inside(
                n,
                right.value,
            ) || one_inside(n, left.guards) || one_inside(n, right.guards),
        },
{
    let (t, u, s, r) = match f {
        MemAssert::Stores { .. } => return,
        MemAssert::AllHold { guards, conclusion, .. } => (conclusion, conclusion, guards, guards),
        MemAssert::Distinct { guards, value, .. } => (value, value, guards, guards),
        MemAssert::Apart { left, right } => (left.value, right.value, left.guards, right.guards),
    };
    assert forall|b: BufferId| #[trigger]
        fact_loads(f, b) == (affine_uses_buffer(t, b) || affine_uses_buffer(u, b) || (exists|i: int|

            0 <= i < s.len() && affine_uses_buffer(#[trigger] s[i], b)) || (exists|i: int|
            0 <= i < r.len() && affine_uses_buffer(#[trigger] r[i], b))) by {}
    if speaks_inside(n, f) {
        let b = choose|b: BufferId| b.0 >= n && #[trigger] fact_loads(f, b);
        if exists|i: int| 0 <= i < s.len() && affine_uses_buffer(#[trigger] s[i], b) {
            lemma_guard_inside(n, s, b);
        } else if exists|i: int| 0 <= i < r.len() && affine_uses_buffer(#[trigger] r[i], b) {
            lemma_guard_inside(n, r, b);
        }
    }
    if word_inside(n, t) {
        let b = choose|b: BufferId| b.0 >= n && #[trigger] affine_uses_buffer(t, b);
        assert(fact_loads(f, b));
    }
    if word_inside(n, u) {
        let b = choose|b: BufferId| b.0 >= n && #[trigger] affine_uses_buffer(u, b);
        assert(fact_loads(f, b));
    }
    if one_inside(n, s) {
        let b = lemma_one_inside(n, s);
        assert(fact_loads(f, b));
    }
    if one_inside(n, r) {
        let b = lemma_one_inside(n, r);
        assert(fact_loads(f, b));
    }
}

/// Whether `f` speaks of a word in a buffer that a plan of `buffers` has not; `None` for a fact
/// about a value.
fn check_speaks_inside(buffers: u64, f: &AssertData) -> (r: Option<bool>)
    ensures
        r matches Some(b) ==> b == speaks_inside(buffers as nat, f.den()),
{
    proof {
        reveal(AssertData::den);
        lemma_speaks(buffers as nat, f.den());
    }
    match f {
        AssertData::Stores { .. } => None,
        AssertData::AllHold { guards, conclusion, .. } => Some(
            is_word_inside(buffers, conclusion) || is_one_inside(buffers, guards),
        ),
        AssertData::Distinct { guards, value, .. } => Some(
            is_word_inside(buffers, value) || is_one_inside(buffers, guards),
        ),
        AssertData::Apart { left, right } => Some(
            is_word_inside(buffers, &left.value) || is_word_inside(buffers, &right.value)
                || is_one_inside(buffers, &left.guards) || is_one_inside(buffers, &right.guards),
        ),
    }
}

/// The facts `to` are those of `from` that speak of buffers of the plan.
fn check_leaves_stay(buffers: u64, from: &Vec<&AssertData>, to: &Vec<AssertData>) -> (r: bool)
    ensures
        r ==> asserts_den(to@) == sift(
            from@.map_values(|f: &AssertData| f.den()),
            |f: MemAssert| !speaks_inside(buffers as nat, f),
            from@.len(),
        ),
{
    let ghost (s, keep) = (
        from@.map_values(|f: &AssertData| f.den()),
        |f: MemAssert| !speaks_inside(buffers as nat, f),
    );
    let ghost all = asserts_den(to@);
    let (mut i, mut n): (usize, usize) = (0, 0);
    while i < from.len()
        invariant
            s == from@.map_values(|f: &AssertData| f.den()) && all == asserts_den(to@),
            keep == (|f: MemAssert| !speaks_inside(buffers as nat, f)),
            i <= from@.len() && n <= to@.len(),
            all.take(n as int) == sift(s, keep, i as nat),
        decreases from@.len() - i,
    {
        assert(s[i as int] == from@[i as int].den());
        let Some(inside) = check_speaks_inside(buffers, from[i]) else { return false };
        if !inside {
            if n >= to.len() || !check_fact_same(from[i], &to[n]) {
                return false;
            }
            assert(all.take(n + 1) =~= all.take(n as int).push(to@[n as int].den()));
            n += 1;
        }
        i += 1;
    }
    assert(all.take(all.len() as int) =~= all);
    n == to.len()
}

/// The outputs `to` are those of `from` that lie in the plan.
fn check_outputs_stay(buffers: u64, from: &Vec<OutputHeld<'_>>, to: &Vec<OutputData>) -> (r: bool)
    ensures
        r ==> to@.map_values(|o: OutputData| o.den()) == sift(
            from@.map_values(|o: OutputHeld| o.den()),
            |o: Output| !lies_inside(buffers as nat, o.view),
            from@.len(),
        ),
{
    let ghost (s, keep) = (
        from@.map_values(|o: OutputHeld| o.den()),
        |o: Output| !lies_inside(buffers as nat, o.view),
    );
    let ghost all = to@.map_values(|o: OutputData| o.den());
    let (mut i, mut n): (usize, usize) = (0, 0);
    while i < from.len()
        invariant
            s == from@.map_values(|o: OutputHeld| o.den()) && all == to@.map_values(
                |o: OutputData| o.den(),
            ),
            keep == (|o: Output| !lies_inside(buffers as nat, o.view)),
            i <= from@.len() && n <= to@.len(),
            all.take(n as int) == sift(s, keep, i as nat),
        decreases from@.len() - i,
    {
        assert(s[i as int] == from@[i as int].den());
        if !check_lies_inside(buffers, &from[i].output.view) {
            if n >= to.len() || !check_same_output(&from[i], &to[n]) {
                return false;
            }
            assert(all.take(n + 1) =~= all.take(n as int).push(to@[n as int].den()));
            n += 1;
        }
        i += 1;
    }
    assert(all.take(all.len() as int) =~= all);
    n == to.len()
}

fn check_same_ports(a: &Vec<PortHeld<'_>>, b: &Vec<PortData>) -> (r: bool)
    ensures
        r ==> a@.map_values(|p: PortHeld| p.den()) == b@.map_values(|p: PortData| p.den()),
{
    let ghost (x, y) = (a@.map_values(|p: PortHeld| p.den()), b@.map_values(|p: PortData| p.den()));
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < b.len()
        invariant
            i <= b@.len() && a@.len() == b@.len(),
            x == a@.map_values(|p: PortHeld| p.den()) && y == b@.map_values(|p: PortData| p.den()),
            forall|m: int| 0 <= m < i ==> #[trigger] x[m] == y[m],
        decreases b@.len() - i,
    {
        if !check_same_port(&a[i], &b[i]) {
            return false;
        }
        assert(x[i as int] == a@[i as int].den() && y[i as int] == b@[i as int].den());
        i += 1;
    }
    assert(x =~= y);
    true
}

/// `c` has what the join `j` has where nothing leaves: the items, the reads, what is asked, the
/// ports and the body.
fn check_rest(j: &Joining<'_>, c: &ContractData) -> (r: bool)
    requires
        c.events@.len() == 1,
    ensures
        r ==> {
            &&& j.den().items == c.den().items && j.den().inputs == c.den().inputs
            &&& j.den().body == c.den().body
            &&& event(j.den()).reads == views_den(c.events@[0].reads@)
            &&& event(j.den()).int_pre == asserts_den(c.events@[0].int_pre@)
        },
{
    proof {
        reveal(ContractData::den);
    }
    let e = &c.events[0];
    let ghost (d, cd) = (j.den(), c.den());
    if !affine_eq(j.items, &c.items) || j.reads.len() != e.reads.len() || j.asks.len()
        != e.int_pre.len() || j.inputs.len() != c.inputs.len() || j.body.len() != c.body.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len() && j.reads@.len() == e.reads@.len(),
            forall|m: int| 0 <= m < i ==> (#[trigger] j.reads@[m]).den() == e.reads@[m].den(),
        decreases e.reads@.len() - i,
    {
        if !view_eq(j.reads[i], &e.reads[i]) {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < e.int_pre.len()
        invariant
            i <= e.int_pre@.len() && j.asks@.len() == e.int_pre@.len(),
            forall|m: int| 0 <= m < i ==> (#[trigger] j.asks@[m]).den() == e.int_pre@[m].den(),
        decreases e.int_pre@.len() - i,
    {
        if !check_fact_same(j.asks[i], &e.int_pre[i]) {
            return false;
        }
        i += 1;
    }
    if !check_same_ports(&j.inputs, &c.inputs) {
        return false;
    }
    i = 0;
    while i < c.body.len()
        invariant
            i <= c.body@.len() && j.body@.len() == c.body@.len(),
            forall|m: int| 0 <= m < i ==> (#[trigger] j.body@[m]).den() == c.body@[m].den(),
        decreases c.body@.len() - i,
    {
        if !check_same_node(&j.body[i], &c.body[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(event(d).reads =~= views_den(e.reads@));
        assert(event(d).int_pre =~= asserts_den(e.int_pre@));
        assert(d.inputs =~= cd.inputs);
        assert(d.body =~= cd.body);
    }
    true
}

/// `c` is the join `j` as a plan of `buffers` buffers has it, with a code of its own.
fn check_sealed(buffers: u64, j: &Joining<'_>, c: &ContractData) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> c.events@.len() == 1 && c.events@[0].launches@.len() == 1 && c.den()
            == with_code(
            sealed(buffers as nat, j.den()),
            c.den().events[0].launches[0].kernel,
            c.den().events[0].launches[0].digest,
        ),
{
    check_one_call(c)?;
    let e = &c.events[0];
    let l = &e.launches[0];
    if l.rank != j.call.rank || l.device != j.call.device || j.call.peer.is_some()
        || j.call.comm.is_some() || !affines_eq(&l.grid, &j.call.grid) || !affines_eq(
        &l.block,
        &j.call.block,
    ) {
        return Err(other_launch());
    }
    if !check_args_stay(buffers, &j.slots, &l.args) {
        return Err(other_launch());
    }
    if !check_rest(j, c) {
        return Err(other_ports());
    }
    if !check_writes_stay(buffers, &j.writes, &e.writes) || !check_outputs_stay(
        buffers,
        &j.outputs,
        &c.outputs,
    ) || !check_leaves_stay(buffers, &j.leaves, &e.int_post) {
        return Err(other_results());
    }
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        reveal(LaunchData::den);
        let (d, s) = (c.den(), sealed(buffers as nat, j.den()));
        assert(d.events[0] == e.den() && event(d).launches[0] == l.den());
        let w = with_code(s, call(d).kernel, call(d).digest);
        assert(call(w) == call(d));
        assert(event(w).launches =~= event(d).launches);
        assert(event(w).preds =~= event(d).preds && event(w).int_post =~= event(d).int_post);
        assert(event(w) == event(d));
        assert(w.events =~= d.events);
        assert(w.outputs == d.outputs);
    }
    Ok(())
}

/// All parts `ks`, one behind the other; or the number of the part at which it fails, and why.
fn join_all<'a>(ks: &Vec<&'a ContractData>) -> (r: Result<Joining<'a>, (usize, &'static str)>)
    ensures
        r matches Ok(j) ==> j.right() && one_call(j.den()) && one_of(
            ks@.map_values(|k: &ContractData| k.den()),
            ks@.len(),
        ) == Some(j.den()),
{
    let ghost ds = ks@.map_values(|k: &ContractData| k.den());
    if ks.is_empty() {
        return Err((0, no_one_call()));
    }
    assert(ds[0] == ks@[0].den());
    let mut j = match begin(ks[0]) {
        Ok(j) => j,
        Err(why) => return Err((0, why)),
    };
    assert(one_of(ds, 1) == Some(ds[0])) by {
        reveal_with_fuel(one_of, 2);
    }
    let mut n: usize = 1;
    while n < ks.len()
        invariant
            ds == ks@.map_values(|k: &ContractData| k.den()),
            1 <= n <= ks@.len(),
            j.right() && one_call(j.den()),
            one_of(ds, n as nat) == Some(j.den()),
        decreases ks@.len() - n,
    {
        assert(ds[n as int] == ks@[n as int].den());
        j =
        match next(j, ks[n]) {
            Ok(x) => x,
            Err(why) => return Err((n, why)),
        };
        n += 1;
    }
    Ok(j)
}

/// `sources_own`, decided.
fn check_sources_own(k: &ContractData) -> (r: bool)
    ensures
        r == sources_own(k.den()),
{
    let ghost d = k.den();
    proof {
        reveal(ContractData::den);
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            d == k.den() && o <= k.outputs@.len() && d.outputs.len() == k.outputs@.len(),
            d.body.len() == k.body@.len(),
            forall|m: int|
                0 <= m < d.outputs.len() ==> #[trigger] d.outputs[m] == k.outputs@[m].den(),
            forall|m: int|
                0 <= m < o ==> ((#[trigger] d.outputs[m]).source matches Operand::Body(b) ==> b
                    < d.body.len()),
        decreases k.outputs@.len() - o,
    {
        assert(d.outputs[o as int] == k.outputs@[o as int].den());
        if let OperandData::Body(b) = &k.outputs[o].source {
            if *b >= k.body.len() as u64 {
                assert(!(d.outputs[o as int].source matches Operand::Body(b) ==> b < d.body.len()));
                return false;
            }
        }
        o += 1;
    }
    true
}

/// **Contract `c` is the parts `ks` as one launch of a plan with `buffers` buffers**, whatever its
/// code; or the number of the part at which it fails, and why.
pub(super) fn check_joined(ks: &Vec<&ContractData>, buffers: u64, c: &ContractData) -> (r: Result<
    (),
    (usize, &'static str),
>)
    ensures
        r is Ok ==> c.events@.len() == 1 && c.events@[0].launches@.len() == 1 && (joined(
            ks@.map_values(|k: &ContractData| k.den()),
            buffers as nat,
        ) matches Some(j) && c.den() == with_code(
            j,
            c.den().events[0].launches[0].kernel,
            c.den().events[0].launches[0].digest,
        )) && sources_own(ks@.map_values(|k: &ContractData| k.den())[0]),
{
    let j = join_all(ks)?;
    let n = ks.len();
    if n == 0 || !check_sources_own(ks[0]) {
        return Err((0, no_operand()));
    }
    assert(ks@.map_values(|k: &ContractData| k.den())[0] == ks@[0].den());
    if let Err(why) = check_only_handed_on(buffers, &j) {
        return Err((n, why));
    }
    match check_sealed(buffers, &j, c) {
        Ok(()) => Ok(()),
        Err(why) => Err((n, why)),
    }
}

} // verus!
