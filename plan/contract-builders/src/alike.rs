//! **One text on several GPUs, each with its own copy of every buffer** (`alike = WORLD`). The text
//! is built once for each GPU, with that GPU's buffers, and [`alike`] makes one contract of what
//! comes out.
//!
//! Every launch stands once for each GPU and waits for launches of its own GPU alone. All GPUs
//! compute the one value of the body: it is made of GPU 0's ports, and each other GPU's port is a
//! mirror, which holds what GPU 0's port holds. Each GPU stores the value in its own buffers.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_collections::nested_lists::NestedLists;
use coral_plan_analysis::copies::{copy_affine, copy_affines};
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::{affine_eq, kind_eq, linear_eq};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{lemma_no_pin, lemma_pinned, Affine, Linear, PinRef, View, Word};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What the joined contract is
/// Event `n` of all: event `n / w` of GPU `n % w`. It waits for the events of its own GPU that it
/// waited for.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn event_of(each: Seq<KernelContract>, n: int) -> AtomicEvent {
    let (w, g) = (each.len() as int, n % each.len() as int);
    let own = each[g].events[n / w];
    AtomicEvent { preds: own.preds.map_values(|p: EventId| EventId((p.0 * w + g) as nat)), ..own }
}

/// The guards of a pin; none without one.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn pin_guards(p: PinRef) -> Seq<Affine> {
    match p.get() {
        Some(pin) => pin.guards,
        None => Seq::empty(),
    }
}

/// The words of a list of sums, in their order.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn words_in(all: Seq<Affine>) -> Seq<Word>
    decreases all.len(),
{
    if all.len() == 0 {
        Seq::empty()
    } else {
        words_in(all.drop_last()) + all.last().words.map_values(|w: (int, Word)| w.1)
    }
}

/// `a - b`, which is a condition as `a >= b`.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn less(a: Word, b: Word) -> Affine {
    Affine {
        linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
        words: seq![(1int, a), (-1int, b)],
    }
}

/// `all` with `a`, once.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn with_one(all: Seq<Affine>, a: Affine) -> Seq<Affine> {
    if all.contains(a) {
        all
    } else {
        all.push(a)
    }
}

/// That each word of `zero` is the same number as the word of `own` in its place: `own >= zero` and
/// `zero >= own`.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn same_words(zero: Seq<Word>, own: Seq<Word>) -> Seq<Affine>
    decreases zero.len(),
{
    if zero.len() == 0 {
        Seq::empty()
    } else {
        let (all, z, o) = (same_words(zero.drop_last(), own.drop_last()), zero.last(), own.last());
        if z == o {
            all
        } else {
            with_one(with_one(all, less(o, z)), less(z, o))
        }
    }
}

/// The words by which a port says how many members it has and whose they are.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn words_of(p: Port) -> Seq<Word> {
    words_in(pin_guards(p.pin).push(p.members))
}

/// Port `own` of another GPU as the mirror of GPU 0's port `zero`, which is port `k`. It reads its
/// own places; its count and its pin are GPU 0's, and it has a point only where its own tables say
/// the same.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn mirror_of(zero: Port, k: nat, own: Port) -> Port {
    let same = same_words(words_of(zero), words_of(own));
    let guards = pin_guards(zero.pin) + own.view.guards + same;
    let view = if same.len() == 0 {
        own.view
    } else {
        View { guards, ..own.view }
    };
    Port { view, members: zero.members, mirror: Some(k), pin: zero.pin, ..own }
}

/// Port `n` of all: GPU 0's own, then those of each other GPU as mirrors.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn port_of(each: Seq<KernelContract>, n: int) -> Port {
    let (many, zero) = (each[0].inputs.len() as int, each[0].inputs);
    if n < many {
        zero[n]
    } else {
        mirror_of(zero[n % many], (n % many) as nat, each[n / many].inputs[n % many])
    }
}

/// Output `n` of all: those of GPU 0, then those of GPU 1, and so on.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn output_of(each: Seq<KernelContract>, n: int) -> Output {
    let many = each[0].outputs.len() as int;
    each[n / many].outputs[n % many]
}

/// **The one contract of a text on several GPUs**, where `each[g]` is what the text says of GPU
/// `g`: the items and the body are GPU 0's.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn joined(each: Seq<KernelContract>) -> KernelContract {
    let (w, zero) = (each.len(), each[0]);
    KernelContract {
        events: Seq::new(zero.events.len() * w, |n: int| event_of(each, n)),
        inputs: Seq::new(zero.inputs.len() * w, |n: int| port_of(each, n)),
        outputs: Seq::new(zero.outputs.len() * w, |n: int| output_of(each, n)),
        ..zero
    }
}

/// The contracts that a list denotes.
// verus-lint: allow(no-new-open-spec): the statement of `alike`, read by people
pub open spec fn contracts_den(each: Seq<ContractData>) -> Seq<KernelContract> {
    each.map_values(|c: ContractData| c.den())
}

// ---------------------------------------------------------------- Lists
/// The last first.
pub(crate) fn reversed<T>(all: Vec<T>) -> (r: Vec<T>)
    ensures
        r@.len() == all@.len(),
        forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] == all@[all@.len() - 1 - k],
{
    let ghost of = all@;
    let mut all = all;
    let mut r: Vec<T> = Vec::new();
    while all.len() > 0
        invariant
            all@.len() + r@.len() == of.len(),
            all@ =~= of.take(all@.len() as int),
            forall|k: int| 0 <= k < r@.len() ==> #[trigger] r@[k] == of[of.len() - 1 - k],
        decreases all@.len(),
    {
        if let Some(x) = all.pop() {
            r.push(x);
        }
    }
    r
}

/// `x` is entry `k` of the lists taken turn by turn: entry `k / w` of list `k % w`, where each list
/// has `n` and comes with its last first.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): a step of the proofs of `alike` and `alike_built`, opaque
pub(crate) open spec fn in_turn<T>(lists: NestedLists<T>, w: int, n: int, k: int, x: T) -> bool {
    0 <= k / w < n && 0 <= k % w < w && x == lists@[k % w][n - 1 - k / w]
}

/// Entry `i` of list `g` has its turn at `i * w + g`.
proof fn lemma_turn<T>(lists: NestedLists<T>, w: int, n: int, i: int, g: int)
    requires
        0 <= i < n,
        0 <= g < w,
    ensures
        in_turn(lists, w, n, i * w + g, lists@[g][n - 1 - i]),
{
    reveal(in_turn);
    lemma_fundamental_div_mod_converse(i * w + g, w, i, g);
}

/// The lists turn by turn: the first of each list, then the second of each, and so on. Each list
/// comes with its last entry first.
pub(crate) fn by_turns<T>(lists: NestedLists<T>, w: usize, n: usize) -> (r: Vec<T>)
    requires
        w > 0,
        lists@.len() == w,
        forall|g: int| 0 <= g < w ==> (#[trigger] lists@[g]).len() == n,
    ensures
        r@.len() == n * w,
        forall|k: int|
            0 <= k < r@.len() ==> in_turn(lists, w as int, n as int, k, #[trigger] r@[k]),
{
    let ghost all = lists;
    let ghost of = lists@;
    let mut lists = lists;
    let mut r: Vec<T> = Vec::new();
    let mut i: usize = 0;
    proof {
        lemma_mul_basics(w as int);
    }
    assert forall|g: int| 0 <= g < w implies #[trigger] lists@[g] == of[g].take(n as int) by {
        assert(of[g].take(n as int) =~= of[g]);
    }
    while i < n
        invariant
            i <= n,
            w > 0,
            of == all@,
            of.len() == w,
            lists@.len() == w,
            r@.len() == i * w,
            forall|g: int| 0 <= g < w ==> (#[trigger] of[g]).len() == n,
            forall|g: int| 0 <= g < w ==> #[trigger] lists@[g] == of[g].take(n - i),
            forall|k: int|
                0 <= k < r@.len() ==> in_turn(all, w as int, n as int, k, #[trigger] r@[k]),
        decreases n - i,
    {
        let mut g: usize = 0;
        while g < w
            invariant
                i < n,
                g <= w,
                w > 0,
                of == all@,
                of.len() == w,
                lists@.len() == w,
                r@.len() == i * w + g,
                forall|h: int| 0 <= h < w ==> (#[trigger] of[h]).len() == n,
                forall|h: int| 0 <= h < g ==> #[trigger] lists@[h] == of[h].take(n - i - 1),
                forall|h: int| g <= h < w ==> #[trigger] lists@[h] == of[h].take(n - i),
                forall|k: int|
                    0 <= k < r@.len() ==> in_turn(all, w as int, n as int, k, #[trigger] r@[k]),
            decreases w - g,
        {
            assert(lists@[g as int] == of[g as int].take(n - i));
            assert(of[g as int].take(n - i).drop_last() =~= of[g as int].take(n - i - 1));
            let x = lists.pop(g);
            proof {
                lemma_turn(all, w as int, n as int, i as int, g as int);
            }
            if let Some(x) = x {
                r.push(x);
            }
            g += 1;
        }
        proof {
            lemma_mul_is_distributive_add_other_way(w as int, i as int, 1);
            lemma_mul_basics(w as int);
        }
        i += 1;
    }
    r
}

// ---------------------------------------------------------------- Events
/// `p * w + g` of each; none where one does not fit.
fn waits_on_own(preds: Vec<u64>, g: u64, w: u64) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(v) ==> v@.map_values(|p: u64| EventId(p as nat)) == preds@.map_values(
            |p: u64| EventId(p as nat),
        ).map_values(|p: EventId| EventId((p.0 * w + g) as nat)),
{
    let mut v: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < preds.len()
        invariant
            i <= preds@.len(),
            v@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] v@[k] == preds@[k] * w + g,
        decreases preds@.len() - i,
    {
        let p = preds[i].checked_mul(w)?.checked_add(g)?;
        v.push(p);
        i += 1;
    }
    assert(v@.map_values(|p: u64| EventId(p as nat)) =~= preds@.map_values(
        |p: u64| EventId(p as nat),
    ).map_values(|p: EventId| EventId((p.0 * w + g) as nat)));
    Some(v)
}

/// The event `own` of GPU `g` of `w`, which waits for its own GPU's among the events of all.
spec fn on_gpu(own: AtomicEvent, g: int, w: int) -> AtomicEvent {
    AtomicEvent { preds: own.preds.map_values(|p: EventId| EventId((p.0 * w + g) as nat)), ..own }
}

/// The events of GPU `g` of `w`, the last first, each waiting for its own GPU's among the events of
/// all.
fn on_own(events: Vec<EventData>, g: u64, w: u64) -> (r: Option<Vec<EventData>>)
    ensures
        r matches Some(v) ==> v@.len() == events@.len() && forall|k: int|
            0 <= k < v@.len() ==> (#[trigger] v@[k]).den() == on_gpu(
                events@[events@.len() - 1 - k].den(),
                g as int,
                w as int,
            ),
{
    let ghost of = events@;
    let mut events = events;
    let mut v: Vec<EventData> = Vec::new();
    while events.len() > 0
        invariant
            events@.len() + v@.len() == of.len(),
            events@ =~= of.take(events@.len() as int),
            forall|k: int|
                0 <= k < v@.len() ==> (#[trigger] v@[k]).den() == on_gpu(
                    of[of.len() - 1 - k].den(),
                    g as int,
                    w as int,
                ),
        decreases events@.len(),
    {
        if let Some(e) = events.pop() {
            let ghost own = e;
            let EventData { launches, preds, reads, writes, int_pre, int_post } = e;
            let preds = waits_on_own(preds, g, w)?;
            let e = EventData { launches, preds, reads, writes, int_pre, int_post };
            proof {
                reveal(EventData::den);
            }
            v.push(e);
        }
    }
    Some(v)
}

// ---------------------------------------------------------------- Ports
/// The words of a list of borrowed words.
spec fn told(all: Seq<&WordData>) -> Seq<Word> {
    all.map_values(|w: &WordData| w.den())
}

/// Adds the words of `a` behind `all`.
fn add_words<'a>(all: Vec<&'a WordData>, a: &'a AffineData) -> (r: Vec<&'a WordData>)
    ensures
        told(r@) == told(all@) + a.den().words.map_values(|w: (int, Word)| w.1),
{
    let ghost before = told(all@);
    let ghost words = a.den().words.map_values(|w: (int, Word)| w.1);
    let mut all = all;
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            words == a.den().words.map_values(|w: (int, Word)| w.1),
            told(all@) =~= before + words.take(i as int),
        decreases a.words@.len() - i,
    {
        assert(words[i as int] == a.words@[i as int].1.den());
        assert(words.take(i + 1) =~= words.take(i as int).push(words[i as int]));
        let ghost had = all@;
        all.push(&a.words[i].1);
        assert(told(all@) =~= told(had).push(words[i as int]));
        i += 1;
    }
    assert(words.take(words.len() as int) =~= words);
    all
}

/// The guards of a pin, as the core has them.
proof fn lemma_guards_of(pin: Option<PinData>)
    ensures
        pin_guards(opt_pin(pin)) == match pin {
            Some(p) => affines_den(p.guards@),
            None => Seq::empty(),
        },
{
    lemma_no_pin();
    if let Some(p) = pin {
        lemma_pinned(p.den());
    }
}

/// The words of a port's pin and of its count.
fn words_told(p: &PortData) -> (r: Vec<&WordData>)
    ensures
        told(r@) == words_of(p.den()),
{
    let ghost guards = pin_guards(p.den().pin);
    let mut all: Vec<&WordData> = Vec::new();
    proof {
        lemma_guards_of(p.pin);
    }
    assert(told(all@) =~= Seq::<Word>::empty());
    if let Some(pin) = &p.pin {
        let mut i: usize = 0;
        assert(guards.take(0) =~= Seq::<Affine>::empty());
        while i < pin.guards.len()
            invariant
                i <= pin.guards@.len(),
                guards == affines_den(pin.guards@),
                told(all@) == words_in(guards.take(i as int)),
            decreases pin.guards@.len() - i,
        {
            all = add_words(all, &pin.guards[i]);
            assert(guards.take(i + 1).drop_last() =~= guards.take(i as int));
            assert(guards.take(i + 1).last() == pin.guards@[i as int].den());
            i += 1;
        }
        assert(guards.take(guards.len() as int) =~= guards);
    }
    assert(told(all@) == words_in(guards));
    let all = add_words(all, &p.members);
    assert(guards.push(p.den().members).drop_last() =~= guards);
    all
}

/// `w` again.
fn copy_word(w: &WordData) -> (r: WordData)
    ensures
        r.den() == w.den(),
{
    WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind }
}

/// Whether two words are the same word.
fn is_word(a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    a.buffer.0 == b.buffer.0 && linear_eq(&a.index, &b.index) && kind_eq(&a.kind, &b.kind)
}

/// Adds `a - b` to `all`, once.
fn add_less(all: Vec<AffineData>, a: &WordData, b: &WordData) -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == with_one(affines_den(all@), less(a.den(), b.den())),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    words.push((1, copy_word(a)));
    words.push((-1, copy_word(b)));
    let new = AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words,
    };
    proof {
        let (r, l) = (new.den(), less(a.den(), b.den()));
        assert(r.linear.terms =~= l.linear.terms);
        assert(r.linear.stride_terms =~= l.linear.stride_terms);
        assert(r.words =~= l.words);
        assert(r == l);
    }
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            new.den() == less(a.den(), b.den()),
            forall|k: int| 0 <= k < i ==> #[trigger] affines_den(all@)[k] != new.den(),
        decreases all@.len() - i,
    {
        if affine_eq(&all[i], &new) {
            assert(affines_den(all@)[i as int] == new.den());
            assert(affines_den(all@).contains(new.den()));
            return all;
        }
        i += 1;
    }
    let ghost had = all@;
    let mut all = all;
    all.push(new);
    assert(affines_den(all@) =~= affines_den(had).push(new.den()));
    all
}

/// The guards of one pair of words more.
proof fn lemma_next_pair(zeros: Seq<Word>, owns: Seq<Word>, i: int)
    requires
        0 <= i < zeros.len(),
        zeros.len() == owns.len(),
    ensures
        same_words(zeros.take(i + 1), owns.take(i + 1)) == ({
            let (all, z, o) = (same_words(zeros.take(i), owns.take(i)), zeros[i], owns[i]);
            if z == o {
                all
            } else {
                with_one(with_one(all, less(o, z)), less(z, o))
            }
        }),
{
    assert(zeros.take(i + 1).drop_last() =~= zeros.take(i));
    assert(owns.take(i + 1).drop_last() =~= owns.take(i));
}

/// The guards that hold each word of `zero` to the word of `own` in its place.
fn hold_same(zero: &Vec<&WordData>, own: &Vec<&WordData>) -> (r: Vec<AffineData>)
    requires
        zero@.len() == own@.len(),
    ensures
        affines_den(r@) == same_words(told(zero@), told(own@)),
{
    let ghost (zs, os) = (told(zero@), told(own@));
    let mut all: Vec<AffineData> = Vec::new();
    let mut i: usize = 0;
    assert(affines_den(all@) =~= Seq::<Affine>::empty());
    while i < zero.len()
        invariant
            i <= zero@.len(),
            zero@.len() == own@.len(),
            zs == told(zero@),
            os == told(own@),
            affines_den(all@) == same_words(zs.take(i as int), os.take(i as int)),
        decreases zero@.len() - i,
    {
        let (z, o) = (zero[i], own[i]);
        proof {
            lemma_next_pair(zs, os, i as int);
            assert(zs[i as int] == z.den() && os[i as int] == o.den());
        }
        if !is_word(z, o) {
            all = add_less(all, o, z);
            all = add_less(all, z, o);
        }
        i += 1;
    }
    assert(zs.take(zs.len() as int) =~= zs && os.take(os.len() as int) =~= os);
    all
}

/// `b` behind `a`.
fn behind(a: Vec<AffineData>, b: Vec<AffineData>) -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == affines_den(a@) + affines_den(b@),
{
    let (mut r, mut b) = (a, b);
    let ghost (x, y) = (a@, b@);
    r.append(&mut b);
    assert(affines_den(r@) =~= affines_den(x) + affines_den(y));
    r
}

/// Port `own` of another GPU as the mirror of `zero`, port `k` of GPU 0; none if the two do not
/// read as many words.
fn mirrored(zero: &PortData, k: u64, own: PortData) -> (r: Option<PortData>)
    ensures
        r matches Some(p) ==> p.den() == mirror_of(zero.den(), k as nat, own.den()),
{
    let (zeros, owns) = (words_told(zero), words_told(&own));
    if zeros.len() != owns.len() {
        return None;
    }
    let same = hold_same(&zeros, &owns);
    let members = copy_affine(&zero.members);
    proof {
        lemma_guards_of(zero.pin);
    }
    let (pin, first) = match &zero.pin {
        Some(p) => (
            Some(PinData { guards: copy_affines(&p.guards), count: copy_linear(&p.count) }),
            copy_affines(&p.guards),
        ),
        None => (None, Vec::new()),
    };
    assert(affines_den(first@) =~= pin_guards(zero.den().pin));
    assert(opt_pin(pin) == zero.den().pin);
    let PortData { view, members: _, zero: zeroed, mirror: _, pin: _ } = own;
    let ghost had = view;
    let view = if same.len() == 0 {
        view
    } else {
        let ViewData { rank, bounds, guards, cells, write_units, codec, lane } = view;
        ViewData {
            rank,
            bounds,
            guards: behind(behind(first, guards), same),
            cells,
            write_units,
            codec,
            lane,
        }
    };
    proof {
        reveal(ViewData::den);
        assert(affines_den(same@).len() == same@.len());
    }
    Some(PortData { view, members, zero: zeroed, mirror: Some(k), pin })
}

// ---------------------------------------------------------------- Bodies
/// Whether two operands are the same.
pub(crate) fn is_operand(a: &OperandData, b: &OperandData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    match (a, b) {
        (OperandData::Input(x), OperandData::Input(y)) => *x == *y,
        (OperandData::Body(x), OperandData::Body(y)) => *x == *y,
        (
            OperandData::Carry { init, body, cont },
            OperandData::Carry { init: init_, body: body_, cont: cont_ },
        ) => *init == *init_ && *body == *body_ && affine_eq(cont, cont_),
        (
            OperandData::Extended { init, body, count, own },
            OperandData::Extended { init: init_, body: body_, count: count_, own: own_ },
        ) => *init == *init_ && *body == *body_ && affine_eq(count, count_) && own.every
            == own_.every && affine_eq(&own.last, &own_.last),
        _ => false,
    }
}

/// Whether two nodes of a body are the same.
fn is_node(a: &BodyNodeData, b: &BodyNodeData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    if a.op != b.op || a.args.len() != b.args.len() || !affine_eq(&a.len, &b.len) {
        return false;
    }
    let mut i: usize = 0;
    while i < a.args.len()
        invariant
            i <= a.args@.len(),
            a.args@.len() == b.args@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] a.args@[k]).den() == b.args@[k].den(),
        decreases a.args@.len() - i,
    {
        if !is_operand(&a.args[i], &b.args[i]) {
            return false;
        }
        i += 1;
    }
    assert(a.den().args =~= b.den().args);
    true
}

/// Whether two bodies are the same.
fn is_body(a: &Vec<BodyNodeData>, b: &Vec<BodyNodeData>) -> (r: bool)
    ensures
        r ==> a@.map_values(|n: BodyNodeData| n.den()) == b@.map_values(|n: BodyNodeData| n.den()),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            a@.len() == b@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] a@[k]).den() == b@[k].den(),
        decreases a@.len() - i,
    {
        if !is_node(&a[i], &b[i]) {
            return false;
        }
        i += 1;
    }
    assert(a@.map_values(|n: BodyNodeData| n.den()) =~= b@.map_values(|n: BodyNodeData| n.den()));
    true
}

// ---------------------------------------------------------------- One contract of all
/// Adds the ports of another GPU, `own`, as mirrors behind `all`, whose first `many` are GPU 0's.
fn add_mirrors(all: Vec<PortData>, many: usize, own: Vec<PortData>) -> (r: Option<Vec<PortData>>)
    requires
        many <= all@.len(),
        own@.len() == many,
    ensures
        r matches Some(v) ==> v@.len() == all@.len() + many && (forall|k: int|
            0 <= k < all@.len() ==> #[trigger] v@[k] == all@[k]) && forall|k: int|
            all@.len() <= k < v@.len() ==> (#[trigger] v@[k]).den() == mirror_of(
                all@[k - all@.len()].den(),
                (k - all@.len()) as nat,
                own@[k - all@.len()].den(),
            ),
{
    let ghost (had, of) = (all@, own@);
    let mut left = reversed(own);
    let mut all = all;
    let mut k: usize = 0;
    while k < many
        invariant
            k <= many,
            many <= had.len(),
            of.len() == many,
            left@.len() == many - k,
            forall|j: int| 0 <= j < left@.len() ==> #[trigger] left@[j] == of[many - 1 - j],
            all@.len() == had.len() + k,
            forall|j: int| 0 <= j < had.len() ==> #[trigger] all@[j] == had[j],
            forall|j: int|
                had.len() <= j < all@.len() ==> (#[trigger] all@[j]).den() == mirror_of(
                    had[j - had.len()].den(),
                    (j - had.len()) as nat,
                    of[j - had.len()].den(),
                ),
        decreases many - k,
    {
        let own = left.pop()?;
        let p = mirrored(&all[k], k as u64, own)?;
        all.push(p);
        k += 1;
    }
    Some(all)
}

/// The lists are the events of GPUs 0 to `g - 1`, each with its last first.
#[verifier::opaque]
spec fn events_till(
    of: Seq<KernelContract>,
    lists: NestedLists<EventData>,
    g: int,
    many: int,
) -> bool {
    lists@.len() == g && (forall|h: int| 0 <= h < g ==> (#[trigger] lists@[h]).len() == many)
        && forall|h: int, k: int|
        0 <= h < g && 0 <= k < many ==> (#[trigger] lists@[h][k]).den() == on_gpu(
            of[h].events[many - 1 - k],
            h,
            of.len() as int,
        )
}

/// The ports are those of GPUs 0 to `g - 1`.
#[verifier::opaque]
spec fn ports_till(of: Seq<KernelContract>, all: Seq<PortData>, g: int, many: int) -> bool {
    all.len() == g * many && many <= all.len() && forall|n: int|
        0 <= n < all.len() ==> (#[trigger] all[n]).den() == port_of(of, n)
}

/// The outputs are those of GPUs 0 to `g - 1`.
#[verifier::opaque]
spec fn outputs_till(of: Seq<KernelContract>, all: Seq<OutputData>, g: int, many: int) -> bool {
    all.len() == g * many && forall|n: int|
        0 <= n < all.len() ==> (#[trigger] all[n]).den() == output_of(of, n)
}

/// The parts of a contract, one by one.
proof fn lemma_parts(c: ContractData)
    ensures
        c.den().events.len() == c.events@.len(),
        forall|k: int|
            0 <= k < c.events@.len() ==> (#[trigger] c.events@[k]).den() == c.den().events[k],
        c.den().items == c.items.den(),
        c.den().inputs.len() == c.inputs@.len(),
        forall|k: int|
            0 <= k < c.inputs@.len() ==> (#[trigger] c.inputs@[k]).den() == c.den().inputs[k],
        c.den().body == c.body@.map_values(|n: BodyNodeData| n.den()),
        c.den().outputs.len() == c.outputs@.len(),
        forall|k: int|
            0 <= k < c.outputs@.len() ==> (#[trigger] c.outputs@[k]).den() == c.den().outputs[k],
{
    reveal(ContractData::den);
}

/// The events of GPU `g` behind those of the GPUs before it.
proof fn lemma_events(
    of: Seq<KernelContract>,
    had: NestedLists<EventData>,
    own: Seq<EventData>,
    all: NestedLists<EventData>,
    g: int,
    many: int,
)
    requires
        events_till(of, had, g, many),
        all@ == had@.push(own),
        0 <= g,
        own.len() == many,
        forall|k: int|
            0 <= k < many ==> (#[trigger] own[k]).den() == on_gpu(
                of[g].events[many - 1 - k],
                g,
                of.len() as int,
            ),
    ensures
        events_till(of, all, g + 1, many),
{
    reveal(events_till);
}

/// The outputs of GPU 0.
proof fn lemma_first_outputs(of: Seq<KernelContract>, all: Seq<OutputData>)
    requires
        all.len() == of[0].outputs.len(),
        forall|k: int| 0 <= k < all.len() ==> (#[trigger] all[k]).den() == of[0].outputs[k],
    ensures
        outputs_till(of, all, 1, all.len() as int),
{
    reveal(outputs_till);
    let many = all.len() as int;
    lemma_mul_basics(many);
    assert forall|n: int| 0 <= n < many implies (#[trigger] all[n]).den() == output_of(of, n) by {
        lemma_fundamental_div_mod_converse(n, many, 0, n);
    }
}

/// The outputs of GPU `g` behind those of the GPUs before it.
proof fn lemma_outputs(
    of: Seq<KernelContract>,
    had: Seq<OutputData>,
    own: Seq<OutputData>,
    g: int,
    many: int,
)
    requires
        0 <= g,
        of[0].outputs.len() == many,
        outputs_till(of, had, g, many),
        own.len() == many,
        forall|k: int| 0 <= k < many ==> (#[trigger] own[k]).den() == of[g].outputs[k],
    ensures
        outputs_till(of, had + own, g + 1, many),
{
    reveal(outputs_till);
    lemma_mul_is_distributive_add_other_way(many, g, 1);
    lemma_mul_basics(many);
    assert forall|n: int| 0 <= n < had.len() + many implies (#[trigger] (had + own)[n]).den()
        == output_of(of, n) by {
        if n >= had.len() {
            let k = n - had.len();
            lemma_fundamental_div_mod_converse(n, many, g, k);
            assert((had + own)[n] == own[k]);
        } else {
            assert((had + own)[n] == had[n]);
        }
    }
}

/// The ports of GPU 0.
proof fn lemma_first_ports(of: Seq<KernelContract>, all: Seq<PortData>)
    requires
        all.len() == of[0].inputs.len(),
        forall|k: int| 0 <= k < all.len() ==> (#[trigger] all[k]).den() == of[0].inputs[k],
    ensures
        ports_till(of, all, 1, all.len() as int),
{
    reveal(ports_till);
    lemma_mul_basics(all.len() as int);
}

/// The ports of GPUs 0 to `g`: `all` is `had`, those of the GPUs before, and the mirrors of `own`,
/// GPU `g`'s.
proof fn lemma_ports(
    of: Seq<KernelContract>,
    had: Seq<PortData>,
    own: Seq<PortData>,
    all: Seq<PortData>,
    g: int,
    many: int,
)
    requires
        0 < g,
        of[0].inputs.len() == many,
        ports_till(of, had, g, many),
        own.len() == many,
        all.len() == had.len() + many,
        forall|n: int| 0 <= n < had.len() ==> #[trigger] all[n] == had[n],
        forall|k: int| 0 <= k < many ==> (#[trigger] own[k]).den() == of[g].inputs[k],
        forall|n: int|
            had.len() <= n < all.len() ==> (#[trigger] all[n]).den() == mirror_of(
                had[n - had.len()].den(),
                (n - had.len()) as nat,
                own[n - had.len()].den(),
            ),
    ensures
        ports_till(of, all, g + 1, many),
{
    reveal(ports_till);
    lemma_mul_is_distributive_add_other_way(many, g, 1);
    lemma_mul_basics(many);
    assert forall|n: int| 0 <= n < all.len() implies (#[trigger] all[n]).den() == port_of(
        of,
        n,
    ) by {
        if n >= had.len() {
            let k = n - had.len();
            lemma_fundamental_div_mod_converse(n, many, g, k);
            assert(had[k].den() == of[0].inputs[k] && own[k].den() == of[g].inputs[k]);
        } else {
            assert(all[n] == had[n]);
        }
    }
}

/// The contract `own` of GPU `g` as one of `w`: its events come with the last first, and each waits
/// for its own GPU's among the events of all.
fn own_parts(
    own: ContractData,
    items: &AffineData,
    body: &Vec<BodyNodeData>,
    g: usize,
    w: usize,
    many: (usize, usize, usize),
) -> (r: Result<ContractData, &'static str>)
    ensures
        r matches Ok(c) ==> own.den().body == body@.map_values(|n: BodyNodeData| n.den())
            && c.events@.len() == many.0 && (forall|k: int|
            0 <= k < many.0 ==> (#[trigger] c.events@[k]).den() == on_gpu(
                own.den().events[many.0 - 1 - k],
                g as int,
                w as int,
            )) && c.inputs@.len() == many.1 && (forall|k: int|
            0 <= k < many.1 ==> (#[trigger] c.inputs@[k]).den() == own.den().inputs[k])
            && c.outputs@.len() == many.2 && forall|k: int|
            0 <= k < many.2 ==> (#[trigger] c.outputs@[k]).den() == own.den().outputs[k],
{
    proof {
        lemma_parts(own);
    }
    let ContractData { events, items: items_, inputs, body: body_, outputs } = own;
    if events.len() != many.0 || inputs.len() != many.1 || outputs.len() != many.2 {
        return Err("ranks that are alike have not the same launches, ports and outputs");
    }
    if !affine_eq(items, &items_) || !is_body(body, &body_) {
        return Err("ranks that are alike do not compute the same");
    }
    match on_own(events, g as u64, w as u64) {
        Some(events) => Ok(ContractData { events, items: items_, inputs, body: body_, outputs }),
        None => Err("ranks that are alike have too many launches"),
    }
}

/// One more list, `v`.
fn put_behind(lists: &mut NestedLists<EventData>, v: Vec<EventData>)
    ensures
        final(lists)@ == old(lists)@.push(v@),
{
    let next = lists.push_list();
    let ghost new = v@;
    lists.put_list(next, v);
    assert(lists@ =~= old(lists)@.push(new));
}

/// The lists have as many events each.
proof fn lemma_as_many(of: Seq<KernelContract>, lists: NestedLists<EventData>, g: int, many: int)
    requires
        events_till(of, lists, g, many),
    ensures
        lists@.len() == g,
        forall|h: int| 0 <= h < g ==> (#[trigger] lists@[h]).len() == many,
{
    reveal(events_till);
}

/// The lists taken turn by turn are the events of the one contract.
proof fn lemma_turns(
    of: Seq<KernelContract>,
    lists: NestedLists<EventData>,
    all: Seq<EventData>,
    many: int,
)
    requires
        of.len() > 0,
        events_till(of, lists, of.len() as int, many),
        forall|n: int|
            0 <= n < all.len() ==> in_turn(lists, of.len() as int, many, n, #[trigger] all[n]),
    ensures
        forall|n: int| 0 <= n < all.len() ==> (#[trigger] all[n]).den() == event_of(of, n),
{
    reveal(events_till);
    let w = of.len() as int;
    assert forall|n: int| 0 <= n < all.len() implies (#[trigger] all[n]).den() == event_of(
        of,
        n,
    ) by {
        assert(in_turn(lists, w, many, n, all[n]));
        reveal(in_turn);
        assert(all[n] == lists@[n % w][many - 1 - n / w]);
    }
}

/// The parts of all GPUs are the one contract.
proof fn lemma_joined(of: Seq<KernelContract>, r: ContractData)
    requires
        of.len() > 0,
        r.events@.len() == of[0].events.len() * of.len(),
        forall|n: int|
            0 <= n < r.events@.len() ==> (#[trigger] r.events@[n]).den() == event_of(of, n),
        r.items.den() == of[0].items,
        ports_till(of, r.inputs@, of.len() as int, of[0].inputs.len() as int),
        r.body@.map_values(|n: BodyNodeData| n.den()) == of[0].body,
        outputs_till(of, r.outputs@, of.len() as int, of[0].outputs.len() as int),
    ensures
        r.den() == joined(of),
{
    reveal(ports_till);
    reveal(outputs_till);
    reveal(ContractData::den);
    let (j, w) = (joined(of), of.len() as int);
    lemma_mul_is_commutative(w, of[0].inputs.len() as int);
    lemma_mul_is_commutative(w, of[0].outputs.len() as int);
    assert(r.den().events =~= j.events);
    assert(r.den().inputs =~= j.inputs);
    assert(r.den().outputs =~= j.outputs);
}

/// **The one contract of a text that runs on each of several GPUs.** `each[g]` is the text's
/// contract on GPU `g`, with that GPU's buffers.
///
/// # Errors
/// No GPU; two that do not say the same body, or have not as many launches, ports, outputs or
/// words.
pub fn alike(each: Vec<ContractData>) -> (r: Result<ContractData, &'static str>)
    ensures
        r matches Ok(c) ==> each@.len() > 0 && c.den() == joined(contracts_den(each@)),
        r is Ok ==> forall|g: int|
            0 <= g < each@.len() ==> (#[trigger] contracts_den(each@)[g]).body == contracts_den(
                each@,
            )[0].body,
{
    let ghost of = contracts_den(each@);
    let w = each.len();
    let mut left = reversed(each);
    let Some(zero) = left.pop() else {
        return Err("a contract of ranks that are alike has no rank");
    };
    assert(zero.den() == of[0]);
    proof {
        lemma_parts(zero);
    }
    let ContractData { events, items, inputs, body, outputs } = zero;
    let (launches, ports, stored) = (events.len(), inputs.len(), outputs.len());
    let Some(events) = on_own(events, 0, w as u64) else {
        return Err("ranks that are alike have too many launches");
    };
    let mut lists: NestedLists<EventData> = NestedLists::new();
    let (mut inputs, mut outputs) = (inputs, outputs);
    proof {
        assert(events_till(of, lists, 0, launches as int)) by {
            reveal(events_till);
        }
        lemma_first_ports(of, inputs@);
        lemma_first_outputs(of, outputs@);
    }
    let ghost (none, own) = (lists, events@);
    put_behind(&mut lists, events);
    proof {
        lemma_events(of, none, own, lists, 0, launches as int);
    }
    let mut g: usize = 1;
    while g < w
        invariant
            1 <= g <= w,
            w == of.len(),
            of == contracts_den(each@),
            left@.len() == w - g,
            forall|j: int| 0 <= j < left@.len() ==> #[trigger] left@[j] == each@[w - 1 - j],
            body@.map_values(|n: BodyNodeData| n.den()) == of[0].body,
            of[0].inputs.len() == ports,
            of[0].outputs.len() == stored,
            forall|h: int| 0 <= h < g ==> (#[trigger] of[h]).body == of[0].body,
            events_till(of, lists, g as int, launches as int),
            ports_till(of, inputs@, g as int, ports as int),
            outputs_till(of, outputs@, g as int, stored as int),
        decreases w - g,
    {
        let Some(own) = left.pop() else {
            return Err("a contract of ranks that are alike has no rank");
        };
        assert(own.den() == of[g as int]);
        let many = (launches, ports, stored);
        let ContractData { events: events_, inputs: inputs_, outputs: outputs_, .. } = own_parts(
            own,
            &items,
            &body,
            g,
            w,
            many,
        )?;
        let ghost (before, own) = (lists, events_@);
        put_behind(&mut lists, events_);
        proof {
            lemma_events(of, before, own, lists, g as int, launches as int);
        }
        let ghost had = inputs@;
        let ghost of_g = inputs_@;
        assert(ports <= had.len()) by {
            reveal(ports_till);
        }
        let Some(more) = add_mirrors(inputs, ports, inputs_) else {
            return Err("two ports of ranks that are alike read not the same words");
        };
        inputs = more;
        proof {
            lemma_ports(of, had, of_g, inputs@, g as int, ports as int);
            lemma_outputs(of, outputs@, outputs_@, g as int, stored as int);
        }
        let mut outputs_ = outputs_;
        outputs.append(&mut outputs_);
        g += 1;
    }
    let ghost lists_ = lists;
    proof {
        lemma_as_many(of, lists, w as int, launches as int);
    }
    let events = by_turns(lists, w, launches);
    let r = ContractData { events, items, inputs, body, outputs };
    proof {
        lemma_turns(of, lists_, events@, launches as int);
        lemma_joined(of, r);
    }
    Ok(r)
}

} // verus!
