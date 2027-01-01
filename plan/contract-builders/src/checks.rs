//! **Two slips that a finished contract cannot have**: an input or an output found by words that no
//! fact bounds, and a pointer that starts behind the end of its buffer. `refuses` is asked by
//! [`crate::contract::Builder::finish`]. A check can only refuse, so no reader has to believe it;
//! what it lets through is said by `indexes_bounded` and `pointers_inside`, and proved.
#![allow(
    clippy::ptr_arg,
    reason = "verified exec code keeps the forms that Verus has specifications for: a Vec, whose view the statements read"
)]
use crate::buffer::{Buf, RowCount, Usage};
use crate::contract::{BufferSaid, BuildParam, LaunchBuild, SlotArg};
use crate::num::{LiveCount, WhyNot};
use coral_graph_ir::plugin::text::same_text;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::{BufferIx, ParamIx};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use coral_plan_ir::terms::{affine_eq, kind_eq, linear_eq};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_upper_bound;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Index words
/// `l` counts with something else than parameters: a coordinate, or one times a parameter.
spec fn goes_along(l: LinearData) -> bool {
    l.stride_terms@.len() > 0 || exists|i: int|
        0 <= i < l.terms@.len() && !((#[trigger] l.terms@[i]).1 is Param)
}

fn along(l: &LinearData) -> (r: bool)
    ensures
        r == goes_along(*l),
{
    if l.stride_terms.len() > 0 {
        return true;
    }
    let mut i = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            l.stride_terms@.len() == 0,
            forall|k: int| 0 <= k < i ==> (#[trigger] l.terms@[k]).1 is Param,
        decreases l.terms.len() - i,
    {
        match l.terms[i].1 {
            VarData::Param(_) => {},
            _ => {
                assert(!(l.terms@[i as int].1 is Param));
                return true;
            },
        }
        i += 1;
    }
    false
}

/// `l` adds a parameter: words behind so many others.
spec fn stands_behind(l: LinearData) -> bool {
    exists|i: int| 0 <= i < l.terms@.len() && (#[trigger] l.terms@[i]).1 is Param
}

fn behind(l: &LinearData) -> (r: bool)
    ensures
        r == stands_behind(*l),
{
    let mut i = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|k: int| 0 <= k < i ==> !((#[trigger] l.terms@[k]).1 is Param),
        decreases l.terms.len() - i,
    {
        if let VarData::Param(_) = l.terms[i].1 {
            assert(l.terms@[i as int].1 is Param);
            return true;
        }
        i += 1;
    }
    false
}

/// What is said of the words at `own` is said of the one at `read`: it is the same word, or `own`
/// goes along the buffer from its beginning.
spec fn speaks_of(own: LinearData, read: LinearData) -> bool {
    own.den() == read.den() || goes_along(own) && !stands_behind(own)
}

/// The condition `g` can fail for such words `w` alone as are small enough by it (`up`), or large
/// enough: `w >= n ==> w <= MOST` bounds each `w`.
spec fn asks_itself(g: AffineData, w: WordData, up: bool) -> bool {
    &&& g.words@.len() == 1
    &&& if up {
        g.words@[0].0 > 0
    } else {
        g.words@[0].0 < 0
    }
    &&& g.words@[0].1.den() == w.den()
    &&& !goes_along(g.linear)
}

fn itself(g: &AffineData, w: &WordData, up: bool) -> (r: bool)
    ensures
        r ==> asks_itself(*g, *w, up),
{
    if g.words.len() != 1 || along(&g.linear) {
        return false;
    }
    let one = &g.words[0];
    (if up {
        one.0 > 0
    } else {
        one.0 < 0
    }) && one.1.buffer.0 == w.buffer.0 && kind_eq(&one.1.kind, &w.kind) && linear_eq(
        &one.1.index,
        &w.index,
    )
}

/// One of `all` is the condition `g`.
spec fn is_among(all: Seq<AffineData>, g: AffineData) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).den() == g.den()
}

fn among(all: &Vec<AffineData>, g: &AffineData) -> (r: bool)
    ensures
        r ==> is_among(all@, *g),
{
    let mut i = 0;
    while i < all.len()
        decreases all.len() - i,
    {
        if affine_eq(&all[i], g) {
            assert(all@[i as int].den() == g.den());
            return true;
        }
        i += 1;
    }
    false
}

/// The fact `f` says how large (`up`) or how small the word `w` can be, by parameters alone,
/// whatever its place. A condition in front of it is about the same word, or stands among `under`,
/// the conditions under which `w` is read.
pub closed spec fn limits(f: AssertData, w: WordData, under: Seq<AffineData>, up: bool) -> bool {
    f matches AssertData::AllHold { guards, conclusion, .. } && {
        &&& conclusion.words@.len() == 1
        &&& if up {
            conclusion.words@[0].0 < 0
        } else {
            conclusion.words@[0].0 > 0
        }
        &&& conclusion.words@[0].1.buffer == w.buffer
        &&& speaks_of(conclusion.words@[0].1.index, w.index)
        &&& !goes_along(conclusion.linear)
        &&& forall|i: int|
            0 <= i < guards@.len() ==> asks_itself(
                #[trigger] guards@[i],
                conclusion.words@[0].1,
                up,
            ) || is_among(under, guards@[i])
    }
}

fn limit(f: &AssertData, w: &WordData, under: &Vec<AffineData>, up: bool) -> (r: bool)
    ensures
        r ==> limits(*f, *w, under@, up),
{
    let (guards, conclusion) = match f {
        AssertData::AllHold { guards, conclusion, .. } => (guards, conclusion),
        _ => return false,
    };
    if conclusion.words.len() != 1 || along(&conclusion.linear) {
        return false;
    }
    let (sign, own) = (&conclusion.words[0].0, &conclusion.words[0].1);
    if own.buffer.0 != w.buffer.0 || up && *sign >= 0 || !up && *sign <= 0 {
        return false;
    }
    if !linear_eq(&own.index, &w.index) && (!along(&own.index) || behind(&own.index)) {
        return false;
    }
    let mut i = 0;
    while i < guards.len()
        invariant
            i <= guards@.len(),
            *own == conclusion.words@[0].1,
            forall|k: int|
                0 <= k < i ==> asks_itself(#[trigger] guards@[k], *own, up) || is_among(
                    under@,
                    guards@[k],
                ),
        decreases guards.len() - i,
    {
        if !itself(&guards[i], own, up) && !among(under, &guards[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// One of `facts` limits the word `w`, read under the conditions `under`.
spec fn limited_by(facts: Seq<AssertData>, w: WordData, under: Seq<AffineData>, up: bool) -> bool {
    exists|k: int| 0 <= k < facts.len() && limits(#[trigger] facts[k], w, under, up)
}

fn is_limited_by(facts: &Vec<AssertData>, w: &WordData, under: &Vec<AffineData>, up: bool) -> (r:
    bool)
    ensures
        r ==> limited_by(facts@, *w, under@, up),
{
    let mut k = 0;
    while k < facts.len()
        decreases facts.len() - k,
    {
        if limit(&facts[k], w, under, up) {
            assert(limits(facts@[k as int], *w, under@, up));
            return true;
        }
        k += 1;
    }
    false
}

/// What a start knows before the launches that run in every unit: what the first launch asks, and
/// what the first `once` launches leave.
pub closed spec fn known_limit(
    s: StartFacts,
    w: WordData,
    under: Seq<AffineData>,
    up: bool,
) -> bool {
    ||| s.events.len() > 0 && limited_by(s.events[0].int_pre@, w, under, up)
    ||| exists|e: int|
        0 <= e < s.once && e < s.events.len() && limited_by(
            (#[trigger] s.events[e]).int_post@,
            w,
            under,
            up,
        )
}

/// The events of a contract, of which the first `once` run once in a step.
pub ghost struct StartFacts {
    /// The events.
    pub events: Seq<EventData>,
    /// How many run once.
    pub once: int,
}

/// The same, to read.
struct StartRead<'a> {
    events: &'a Vec<EventData>,
    once: usize,
}

impl StartRead<'_> {
    spec fn said(self) -> StartFacts {
        StartFacts { events: self.events@, once: self.once as int }
    }

    /// Whether the word `w` is limited.
    fn limits(&self, w: &WordData, under: &Vec<AffineData>, up: bool) -> (r: bool)
        ensures
            r ==> known_limit(self.said(), *w, under@, up),
    {
        if self.events.len() == 0 {
            return false;
        }
        if is_limited_by(&self.events[0].int_pre, w, under, up) {
            return true;
        }
        let mut e = 0;
        while e < self.once && e < self.events.len()
            decreases self.events.len() - e,
        {
            if is_limited_by(&self.events[e].int_post, w, under, up) {
                assert(limited_by(self.said().events[e as int].int_post@, *w, under@, up));
                return true;
            }
            e += 1;
        }
        false
    }
}

/// One of the conditions `under` keeps the word `w` itself from being too small: `0 <= w`, where a
/// word below 0 stands for none.
spec fn read_from(w: WordData, under: Seq<AffineData>) -> bool {
    exists|k: int| 0 <= k < under.len() && asks_itself(#[trigger] under[k], w, true)
}

fn is_read_from(w: &WordData, under: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> read_from(*w, under@),
{
    let mut k = 0;
    while k < under.len()
        decreases under.len() - k,
    {
        if itself(&under[k], w, true) {
            assert(asks_itself(under@[k as int], *w, true));
            return true;
        }
        k += 1;
    }
    false
}

/// A fact says how large the word `w` can be, and one how small, read under the conditions `under`.
/// How small, one of these conditions may say too; not how large, for the kernel reads the word
/// whatever it is.
pub closed spec fn word_bounded(s: StartFacts, w: WordData, under: Seq<AffineData>) -> bool {
    known_limit(s, w, under, true) && (known_limit(s, w, under, false) || read_from(w, under))
}

/// Whether the word `w` is limited from above and from below.
fn word_is_bounded(s: &StartRead, w: &WordData, under: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> word_bounded(s.said(), *w, under@),
{
    s.limits(w, under, true) && (is_read_from(w, under) || s.limits(w, under, false))
}

/// Each word that `a` counts with is limited.
pub closed spec fn sum_bounded(s: StartFacts, a: AffineData, under: Seq<AffineData>) -> bool {
    forall|i: int| 0 <= i < a.words@.len() ==> word_bounded(s, (#[trigger] a.words@[i]).1, under)
}

fn sum_is_bounded(s: &StartRead, a: &AffineData, under: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> sum_bounded(s.said(), *a, under@),
{
    let mut i = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            forall|j: int|
                0 <= j < i ==> word_bounded(s.said(), (#[trigger] a.words@[j]).1, under@),
        decreases a.words.len() - i,
    {
        if !word_is_bounded(s, &a.words[i].1, under) {
            return false;
        }
        i += 1;
    }
    true
}

/// Each word of the sums `all` is limited.
pub closed spec fn sums_bounded(
    s: StartFacts,
    all: Seq<AffineData>,
    under: Seq<AffineData>,
) -> bool {
    forall|i: int| 0 <= i < all.len() ==> sum_bounded(s, #[trigger] all[i], under)
}

fn sums_are_bounded(s: &StartRead, all: &Vec<AffineData>, under: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> sums_bounded(s.said(), all@, under@),
{
    let mut i = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|k: int| 0 <= k < i ==> sum_bounded(s.said(), #[trigger] all@[k], under@),
        decreases all.len() - i,
    {
        if !sum_is_bounded(s, &all[i], under) {
            return false;
        }
        i += 1;
    }
    true
}

/// Each word by which `v` finds its elements, in its conditions and in the places of its cells, is
/// limited.
pub closed spec fn view_bounded(s: StartFacts, v: ViewData) -> bool {
    &&& sums_bounded(s, v.guards@, v.guards@)
    &&& forall|i: int|
        0 <= i < v.cells@.len() ==> sum_bounded(s, (#[trigger] v.cells@[i]).offset, v.guards@)
}

fn view_is_bounded(s: &StartRead, v: &ViewData) -> (r: bool)
    ensures
        r ==> view_bounded(s.said(), *v),
{
    if !sums_are_bounded(s, &v.guards, &v.guards) {
        return false;
    }
    let mut i = 0;
    while i < v.cells.len()
        invariant
            i <= v.cells@.len(),
            forall|k: int|
                0 <= k < i ==> sum_bounded(s.said(), (#[trigger] v.cells@[k]).offset, v.guards@),
        decreases v.cells.len() - i,
    {
        if !sum_is_bounded(s, &v.cells[i].offset, &v.guards) {
            return false;
        }
        i += 1;
    }
    true
}

/// Each word by which one of `args` tells which items it takes values from is limited: where a
/// value carried from the item before goes on, and how many members an extended operand has and
/// which item is its last. No condition stands in front: the word is read at each item.
pub closed spec fn carried_bounded(s: StartFacts, args: Seq<OperandData>) -> bool {
    forall|k: int| 0 <= k < args.len() ==> operand_bounded(s, #[trigger] args[k])
}

/// The words by which an operand tells which items it takes values from are limited.
spec fn operand_bounded(s: StartFacts, o: OperandData) -> bool {
    match o {
        OperandData::Carry { init: _, body: _, cont } => sum_bounded(s, cont, Seq::empty()),
        OperandData::Extended { init: _, body: _, count, own } => sum_bounded(
            s,
            count,
            Seq::empty(),
        ) && sum_bounded(s, own.last, Seq::empty()),
        OperandData::Input(_) | OperandData::Body(_) => true,
    }
}

fn carried_are_bounded(s: &StartRead, args: &Vec<OperandData>) -> (r: bool)
    ensures
        r ==> carried_bounded(s.said(), args@),
{
    let under: Vec<AffineData> = Vec::new();
    assert(under@ =~= Seq::empty());
    let mut k = 0;
    while k < args.len()
        invariant
            k <= args@.len(),
            under@ == Seq::<AffineData>::empty(),
            forall|j: int| 0 <= j < k ==> operand_bounded(s.said(), #[trigger] args@[j]),
        decreases args.len() - k,
    {
        match &args[k] {
            OperandData::Carry { init: _, body: _, cont } => {
                if !sum_is_bounded(s, cont, &under) {
                    return false;
                }
            },
            OperandData::Extended { init: _, body: _, count, own } => {
                if !sum_is_bounded(s, count, &under) || !sum_is_bounded(s, &own.last, &under) {
                    return false;
                }
            },
            OperandData::Input(_) | OperandData::Body(_) => {},
        }
        k += 1;
    }
    true
}

/// Every word by which an input or an output finds its elements, in its places and in its
/// conditions, is limited from above and from below: by a fact that the first launch asks, or that
/// one of the first `once` launches leaves. How many members an input has may be counted by a word
/// that a launch leaves. So is every word that tells where an item goes on from the item before it,
/// or how many members an extended operand has and which item is its last.
pub closed spec fn indexes_bounded(c: ContractData, once: int) -> bool {
    let s = StartFacts { events: c.events@, once };
    &&& c.events@.len() > 0
    &&& forall|i: int| 0 <= i < c.inputs@.len() ==> view_bounded(s, (#[trigger] c.inputs@[i]).view)
    &&& forall|i: int|
        0 <= i < c.outputs@.len() ==> view_bounded(s, (#[trigger] c.outputs@[i]).view)
    &&& forall|i: int| 0 <= i < c.body@.len() ==> carried_bounded(s, (#[trigger] c.body@[i]).args@)
}

/// Whether every index word of `c` is limited; the first `once` launches run once in a step.
///
/// # Errors
///
/// Why not.
pub fn check_indexes(c: &ContractData, once: usize) -> (r: Result<(), WhyNot>)
    ensures
        r is Ok ==> indexes_bounded(*c, once as int),
{
    if c.events.len() == 0 {
        return Err("the contract has no launch");
    }
    let s = StartRead { events: &c.events, once };
    let mut i = 0;
    while i < c.inputs.len()
        invariant
            i <= c.inputs@.len(),
            forall|k: int| 0 <= k < i ==> view_bounded(s.said(), (#[trigger] c.inputs@[k]).view),
        decreases c.inputs.len() - i,
    {
        if !view_is_bounded(&s, &c.inputs[i].view) {
            return Err(
                "an input is found by words of a buffer, and no fact says how far they go when the first launch starts",
            );
        }
        i += 1;
    }
    let mut i = 0;
    while i < c.outputs.len()
        invariant
            i <= c.outputs@.len(),
            forall|k: int| 0 <= k < i ==> view_bounded(s.said(), (#[trigger] c.outputs@[k]).view),
        decreases c.outputs.len() - i,
    {
        if !view_is_bounded(&s, &c.outputs[i].view) {
            return Err(
                "an output is found by words of a buffer, and no fact says how far they go when the first launch starts",
            );
        }
        i += 1;
    }
    let mut i = 0;
    while i < c.body.len()
        invariant
            i <= c.body@.len(),
            forall|k: int| 0 <= k < i ==> carried_bounded(s.said(), (#[trigger] c.body@[k]).args@),
        decreases c.body.len() - i,
    {
        if !carried_are_bounded(&s, &c.body[i].args) {
            return Err(
                "an item goes on by words of a buffer, and no fact says how far they go when the first launch starts",
            );
        }
        i += 1;
    }
    Ok(())
}

// ---------------------------------------------------------------- Pointers
/// `a` is the constant `n`.
spec fn is_whole(a: AffineData, n: int) -> bool {
    a.linear.terms@.len() == 0 && a.linear.stride_terms@.len() == 0 && a.words@.len() == 0
        && a.linear.constant == n
}

/// The buffer `b` has `n` bytes: of a table so many for each of its most rows. None where the plan
/// counts them.
spec fn has_bytes(b: BufferSaid, n: int) -> bool {
    b.bytes matches Some(k) && n == if b.most == 0 {
        k as int
    } else {
        k * b.most
    }
}

/// The bytes of `b`; none where the plan counts them.
fn bytes_of_said(b: &BufferSaid) -> (r: Option<u128>)
    ensures
        r matches Some(n) ==> has_bytes(*b, n as int),
        r is None ==> b.bytes is None,
{
    let n = b.bytes?;
    if b.most == 0 {
        return Some(n as u128);
    }
    let (n, most) = (n as u128, b.most as u128);
    assert(n * most <= u64::MAX * u64::MAX) by {
        lemma_mul_upper_bound(n as int, u64::MAX as int, most as int, u64::MAX as int);
    }
    Some(n * most)
}

/// How far a distance of 32 bits goes, `coral_plan_schema::binary::RANGE32_BYTES`, which no proof
/// can name: a test below holds the two together.
const REACH: u64 = 0x7fff_fffe;

/// Why a build that keeps a byte's distance from the pointer `a` in 32 bits would lose bytes of its
/// buffer. A buffer whose bytes the plan counts is held at a start alone (`check_marked_pointers`,
/// `plan/devices/src/marked_pointers.rs`), which asks this again of every buffer.
pub(crate) fn too_far(buffers: &Vec<BufferSaid>, a: &SlotArg, p: &BuildParam) -> (r: Option<
    WhyNot,
>) {
    let (x, n) = match a {
        SlotArg::Pointer(x, n) | SlotArg::As(x, n) | SlotArg::Map(x, n, _) => (x, n),
        _ => return None,
    };
    if !p.range32 || x.place >= buffers.len() as u64 {
        return None;
    }
    let from = match n.size() {
        Some(n) => n as u128,
        None => return None,
    };
    match bytes_of_said(&buffers[x.place as usize]) {
        Some(all) if from > all => Some("a pointer starts past the end of its buffer"),
        Some(all) if all > from && all - from > REACH as u128 => Some(FURTHER),
        _ => None,
    }
}

/// A pool at a pointer from which its build reaches 32 bits.
pub(crate) struct NearPool {
    /// The launch, by its event.
    event: usize,
    /// The pool.
    pool: Buf,
    /// Where in it the pointer lies.
    from: u64,
}

/// Adds the pools that the launch `event` of `build` is given by `words` at such a pointer to
/// `near`.
pub(crate) fn near_pools(
    near: &mut Vec<NearPool>,
    event: usize,
    build: &LaunchBuild,
    words: &Vec<(String, SlotArg)>,
) {
    for i in 0..build.params.len() {
        let p = &build.params[i];
        for j in 0..words.len() {
            if p.range32 && same_text(words[j].0.as_str(), p.name) {
                let (x, n) = match &words[j].1 {
                    SlotArg::Pointer(x, n) | SlotArg::As(x, n) | SlotArg::Map(x, n, _) => (x, n),
                    _ => continue,
                };
                if let (Usage::Pool, Some(from)) = (x.usage, n.size()) {
                    near.push(NearPool { event, pool: *x, from: from as u64 });
                }
            }
        }
    }
}

/// No live count is over the size that it is captured at, and the plan gives each.
spec fn counts_fit(lives: Seq<LiveCount>, args: Args) -> bool {
    forall|k: int|
        0 <= k < lives.len() ==> args.ints.contains_key(
            ParamId((#[trigger] lives[k]).param.0 as nat),
        ) && args.ints[ParamId(lives[k].param.0 as nat)] <= lives[k].size
}

/// Wherever the facts `pre` hold and the live counts fit, the plan gives the number `p`, and it is
/// at most `most`.
#[verifier::opaque]
spec fn is_most(pre: Seq<AssertData>, lives: Seq<LiveCount>, p: ParamIx, most: u64) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(asserts_den(pre), m, args) && counts_fit(lives, args) ==> args.ints.contains_key(
            ParamId(p.0 as nat),
        ) && args.ints[ParamId(p.0 as nat)] <= most
}

/// The fact `f` is `most - p >= 0`, asked once.
spec fn says_most(f: AssertData, p: ParamIx, most: int) -> bool {
    f matches AssertData::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds@.len()
        == 0 && guards@.len() == 0 && conclusion.words@.len() == 0
        && conclusion.linear.stride_terms@.len() == 0 && conclusion.linear.terms@ == seq![
        (-1i64, VarData::Param(p)),
    ] && conclusion.linear.constant == most
}

/// Where such a fact holds, the number is no more.
proof fn lemma_says_most(f: AssertData, p: ParamIx, most: int, m: Mem, args: Args)
    requires
        says_most(f, p, most),
        holds(no_codecs(), m, args, IMap::empty(), f.den(), IMap::empty()),
    ensures
        args.ints.contains_key(ParamId(p.0 as nat)),
        args.ints[ParamId(p.0 as nat)] <= most,
{
    let c = f->AllHold_conclusion;
    let at: Point = Seq::empty();
    assert(f.den() == (MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: c.den(),
    })) by {
        reveal(AssertData::den);
        assert(linears_den(f->AllHold_bounds@) =~= Seq::<Linear>::empty());
        assert(affines_den(f->AllHold_guards@) =~= Seq::<Affine>::empty());
    }
    let a = f.den();
    assert(in_box(args, at, a->AllHold_rank, a->AllHold_bounds));
    assert(guards_hold(m, args, at, a->AllHold_guards));
    assert(eval_affine(m, args, at, c.den()) matches Some(v) && v >= 0);
    assert(c.den().words.len() == 0);
    let l = c.linear;
    reveal_with_fuel(sum_terms, 2);
    assert(l.den().terms.len() == 1 && l.den().terms[0] == (-1int, VarData::Param(p).den()));
    assert(l.den().stride_terms.len() == 0);
}

/// So it is where one of the facts `pre` says that.
proof fn lemma_most_by_fact(
    pre: Seq<AssertData>,
    lives: Seq<LiveCount>,
    i: int,
    p: ParamIx,
    n: int,
    most: u64,
)
    requires
        0 <= i < pre.len(),
        says_most(pre[i], p, n) && n <= most,
    ensures
        is_most(pre, lives, p, most),
{
    reveal(is_most);
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(asserts_den(pre), m, args) && counts_fit(
            lives,
            args,
        ) implies args.ints.contains_key(ParamId(p.0 as nat)) && args.ints[ParamId(p.0 as nat)]
        <= most by {
        assert(asserts_den(pre)[i] == pre[i].den());
        lemma_says_most(pre[i], p, n, m, args);
    }
}

/// So it is where `most_of` found a number in fact `i`.
proof fn lemma_a_fact(pre: Seq<AssertData>, lives: Seq<LiveCount>, i: int, p: ParamIx, most: u64)
    requires
        0 <= i < pre.len(),
        exists|n: int| #[trigger] says_most(pre[i], p, n) && n <= most,
    ensures
        is_most(pre, lives, p, most),
{
    let n = choose|n: int| #[trigger] says_most(pre[i], p, n) && n <= most;
    lemma_most_by_fact(pre, lives, i, p, n, most);
}

/// The most that the fact `f` lets the parameter `p` be, whatever else holds.
fn most_of(f: &AssertData, p: ParamIx) -> (r: Option<u64>)
    ensures
        r matches Some(most) ==> exists|n: int| #[trigger] says_most(*f, p, n) && n <= most,
{
    let (rank, bounds, guards, conclusion) = match f {
        AssertData::AllHold { rank, bounds, guards, conclusion } => (
            *rank,
            bounds,
            guards,
            conclusion,
        ),
        _ => return None,
    };
    let l = &conclusion.linear;
    if rank != 0 || bounds.len() != 0 || guards.len() != 0 || conclusion.words.len() != 0
        || l.stride_terms.len() != 0 || l.terms.len() != 1 || l.terms[0].0 != -1 {
        return None;
    }
    match l.terms[0].1 {
        VarData::Param(q) if q.0 == p.0 => {
            proof {
                assert(l.terms@ =~= seq![(-1i64, VarData::Param(p))]);
                assert(says_most(*f, p, l.constant as int));
            }
            Some(
                if l.constant < 0 {
                    0
                } else {
                    l.constant as u64
                },
            )
        },
        _ => None,
    }
}

/// No coordinate and no number is multiplied by more than `page` in `l`.
#[verifier::opaque]
spec fn terms_within(l: LinearData, page: int) -> bool {
    forall|k: int| 0 <= k < l.terms@.len() ==> (#[trigger] l.terms@[k]).0 <= page
}

/// No word is multiplied by more than `page` in `a`.
#[verifier::opaque]
spec fn words_within(a: AffineData, page: int) -> bool {
    forall|k: int| 0 <= k < a.words@.len() ==> (#[trigger] a.words@[k]).0 <= page
}

/// So it is in each of the first `n` cells of `v` that lie in `pool`, of its coordinates, numbers
/// and words.
#[verifier::opaque]
spec fn cells_within(v: ViewData, n: int, pool: BufferIx, page: int) -> bool {
    forall|j: int|
        0 <= j < n && (#[trigger] v.cells@[j]).buffer.0 == pool.0 ==> terms_within(
            v.cells@[j].offset.linear,
            page,
        ) && words_within(v.cells@[j].offset, page)
}

/// And in those of each of the first `n` of the views `all`.
#[verifier::opaque]
spec fn views_within(all: Seq<ViewData>, n: int, pool: BufferIx, page: int) -> bool {
    forall|i: int|
        0 <= i < n ==> cells_within(#[trigger] all[i], all[i].cells@.len() as int, pool, page)
}

/// Steps within one number are within a larger one, in a cell's place.
proof fn lemma_place_wider(a: AffineData, page: int, more: int)
    requires
        page <= more,
    ensures
        terms_within(a.linear, page) ==> terms_within(a.linear, more),
        words_within(a, page) ==> words_within(a, more),
{
    reveal(terms_within);
    reveal(words_within);
}

/// In the cells of a view.
proof fn lemma_cells_wider(v: ViewData, n: int, pool: BufferIx, page: int, more: int)
    requires
        cells_within(v, n, pool, page) && page <= more,
    ensures
        cells_within(v, n, pool, more),
{
    reveal(cells_within);
    assert forall|j: int|
        0 <= j < n && (#[trigger] v.cells@[j]).buffer.0 == pool.0 implies terms_within(
        v.cells@[j].offset.linear,
        more,
    ) && words_within(v.cells@[j].offset, more) by {
        lemma_place_wider(v.cells@[j].offset, page, more);
    }
}

/// And in those of several.
proof fn lemma_wider(all: Seq<ViewData>, n: int, pool: BufferIx, page: int, more: int)
    requires
        views_within(all, n, pool, page) && page <= more,
    ensures
        views_within(all, n, pool, more),
{
    reveal(views_within);
    assert forall|i: int| 0 <= i < n implies cells_within(
        #[trigger] all[i],
        all[i].cells@.len() as int,
        pool,
        more,
    ) by {
        lemma_cells_wider(all[i], all[i].cells@.len() as int, pool, page, more);
    }
}

/// The largest number by which a coordinate or a number of the plan is multiplied in `l`, or `had`,
/// if that is more.
fn term_of(l: &LinearData, had: i64) -> (r: i64)
    ensures
        had <= r && terms_within(*l, r as int),
{
    let mut most = had;
    for k in 0..l.terms.len()
        invariant
            had <= most,
            forall|h: int| 0 <= h < k ==> (#[trigger] l.terms@[h]).0 <= most,
    {
        if l.terms[k].0 > most {
            most = l.terms[k].0;
        }
    }
    proof {
        reveal(terms_within);
    }
    most
}

/// The same of a word in `a`.
fn word_of(a: &AffineData, had: i64) -> (r: i64)
    ensures
        had <= r && words_within(*a, r as int),
{
    let mut most = had;
    for k in 0..a.words.len()
        invariant
            had <= most,
            forall|h: int| 0 <= h < k ==> (#[trigger] a.words@[h]).0 <= most,
    {
        if a.words[k].0 > most {
            most = a.words[k].0;
        }
    }
    proof {
        reveal(words_within);
    }
    most
}

/// The largest number by which a coordinate or a word is multiplied in the cells of `v` that lie in
/// `pool`, or `had`, if that is more.
fn page_in(v: &ViewData, pool: BufferIx, had: i64) -> (r: i64)
    ensures
        had <= r && cells_within(*v, v.cells@.len() as int, pool, r as int),
{
    let mut most = had;
    proof {
        reveal(cells_within);
    }
    for j in 0..v.cells.len()
        invariant
            had <= most && cells_within(*v, j as int, pool, most as int),
    {
        if v.cells[j].buffer.0 == pool.0 {
            let a = &v.cells[j].offset;
            let (was, one) = (most, term_of(&a.linear, most));
            most = word_of(a, one);
            proof {
                lemma_place_wider(*a, one as int, most as int);
                lemma_cells_wider(*v, j as int, pool, was as int, most as int);
            }
        }
        proof {
            reveal(cells_within);
        }
    }
    most
}

/// The largest number by which a coordinate or a word is multiplied where the views `all` find a
/// byte of `pool`: the bytes of a page.
fn page_of(all: &Vec<ViewData>, pool: BufferIx) -> (r: u64)
    ensures
        views_within(all@, all@.len() as int, pool, r as int),
{
    let mut most: i64 = 0;
    proof {
        reveal(views_within);
    }
    for i in 0..all.len()
        invariant
            0 <= most && views_within(all@, i as int, pool, most as int),
    {
        let had = most;
        most = page_in(&all[i], pool, had);
        proof {
            lemma_wider(all@, i as int, pool, had as int, most as int);
            reveal(views_within);
        }
    }
    most as u64
}

/// No view of the launch `e` goes in steps of more than `page` bytes through `pool`.
spec fn all_within(e: EventData, pool: BufferIx, page: u64) -> bool {
    &&& views_within(e.reads@, e.reads@.len() as int, pool, page as int)
    &&& views_within(e.writes@, e.writes@.len() as int, pool, page as int)
}

/// **From its pointer the launch reaches the whole pool `one`**: what the facts of the launch and
/// the live counts let its pages be, `most` of them, each of `page` bytes, ends no further than a
/// build keeps in 32 bits; and no view of the launch goes in larger steps through the pool.
#[verifier::opaque]
pub(crate) closed spec fn is_near(
    one: NearPool,
    es: Seq<EventData>,
    lives: Seq<LiveCount>,
) -> bool {
    let e = es[one.event as int];
    &&& one.event < es.len()
    &&& one.pool.rows matches RowCount::Live(n) && exists|most: u64, page: u64| #[trigger]
        is_most(e.int_pre@, lives, n.param, most) && #[trigger] all_within(e, one.pool.ix, page)
            && one.from <= most * page <= one.from + REACH
}

/// The most that the number `p` can be when the launch `e` starts. None: nothing says.
fn most_pages(e: &EventData, lives: &Vec<LiveCount>, p: ParamIx) -> (r: Option<u64>)
    ensures
        r matches Some(most) ==> is_most(e.int_pre@, lives@, p, most),
{
    // A live count is at most the size that the launch is captured for.
    let mut most: Option<u64> = None;
    for k in 0..lives.len()
        invariant
            most matches Some(n) ==> is_most(e.int_pre@, lives@, p, n),
    {
        if lives[k].param.0 == p.0 {
            most = Some(lives[k].size as u64);
            proof {
                reveal(is_most);
                assert(lives@[k as int].param == p);
            }
        }
    }
    for k in 0..e.int_pre.len()
        invariant
            most matches Some(n) ==> is_most(e.int_pre@, lives@, p, n),
    {
        if let Some(n) = most_of(&e.int_pre[k], p) {
            proof {
                lemma_a_fact(e.int_pre@, lives@, k as int, p, n);
            }
            most =
            match most {
                Some(m) if m <= n => Some(m),
                _ => Some(n),
            };
        }
    }
    most
}

/// Why one of the pools `near` reaches further than its pointer does. Its bytes are the plan's
/// pages, so they are a live count, or a fact at the launch has to say how many there are at the
/// most; [`too_far`] of a pool, and like it asked again by a start of what a plan has.
pub(crate) fn pools_too_far(
    events: &Vec<EventData>,
    lives: &Vec<LiveCount>,
    near: &Vec<NearPool>,
) -> (r: Option<WhyNot>)
    ensures
        r is None ==> forall|i: int|
            0 <= i < near@.len() ==> is_near(#[trigger] near@[i], events@, lives@),
{
    for i in 0..near.len()
        invariant
            forall|k: int| 0 <= k < i ==> is_near(#[trigger] near@[k], events@, lives@),
    {
        let one = &near[i];
        let pages = match one.pool.rows {
            RowCount::Live(n) => n.param,
            _ => return Some(UNBOUNDED),
        };
        if one.event >= events.len() {
            return Some("the contract has no such launch");
        }
        let e = &events[one.event];
        let most = match most_pages(e, lives, pages) {
            Some(n) => n,
            None => return Some(UNBOUNDED),
        };
        let (read, written) = (page_of(&e.reads, one.pool.ix), page_of(&e.writes, one.pool.ix));
        let page = if read > written {
            read
        } else {
            written
        };
        proof {
            lemma_wider(e.reads@, e.reads@.len() as int, one.pool.ix, read as int, page as int);
            lemma_wider(
                e.writes@,
                e.writes@.len() as int,
                one.pool.ix,
                written as int,
                page as int,
            );
        }
        match most.checked_mul(page) {
            Some(all) => {
                if one.from > all {
                    return Some("a pointer starts past the end of its buffer");
                }
                if all - one.from > REACH {
                    return Some(FURTHER);
                }
                proof {
                    reveal(is_near);
                    assert(is_most(e.int_pre@, lives@, pages, most) && all_within(
                        *e,
                        one.pool.ix,
                        page,
                    ));
                }
            },
            None => return Some(FURTHER),
        }
    }
    None
}

const UNBOUNDED: WhyNot = "no fact bounds the pages of a pool whose pointer has 32-bit distances";

const FURTHER: WhyNot =
    "a launch reaches past 2 GB from a pointer whose build keeps 32-bit distances";

/// The argument `a` is no pointer that starts at or behind the end of its buffer, of which each of
/// `of` GPUs has one side by side. A buffer without a byte has no end to start behind.
pub closed spec fn starts_inside(buffers: Seq<BufferSaid>, of: u64, a: ArgData) -> bool {
    a matches ArgData::Ptr { buffer, offset } ==> {
        &&& of > 0 && buffer.0 / of < buffers.len()
        &&& forall|n: int, at: int|
            #![trigger has_bytes(buffers[(buffer.0 / of) as int], n), is_whole(offset, at)]
            has_bytes(buffers[(buffer.0 / of) as int], n) && is_whole(offset, at) && n > 0 ==> at
                < n
    }
}

/// Each pointer that a launch is given starts inside its buffer.
pub closed spec fn pointers_inside(buffers: Seq<BufferSaid>, of: u64, l: LaunchData) -> bool {
    forall|i: int| 0 <= i < l.args@.len() ==> starts_inside(buffers, of, #[trigger] l.args@[i])
}

/// Whether the argument `a` starts inside its buffer.
fn check_pointer(buffers: &Vec<BufferSaid>, of: u64, a: &ArgData) -> (r: Result<(), WhyNot>)
    ensures
        r is Ok ==> starts_inside(buffers@, of, *a),
{
    let (buffer, offset) = match a {
        ArgData::Ptr { buffer, offset } => (buffer, offset),
        _ => return Ok(()),
    };
    if of == 0 || buffer.0 / of >= buffers.len() as u64 {
        return Err("a launch is given a buffer that the contract does not have");
    }
    let b = &buffers[(buffer.0 / of) as usize];
    let bytes = match bytes_of_said(b) {
        None => return Ok(()),
        Some(n) => n,
    };
    assert(has_bytes(*b, bytes as int));
    if bytes > 0 && offset.linear.terms.len() == 0 && offset.linear.stride_terms.len() == 0
        && offset.words.len() == 0 && offset.linear.constant >= 0 && offset.linear.constant as u128
        >= bytes {
        return Err("a pointer starts past the end of its buffer");
    }
    Ok(())
}

/// Whether each pointer that the launch `l` is given starts inside its buffer.
///
/// # Errors
///
/// Why not.
pub fn check_pointers(buffers: &Vec<BufferSaid>, of: u64, l: &LaunchData) -> (r: Result<(), WhyNot>)
    ensures
        r is Ok ==> pointers_inside(buffers@, of, *l),
{
    let mut i = 0;
    while i < l.args.len()
        invariant
            i <= l.args@.len(),
            forall|k: int| 0 <= k < i ==> starts_inside(buffers@, of, #[trigger] l.args@[k]),
        decreases l.args.len() - i,
    {
        if let Err(why) = check_pointer(buffers, of, &l.args[i]) {
            return Err(why);
        }
        i += 1;
    }
    Ok(())
}

/// Each pointer that a launch of the event is given starts inside its buffer.
pub closed spec fn event_inside(buffers: Seq<BufferSaid>, of: u64, e: EventData) -> bool {
    forall|i: int|
        0 <= i < e.launches@.len() ==> pointers_inside(buffers, of, #[trigger] e.launches@[i])
}

/// Why `c` is no contract, by the two rules of this file.
pub(crate) fn refuses(c: &ContractData, buffers: &Vec<BufferSaid>, of: u64, once: usize) -> (r:
    Option<WhyNot>)
    ensures
        r is None ==> indexes_bounded(*c, once as int) && forall|e: int|
            0 <= e < c.events@.len() ==> event_inside(buffers@, of, #[trigger] c.events@[e]),
{
    let mut e = 0;
    while e < c.events.len()
        invariant
            e <= c.events@.len(),
            forall|k: int| 0 <= k < e ==> event_inside(buffers@, of, #[trigger] c.events@[k]),
        decreases c.events.len() - e,
    {
        let launches = &c.events[e].launches;
        let mut i = 0;
        while i < launches.len()
            invariant
                i <= launches@.len(),
                forall|k: int|
                    0 <= k < i ==> pointers_inside(buffers@, of, #[trigger] launches@[k]),
            decreases launches.len() - i,
        {
            if let Err(why) = check_pointers(buffers, of, &launches[i]) {
                return Some(why);
            }
            i += 1;
        }
        e += 1;
    }
    match check_indexes(c, once) {
        Ok(()) => None,
        Err(why) => Some(why),
    }
}

} // verus!
#[cfg(test)]
mod tests {
    #[test]
    fn the_reach_is_that_of_the_builds() {
        assert_eq!(
            super::REACH,
            coral_plan_schema::binary::RANGE32_BYTES as u64
        );
    }
}
