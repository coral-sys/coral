//! **What a tag says**: this value of the chips' text, at each point, is that element of that node
//! of the definition, for that item.
use crate::linear::*;
#[cfg(verus_keep_ghost)]
use crate::points::*;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// **Where a value is the definition's**: where a truth value of the definition, of the tag's own
/// item, is true. Elsewhere nothing is said of the chips' number: it is a stale slot's, or another
/// request's.
#[derive(Clone)]
pub struct TagGuard {
    /// The truth value.
    pub node: usize,
    /// Which element of it.
    pub at: Vec<PointMap>,
}

/// Which element of the definition each element of a value is.
#[derive(Clone)]
pub struct Tag {
    /// The value of the definition.
    pub node: usize,
    /// For which item; none for what belongs to all, such as a weight.
    pub item: Option<PointMap>,
    /// Which element of it: a chip's number, always 0, then the place.
    pub at: Vec<PointMap>,
    /// The chip has a share: the sum over the chips is the element.
    pub share: bool,
    /// Where it is so; none for everywhere.
    pub only: Option<TagGuard>,
    /// The tag is not shown here: who calls owes it, as he does of each argument. So a launch may
    /// begin at a value in the middle of a text.
    pub given: bool,
    /// The tag says only **whose the value is**, by `item`, and nothing of its number: `node` and
    /// `at` are read by nobody. So the definition need not have what a text makes on the way to one
    /// of its elements, as a chip's part of a maximum.
    pub whose_alone: bool,
}

/// **The tag says what number the value is.** Every rule that uses an operand's number asks this.
pub(crate) fn says_number(g: &Tag) -> (r: bool)
    ensures
        r == !g.whose_alone,
{
    !g.whose_alone
}

/// The points of a value.
pub(crate) open(crate) spec fn box_of(t: ProgramText, v: int) -> Seq<u64> {
    seq![t.chips] + t.values@[v].shape@
}

/// How many numbers a point of a value has.
pub(crate) open(crate) spec fn width_of(t: ProgramText, v: int) -> int {
    t.values@[v].shape@.len() as int + 1
}

/// The point belongs to item `b`, or to all.
pub(crate) open(crate) spec fn is_of(g: Tag, p: Seq<int>, b: int) -> bool {
    g.item matches Some(l) ==> lin(l, p) == b
}

/// A truth value that is true.
pub(crate) open(crate) spec fn is_true(n: ElementValue) -> bool {
    n matches ElementValue::Int(q) && q != 0
}

/// The guard is true at the point, in the definition's run `sb`.
pub(crate) open(crate) spec fn allowed(
    d: ProgramText,
    sb: RunInputs,
    only: Option<TagGuard>,
    p: Seq<int>,
) -> bool {
    only matches Some(u) ==> is_true(val(d, sb, u.node as int, place(u.at@, p)))
}

/// **Whose a point is asked to be, and by which run of the definition its guards are read.** Of
/// two runs of the text that round alike both have one and the same `run` beside them.
pub ghost struct Whose {
    /// The item.
    pub item: int,
    /// The definition.
    pub d: ProgramText,
    /// Its run for that item.
    pub run: RunInputs,
}

/// The point belongs to the item, or to all, and the tag's guard is true there.
pub(crate) open(crate) spec fn is_whose(g: Tag, p: Seq<int>, b: Whose) -> bool {
    is_of(g, p, b.item) && allowed(b.d, b.run, g.only, p)
}

/// The guard is one of the definition's values, at a place for each of its dimensions.
pub(crate) open(crate) spec fn guard_made(d: ProgramText, only: Option<TagGuard>, w: int) -> bool {
    only matches Some(u) ==> u.node < d.values@.len() && u.at@.len() == width_of(d, u.node as int)
        && wide(u.at@, w)
}

/// The map does not look at the chip.
pub(crate) open(crate) spec fn off_chip(l: PointMap) -> bool {
    l.ks@.len() > 0 && l.ks@[0] == 0
}

pub(crate) open(crate) spec fn well_made(t: ProgramText, d: ProgramText, v: int, g: Tag) -> bool {
    &&& guard_made(d, g.only, width_of(t, v)) && (g.share ==> g.only is None)
    &&& g.item matches Some(l) ==> l.ks@.len() == width_of(t, v)
    &&& if g.whose_alone {
        !g.share
    } else {
        names_an_element(t, d, v, g)
    }
}

/// The tag's map goes from the value's points to those of its node.
pub(crate) open(crate) spec fn names_an_element(
    t: ProgramText,
    d: ProgramText,
    v: int,
    g: Tag,
) -> bool {
    &&& g.node < d.values@.len() && g.at@.len() == width_of(d, g.node as int)
    &&& wide(g.at@, width_of(t, v))
    &&& g.share ==> is_float(t.values@[v].element) && (forall|k: int|
        0 <= k < g.at@.len() ==> off_chip(#[trigger] g.at@[k])) && (g.item matches Some(l)
        ==> off_chip(l))
}

/// What all chips have at one place.
pub(crate) open(crate) spec fn on_chips(
    t: ProgramText,
    s: RunInputs,
    v: int,
    p: Seq<int>,
) -> spec_fn(int) -> ElementValue {
    |c: int| val(t, s, v, p.update(0, c))
}

/// **A definition's run, for an item of the run `s`**: the same functions, nothing rounded, and
/// what is not known is not known.
#[verifier::opaque]
pub open(crate) spec fn is_an_items(s: RunInputs, sb: RunInputs, d: ProgramText) -> bool {
    &&& plain(sb) && runs_as(s, sb) && sb.chips == d.chips
    &&& forall|v: int, c: int, i: Seq<int>, g: OperandElements| #[trigger]
        (sb.other)(v, c, i, g) is Unknown
}

/// The run `sb` is a definition's for an item of `s`, and the guard is true in it at the point.
pub(crate) open(crate) spec fn lives(
    s: RunInputs,
    d: ProgramText,
    sb: RunInputs,
    only: Option<TagGuard>,
    p: Seq<int>,
) -> bool {
    is_an_items(s, sb, d) && allowed(d, sb, only, p)
}

/// **The tag holds** in the run `s`, `sd(b)` being the definition's run for item `b`.
#[verifier::opaque]
pub open(crate) spec fn holds_in(
    t: ProgramText,
    d: ProgramText,
    s: RunInputs,
    sd: spec_fn(int) -> RunInputs,
    v: int,
    g: Tag,
) -> bool {
    g.whose_alone || forall|p: Seq<int>, b: int|
        boxed(box_of(t, v), p) && #[trigger] is_of(g, p, b) && lives(s, d, sd(b), g.only, p) ==> (
        if g.share {
            as_float(
                gathered(
                    Reduction::Add,
                    t.values@[v].element,
                    t.chips as nat,
                    on_chips(t, s, v, p),
                ),
            )
        } else {
            val(t, s, v, p)
        }) == val(d, sd(b), g.node as int, place(g.at@, p))
}

/// Who calls owes the tag of value `v`: an argument, or one that says so.
pub(crate) open(crate) spec fn is_given(t: ProgramText, given: Seq<Option<Tag>>, v: int) -> bool {
    &&& 0 <= v < given.len() && v < t.values@.len() && given[v] is Some
    &&& t.values@[v].line is Argument || given[v]->0.given
}

/// The tag of value `v` speaks of the point `p` of the run `s`, for item `b` and its run `sb`.
pub(crate) open(crate) spec fn speaks(
    (t, d, given): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (s, sb): (RunInputs, RunInputs),
    (v, p, b): (int, Seq<int>, int),
) -> bool {
    &&& 0 <= v < given.len() && v < t.values@.len() && given[v] is Some
    &&& boxed(box_of(t, v), p) && is_of(given[v]->0, p, b) && lives(s, d, sb, given[v]->0.only, p)
}

/// **The premise on whole numbers: each one that the text works out is in its type's range**,
/// and what a line chooses by is a whole number, wherever a tag speaks of it. It is asked of the
/// text's run alone. Without it a run may name any whole number, and the definition's another.
///
/// Of a line that makes a whole number of a float ([`made_of_a_float`]) nothing of the kind is
/// asked: there it is that numbers enter the item's own run of the definition
/// (`numbers_enter`). What stands in another item's rows is no matter.
#[verifier::opaque]
pub open(crate) spec fn wholes_known(
    t: ProgramText,
    d: ProgramText,
    given: Seq<Option<Tag>>,
    s: RunInputs,
    sd: spec_fn(int) -> RunInputs,
) -> bool {
    forall|v: int, p: Seq<int>, b: int| #[trigger]
        speaks((t, d, given), (s, sd(b)), (v, p, b)) && !is_given(t, given, v)
            ==> if made_of_a_float(t, v) {
            numbers_enter(d, sd(b))
        } else {
            whole_at(t, s, v, p)
        }
}

/// **A run of the text, and the definition's for each item, that belong together**: nothing is
/// rounded, and each value that is given is what its tag says. Of an item for which `sd` has no
/// run of the definition ([`is_an_items`]) nothing is asked and nothing is said: a seat in which
/// nobody sits, or all items but the one that a caller asks for. What the text's run names where
/// nothing is known may be anything (`other`, `kernels`); of `orders` it is asked that
/// they are those of sorts (`value::sorts_fairly`).
pub(crate) open(crate) spec fn together(
    t: ProgramText,
    d: ProgramText,
    given: Seq<Option<Tag>>,
    s: RunInputs,
    sd: spec_fn(int) -> RunInputs,
) -> bool {
    &&& plain(s) && s.chips == t.chips && sorts_fairly(s.orders)
    &&& forall|v: int| #[trigger] is_given(t, given, v) ==> holds_in(t, d, s, sd, v, given[v]->0)
    &&& wholes_known(t, d, given, s, sd)
}

/// What an item's run is.
pub(crate) proof fn lemma_items_run(s: RunInputs, sb: RunInputs, d: ProgramText)
    requires
        is_an_items(s, sb, d),
    ensures
        plain(sb) && runs_as(s, sb) && sb.chips == d.chips,
{
    reveal(is_an_items);
}

/// The premise on whole numbers, at one point.
pub(crate) proof fn lemma_whole_here(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (s, sd): (RunInputs, spec_fn(int) -> RunInputs),
    (v, g): (int, Tag),
    (p, b): (Seq<int>, int),
)
    requires
        together(t, d, tags, s, sd) && 0 <= v < tags.len() && v < t.values@.len(),
        tags[v] == Some(g) && !is_given(t, tags, v) && !made_of_a_float(t, v),
        boxed(box_of(t, v), p) && is_of(g, p, b) && lives(s, d, sd(b), g.only, p),
    ensures
        whole_at(t, s, v, p),
        plain(s) && plain(sd(b)) && runs_as(s, sd(b)) && sd(b).chips == d.chips,
{
    reveal(wholes_known);
    reveal(is_an_items);
    assert(speaks((t, d, tags), (s, sd(b)), (v, p, b)));
}

/// The same of a line that decides by floats.
pub(crate) proof fn lemma_numbers_here(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (s, sd): (RunInputs, spec_fn(int) -> RunInputs),
    (v, g): (int, Tag),
    (p, b): (Seq<int>, int),
)
    requires
        together(t, d, tags, s, sd) && 0 <= v < tags.len() && v < t.values@.len(),
        tags[v] == Some(g) && !is_given(t, tags, v) && made_of_a_float(t, v),
        boxed(box_of(t, v), p) && is_of(g, p, b) && lives(s, d, sd(b), g.only, p),
    ensures
        numbers_enter(d, sd(b)),
{
    reveal(wholes_known);
    assert(speaks((t, d, tags), (s, sd(b)), (v, p, b)));
}

/// **The tag holds in every run** in which the arguments are what their tags say.
#[verifier::opaque]
pub open(crate) spec fn tag_stands(
    t: ProgramText,
    d: ProgramText,
    given: Seq<Option<Tag>>,
    v: int,
    g: Tag,
) -> bool {
    &&& well_made(t, d, v, g)
    &&& forall|s: RunInputs, sd: spec_fn(int) -> RunInputs| #[trigger]
        together(t, d, given, s, sd) ==> holds_in(t, d, s, sd, v, g)
}

/// What is claimed of one value, if numbers enter a program: an argument of floats has real
/// numbers. Of most types of whole numbers nothing is claimed, for their elements may be the bits
/// of floats.
pub(crate) open(crate) spec fn claim(t: ProgramText, v: int) -> Option<KnownNumber> {
    if t.values@[v].line is Argument && (is_float(t.values@[v].element) || holds_no_float(
        t.values@[v].element,
    )) {
        Some(
            KnownNumber {
                kind: if is_float(t.values@[v].element) {
                    NumberKind::Real
                } else {
                    NumberKind::Whole
                },
                low: None,
                high: None,
            },
        )
    } else {
        None
    }
}

pub(crate) open(crate) spec fn claims(t: ProgramText) -> Seq<Option<KnownNumber>> {
    Seq::new(t.values@.len(), |v: int| claim(t, v))
}

/// No float is as wide as this type: so an element of it is never the bits of one
/// (`ElementValue::Held`).
#[verifier::opaque]
pub open spec fn holds_no_float(e: Element) -> bool {
    e is I64
}

/// **The runs that are spoken of**: nothing is rounded, the functions keep their laws, each float
/// of an argument is a real number, each count is a whole one, and what is sorted is sorted fairly.
#[verifier::opaque]
pub open(crate) spec fn numbers_enter(t: ProgramText, s: RunInputs) -> bool {
    is_fair(t, claims(t), s)
}

/// What is known of each element of a value.
#[derive(Clone, Copy)]
pub enum NumberKind {
    /// A whole number, or a truth.
    Whole,
    /// A real number: no infinity, and not lost.
    Real,
    /// A real number from 0 on.
    From0,
    /// A real number above 0.
    Above0,
}

/// What is known: the kind, and two whole numbers that a real one lies between, where the text has
/// them. They are kept for a cast: one to a whole-number type is a number only if it fits.
#[derive(Clone, Copy)]
pub struct KnownNumber {
    /// Which of the four it is.
    pub kind: NumberKind,
    /// It is this or more.
    pub low: Option<i64>,
    /// It is this or less.
    pub high: Option<i64>,
}

/// The text sorts.
#[verifier::opaque]
pub open spec fn has_a_sort(t: ProgramText) -> bool {
    exists|v: int| 0 <= v < t.values@.len() && (#[trigger] t.values@[v]).line is Sort
}

/// The number lies between them, as far as they are given.
pub(crate) open(crate) spec fn is_between(
    n: ElementValue,
    (low, high): (Option<i64>, Option<i64>),
) -> bool {
    &&& low matches Some(l) ==> n is Real && n->Real_0 >= l as real
    &&& high matches Some(h) ==> n is Real && n->Real_0 <= h as real
}

/// **The runs that are spoken of**: nothing is rounded, the two laws hold, and each argument for
/// which something is claimed has it.
#[verifier::opaque]
pub open(crate) spec fn is_fair(
    t: ProgramText,
    given: Seq<Option<KnownNumber>>,
    s: RunInputs,
) -> bool {
    &&& plain(s) && s.chips == t.chips
    &&& has_a_sort(t) ==> sorts_fairly(s.orders)
    &&& keeps_these(s.meaning.of)
    &&& forall|v: int, p: Seq<int>|
        #![trigger given[v], val(t, s, v, p)]
        0 <= v < given.len() && v < t.values@.len() && given[v] is Some && boxed(box_of(t, v), p)
            ==> is_known(val(t, s, v, p), given[v]->0)
}

pub(crate) open(crate) spec fn is_kind(n: ElementValue, k: NumberKind) -> bool {
    match k {
        NumberKind::Whole => n is Int,
        NumberKind::Real => n is Real,
        NumberKind::From0 => n is Real && n->Real_0 >= 0real,
        NumberKind::Above0 => n is Real && n->Real_0 > 0real,
    }
}

pub(crate) open(crate) spec fn is_known(n: ElementValue, k: KnownNumber) -> bool {
    is_kind(n, k.kind) && is_between(n, (k.low, k.high))
}

/// **Two laws of the functions**: an exponential is above 0; and the root of a number from 0 on is
/// from 0 on, and its square is the number.
pub(crate) open(crate) spec fn keeps_these(f: Functions) -> bool {
    keeps_the_law(f, RealLaw::ExpAbove0) && keeps_the_law(f, RealLaw::Root)
}

} // verus!
