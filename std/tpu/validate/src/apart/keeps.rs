//! **What a line reads is its item's own.** A yes of the check says it beside that each tag stands:
//! at a point of item `b` the line reads its operands at points whose tags give them to `b`, or to
//! all. It is said of the chips' text and its tags alone, and no definition is named.
#[cfg(verus_keep_ghost)]
use crate::linear::*;
#[cfg(verus_keep_ghost)]
use crate::moves::{moves_by, only_moves};
#[cfg(verus_keep_ghost)]
use crate::points::{same_work, val};
#[cfg(verus_keep_ghost)]
use crate::tags::*;
#[cfg(verus_keep_ghost)]
use crate::points::numbers_read;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::inside;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::rounds_alike;
#[cfg(verus_keep_ghost)]
use crate::points::put_sizes;
#[cfg(verus_keep_ghost)]
use crate::points::number_at;
use crate::linear::PointMap;
use crate::tags::TagGuard;
use vstd::prelude::*;

verus! {

/// Point `q` of value `x` is item `b`'s, or belongs to all, by its tag, and its guard is true.
pub(crate) open(crate) spec fn own_at(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    x: int,
    q: Seq<int>,
    b: Whose,
) -> bool {
    &&& 0 <= x < tags.len() && tags[x] is Some
    &&& boxed(box_of(t, x), q) && is_whose(tags[x]->0, q, b)
}

/// Element `p` of value `v` is element `q` of what its line reads `j`-th, in every run.
#[verifier::opaque]
pub(crate) open(crate) spec fn has_from(
    t: ProgramText,
    (v, p): (int, Seq<int>),
    (j, q): (int, Seq<int>),
) -> bool {
    let xs = operands(t.values@[v].line);
    0 <= j < xs.len() && forall|s: RunInputs|
        s.chips == t.chips ==> #[trigger] val(t, s, v, p) == val(t, s, xs[j] as int, q)
}

/// The lines that give one element of an operand, and have no linear map of their own point.
pub(crate) open(crate) spec fn moves_one(line: Line) -> bool {
    line is Reshape || line is Concatenate || line is AllGather || line is AllToAll
}

/// In some run the numbers of the take at `p` name this place.
#[verifier::opaque]
pub(crate) open(crate) spec fn could_name(
    t: ProgramText,
    (x, at): (usize, usize),
    p: Seq<int>,
    named: Seq<int>,
) -> bool {
    let first = t.values@[x as int].shape@.take(t.values@[at as int].shape@.last() as int);
    exists|s: RunInputs|
        s.chips == t.chips && #[trigger] place_named(first, numbers_read(t, s, at, p)) == named
}

/// **Value `on` turns another one off**: it is the condition of a select whose first operand has a
/// guard. Only there the numbers hang on what the definition says of a truth value: where the guard
/// is false the first operand is a stale slot's, and the condition has to be false with it.
#[verifier::opaque]
pub open(crate) spec fn turns_off(t: ProgramText, tags: Seq<Option<Tag>>, on: int) -> bool {
    exists|v: int| #[trigger] is_guarding(t, tags, v, on)
}

pub(crate) open(crate) spec fn is_guarding(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    on: int,
) -> bool {
    &&& 0 <= v < t.values@.len()
    &&& t.values@[v].line matches Line::Select(c, yes, _) && c == on && tags[yes as int] is Some
        && tags[yes as int]->0.only is Some && !(tags[v] is Some && tags[v]->0.only is Some)
}

/// **A run that is fair to item `b`**: the truths that turn a value off say what their tags say. Of
/// a stale slot nothing is asked, and of a truth that turns nothing off neither: two runs of the
/// item have it alike, as any other number.
#[verifier::opaque]
pub open(crate) spec fn is_fair(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    s: RunInputs,
    b: Whose,
) -> bool {
    forall|v: int, p: Seq<int>| #[trigger]
        own_at(t, tags, v, p, b) && t.values@[v].element is Bool && is_steady(t, v)
            && !tags[v]->0.whose_alone && !tags[v]->0.share && turns_off(t, tags, v) ==> val(
            t,
            s,
            v,
            p,
        ) == val(b.d, b.run, tags[v]->0.node as int, place(tags[v]->0.at@, p))
}

/// The first operand of a select has a guard, and in each fair run the condition is false. So it is
/// not asked.
#[verifier::opaque]
pub(crate) open(crate) spec fn turned_off(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    (on, yes): (int, int),
    p: Seq<int>,
    b: Whose,
) -> bool {
    tags[yes]->0.only is Some && forall|s: RunInputs| #[trigger]
        is_fair(t, tags, s, b) ==> val(t, s, on, p) == ElementValue::Int(0)
}

/// **What the line of value `v` reads for the point `p` is item `b`'s own**, or does not count. For
/// a take the rows are all that its numbers name in some run, whatever they are there.
pub(crate) open(crate) spec fn reads_own(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    p: Seq<int>,
    b: Whose,
) -> bool {
    let (line, i) = (t.values@[v].line, p.skip(1));
    match line {
        Line::Argument(_) | Line::Iota { .. } | Line::ChipIndex => true,
        Line::Barrier(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. } => exists|x: int, m: Seq<PointMap>| #[trigger]
            moves_by(t, v, x, m) && operands(line)[0] == x && operands(line).len() == 1 && own_at(
                t,
                tags,
                x,
                place(m, p),
                b,
            ),
        Line::Reduce { x, by, dims } => {
            let s = t.values@[x as int].shape@;
            forall|k: Seq<int>| #[trigger]
                inside(lengths_of(s, dims@), k) ==> own_at(
                    t,
                    tags,
                    x as int,
                    seq![p[0]] + in_reduction(s.len(), dims@, i, k),
                    b,
                )
        },
        Line::AllReduce(x) => forall|c: int|
            0 <= c < t.chips ==> own_at(t, tags, x as int, #[trigger] p.update(0, c), b),
        Line::Dot { x, y, batch_x, batch_y, sum_x, sum_y } => {
            let (sx, sy) = (t.values@[x as int].shape@, t.values@[y as int].shape@);
            let (bx, by) = ((batch_x@, sum_x@), (batch_y@, sum_y@));
            forall|k: Seq<int>| #[trigger]
                inside(lengths_of(sx, sum_x@), k) ==> {
                    let p = seq![p[0]] + in_product(sx.len(), bx, batch_x@.len() as int, i, k);
                    let q = seq![p[0]] + in_product(sy.len(), by, sx.len() - sum_x@.len(), i, k);
                    own_at(t, tags, x as int, p, b) && own_at(t, tags, y as int, q, b)
                }
        },
        Line::Select(on, yes, no) => {
            &&& own_at(t, tags, on as int, p, b) && own_at(t, tags, no as int, p, b)
            &&& own_at(t, tags, yes as int, p, b) || turned_off(
                t,
                tags,
                (on as int, yes as int),
                p,
                b,
            )
        },
        Line::TakeRows { x, at } => {
            let (one, sx) = (t.values@[at as int].shape@, t.values@[x as int].shape@);
            let (r, k) = (one.len() - 1, one.last() as int);
            &&& 0 <= r < p.len() && k <= sx.len()
            &&& forall|a: int| 0 <= a < k ==> #[trigger] sx[a] > 0
            &&& forall|a: int|
                0 <= a < k ==> own_at(t, tags, at as int, #[trigger] number_at(p, r, a), b)
            &&& forall|named: Seq<int>|
                boxed(sx.take(k), named) && could_name(t, (x, at), p, named) ==> own_at(
                    t,
                    tags,
                    x as int,
                    #[trigger] row_at(p, r, named),
                    b,
                )
        },
        Line::Reshape(_)
        | Line::Concatenate { .. }
        | Line::AllGather { .. }
        | Line::AllToAll { .. } => exists|j: int, q: Seq<int>| #[trigger]
            has_from(t, (v, p), (j, q)) && own_at(t, tags, operands(line)[j] as int, q, b),
        Line::PutRows { x, at, new, differ } => {
            let (rows, first) = put_sizes(t, (x, at));
            &&& put_lies(t, v, (x, at, new)) && own_at(t, tags, x as int, p, b)
            &&& forall|d: int, u: int, a: int|
                0 <= d < t.chips && (differ || d == p[0]) && 0 <= u < rows && 0 <= a < first.len()
                    ==> own_at(t, tags, at as int, #[trigger] seq![d, u, a], b)
            &&& forall|u: int|
                0 <= u < rows ==> own_at(
                    t,
                    tags,
                    new as int,
                    #[trigger] new_at(p, first.len() as int, u),
                    b,
                )
        },
        Line::BitcastConvert(x) => own_at(t, tags, x as int, p, b),
        Line::TakeAlong { x, at } => {
            let (r, long) = (p.len() - 2, t.values@[x as int].shape@.last());
            &&& 0 <= r && long > 0 && own_at(t, tags, at as int, p, b)
            &&& forall|a: int|
                0 <= a < long ==> own_at(t, tags, x as int, #[trigger] number_at(p, r, a), b)
        },
        _ => same_work(line, line) && forall|j: int|
            0 <= j < operands(line).len() ==> own_at(
                t,
                tags,
                #[trigger] operands(line)[j] as int,
                p,
                b,
            ),
    }
}

/// The map leaves the chip as it is, and nothing else that it names looks at the chip.
pub(crate) open(crate) spec fn chip_kept(m: Seq<PointMap>) -> bool {
    &&& m.len() > 0 && m[0].base == 0 && m[0].ks@.len() > 0 && m[0].ks@[0] == 1
    &&& forall|d: int| 0 < d < m[0].ks@.len() ==> #[trigger] m[0].ks@[d] == 0
    &&& forall|d: int| 0 < d < m.len() ==> off_chip(#[trigger] m[d])
}

/// **Of a line that moves**: one map for all points, which leaves the chip as it is.
#[verifier::opaque]
pub(crate) open(crate) spec fn moves_own(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    (v, g): (int, Tag),
    (x, m): (int, Seq<PointMap>),
) -> bool {
    &&& moves_by(t, v, x, m) && chip_kept(m)
    &&& operands(t.values@[v].line)[0] == x && operands(t.values@[v].line).len() == 1
    &&& forall|p: Seq<int>, b: Whose|
        boxed(box_of(t, v), p) && #[trigger] is_whose(g, p, b) && b.d == d ==> own_at(
            t,
            tags,
            x,
            place(m, p),
            b,
        )
}

/// **Of a line that gives one element of an operand, for two chips at one place**: the two come
/// from one place of one operand, and what all chips get of a gather is the very same element.
pub(crate) open(crate) spec fn one_from(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    (p, q): (Seq<int>, Seq<int>),
    b: Whose,
) -> bool {
    let line = t.values@[v].line;
    exists|j: int, a: Seq<int>, c: Seq<int>|
        #![trigger has_from(t, (v, p), (j, a)), has_from(t, (v, q), (j, c))]
        has_from(t, (v, p), (j, a)) && has_from(t, (v, q), (j, c)) && one_place(a, c) && own_at(
            t,
            tags,
            operands(line)[j] as int,
            a,
            b,
        ) && own_at(t, tags, operands(line)[j] as int, c, b) && (line is AllGather ==> a == c)
}

/// Two points of one place.
pub(crate) open(crate) spec fn one_place(p: Seq<int>, q: Seq<int>) -> bool {
    p.len() > 0 && p.len() == q.len() && p.skip(1) == q.skip(1)
}

/// The same at each point that the tag `g` of value `v` gives to an item. A put of a share
/// may read rows of other items too, if it is made of none of them (`placed_own`).
#[verifier::opaque]
pub(crate) open(crate) spec fn keeps_own(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    g: Tag,
) -> bool {
    &&& forall|p: Seq<int>, b: Whose|
        boxed(box_of(t, v), p) && #[trigger] is_whose(g, p, b) && b.d == d && !is_given(t, tags, v)
            ==> reads_own(t, tags, v, p, b) || g.share && t.values@[v].line is PutRows
            && crate::apart::keeps::placed_own(t, tags, v, p, b)
    &&& !is_given(t, tags, v) && only_moves(t.values@[v].line) ==> exists|x: int, m: Seq<PointMap>|
     #[trigger]
        moves_own(t, d, tags, (v, g), (x, m))
    &&& !is_given(t, tags, v) && moves_one(t.values@[v].line) && !(t.values@[v].line is AllToAll)
        ==> forall|p: Seq<int>, q: Seq<int>, b: Whose|
        boxed(box_of(t, v), p) && boxed(box_of(t, v), q) && #[trigger] is_whose(g, p, b)
            && #[trigger] is_whose(g, q, b) && b.d == d && one_place(p, q) ==> one_from(
            t,
            tags,
            v,
            (p, q),
            b,
        )
}

/// The values before `n` keep to their items.
#[verifier::opaque]
pub(crate) open(crate) spec fn keep_below(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    n: int,
) -> bool {
    forall|v: int|
        0 <= v < n && v < tags.len() && #[trigger] tags[v] is Some ==> keeps_own(
            t,
            d,
            tags,
            v,
            tags[v]->0,
        )
}

/// **The second thing that a yes says**, of the chips' text alone.
#[verifier::opaque]
pub open(crate) spec fn all_keep(t: ProgramText, d: ProgramText, tags: Seq<Option<Tag>>) -> bool {
    &&& coral_tpu_program::steps::ordered(t) && tags.len() == t.values@.len()
    &&& keep_below(t, d, tags, tags.len() as int)
}

// ---------------------------------------------------------------- From a rule's questions
/// What one question of a rule says: read at `mx`, value `x` is the item's own in the whole box.
#[verifier::opaque]
pub(crate) open(crate) spec fn own_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    sizes: Seq<u64>,
    on: On,
) -> bool {
    forall|p: Seq<int>, b: Whose|
        boxed(sizes, p) && #[trigger] crate::apart::keeps::under(on, p, b) && b.d == d ==> own_at(
            t,
            tags,
            x,
            place(mx, p),
            b,
        )
}

pub(crate) proof fn lemma_own_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (sizes, on): (Seq<u64>, On),
    (p, b): (Seq<int>, Whose),
)
    requires
        own_read((t, d, tags), (x, mx), sizes, on) && boxed(sizes, p),
        crate::apart::keeps::under(on, p, b) && b.d == d,
    ensures
        own_at(t, tags, x, place(mx, p), b),
{
    reveal(own_read);
}

// ---------------------------------------------------------------- A put, in two runs
/// Two runs of which a put is asked.
pub(crate) open(crate) spec fn alike_around(
    (t, tags): (ProgramText, Seq<Option<Tag>>),
    v: int,
    (s, o): (RunInputs, RunInputs),
    b: Whose,
) -> bool {
    &&& rounds_alike(s, o) && s.chips == t.chips && sorts_fairly(s.orders)
    &&& list_alike(t, v, (s, o)) && sources_alike((t, tags), v, (s, o), b)
}

/// The put's list is the same in both.
#[verifier::opaque]
pub(crate) open(crate) spec fn list_alike(
    t: ProgramText,
    v: int,
    (s, o): (RunInputs, RunInputs),
) -> bool {
    t.values@[v].line matches Line::PutRows { at, .. } && forall|q: Seq<int>| #[trigger]
        val(t, s, at as int, q) == val(t, o, at as int, q)
}

/// **The put at `p` is made of item `b`'s own**: any two such runs have the same there.
#[verifier::opaque]
pub(crate) open(crate) spec fn placed_own(
    t: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    p: Seq<int>,
    b: Whose,
) -> bool {
    forall|s: RunInputs, o: RunInputs| #[trigger]
        alike_around((t, tags), v, (s, o), b) ==> val(t, s, v, p) == val(t, o, v, p)
}

/// The two runs agree on what is item `b`'s own, or of all, before value `v`.
#[verifier::opaque]
pub(crate) open(crate) spec fn sources_alike(
    (t, tags): (ProgramText, Seq<Option<Tag>>),
    v: int,
    (s, o): (RunInputs, RunInputs),
    b: Whose,
) -> bool {
    forall|x: int, q: Seq<int>| #[trigger]
        own_at(t, tags, x, q, b) && x < v ==> val(t, s, x, q) == val(t, o, x, q)
}

/// Row `u` of the new ones, at the point `p`.
pub(crate) open(crate) spec fn new_at(p: Seq<int>, k: int, u: int) -> Seq<int> {
    seq![p[0], u] + p.skip(1 + k)
}

/// How a put lies: a list of rows, each a place of the first dimensions.
pub(crate) open(crate) spec fn put_lies(
    t: ProgramText,
    v: int,
    (x, at, new): (usize, usize, usize),
) -> bool {
    let (list, sx) = (t.values@[at as int].shape@, t.values@[x as int].shape@);
    &&& 0 <= v < t.values@.len() && x < v && at < v && new < v
    &&& list.len() == 2 && list[1] <= sx.len() < 999 && sx == t.values@[v].shape@
}

/// **The run that rounds nothing, and else does as `s`.** Where a line that only moves says
/// nothing, and the run names nothing either, `s` may still make some float of it; the twin names
/// that very one.
#[verifier::opaque]
pub open spec fn exact_twin(s: RunInputs) -> RunInputs {
    RunInputs {
        meaning: Meaning {
            of: s.meaning.of,
            round: |v: int, i: Seq<int>, xs: Seq<ElementValue>, x: ElementValue| x,
        },
        other: |v: int, c: int, i: Seq<int>, given: OperandElements|
            {
                let x = (s.other)(v, c, i, given);
                if x is Unknown {
                    as_float((s.meaning.round)(v, i, Seq::empty(), ElementValue::Unknown))
                } else {
                    x
                }
            },
        ..s
    }
}

/// Value `v` is the same in each run as in its exact twin, at every point.
#[verifier::opaque]
pub open(crate) spec fn is_steady(t: ProgramText, v: int) -> bool {
    forall|s: RunInputs, p: Seq<int>| #[trigger] val(t, s, v, p) == val(t, exact_twin(s), v, p)
}

/// The place that the numbers name, each held inside its range.
pub(crate) open(crate) spec fn place_named(
    first: Seq<u64>,
    number: spec_fn(int) -> ElementValue,
) -> Seq<int> {
    Seq::new(first.len(), |a: int| clamped(whole_of(number(a)), first[a] as int))
}

/// The point of the array where it reads, if the row's place is `named`.
pub(crate) open(crate) spec fn row_at(p: Seq<int>, r: int, named: Seq<int>) -> Seq<int> {
    seq![p[0]] + named + p.skip(1 + r)
}

/// To whom a point belongs, and where its tag speaks at all: a tag's `item` and its `only`.
#[allow(dead_code, reason = "a proof alone names it")]
pub(crate) type On = (Option<PointMap>, Option<TagGuard>);

/// The point belongs to item `b`, or to all.
pub(crate) open(crate) spec fn item_is(item: Option<PointMap>, p: Seq<int>, b: int) -> bool {
    item matches Some(l) ==> lin(l, p) == b
}

/// The point is item `b`'s, or all's, and the guard is true there.
pub(crate) open(crate) spec fn under(on: On, p: Seq<int>, b: Whose) -> bool {
    item_is(on.0, p, b.item) && allowed(b.d, b.run, on.1, p)
}

} // verus!
