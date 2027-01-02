//! **The rules, one a family of instructions.** Each takes the tag of a value as the caller gave
//! it, and says yes only if the tag holds in every run.
use crate::own_tags::Tags;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::*;
use crate::linear::*;
use crate::moves::*;
#[cfg(verus_keep_ghost)]
use crate::points::*;
use crate::reads::*;
use crate::tags::*;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::inside;
#[cfg(verus_keep_ghost)]
use crate::points::lemma_turned;
#[cfg(verus_keep_ghost)]
use crate::tags::numbers_enter;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::item_is;
use crate::moves::{box_with, copied};
use vstd::prelude::*;

verus! {

/// What a rule is given, if its line decides by no float: nearly all are.
pub(crate) open(crate) spec fn asked(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    g: Tag,
) -> bool {
    asked_of_any(t, d, tags, v, g) && !made_of_a_float(t, v)
}

/// What every rule is given: a tag that has the lengths it should, and all before it stand.
pub(crate) open(crate) spec fn asked_of_any(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
    g: Tag,
) -> bool {
    &&& ordered(t) && ordered(d) && 0 <= v < t.values@.len()
    &&& stand_below(t, d, tags, v) && well_made(t, d, v, g) && !g.whose_alone
    &&& v < tags.len() && tags[v] == Some(g) && !is_given(t, tags, v)
}

// ---------------------------------------------------------------- Moves
/// The value has at each point what its operand has where the map leads, and the operand is the
/// tag's node there.
proof fn lemma_a_move_stands(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (x, m): (int, Seq<PointMap>),
    map: Seq<PointMap>,
)
    requires
        asked(t, d, tags, v, g) && !g.share && moves_by(t, v, x, m),
        forall|p: Seq<int>| #[trigger] place(map, p) == place(g.at@, p),
        same_read((t, d, tags), (x, m), (g.node as int, map), box_of(t, v), (g.item, g.only)),
    ensures
        tag_stands(t, d, tags, v, g),
{
    reveal(tag_stands);
    assert forall|s: RunInputs, sd: spec_fn(int) -> RunInputs| #[trigger]
        together(t, d, tags, s, sd) implies holds_in(t, d, s, sd, v, g) by {
        reveal(holds_in);
        assert forall|p: Seq<int>, b: int|
            boxed(box_of(t, v), p) && #[trigger] is_of(g, p, b) && lives(
                s,
                d,
                sd(b),
                g.only,
                p,
            ) implies val(t, s, v, p) == val(d, sd(b), g.node as int, place(g.at@, p)) by {
            lemma_read(
                (t, d, tags),
                (x, m),
                (g.node as int, map),
                (box_of(t, v), (g.item, g.only)),
                (s, sd),
                (p, b),
            );
            assert(place(map, p) == place(g.at@, p));
            assert(val(t, s, v, p) == val(t, s, x, place(m, p)));
        }
    }
}

/// A line that moves has its operand's node.
pub(crate) fn moves(t: &ProgramText, d: &ProgramText, tags: &Tags, v: usize, g: &Tag) -> (r: bool)
    requires
        asked(*t, *d, tags@, v as int, *g),
    ensures
        r ==> tag_stands(*t, *d, tags@, v as int, *g),
        r ==> keeps_own(*t, *d, tags@, v as int, *g),
{
    let w = own_width(t, v);
    let Some((x, m)) = moved_by(t, v) else {
        return false;
    };
    if g.share || w == 0 || !keeps_the_chip(&m) {
        return false;
    }
    let none: Vec<u64> = Vec::new();
    let sizes = box_with(t, v, &none);
    assert(sizes@ =~= box_of(*t, v as int));
    let at = copied(&g.at, Ghost(w as int));
    let ghost map = at@;
    let read = ((t, d, tags), (x, &m), (g.node, at), &sizes, (&g.item, &g.only));
    if !reads_alike(read.0, Ghost(v as int), read.1, read.2, read.3, read.4) {
        return false;
    }
    proof {
        lemma_move_keeps((*t, *d, tags@), (v as int, *g), (x as int, m@));
        lemma_a_move_stands((*t, *d, tags@), (v as int, *g), (x as int, m@), map);
    }
    true
}

/// Whether the map leaves the chip as it is. It is so of every map that `moved_by` makes, and is
/// asked of it.
pub(crate) fn keeps_the_chip(m: &Vec<PointMap>) -> (r: bool)
    ensures
        r ==> chip_kept(m@),
{
    if m.len() == 0 || m[0].base != 0 || m[0].ks.len() == 0 || m[0].ks[0] != 1 {
        return false;
    }
    let mut d: usize = 1;
    while d < m[0].ks.len()
        invariant
            1 <= d && m@.len() > 0,
            forall|e: int| 0 < e < d && e < m@[0].ks@.len() ==> #[trigger] m@[0].ks@[e] == 0,
        decreases m@[0].ks@.len() - d,
    {
        if m[0].ks[d] != 0 {
            return false;
        }
        d += 1;
    }
    d = 1;
    while d < m.len()
        invariant
            1 <= d,
            forall|e: int| 0 < e < d && e < m@.len() ==> off_chip(#[trigger] m@[e]),
        decreases m@.len() - d,
    {
        if m[d].ks.len() == 0 || m[d].ks[0] != 0 {
            return false;
        }
        d += 1;
    }
    true
}

pub(crate) proof fn lemma_move_keeps(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (x, m): (int, Seq<PointMap>),
)
    requires
        moves_by(t, v, x, m) && operands(t.values@[v].line) == seq![x as usize],
        x <= usize::MAX && own_read((t, d, tags), (x, m), box_of(t, v), (g.item, g.only)),
        chip_kept(m),
        only_moves(t.values@[v].line),
    ensures
        keeps_own(t, d, tags, v, g),
{
    reveal(keeps_own);
    assert forall|p: Seq<int>, b: Whose|
        boxed(box_of(t, v), p) && #[trigger] is_whose(g, p, b) && b.d == d implies reads_own(
        t,
        tags,
        v,
        p,
        b,
    ) by {
        assert(item_is(g.item, p, b.item));
        lemma_own_read((t, d, tags), (x, m), (box_of(t, v), (g.item, g.only)), (p, b));
    }
    assert(moves_own(t, d, tags, (v, g), (x, m))) by {
        reveal(moves_own);
        assert forall|p: Seq<int>, b: Whose|
            boxed(box_of(t, v), p) && #[trigger] is_whose(g, p, b) && b.d == d implies own_at(
            t,
            tags,
            x,
            place(m, p),
            b,
        ) by {
            assert(item_is(g.item, p, b.item));
            lemma_own_read((t, d, tags), (x, m), (box_of(t, v), (g.item, g.only)), (p, b));
        }
    }
}

// ---------------------------------------------------------------- Element by element
fn same_unary(a: UnaryOp, b: UnaryOp) -> (r: bool)
    ensures
        r ==> a == b,
{
    match (a, b) {
        (UnaryOp::Negate, UnaryOp::Negate)
        | (UnaryOp::Exponential, UnaryOp::Exponential)
        | (UnaryOp::Log, UnaryOp::Log)
        | (UnaryOp::LogPlusOne, UnaryOp::LogPlusOne)
        | (UnaryOp::Sqrt, UnaryOp::Sqrt)
        | (UnaryOp::Rsqrt, UnaryOp::Rsqrt)
        | (UnaryOp::Cosine, UnaryOp::Cosine)
        | (UnaryOp::Sine, UnaryOp::Sine)
        | (UnaryOp::Not, UnaryOp::Not) => true,
        _ => false,
    }
}

fn same_binary(a: BinaryOp, b: BinaryOp) -> (r: bool)
    ensures
        r ==> a == b,
{
    match (a, b) {
        (BinaryOp::Add, BinaryOp::Add)
        | (BinaryOp::Subtract, BinaryOp::Subtract)
        | (BinaryOp::Multiply, BinaryOp::Multiply)
        | (BinaryOp::Divide, BinaryOp::Divide)
        | (BinaryOp::Maximum, BinaryOp::Maximum)
        | (BinaryOp::Minimum, BinaryOp::Minimum)
        | (BinaryOp::And, BinaryOp::And)
        | (BinaryOp::Or, BinaryOp::Or)
        | (BinaryOp::Xor, BinaryOp::Xor)
        | (BinaryOp::ShiftRightLogical, BinaryOp::ShiftRightLogical) => true,
        _ => false,
    }
}

fn same_order(a: Comparison, b: Comparison) -> (r: bool)
    ensures
        r ==> a == b,
{
    match (a, b) {
        (Comparison::Eq, Comparison::Eq)
        | (Comparison::Ne, Comparison::Ne)
        | (Comparison::Lt, Comparison::Lt)
        | (Comparison::Le, Comparison::Le)
        | (Comparison::Gt, Comparison::Gt)
        | (Comparison::Ge, Comparison::Ge) => true,
        _ => false,
    }
}

fn same_number(a: Number, b: Number) -> (r: bool)
    ensures
        r ==> a == b,
{
    match (a, b) {
        (Number::Truth(x), Number::Truth(y)) => x == y,
        (Number::Whole { minus: m, size: x }, Number::Whole { minus: n, size: y }) => m == n && x
            == y,
        (
            Number::Decimal { minus: a0, whole: a1, part: a2, places: a3, low: a4, power: a5 },
            Number::Decimal { minus: b0, whole: b1, part: b2, places: b3, low: b4, power: b5 },
        ) => a0 == b0 && a1 == b1 && a2 == b2 && a3 == b3 && a4 == b4 && a5 == b5,
        (Number::Infinity { minus: m }, Number::Infinity { minus: n }) => m == n,
        (Number::TwiceRootOfTwoOverPi, Number::TwiceRootOfTwoOverPi) => true,
        _ => false,
    }
}

pub(crate) fn works_alike(a: &Line, b: &Line) -> (r: bool)
    ensures
        r ==> same_work(*a, *b),
{
    match (a, b) {
        (Line::Constant(m), Line::Constant(n)) => same_number(*m, *n),
        (Line::Convert(_), Line::Convert(_)) => true,
        (Line::IsFinite(_), Line::IsFinite(_)) => true,
        (Line::Unary(f, _), Line::Unary(g, _)) => same_unary(*f, *g),
        (Line::Binary(f, _, _), Line::Binary(g, _, _)) => same_binary(*f, *g),
        (Line::Compare(f, _, _), Line::Compare(g, _, _)) => same_order(*f, *g),
        (Line::Select(_, _, _), Line::Select(_, _, _)) => true,
        _ => false,
    }
}

/// The operands of a line that works element by element.
pub(crate) fn given_of(a: &Line) -> (r: Vec<usize>)
    ensures
        same_work(*a, *a) ==> r@ == operands(*a),
{
    let mut all: Vec<usize> = Vec::new();
    match a {
        Line::Convert(x) | Line::IsFinite(x) | Line::Unary(_, x) => {
            all.push(*x);
        },
        Line::Binary(_, x, y) | Line::Compare(_, x, y) => {
            all.push(*x);
            all.push(*y);
        },
        Line::Select(x, y, z) => {
            all.push(*x);
            all.push(*y);
            all.push(*z);
        },
        _ => {},
    }
    proof {
        reveal(operands);
        if same_work(*a, *a) {
            assert(all@ =~= operands(*a));
        }
    }
    all
}

/// **The chips' answer is the definition's**, where the line decides by floats: the operands are
/// the definition's, and its answer is known.
proof fn lemma_decided_alike(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (s, sd): (RunInputs, spec_fn(int) -> RunInputs),
    (p, b): (Seq<int>, int),
)
    requires
        asked_of_any(t, d, tags, v, g) && made_of_a_float(t, v) && is_decided(d, g.node as int),
        together(t, d, tags, s, sd) && boxed(box_of(t, v), p) && is_of(g, p, b),
        lives(s, d, sd(b), g.only, p) && boxed(box_of(d, g.node as int), place(g.at@, p)),
        same_work(t.values@[v].line, d.values@[g.node as int].line),
        same_types(t, v, d, g.node as int),
        same_given((t, s, v, p), (d, sd(b), g.node as int, place(g.at@, p))),
    ensures
        val(t, s, v, p) == val(d, sd(b), g.node as int, place(g.at@, p)),
{
    let (one, other) = ((t, s, v, p), (d, sd(b), g.node as int, place(g.at@, p)));
    lemma_items_run(s, sd(b), d);
    lemma_numbers_here((t, d, tags), (s, sd), (v, g), (p, b));
    reveal(is_decided);
    lemma_turned(one, other);
    lemma_same_work(other, one);
}

/// An operand of the text and the definition's: of one type, the text's the item's own, and at each
/// point one has what the other has.
spec fn given_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    g: Tag,
    (x, y): (int, int),
    (own, sizes): (Seq<PointMap>, Seq<u64>),
) -> bool {
    &&& t.values@[x].element == d.values@[y].element
    &&& own_read((t, d, tags), (x, own), sizes, (g.item, g.only))
    &&& exists|my: Seq<PointMap>|
        (forall|p: Seq<int>| #[trigger] place(my, p) == place(g.at@, p)) && #[trigger] same_read(
            (t, d, tags),
            (x, own),
            (y, my),
            sizes,
            (g.item, g.only),
        )
}

/// So it is read, by a copy `my` of the tag's maps.
proof fn lemma_given_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    g: Tag,
    (x, y): (int, int),
    my: Seq<PointMap>,
    (own, sizes): (Seq<PointMap>, Seq<u64>),
)
    requires
        t.values@[x].element == d.values@[y].element,
        own_read((t, d, tags), (x, own), sizes, (g.item, g.only)),
        forall|p: Seq<int>| #[trigger] place(my, p) == place(g.at@, p),
        same_read((t, d, tags), (x, own), (y, my), sizes, (g.item, g.only)),
    ensures
        given_read((t, d, tags), g, (x, y), (own, sizes)),
{
}

/// The line and the definition's do one work, and each operand is the definition's.
spec fn works_so(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    own: Seq<PointMap>,
) -> bool {
    let n = g.node as int;
    let (xs, ys) = (operands(t.values@[v].line), operands(d.values@[n].line));
    &&& asked_of_any(t, d, tags, v, g) && !g.share
    &&& same_work(t.values@[v].line, d.values@[n].line)
    &&& t.values@[v].element == d.values@[n].element && xs.len() == ys.len()
    &&& forall|p: Seq<int>| p.len() == width_of(t, v) ==> #[trigger] place(own, p) == p
    &&& forall|j: int|
        0 <= j < xs.len() ==> given_read(
            (t, d, tags),
            g,
            (#[trigger] xs[j] as int, ys[j] as int),
            (own, box_of(t, v)),
        )
}

/// Then the value is the item's own where its operands are.
proof fn lemma_work_keeps(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    own: Seq<PointMap>,
)
    requires
        works_so((t, d, tags), (v, g), own),
    ensures
        keeps_own(t, d, tags, v, g),
{
    reveal(keeps_own);
    let (line, xs) = (t.values@[v].line, operands(t.values@[v].line));
    assert(same_work(line, line) && box_of(t, v).len() == width_of(t, v));
    assert forall|p: Seq<int>, b: Whose|
        boxed(box_of(t, v), p) && #[trigger] is_whose(g, p, b) && b.d == d implies reads_own(
        t,
        tags,
        v,
        p,
        b,
    ) by {
        assert(item_is(g.item, p, b.item) && place(own, p) == p);
        assert forall|j: int| 0 <= j < xs.len() implies own_at(
            t,
            tags,
            #[trigger] xs[j] as int,
            p,
            b,
        ) by {
            let on = (g.item, g.only);
            lemma_own_read((t, d, tags), (xs[j] as int, own), (box_of(t, v), on), (p, b));
        }
        if let Line::Select(on, yes, no) = line {
            reveal(operands);
            assert(xs[0] == on && xs[1] == yes && xs[2] == no);
        }
    }
}

/// At one point the operands have the numbers of the definition's.
proof fn lemma_given_alike(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    own: Seq<PointMap>,
    (s, sd): (RunInputs, spec_fn(int) -> RunInputs),
    (p, b): (Seq<int>, int),
)
    requires
        works_so((t, d, tags), (v, g), own) && together(t, d, tags, s, sd),
        boxed(box_of(t, v), p) && is_of(g, p, b) && lives(s, d, sd(b), g.only, p),
    ensures
        same_given((t, s, v, p), (d, sd(b), g.node as int, place(g.at@, p))),
        same_types(t, v, d, g.node as int),
{
    let (xs, ys) = (operands(t.values@[v].line), operands(d.values@[g.node as int].line));
    let (sizes, on) = (box_of(t, v), (g.item, g.only));
    assert(item_is(g.item, p, b) && place(own, p) == p);
    assert forall|j: int| 0 <= j < xs.len() implies #[trigger] val(t, s, xs[j] as int, p) == val(
        d,
        sd(b),
        ys[j] as int,
        place(g.at@, p),
    ) by {
        let (x, y) = (xs[j] as int, ys[j] as int);
        assert(given_read((t, d, tags), g, (x, y), (own, sizes)));
        let my = choose|my: Seq<PointMap>|
            (forall|p: Seq<int>| #[trigger] place(my, p) == place(g.at@, p))
                && #[trigger] same_read((t, d, tags), (x, own), (y, my), sizes, on);
        lemma_read((t, d, tags), (x, own), (y, my), (sizes, on), (s, sd), (p, b));
        assert(place(my, p) == place(g.at@, p));
    }
    assert forall|j: int| 0 <= j < xs.len() implies #[trigger] t.values@[xs[j] as int].element
        == d.values@[ys[j] as int].element by {
        assert(given_read((t, d, tags), g, (xs[j] as int, ys[j] as int), (own, sizes)));
    }
}

/// So the value is the definition's in every run.
proof fn lemma_work_stands(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    own: Seq<PointMap>,
)
    requires
        works_so((t, d, tags), (v, g), own),
        made_of_a_float(t, v) ==> is_decided(d, g.node as int) && forall|p: Seq<int>| #[trigger]
            boxed(box_of(t, v), p) ==> boxed(box_of(d, g.node as int), place(g.at@, p)),
    ensures
        tag_stands(t, d, tags, v, g),
{
    reveal(tag_stands);
    assert forall|s: RunInputs, sd: spec_fn(int) -> RunInputs| #[trigger]
        together(t, d, tags, s, sd) implies holds_in(t, d, s, sd, v, g) by {
        reveal(holds_in);
        assert forall|p: Seq<int>, b: int|
            boxed(box_of(t, v), p) && #[trigger] is_of(g, p, b) && lives(
                s,
                d,
                sd(b),
                g.only,
                p,
            ) implies val(t, s, v, p) == val(d, sd(b), g.node as int, place(g.at@, p)) by {
            lemma_given_alike((t, d, tags), (v, g), own, (s, sd), (p, b));
            if made_of_a_float(t, v) {
                lemma_decided_alike((t, d, tags), (v, g), (s, sd), (p, b));
            } else {
                lemma_whole_here((t, d, tags), (s, sd), (v, g), (p, b));
                lemma_same_work((t, s, v, p), (d, sd(b), g.node as int, place(g.at@, p)));
            }
        }
    }
}

/// A line that works element by element has the node that does the same work, if each operand is
/// the node's. Of a line that makes a whole number or a truth of a float the caller has to know
/// that the definition's answer is known (`is_decided`). The check asks this rule of no such line.
pub(crate) fn element_by_element(
    t: &ProgramText,
    d: &ProgramText,
    tags: &Tags,
    v: usize,
    g: &Tag,
) -> (r: bool)
    requires
        asked_of_any(*t, *d, tags@, v as int, *g),
        made_of_a_float(*t, v as int) ==> is_decided(*d, g.node as int),
    ensures
        r ==> tag_stands(*t, *d, tags@, v as int, *g),
        r ==> keeps_own(*t, *d, tags@, v as int, *g),
{
    let n = g.node;
    let w = own_width(t, v);
    if g.share || w == 0 || !works_alike(&t.values[v].line, &d.values[n].line)
        || t.values[v].element != d.values[n].element {
        return false;
    }
    let (xs, ys) = (given_of(&t.values[v].line), given_of(&d.values[n].line));
    let its = box_with(d, n, &Vec::new());
    if !all_stay(&g.at, &box_with(t, v, &Vec::new()), &its) && it_decides(t, v) {
        return false;
    }
    let ghost inside = forall|p: Seq<int>| #[trigger]
        boxed(box_of(*t, v as int), p) ==> boxed(box_of(*d, n as int), place(g.at@, p));
    let none: Vec<u64> = Vec::new();
    let sizes = box_with(t, v, &none);
    assert(sizes@ =~= box_of(*t, v as int));
    let own = as_it_is(w);
    proof {
        lemma_before(*t, v as int);
        lemma_before(*d, n as int);
        reveal(operands);
    }
    if xs.len() != ys.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < xs.len()
        invariant
            k <= xs@.len() && xs@.len() == ys@.len() && n < d.values@.len(),
            asked_of_any(*t, *d, tags@, v as int, *g) && w == width_of(*t, v as int),
            inside || !made_of_a_float(*t, v as int),
            forall|j: int| 0 <= j < xs@.len() ==> #[trigger] xs@[j] < v,
            forall|j: int| 0 <= j < ys@.len() ==> #[trigger] ys@[j] < n,
            sizes@ == box_of(*t, v as int) && own@.len() == w && wide(own@, w as int),
            xs@ == operands(t.values@[v as int].line),
            forall|j: int|
                0 <= j < k ==> given_read(
                    (*t, *d, tags@),
                    *g,
                    (#[trigger] xs@[j] as int, ys@[j] as int),
                    (own@, sizes@),
                ),
        decreases xs@.len() - k,
    {
        let (x, y) = (xs[k], ys[k]);
        if t.values[x].element != d.values[y].element || own_width(d, y) != g.at.len() || own_width(
            d,
            y,
        ) == 0 {
            return false;
        }
        let my = copied(&g.at, Ghost(w as int));
        let ghost map = my@;
        if !reads_alike(
            (t, d, tags),
            Ghost(v as int),
            (x, &own),
            (y, my),
            &sizes,
            (&g.item, &g.only),
        ) {
            return false;
        }
        proof {
            lemma_given_read((*t, *d, tags@), *g, (x as int, y as int), map, (own@, sizes@));
        }
        k += 1;
    }
    proof {
        assert(works_so((*t, *d, tags@), (v as int, *g), own@));
        lemma_work_keeps((*t, *d, tags@), (v as int, *g), own@);
        lemma_work_stands((*t, *d, tags@), (v as int, *g), own@);
    }
    true
}

// ---------------------------------------------------------------- Sums
/// The tag's map does not change with the chip.
pub(crate) proof fn lemma_off_chip(l: PointMap, p: Seq<int>, c: int, n: nat)
    requires
        off_chip(l) && n <= l.ks@.len() && n <= p.len() && p.len() > 0,
    ensures
        sum_to(l.ks@, p.update(0, c), n) == sum_to(l.ks@, p, n),
    decreases n,
{
    if n > 0 {
        lemma_off_chip(l, p, c, (n - 1) as nat);
        if n == 1 {
            assert(0 * c == 0 && 0 * p[0] == 0);
        }
    }
}

/// The chip's number alone.
proof fn lemma_chip_alone(ks: Seq<i64>, p: Seq<int>, n: nat)
    requires
        ks.len() > 0 && ks[0] == 1 && n <= ks.len(),
        forall|d: int| 0 < d < ks.len() ==> #[trigger] ks[d] == 0,
    ensures
        sum_to(ks, p, n) == (if n == 0 {
            0
        } else {
            p[0]
        }),
    decreases n,
{
    if n > 0 {
        lemma_chip_alone(ks, p, (n - 1) as nat);
        assert(1 * p[n - 1] == p[n - 1] && 0 * p[n - 1] == 0);
        if n > 1 {
            assert(ks[n - 1] == 0);
        }
    }
}

/// What a map that leaves the chip names for two points of one place.
pub(crate) proof fn lemma_kept(m: Seq<PointMap>, w: int, p: Seq<int>, q: Seq<int>)
    requires
        chip_kept(m) && wide(m, w) && p.len() == w && one_place(p, q),
    ensures
        one_place(place(m, p), place(m, q)) && place(m, q)[0] == q[0],
{
    lemma_chip_alone(m[0].ks@, q, m[0].ks@.len());
    assert(q =~= p.update(0, q[0])) by {
        assert forall|e: int| 0 < e < p.len() implies p[e] == q[e] by {
            assert(p.skip(1)[e - 1] == q.skip(1)[e - 1]);
        }
    }
    let (x, y) = (place(m, p), place(m, q));
    assert forall|d: int| 0 <= d < x.skip(1).len() implies x.skip(1)[d] == y.skip(1)[d] by {
        let l = m[d + 1];
        assert(off_chip(l) && l.ks@.len() == w);
        lemma_off_chip(l, p, q[0], l.ks@.len());
    }
    assert(x.skip(1) =~= y.skip(1));
}

/// So a share's tag says one thing on all chips.
pub(crate) proof fn lemma_on_each(
    t: ProgramText,
    d: ProgramText,
    v: int,
    g: Tag,
    p: Seq<int>,
    c: int,
)
    requires
        well_made(t, d, v, g) && g.share && p.len() == width_of(t, v),
    ensures
        place(g.at@, p.update(0, c)) == place(g.at@, p),
        forall|b: int| is_of(g, p.update(0, c), b) == #[trigger] is_of(g, p, b),
{
    let q = p.update(0, c);
    assert forall|e: int| 0 <= e < g.at@.len() implies lin(g.at@[e], q) == lin(
        #[trigger] g.at@[e],
        p,
    ) by {
        lemma_off_chip(g.at@[e], p, c, g.at@[e].ks@.len());
    }
    assert(place(g.at@, q) =~= place(g.at@, p));
    if let Some(l) = g.item {
        lemma_off_chip(l, p, c, l.ks@.len());
    }
}

/// Whether numbers of the type may be rounded.
pub(crate) fn is_a_float(e: Element) -> (r: bool)
    ensures
        r == is_float(e),
{
    let r = match e {
        Element::F8E4M3Fn | Element::Bf16 | Element::F16 | Element::F32 => true,
        _ => false,
    };
    proof {
        reveal(is_float);
    }
    r
}

/// Value `v` is the chips' sum of value `x`, which is a share, and the two tags name one node at
/// one place, for the same items.
spec fn is_joined(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (x, h): (int, Tag),
) -> bool {
    &&& asked(t, d, tags, v, g) && t.values@[v].line == Line::AllReduce(x as usize)
    &&& 0 <= x < v && x <= usize::MAX && tags[x] == Some(h) && !h.whose_alone && !g.share && h.share
    &&& tag_stands(t, d, tags, x, h) && well_made(t, d, x, h) && h.node == g.node
    &&& box_of(t, x) == box_of(t, v) && t.values@[x].element == t.values@[v].element
    &&& forall|p: Seq<int>| #[trigger] boxed(box_of(t, v), p) ==> place(h.at@, p) == place(g.at@, p)
    &&& forall|p: Seq<int>, b: int|
        boxed(box_of(t, v), p) && #[trigger] is_of(g, p, b) ==> is_of(h, p, b)
}

/// Each chip's share is read where the item has it.
proof fn lemma_a_join_keeps(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (x, h): (int, Tag),
)
    requires
        is_joined((t, d, tags), (v, g), (x, h)),
    ensures
        keeps_own(t, d, tags, v, g),
{
    reveal(keeps_own);
    assert forall|p: Seq<int>, b: Whose|
        boxed(box_of(t, v), p) && #[trigger] is_whose(g, p, b) && b.d == d implies reads_own(
        t,
        tags,
        v,
        p,
        b,
    ) by {
        assert(is_of(g, p, b.item) && is_of(h, p, b.item));
        assert forall|c: int| 0 <= c < t.chips implies own_at(
            t,
            tags,
            x,
            #[trigger] p.update(0, c),
            b,
        ) by {
            lemma_on_each(t, d, x, h, p, c);
            assert(is_whose(h, p, b));
        }
    }
}

/// The sum of the shares is the node's element.
proof fn lemma_a_join_stands(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (x, h): (int, Tag),
)
    requires
        is_joined((t, d, tags), (v, g), (x, h)),
    ensures
        tag_stands(t, d, tags, v, g),
{
    reveal(tag_stands);
    let e = t.values@[v].element;
    assert forall|s: RunInputs, sd: spec_fn(int) -> RunInputs| #[trigger]
        together(t, d, tags, s, sd) implies holds_in(t, d, s, sd, v, g) by {
        assert(holds_in(t, d, s, sd, x, h));
        reveal(holds_in);
        assert forall|p: Seq<int>, b: int|
            boxed(box_of(t, v), p) && #[trigger] is_of(g, p, b) && lives(
                s,
                d,
                sd(b),
                g.only,
                p,
            ) implies val(t, s, v, p) == val(d, sd(b), g.node as int, place(g.at@, p)) by {
            assert(is_of(h, p, b));
            let a = on_chips(t, s, x, p);
            assert forall|c: int| 0 <= c < s.chips implies #[trigger] a(c) == value(
                t.values@,
                t.kernels@,
                s,
                x,
                c,
                p.skip(1),
            ) by {
                assert(p.update(0, c).skip(1) =~= p.skip(1));
            }
            lemma_all_reduce(t, s, v, x as usize, a, p[0], p.skip(1));
            let sum = gathered(Reduction::Add, e, s.chips, a);
            assert(is_float(e));
            lemma_makes(s, v, p.skip(1), e, true, sum, Seq::new(s.chips, a));
        }
    }
}

/// The chips' shares, added up, are the node.
pub(crate) fn joins(t: &ProgramText, d: &ProgramText, tags: &Tags, v: usize, g: &Tag) -> (r: bool)
    requires
        asked(*t, *d, tags@, v as int, *g),
    ensures
        r ==> tag_stands(*t, *d, tags@, v as int, *g),
        r ==> keeps_own(*t, *d, tags@, v as int, *g),
{
    let Line::AllReduce(x) = &t.values[v].line else {
        return false;
    };
    let x = *x;
    proof {
        lemma_before(*t, v as int);
        lemma_as_many(*t, *d, tags@, v as int);
    }
    let h = match tags.of(x) {
        Some(h) => h,
        None => return false,
    };
    proof {
        lemma_stands_before((*t, *d, tags@), v as int, (x as int, *h));
    }
    let none: Vec<u64> = Vec::new();
    let sizes = box_with(t, v, &none);
    assert(sizes@ =~= box_of(*t, v as int));
    let items = match (&h.item, &g.item) {
        (None, _) => true,
        (Some(a), Some(b)) => alike_in(a, b, &sizes),
        _ => false,
    };
    if !says_number(h) || g.share || !h.share || h.node != g.node || !items || !all_alike_in(
        &h.at,
        &g.at,
        &sizes,
    ) || t.values[v].element != t.values[x].element || !same_sizes(
        &t.values[v].shape,
        &t.values[x].shape,
    ) {
        return false;
    }
    proof {
        let (of_text, tag, read) = ((*t, *d, tags@), (v as int, *g), (x as int, *h));
        lemma_a_join_keeps(of_text, tag, read);
        lemma_a_join_stands(of_text, tag, read);
    }
    true
}

pub(crate) fn same_sizes(a: &Vec<u64>, b: &Vec<u64>) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < a.len()
        invariant
            d <= a@.len() && a@.len() == b@.len(),
            forall|e: int| 0 <= e < d ==> a@[e] == b@[e],
        decreases a@.len() - d,
    {
        if a[d] != b[d] {
            return false;
        }
        d += 1;
    }
    assert(a@ =~= b@);
    true
}

/// The first `n` folded, as a float has it.
pub(crate) open(crate) spec fn folded(
    by: Reduction,
    e: Element,
    n: nat,
    f: spec_fn(int) -> ElementValue,
) -> ElementValue {
    as_float(gathered(by, e, n, f))
}

/// One step of a fold, as a float has it.
pub(crate) open(crate) spec fn joined(
    by: Reduction,
    e: Element,
    x: ElementValue,
    y: ElementValue,
) -> ElementValue {
    as_float(two(repeated(by), e, x, y))
}

pub(crate) proof fn lemma_joined(
    by: Reduction,
    e: Element,
    x: ElementValue,
    y: ElementValue,
    z: ElementValue,
)
    requires
        may_be_cut(by, e) && loose(x) && loose(y) && loose(z),
    ensures
        loose(two(repeated(by), e, x, y)),
        joined(by, e, as_float(x), as_float(y)) == joined(by, e, x, y),
        joined(by, e, joined(by, e, x, y), z) == joined(by, e, x, joined(by, e, y, z)),
        joined(by, e, x, y) == joined(by, e, y, x),
        joined(by, e, x, neutral(by, e)) == as_float(x),
        as_float(as_float(x)) == as_float(x) && loose(as_float(x)),
{
    reveal(two);
    reveal(two_reals);
    reveal(as_float);
    reveal(repeated);
    reveal(neutral);
}

pub(crate) proof fn lemma_loose(by: Reduction, e: Element, n: nat, f: spec_fn(int) -> ElementValue)
    requires
        may_be_cut(by, e) && forall|k: int| 0 <= k < n ==> loose(#[trigger] f(k)),
    ensures
        loose(gathered(by, e, n, f)),
    decreases n,
{
    reveal(gathered);
    reveal(neutral);
    if n > 0 {
        lemma_loose(by, e, (n - 1) as nat, f);
        lemma_joined(by, e, gathered(by, e, (n - 1) as nat, f), f(n - 1), ElementValue::Nan);
    }
}

/// One more term; and a fold of none.
pub(crate) proof fn lemma_more(by: Reduction, e: Element, n: nat, f: spec_fn(int) -> ElementValue)
    requires
        may_be_cut(by, e) && forall|k: int| 0 <= k < n + 1 ==> loose(#[trigger] f(k)),
    ensures
        folded(by, e, n + 1, f) == joined(by, e, folded(by, e, n, f), f(n as int)),
        loose(folded(by, e, n, f)),
        folded(by, e, 0, f) == neutral(by, e),
{
    reveal(gathered);
    lemma_loose(by, e, n, f);
    let (s, x) = (gathered(by, e, n, f), f(n as int));
    lemma_joined(by, e, s, x, ElementValue::Nan);
    lemma_joined(by, e, as_float(s), x, ElementValue::Nan);
    reveal(as_float);
    reveal(neutral);
}

/// A number that a float may have while it is added up.
pub(crate) open(crate) spec fn loose(x: ElementValue) -> bool {
    x is Real || x is Low || x is High || x is Nan || x is Unknown
}

/// **The fold may be cut into blocks**: a sum of floats, or the largest or the smallest of them in
/// a format that has both infinities. In one without them nothing is known of their order, so there
/// the order of the terms could count.
pub(crate) open(crate) spec fn may_be_cut(by: Reduction, e: Element) -> bool {
    is_float(e) && (by is Add || infinity_bits(e) is Some)
}

/// The answer of value `v` is one of its type, in every such run.
#[verifier::opaque]
pub(crate) open(crate) spec fn is_decided(t: ProgramText, v: int) -> bool {
    forall|s: RunInputs, p: Seq<int>| #[trigger]
        numbers_enter(t, s) && #[trigger] boxed(box_of(t, v), p) ==> whole_at(t, s, v, p)
}

/// Whether the line of value `v` decides by floats.
pub(crate) fn it_decides(t: &ProgramText, v: usize) -> (r: bool)
    requires
        ordered(*t) && v < t.values@.len(),
    ensures
        r == made_of_a_float(*t, v as int),
{
    proof {
        lemma_before(*t, v as int);
    }
    !is_a_float(t.values[v].element) && match &t.values[v].line {
        Line::Compare(_, x, _) => is_a_float(t.values[*x].element),
        Line::Convert(x) => is_a_float(t.values[*x].element),
        _ => false,
    }
}

} // verus!
