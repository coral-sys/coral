//! **Linear work on a share before the join**: what is done to each chip's share is done to their
//! sum. A share is turned in sign, cast to another float, multiplied or divided by a number that
//! all chips have alike, added to another share, chosen by a condition that all chips have alike,
//! or moved. A share and a whole value are never added: that would count the value once a chip.
use crate::own_tags::Tags;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_zero_over;
#[cfg(verus_keep_ghost)]
use coral_math::real::lemma_none_of;
use crate::linear::*;
use crate::moves::*;
#[cfg(verus_keep_ghost)]
use crate::points::*;
use crate::reads::*;
use crate::rules::*;
use crate::tags::*;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::sums::lemma_gathered;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use crate::rules::{folded, lemma_joined, lemma_more};
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::item_is;
use crate::moves::{box_with, copied};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Reading a share
/// What the chips have of value `x`, added up where `mx` says, is value `y` of the definition.
#[verifier::opaque]
pub(crate) open(crate) spec fn sum_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (y, my): (int, Seq<PointMap>),
    sizes: Seq<u64>,
    item: Option<PointMap>,
) -> bool {
    forall|s: RunInputs, sd: spec_fn(int) -> RunInputs, p: Seq<int>, b: int| #[trigger]
        together(t, d, tags, s, sd) && is_an_items(s, sd(b), d) && boxed(sizes, p)
            && #[trigger] item_is(item, p, b) ==> folded(
            Reduction::Add,
            t.values@[x].element,
            t.chips as nat,
            on_chips(t, s, x, place(mx, p)),
        ) == val(d, sd(b), y, place(my, p))
}

/// What [`sum_read`] says at one point.
pub(crate) proof fn lemma_sum_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (y, my): (int, Seq<PointMap>),
    (sizes, item): (Seq<u64>, Option<PointMap>),
    (s, sd): (RunInputs, spec_fn(int) -> RunInputs),
    (p, b): (Seq<int>, int),
)
    requires
        sum_read((t, d, tags), (x, mx), (y, my), sizes, item),
        together(t, d, tags, s, sd) && boxed(sizes, p) && item_is(item, p, b),
        is_an_items(s, sd(b), d),
    ensures
        folded(
            Reduction::Add,
            t.values@[x].element,
            t.chips as nat,
            on_chips(t, s, x, place(mx, p)),
        ) == val(d, sd(b), y, place(my, p)),
{
    reveal(sum_read);
}

/// So the chips' sum of value `x` has the number of value `y` of the definition there, for its tag
/// stands and says that it is a share.
proof fn lemma_sum_found(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    own: Tag,
    (y, its): (int, Seq<PointMap>),
    (sizes, item): (Seq<u64>, Option<PointMap>),
)
    requires
        0 <= x < tags.len() && tags[x] == Some(own) && tag_stands(t, d, tags, x, own),
        own.share && own.only is None,
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> boxed(box_of(t, x), place(mx, p)),
        forall|p: Seq<int>, b: int| #[trigger]
            item_is(item, p, b) && boxed(sizes, p) ==> item_is(own.item, place(mx, p), b),
        named_read((t, d, tags), (x, mx), (y, its), sizes),
    ensures
        sum_read((t, d, tags), (x, mx), (y, its), sizes, item),
{
    reveal(sum_read);
    assert forall|s: RunInputs, sd: spec_fn(int) -> RunInputs, p: Seq<int>, b: int| #[trigger]
        together(t, d, tags, s, sd) && is_an_items(s, sd(b), d) && boxed(sizes, p)
            && #[trigger] item_is(item, p, b) implies folded(
        Reduction::Add,
        t.values@[x].element,
        t.chips as nat,
        on_chips(t, s, x, place(mx, p)),
    ) == val(d, sd(b), y, place(its, p)) by {
        let q = place(mx, p);
        assert(boxed(box_of(t, x), q));
        assert(item_is(own.item, q, b) && is_of(own, q, b));
        assert(holds_in(t, d, s, sd, x, own)) by {
            reveal(tag_stands);
        }
        reveal(holds_in);
        lemma_named((t, d, tags), (x, mx), (y, its), sizes, (sd(b), p));
    }
}

/// [`reads_alike`] of an operand that is a share.
pub(crate) fn sums_alike(
    (t, d, tags): (&ProgramText, &ProgramText, &Tags),
    Ghost(v): Ghost<int>,
    (x, mx): (usize, &Vec<PointMap>),
    (y, my): (usize, Vec<PointMap>),
    sizes: &Vec<u64>,
    item: &Option<PointMap>,
) -> (r: bool)
    requires
        ordered(*d) && x < v <= t.values@.len() && y < d.values@.len(),
        stand_below(*t, *d, tags@, v),
        wide(mx@, sizes@.len() as int) && wide(my@, sizes@.len() as int),
        my@.len() == width_of(*d, y as int),
    ensures
        r ==> sum_read((*t, *d, tags@), (x as int, mx@), (y as int, my@), sizes@, *item),
        r ==> own_read((*t, *d, tags@), (x as int, mx@), sizes@, (*item, None::<TagGuard>)),
{
    let w = sizes.len();
    let none: Vec<u64> = Vec::new();
    proof {
        lemma_as_many(*t, *d, tags@, v);
    }
    let own = match tags.of(x) {
        Some(g) => g,
        None => return false,
    };
    proof {
        lemma_stands_before((*t, *d, tags@), v, (x as int, *own));
    }
    if !says_number(own) || !own.share || mx.len() != own_width(t, x) {
        return false;
    }
    let of_x = box_with(t, x, &none);
    assert(of_x@ =~= box_of(*t, x as int));
    if !all_stay(mx, sizes, &of_x) || !item_fits(&own.item, mx, sizes, item) {
        return false;
    }
    let ghost (of_text, read) = ((*t, *d, tags@), (x as int, mx@));
    proof {
        lemma_own_found(of_text, read, *own, (sizes@, (*item, None::<TagGuard>)));
    }
    let ghost its = my@;
    let Some((n, m)) = looked_through(d, y, my, sizes) else {
        return false;
    };
    let Some(at) = all_behind(&own.at, mx, w) else {
        return false;
    };
    let ghost named = at@;
    let Some((k, at)) = looked_through(d, own.node, at, sizes) else {
        return false;
    };
    if n != k || !all_alike_in(&at, &m, sizes) {
        return false;
    }
    proof {
        lemma_named_found(
            of_text,
            read,
            *own,
            (y as int, its),
            (n as int, m@),
            (named, at@),
            sizes@,
        );
        lemma_sum_found(of_text, read, *own, (y as int, its), (sizes@, *item));
    }
    true
}

/// The chips' sum of a value that each chip moves alike is that of its operand, where the map
/// leads.
proof fn lemma_a_moved_share_stands(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (x, m): (int, Seq<PointMap>),
    map: Seq<PointMap>,
)
    requires
        asked(t, d, tags, v, g) && g.share && moves_by(t, v, x, m),
        t.values@[x].element == t.values@[v].element,
        forall|p: Seq<int>| #[trigger] place(map, p) == place(g.at@, p),
        forall|p: Seq<int>, c: int|
            p.len() == width_of(t, v) ==> #[trigger] place(m, p.update(0, c)) == place(m, p).update(
                0,
                c,
            ),
        sum_read((t, d, tags), (x, m), (g.node as int, map), box_of(t, v), g.item),
    ensures
        tag_stands(t, d, tags, v, g),
{
    let e = t.values@[v].element;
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
            ) implies as_float(gathered(Reduction::Add, e, t.chips as nat, on_chips(t, s, v, p)))
            == val(d, sd(b), g.node as int, place(g.at@, p)) by {
            let (ox, oy) = ((x, m), (g.node as int, map));
            lemma_sum_read((t, d, tags), ox, oy, (box_of(t, v), g.item), (s, sd), (p, b));
            let (has, had) = (on_chips(t, s, v, p), on_chips(t, s, x, place(m, p)));
            assert forall|c: int| 0 <= c < t.chips implies #[trigger] has(c) == had(c) by {
                let o = p.update(0, c);
                assert(val(t, s, v, o) == val(t, s, x, place(m, o)));
                assert(place(m, o) == place(m, p).update(0, c));
            }
            lemma_gathered((Reduction::Add, e), t.chips as nat, has, had);
            assert(place(map, p) == place(g.at@, p));
        }
    }
}

// ---------------------------------------------------------------- The rules
/// A move of a share, which is no move from chip to chip.
pub(crate) fn moves_a_share(t: &ProgramText, d: &ProgramText, tags: &Tags, v: usize, g: &Tag) -> (r:
    bool)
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
    if !g.share || w == 0 || t.values[x].element != t.values[v].element || !stays_on_chip(&m, w) {
        return false;
    }
    let none: Vec<u64> = Vec::new();
    let sizes = box_with(t, v, &none);
    assert(sizes@ =~= box_of(*t, v as int));
    let at = copied(&g.at, Ghost(w as int));
    let ghost map = at@;
    if !sums_alike((t, d, tags), Ghost(v as int), (x, &m), (g.node, at), &sizes, &g.item) {
        return false;
    }
    proof {
        lemma_move_keeps((*t, *d, tags@), (v as int, *g), (x as int, m@));
        lemma_a_moved_share_stands((*t, *d, tags@), (v as int, *g), (x as int, m@), map);
    }
    true
}

/// A map that keeps the chip reads at the same place on each.
proof fn lemma_the_same_on_each(m: Seq<PointMap>, w: int)
    requires
        wide(m, w) && 0 < w && chip_kept(m),
    ensures
        forall|p: Seq<int>, c: int|
            p.len() == w ==> #[trigger] place(m, p.update(0, c)) == place(m, p).update(0, c),
{
    assert forall|p: Seq<int>, c: int| p.len() == w implies #[trigger] place(m, p.update(0, c))
        == place(m, p).update(0, c) by {
        let (q, x) = (p.update(0, c), place(m, p));
        assert(p.skip(1) =~= q.skip(1));
        lemma_kept(m, w, p, q);
        let y = place(m, q);
        assert forall|k: int| 0 < k < y.len() implies y[k] == x[k] by {
            assert(y.skip(1)[k - 1] == x.skip(1)[k - 1]);
        }
        assert(y =~= x.update(0, c));
    }
}

/// The map reads the chip's own, and at the same place on each.
pub(crate) fn stays_on_chip(m: &Vec<PointMap>, w: usize) -> (r: bool)
    requires
        wide(m@, w as int) && 0 < w,
    ensures
        r ==> chip_kept(m@) && forall|p: Seq<int>, c: int|
            p.len() == w ==> #[trigger] place(m@, p.update(0, c)) == place(m@, p).update(0, c),
{
    let r = keeps_the_chip(m);
    proof {
        if r {
            lemma_the_same_on_each(m@, w as int);
        }
    }
    r
}

/// The digits of the number are all 0.
spec fn has_no_digit(n: Number) -> bool {
    match n {
        Number::Whole { size, .. } => size == 0,
        Number::Decimal { whole, part, .. } => whole == 0 && part == 0,
        _ => false,
    }
}

/// Such a number is 0, whatever its power of ten is.
proof fn lemma_no_digits(n: Number)
    requires
        has_no_digit(n),
    ensures
        forall|s: RunInputs, e: Element|
            is_float(e) ==> #[trigger] constant_by(s.meaning.of, n, e) == ElementValue::Real(0real),
{
    assert forall|s: RunInputs, e: Element| is_float(e) implies #[trigger] constant_by(
        s.meaning.of,
        n,
        e,
    ) == ElementValue::Real(0real) by {
        reveal(constant_by);
        reveal(coral_tpu_program::number::constant);
        reveal(signed);
        if let Number::Decimal { places, power, .. } = n {
            let (a, b) = (ten_to(places as nat), ten_to(power as nat));
            lemma_ten(places as nat);
            lemma_ten(power as nat);
            lemma_zero_over(a);
            lemma_zero_over(b);
            lemma_none_of(0real, b);
        }
    }
}

/// A number whose digits are all 0.
pub(crate) fn is_nought(n: &Number) -> (r: bool)
    ensures
        r ==> forall|s: RunInputs, e: Element|
            is_float(e) ==> #[trigger] constant_by(s.meaning.of, *n, e) == ElementValue::Real(
                0real,
            ),
{
    let r = match n {
        Number::Whole { size, .. } => *size == 0,
        Number::Decimal { whole, part, .. } => *whole == 0 && *part == 0,
        _ => false,
    };
    proof {
        if r {
            lemma_no_digits(*n);
        }
    }
    r
}

pub(crate) proof fn lemma_ten(n: nat)
    ensures
        ten_to(n) > 0real,
    decreases n,
{
    reveal(ten_to);
    if n > 0 {
        lemma_ten((n - 1) as nat);
    }
}

/// A constant 0 on each chip has the sum 0, and reads nothing.
proof fn lemma_noughts_stand(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (v, g): (int, Tag),
    (m, k): (Number, Number),
)
    requires
        asked(t, d, tags, v, g) && g.share,
        t.values@[v].line == Line::Constant(m) && d.values@[g.node as int].line == Line::Constant(
            k,
        ),
        t.values@[v].element == d.values@[g.node as int].element,
        forall|s: RunInputs, e: Element|
            is_float(e) ==> #[trigger] constant_by(s.meaning.of, m, e) == ElementValue::Real(0real),
        forall|s: RunInputs, e: Element|
            is_float(e) ==> #[trigger] constant_by(s.meaning.of, k, e) == ElementValue::Real(0real),
    ensures
        tag_stands(t, d, tags, v, g) && keeps_own(t, d, tags, v, g),
{
    let (n, e) = (g.node as int, t.values@[v].element);
    assert(keeps_own(t, d, tags, v, g)) by {
        reveal(keeps_own);
        reveal(operands);
    }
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
            ) implies as_float(gathered(Reduction::Add, e, t.chips as nat, on_chips(t, s, v, p)))
            == val(d, sd(b), n, place(g.at@, p)) by {
            let has = on_chips(t, s, v, p);
            lemma_items_run(s, sd(b), d);
            assert forall|c: int| #[trigger] has(c) == ElementValue::Real(0real) by {
                lemma_nought(t, s, v, p.update(0, c), m);
            }
            lemma_nought(d, sd(b), n, place(g.at@, p), k);
            lemma_only_noughts(e, t.chips as nat, has);
        }
    }
}

/// **0 on each chip is a share of 0**, and of no other constant.
pub(crate) fn nought_is_a_share(
    t: &ProgramText,
    d: &ProgramText,
    tags: &Tags,
    v: usize,
    g: &Tag,
) -> (r: bool)
    requires
        asked(*t, *d, tags@, v as int, *g),
    ensures
        r ==> tag_stands(*t, *d, tags@, v as int, *g),
        r ==> keeps_own(*t, *d, tags@, v as int, *g),
{
    let n = g.node;
    let (Line::Constant(a), Line::Constant(b)) = (&t.values[v].line, &d.values[n].line) else {
        return false;
    };
    let e = t.values[v].element;
    let ghost (m, k) = (*a, *b);
    if !g.share || e != d.values[n].element || !is_nought(a) || !is_nought(b) {
        return false;
    }
    proof {
        lemma_noughts_stand((*t, *d, tags@), (v as int, *g), (m, k));
    }
    true
}

pub(crate) proof fn lemma_nought(t: ProgramText, s: RunInputs, v: int, p: Seq<int>, n: Number)
    requires
        ordered(t) && 0 <= v < t.values@.len() && plain(s) && is_float(t.values@[v].element),
        t.values@[v].line == (Line::Constant(n)),
        constant_by(s.meaning.of, n, t.values@[v].element) == ElementValue::Real(0real),
    ensures
        val(t, s, v, p) == ElementValue::Real(0real),
{
    lemma_work(t, s, v, p);
    reveal(work_of);
    reveal(said);
    reveal(as_float);
}

proof fn lemma_only_noughts(e: Element, n: nat, f: spec_fn(int) -> ElementValue)
    requires
        is_float(e) && forall|c: int| #[trigger] f(c) == ElementValue::Real(0real),
    ensures
        folded(Reduction::Add, e, n, f) == ElementValue::Real(0real),
    decreases n,
{
    reveal(neutral);
    if n == 0 {
        lemma_more(Reduction::Add, e, 0, f);
    } else {
        lemma_only_noughts(e, (n - 1) as nat, f);
        lemma_more(Reduction::Add, e, (n - 1) as nat, f);
        lemma_joined(
            Reduction::Add,
            e,
            ElementValue::Real(0real),
            ElementValue::Nan,
            ElementValue::Nan,
        );
        reveal(as_float);
        assert(f(n - 1) == ElementValue::Real(0real));
    }
}

} // verus!
