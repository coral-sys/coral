//! **Two reads are one**: what a line of the text reads of its operand is what the definition's
//! line reads of its own, at every point of a box. Every rule is made of this.
use crate::own_tags::Tags;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::*;
use crate::linear::*;
use crate::moves::*;
#[cfg(verus_keep_ghost)]
use crate::points::*;
use crate::tags::*;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::On;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::{item_is, under};
use crate::moves::{box_with, copied};
use vstd::prelude::*;

verus! {

/// Value `x` of the text at `mx` is value `y` of the definition at `my`, in the whole box.
#[verifier::opaque]
pub(crate) open(crate) spec fn same_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (y, my): (int, Seq<PointMap>),
    sizes: Seq<u64>,
    on: On,
) -> bool {
    forall|s: RunInputs, sd: spec_fn(int) -> RunInputs, p: Seq<int>, b: int| #[trigger]
        together(t, d, tags, s, sd) && lives(s, d, sd(b), on.1, p) && boxed(sizes, p)
            && #[trigger] item_is(on.0, p, b) ==> val(t, s, x, place(mx, p)) == val(
            d,
            sd(b),
            y,
            place(my, p),
        )
}

/// The tags of the values before `v` stand.
#[verifier::opaque]
pub(crate) open(crate) spec fn stand_below(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    v: int,
) -> bool {
    &&& tags.len() == t.values@.len()
    &&& forall|u: int|
        0 <= u < v && u < tags.len() && #[trigger] tags[u] is Some ==> tag_stands(
            t,
            d,
            tags,
            u,
            tags[u]->0,
        )
}

/// The items agree, where the map of the one behind `mx` is that of the other.
proof fn lemma_items_agree(
    (own, x): (PointMap, PointMap),
    mx: Seq<PointMap>,
    (sizes, k): (Seq<u64>, PointMap),
)
    requires
        forall|p: Seq<int>| #[trigger] lin(x, p) == lin(own, place(mx, p)),
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> lin(x, p) == lin(k, p),
    ensures
        forall|p: Seq<int>, b: int| #[trigger]
            item_is(Some(k), p, b) && boxed(sizes, p) ==> item_is(Some(own), place(mx, p), b),
{
    assert forall|p: Seq<int>, b: int| #[trigger]
        item_is(Some(k), p, b) && boxed(sizes, p) implies item_is(Some(own), place(mx, p), b) by {
        assert(lin(x, p) == lin(k, p));
    }
}

/// Whether the items agree: what belongs to all is good for each.
pub(crate) fn item_fits(
    own: &Option<PointMap>,
    mx: &Vec<PointMap>,
    sizes: &Vec<u64>,
    item: &Option<PointMap>,
) -> (r: bool)
    requires
        wide(mx@, sizes@.len() as int),
        own matches Some(l) ==> l.ks@.len() == mx@.len(),
    ensures
        r ==> forall|p: Seq<int>, b: int| #[trigger]
            item_is(*item, p, b) && boxed(sizes@, p) ==> item_is(*own, place(mx@, p), b),
{
    match (own, item) {
        (None, _) => true,
        (Some(l), Some(k)) => match behind(l, mx, sizes.len()) {
            Some(x) => {
                let r = alike_in(&x, k, sizes);
                proof {
                    if r {
                        lemma_items_agree((*l, x), mx@, (sizes@, *k));
                    }
                }
                r
            },
            None => false,
        },
        (Some(_), None) => false,
    }
}

/// What [`same_read`] says at one point.
pub(crate) proof fn lemma_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (y, my): (int, Seq<PointMap>),
    (sizes, on): (Seq<u64>, On),
    (s, sd): (RunInputs, spec_fn(int) -> RunInputs),
    (p, b): (Seq<int>, int),
)
    requires
        same_read((t, d, tags), (x, mx), (y, my), sizes, on),
        together(t, d, tags, s, sd) && boxed(sizes, p) && item_is(on.0, p, b),
        lives(s, d, sd(b), on.1, p),
    ensures
        val(t, s, x, place(mx, p)) == val(d, sd(b), y, place(my, p)),
{
    reveal(same_read);
}

/// **What the tag of `x` names at `mx` is value `y` at `my`**, in every run of the definition. No
/// number of the text is in it.
#[verifier::opaque]
pub(crate) open(crate) spec fn named_read(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (y, my): (int, Seq<PointMap>),
    sizes: Seq<u64>,
) -> bool {
    !tags[x]->0.whose_alone && forall|sb: RunInputs, p: Seq<int>|
        boxed(sizes, p) ==> #[trigger] val(d, sb, y, place(my, p)) == val(
            d,
            sb,
            tags[x]->0.node as int,
            place(tags[x]->0.at@, place(mx, p)),
        )
}

pub(crate) proof fn lemma_named(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    (y, my): (int, Seq<PointMap>),
    sizes: Seq<u64>,
    (sb, p): (RunInputs, Seq<int>),
)
    requires
        named_read((t, d, tags), (x, mx), (y, my), sizes) && boxed(sizes, p),
    ensures
        !tags[x]->0.whose_alone,
        val(d, sb, y, place(my, p)) == val(
            d,
            sb,
            tags[x]->0.node as int,
            place(tags[x]->0.at@, place(mx, p)),
        ),
{
    reveal(named_read);
}

/// The text has as many tags as values, where the first ones stand.
pub(crate) proof fn lemma_as_many(t: ProgramText, d: ProgramText, tags: Seq<Option<Tag>>, v: int)
    requires
        stand_below(t, d, tags, v),
    ensures
        tags.len() == t.values@.len(),
{
    reveal(stand_below);
}

/// The tag of an earlier value stands, and has the lengths that it should.
pub(crate) proof fn lemma_stands_before(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    v: int,
    (x, own): (int, Tag),
)
    requires
        stand_below(t, d, tags, v) && 0 <= x < v && x < tags.len() && tags[x] == Some(own),
    ensures
        tag_stands(t, d, tags, x, own) && well_made(t, d, x, own),
{
    reveal(stand_below);
    reveal(tag_stands);
    assert(tags[x] is Some);
}

/// What is read at `mx` is the item's own, where the two items and the two guards agree.
pub(crate) proof fn lemma_own_found(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    own: Tag,
    (sizes, on): (Seq<u64>, On),
)
    requires
        0 <= x < tags.len() && tags[x] == Some(own),
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> boxed(box_of(t, x), place(mx, p)),
        forall|p: Seq<int>, b: int| #[trigger]
            item_is(on.0, p, b) && boxed(sizes, p) ==> item_is(own.item, place(mx, p), b),
        forall|sb: RunInputs, p: Seq<int>|
            boxed(sizes, p) && #[trigger] allowed(d, sb, on.1, p) ==> allowed(
                d,
                sb,
                own.only,
                place(mx, p),
            ),
    ensures
        own_read((t, d, tags), (x, mx), sizes, on),
{
    reveal(own_read);
    assert forall|p: Seq<int>, b: Whose|
        boxed(sizes, p) && #[trigger] under(on, p, b) && b.d == d implies own_at(
        t,
        tags,
        x,
        place(mx, p),
        b,
    ) by {
        assert(item_is(on.0, p, b.item) && allowed(d, b.run, on.1, p));
        assert(item_is(own.item, place(mx, p), b.item));
        assert(allowed(d, b.run, own.only, place(mx, p)));
    }
}

/// What the tag names at `mx` is value `y` at `its`: behind all moves both are value `n` of the
/// definition, at one place.
pub(crate) proof fn lemma_named_found(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    own: Tag,
    (y, its): (int, Seq<PointMap>),
    (n, m): (int, Seq<PointMap>),
    (named, at): (Seq<PointMap>, Seq<PointMap>),
    sizes: Seq<u64>,
)
    requires
        tags[x] == Some(own) && !own.whose_alone,
        one_element(d, (n, m), (y, its), sizes),
        one_element(d, (n, at), (own.node as int, named), sizes),
        forall|p: Seq<int>| #[trigger] place(named, p) == place(own.at@, place(mx, p)),
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> place(at, p) == place(m, p),
    ensures
        named_read((t, d, tags), (x, mx), (y, its), sizes),
{
    reveal(one_element);
    reveal(named_read);
    assert forall|sb: RunInputs, p: Seq<int>| boxed(sizes, p) implies #[trigger] val(
        d,
        sb,
        y,
        place(its, p),
    ) == val(d, sb, own.node as int, place(own.at@, place(mx, p))) by {
        let o = own.node as int;
        assert(place(own.at@, place(mx, p)) == place(named, p));
        assert(val(d, sb, n, place(at, p)) == val(d, sb, o, place(named, p)));
        assert(val(d, sb, n, place(m, p)) == val(d, sb, y, place(its, p)));
    }
}

/// So value `x` of the text has the number of value `y` of the definition there, for its tag
/// stands.
proof fn lemma_same_found(
    (t, d, tags): (ProgramText, ProgramText, Seq<Option<Tag>>),
    (x, mx): (int, Seq<PointMap>),
    own: Tag,
    (y, its): (int, Seq<PointMap>),
    (sizes, on): (Seq<u64>, On),
)
    requires
        0 <= x < tags.len() && tags[x] == Some(own) && tag_stands(t, d, tags, x, own),
        !own.share && own_read((t, d, tags), (x, mx), sizes, on),
        named_read((t, d, tags), (x, mx), (y, its), sizes),
    ensures
        same_read((t, d, tags), (x, mx), (y, its), sizes, on),
{
    reveal(same_read);
    assert forall|s: RunInputs, sd: spec_fn(int) -> RunInputs, p: Seq<int>, b: int| #[trigger]
        together(t, d, tags, s, sd) && lives(s, d, sd(b), on.1, p) && boxed(sizes, p)
            && #[trigger] item_is(on.0, p, b) implies val(t, s, x, place(mx, p)) == val(
        d,
        sd(b),
        y,
        place(its, p),
    ) by {
        let (q, one) = (place(mx, p), Whose { item: b, d, run: sd(b) });
        assert(under(on, p, one));
        lemma_own_read((t, d, tags), (x, mx), (sizes, on), (p, one));
        assert(is_of(own, q, b));
        assert(holds_in(t, d, s, sd, x, own)) by {
            reveal(tag_stands);
        }
        reveal(holds_in);
        lemma_named((t, d, tags), (x, mx), (y, its), sizes, (sd(b), p));
    }
}

/// **The one question of every rule.**
pub(crate) fn reads_alike(
    (t, d, tags): (&ProgramText, &ProgramText, &Tags),
    Ghost(v): Ghost<int>,
    (x, mx): (usize, &Vec<PointMap>),
    (y, my): (usize, Vec<PointMap>),
    sizes: &Vec<u64>,
    (item, only): (&Option<PointMap>, &Option<TagGuard>),
) -> (r: bool)
    requires
        ordered(*d) && guard_made(*d, *only, sizes@.len() as int),
        x < v <= t.values@.len() && y < d.values@.len(),
        stand_below(*t, *d, tags@, v),
        wide(mx@, sizes@.len() as int) && wide(my@, sizes@.len() as int),
        my@.len() == width_of(*d, y as int),
    ensures
        r ==> same_read((*t, *d, tags@), (x as int, mx@), (y as int, my@), sizes@, (*item, *only)),
        r ==> own_read((*t, *d, tags@), (x as int, mx@), sizes@, (*item, *only)),
        r ==> named_read((*t, *d, tags@), (x as int, mx@), (y as int, my@), sizes@),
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
    if !says_number(own) || own.share || mx.len() != own_width(t, x) {
        return false;
    }
    let of_x = box_with(t, x, &none);
    assert(of_x@ =~= box_of(*t, x as int));
    if !all_stay(mx, sizes, &of_x) || !item_fits(&own.item, mx, sizes, item) || !guard_fits(
        d,
        &own.only,
        mx,
        sizes,
        only,
    ) {
        return false;
    }
    let ghost (of_text, read) = ((*t, *d, tags@), (x as int, mx@));
    proof {
        lemma_own_found(of_text, read, *own, (sizes@, (*item, *only)));
    }
    let ghost its = my@;
    let Some((n, m)) = looked_through(d, y, my, sizes) else {
        return false;
    };
    let Some(at) = all_behind(&own.at, mx, w) else {
        return false;
    };
    // What the tag names may be a move too, which was not looked through before.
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
        lemma_same_found(of_text, read, *own, (y as int, its), (sizes@, (*item, *only)));
    }
    true
}

pub(crate) fn own_width(t: &ProgramText, v: usize) -> (r: usize)
    requires
        v < t.values@.len(),
    ensures
        r == width_of(*t, v as int) || r == 0,
{
    let n = t.values[v].shape.len();
    if n < 1000 {
        n + 1
    } else {
        0
    }
}

/// Maps that give each number of the point give the point.
proof fn lemma_itself(all: Seq<PointMap>)
    requires
        forall|e: int, p: Seq<int>| 0 <= e < all.len() ==> #[trigger] lin(all[e], p) == p[e],
    ensures
        forall|p: Seq<int>| p.len() == all.len() ==> #[trigger] place(all, p) == p,
{
    assert forall|p: Seq<int>| p.len() == all.len() implies #[trigger] place(all, p) == p by {
        assert(place(all, p) =~= p);
    }
}

/// Each point as it is.
pub(crate) fn as_it_is(w: usize) -> (r: Vec<PointMap>)
    ensures
        r@.len() == w && wide(r@, w as int),
        forall|p: Seq<int>| p.len() == w ==> #[trigger] place(r@, p) == p,
{
    let mut all: Vec<PointMap> = Vec::new();
    while all.len() < w
        invariant
            all@.len() <= w && wide(all@, w as int),
            forall|e: int, p: Seq<int>| 0 <= e < all@.len() ==> #[trigger] lin(all@[e], p) == p[e],
        decreases w - all@.len(),
    {
        let n = all.len();
        all.push(number(n, 0, w));
    }
    proof {
        lemma_itself(all@);
    }
    all
}

/// Two guards are one truth value of the definition at one place.
proof fn lemma_one_guard(
    d: ProgramText,
    (own, only): (TagGuard, TagGuard),
    (mx, sizes): (Seq<PointMap>, Seq<u64>),
    (map, other): (Seq<PointMap>, Seq<PointMap>),
    n: int,
    (m, l): (Seq<PointMap>, Seq<PointMap>),
)
    requires
        forall|p: Seq<int>| #[trigger] place(map, p) == place(own.at@, place(mx, p)),
        forall|p: Seq<int>| #[trigger] place(other, p) == place(only.at@, p),
        one_element(d, (n, m), (own.node as int, map), sizes),
        one_element(d, (n, l), (only.node as int, other), sizes),
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> place(m, p) == place(l, p),
    ensures
        forall|sb: RunInputs, p: Seq<int>|
            boxed(sizes, p) ==> #[trigger] allowed(d, sb, Some(only), p) == allowed(
                d,
                sb,
                Some(own),
                place(mx, p),
            ),
{
    reveal(one_element);
    assert forall|sb: RunInputs, p: Seq<int>| boxed(sizes, p) implies #[trigger] allowed(
        d,
        sb,
        Some(only),
        p,
    ) == allowed(d, sb, Some(own), place(mx, p)) by {
        assert(place(map, p) == place(own.at@, place(mx, p)));
        assert(val(d, sb, n, place(m, p)) == val(d, sb, own.node as int, place(map, p)));
        assert(val(d, sb, n, place(l, p)) == val(d, sb, only.node as int, place(other, p)));
    }
}

/// Where the guard `only` is true, the guard of what is read there is: they are one value of the
/// definition at one place.
pub(crate) fn guard_fits(
    d: &ProgramText,
    own: &Option<TagGuard>,
    mx: &Vec<PointMap>,
    sizes: &Vec<u64>,
    only: &Option<TagGuard>,
) -> (r: bool)
    requires
        ordered(*d) && wide(mx@, sizes@.len() as int),
        guard_made(*d, *own, mx@.len() as int) && guard_made(*d, *only, sizes@.len() as int),
    ensures
        r ==> forall|sb: RunInputs, p: Seq<int>|
            boxed(sizes@, p) && #[trigger] allowed(*d, sb, *only, p) ==> allowed(
                *d,
                sb,
                *own,
                place(mx@, p),
            ),
        r && *own is Some ==> *only is Some && forall|sb: RunInputs, p: Seq<int>|
            boxed(sizes@, p) ==> #[trigger] allowed(*d, sb, *only, p) == allowed(
                *d,
                sb,
                *own,
                place(mx@, p),
            ),
{
    let Some(u) = own else {
        return true;
    };
    let Some(o) = only else {
        return false;
    };
    let w = sizes.len();
    let Some(at) = all_behind(&u.at, mx, w) else {
        return false;
    };
    let its = copied(&o.at, Ghost(w as int));
    let ghost (map, other) = (at@, its@);
    let (Some((n, m)), Some((k, l))) = (
        looked_through(d, u.node, at, sizes),
        looked_through(d, o.node, its, sizes),
    ) else {
        return false;
    };
    if n != k || !all_alike_in(&m, &l, sizes) {
        return false;
    }
    proof {
        lemma_one_guard(*d, (*u, *o), (mx@, sizes@), (map, other), n as int, (m@, l@));
    }
    true
}

} // verus!
