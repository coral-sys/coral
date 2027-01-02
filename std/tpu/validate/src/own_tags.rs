//! **The tags of one launch, in a text of many.** A launch is one call of an operator. A text may
//! have the lines of several, and a launch has tags for its own alone, and for what it is given. So
//! only those are kept and walked. What they say is the whole list all the same, with a place for
//! each value of the text (`Tags::view`), and the statements speak of that list.
use crate::linear::PointMap;
use crate::tags::{TagGuard, Tag};
use vstd::prelude::*;

verus! {

/// A tag or none for each value of the text. For a value that is named twice the first counts:
/// `own` before `before`.
pub struct Tags {
    /// How many values the text has.
    pub long: usize,
    /// Where the launch's own lines begin.
    pub from: usize,
    /// A tag or none for each of its lines, in order.
    pub own: Vec<Option<Tag>>,
    /// The tags of the values that it is given and that stand outside its lines.
    pub before: Vec<(usize, Tag)>,
}

/// The tag that the list has for value `v`, from place `k` on.
spec fn named_from(all: Seq<(usize, Tag)>, k: int, v: int) -> Option<Tag>
    decreases all.len() - k,
{
    if k < 0 || k >= all.len() {
        None
    } else if all[k].0 == v {
        Some(all[k].1)
    } else {
        named_from(all, k + 1, v)
    }
}

/// A value that the list does not name has no tag in it.
proof fn lemma_not_named(all: Seq<(usize, Tag)>, k: int, v: int)
    requires
        0 <= k && forall|j: int| k <= j < all.len() ==> (#[trigger] all[j]).0 != v,
    ensures
        named_from(all, k, v) is None,
    decreases all.len() - k,
{
    if k < all.len() {
        lemma_not_named(all, k + 1, v);
    }
}

impl View for Tags {
    type V = Seq<Option<Tag>>;

    closed spec fn view(&self) -> Seq<Option<Tag>> {
        Seq::new(
            self.long as nat,
            |v: int|
                if self.from <= v < self.from + self.own@.len() {
                    self.own@[v - self.from]
                } else {
                    named_from(self.before@, 0, v)
                },
        )
    }
}

/// Where neither the launch's own lines nor what it is given have a value, there is no tag.
proof fn lemma_none_between(s: Tags, v: int, best: int)
    requires
        0 <= v && best <= s.long,
        s.own@.len() == 0 || best <= s.from || v >= s.from + s.own@.len(),
        forall|j: int|
            0 <= j < s.before@.len() ==> (#[trigger] s.before@[j]).0 < v || s.before@[j].0 >= best,
    ensures
        forall|u: int| v <= u < best ==> #[trigger] s@[u] is None,
{
    assert forall|u: int| v <= u < best implies #[trigger] s@[u] is None by {
        lemma_not_named(s.before@, 0, u);
    }
}

impl Tags {
    /// The tags of a text whose lines are all the launch's own.
    pub fn whole(own: Vec<Option<Tag>>) -> (r: Tags)
        ensures
            r@ == own@,
    {
        let r = Tags { long: own.len(), from: 0, own, before: Vec::new() };
        assert(r@ =~= own@);
        r
    }

    /// How many values the text has.
    #[allow(clippy::len_without_is_empty, reason = "a text with no value has no tags to ask for")]
    pub fn len(&self) -> (r: usize)
        ensures
            r == self@.len(),
    {
        self.long
    }

    /// **The next value of which the launch speaks**, from `v` on: a line of its own, with a tag or
    /// none, or one that it is given. So a walk over what has a tag costs the launch's lines, and
    /// not the text's.
    pub fn next(&self, v: usize) -> (r: usize)
        requires
            v <= self@.len(),
        ensures
            v <= r <= self@.len(),
            forall|u: int| v <= u < r ==> #[trigger] self@[u] is None,
    {
        if v >= self.long || v >= self.from && v - self.from < self.own.len() {
            return v;
        }
        let mut best = self.long;
        if v < self.from && self.from < best && self.own.len() > 0 {
            best = self.from;
        }
        let mut k: usize = 0;
        while k < self.before.len()
            invariant
                k <= self.before@.len() && v <= best <= self.long,
                self.own@.len() == 0 || best <= self.from || v >= self.from + self.own@.len(),
                forall|j: int|
                    0 <= j < k ==> (#[trigger] self.before@[j]).0 < v || self.before@[j].0 >= best,
            decreases self.before@.len() - k,
        {
            let u = self.before[k].0;
            if v <= u && u < best {
                best = u;
            }
            k += 1;
        }
        proof {
            lemma_none_between(*self, v as int, best as int);
        }
        best
    }

    /// The tag of value `v`.
    pub fn of(&self, v: usize) -> (r: Option<&Tag>)
        requires
            v < self@.len(),
        ensures
            r matches Some(g) ==> self@[v as int] == Some(*g),
            r is None ==> self@[v as int] is None,
    {
        if v >= self.from && v - self.from < self.own.len() {
            return self.own[v - self.from].as_ref();
        }
        let mut k: usize = 0;
        while k < self.before.len()
            invariant
                k <= self.before@.len() && v < self@.len(),
                !(self.from <= v < self.from + self.own@.len()),
                self@[v as int] == named_from(self.before@, k as int, v as int),
            decreases self.before@.len() - k,
        {
            if self.before[k].0 == v {
                return Some(&self.before[k].1);
            }
            k += 1;
        }
        None
    }
}

/// The two maps are one, by what stands in them.
#[verifier::opaque]
pub open spec fn is_map_again(a: PointMap, b: PointMap) -> bool {
    a.base == b.base && a.ks@ == b.ks@
}

/// Each of the one is that of the other.
#[verifier::opaque]
pub open spec fn are_maps_again(a: Seq<PointMap>, b: Seq<PointMap>) -> bool {
    a.len() == b.len() && forall|k: int| 0 <= k < a.len() ==> is_map_again(#[trigger] a[k], b[k])
}

/// The two tags say one thing, by what stands in them.
#[verifier::opaque]
pub open spec fn is_again(a: Tag, b: Tag) -> bool {
    &&& a.node == b.node && a.share == b.share && a.given == b.given && a.whose_alone
        == b.whose_alone && are_maps_again(a.at@, b.at@)
    &&& match (a.only, b.only) {
        (Some(x), Some(y)) => x.node == y.node && are_maps_again(x.at@, y.at@),
        (None, None) => true,
        _ => false,
    }
    &&& match (a.item, b.item) {
        (Some(x), Some(y)) => is_map_again(x, y),
        (None, None) => true,
        _ => false,
    }
}

/// **`some` are the tags of the values before `k` alone.**
#[verifier::opaque]
pub open spec fn is_front(some: Seq<Option<Tag>>, tags: Seq<Option<Tag>>, k: int) -> bool {
    some.len() == tags.len() && forall|v: int|
        0 <= v < tags.len() ==> match #[trigger] some[v] {
            Some(g) => v < k && tags[v] is Some && is_again(g, tags[v]->0),
            None => v < k ==> tags[v] is None,
        }
}

fn map_again(l: &PointMap) -> (r: PointMap)
    ensures
        is_map_again(r, *l),
{
    let mut ks: Vec<i64> = Vec::new();
    while ks.len() < l.ks.len()
        invariant
            ks@.len() <= l.ks@.len() && forall|k: int| 0 <= k < ks@.len() ==> ks@[k] == l.ks@[k],
        decreases l.ks@.len() - ks@.len(),
    {
        ks.push(l.ks[ks.len()]);
    }
    proof {
        reveal(is_map_again);
        assert(ks@ =~= l.ks@);
    }
    PointMap { base: l.base, ks }
}

fn maps_again(all: &Vec<PointMap>) -> (r: Vec<PointMap>)
    ensures
        are_maps_again(r@, all@),
{
    let mut at: Vec<PointMap> = Vec::new();
    while at.len() < all.len()
        invariant
            at@.len() <= all@.len(),
            forall|k: int| 0 <= k < at@.len() ==> is_map_again(#[trigger] at@[k], all@[k]),
        decreases all@.len() - at@.len(),
    {
        at.push(map_again(&all[at.len()]));
    }
    proof {
        reveal(are_maps_again);
    }
    at
}

/// The same tag once more.
fn tag_again(g: &Tag) -> (r: Tag)
    ensures
        is_again(r, *g),
{
    let at = maps_again(&g.at);
    let item = match &g.item {
        Some(l) => Some(map_again(l)),
        None => None,
    };
    let only = match &g.only {
        Some(u) => Some(TagGuard { node: u.node, at: maps_again(&u.at) }),
        None => None,
    };
    proof {
        reveal(is_again);
    }
    Tag { node: g.node, item, at, share: g.share, only, given: g.given, whose_alone: g.whose_alone }
}

/// The second list has the first one's tags at the same places, but a value from `k` on is named
/// by no number of the text.
spec fn are_named_before(a: Seq<(usize, Tag)>, b: Seq<(usize, Tag)>, k: int, long: int) -> bool {
    a.len() == b.len() && forall|n: int|
        0 <= n < a.len() ==> is_again((#[trigger] b[n]).1, a[n].1) && b[n].0 == if a[n].0 < k {
            a[n].0 as int
        } else {
            long
        }
}

proof fn lemma_named_before(
    (a, b): (Seq<(usize, Tag)>, Seq<(usize, Tag)>),
    (k, long): (int, int),
    n: int,
    v: int,
)
    requires
        are_named_before(a, b, k, long) && k <= long && 0 <= v < long && 0 <= n,
    ensures
        match named_from(b, n, v) {
            Some(g) => v < k && named_from(a, n, v) is Some && is_again(g, named_from(a, n, v)->0),
            None => v < k ==> named_from(a, n, v) is None,
        },
    decreases a.len() - n,
{
    if n < a.len() {
        assert(is_again(b[n].1, a[n].1));
        lemma_named_before((a, b), (k, long), n + 1, v);
    }
}

/// The second has the tags of the first before `k`, its own and the given ones, and no other.
proof fn lemma_below(s: Tags, r: Tags, k: int)
    requires
        0 <= k <= s@.len() && r.long == s.long && r.from == s.from,
        r.own@.len() <= s.own@.len(),
        r.own@.len() == 0 || s.from + r.own@.len() <= k,
        r.own@.len() == s.own@.len() || k <= s.from + r.own@.len(),
        forall|j: int|
            0 <= j < r.own@.len() ==> match #[trigger] r.own@[j] {
                Some(g) => s.own@[j] is Some && is_again(g, s.own@[j]->0),
                None => s.own@[j] is None,
            },
        are_named_before(s.before@, r.before@, k, s.long as int),
    ensures
        is_front(r@, s@, k),
{
    reveal(is_front);
    assert forall|v: int| 0 <= v < s@.len() implies match #[trigger] r@[v] {
        Some(g) => v < k && s@[v] is Some && is_again(g, s@[v]->0),
        None => v < k ==> s@[v] is None,
    } by {
        lemma_named_before((s.before@, r.before@), (k, s.long as int), 0, v);
        if s.from <= v < s.from + r.own@.len() {
            assert(r@[v] == r.own@[v - s.from]);
        }
    }
}

impl Tags {
    /// The tags of the values before `k` alone.
    pub fn below(&self, k: usize) -> (r: Tags)
        requires
            k <= self@.len(),
        ensures
            is_front(r@, self@, k as int),
    {
        let room = k.saturating_sub(self.from);
        let mut own: Vec<Option<Tag>> = Vec::new();
        while own.len() < self.own.len() && own.len() < room
            invariant
                own@.len() <= self.own@.len() && own@.len() <= room,
                forall|j: int|
                    0 <= j < own@.len() ==> match #[trigger] own@[j] {
                        Some(g) => self.own@[j] is Some && is_again(g, self.own@[j]->0),
                        None => self.own@[j] is None,
                    },
            decreases self.own@.len() - own@.len(),
        {
            let one = match &self.own[own.len()] {
                Some(g) => Some(tag_again(g)),
                None => None,
            };
            own.push(one);
        }
        let mut before: Vec<(usize, Tag)> = Vec::new();
        while before.len() < self.before.len()
            invariant
                before@.len() <= self.before@.len(),
                forall|n: int|
                    0 <= n < before@.len() ==> is_again(
                        (#[trigger] before@[n]).1,
                        self.before@[n].1,
                    ) && before@[n].0 == if self.before@[n].0 < k {
                        self.before@[n].0
                    } else {
                        self.long
                    },
            decreases self.before@.len() - before@.len(),
        {
            let (v, g) = &self.before[before.len()];
            let at = if *v < k {
                *v
            } else {
                self.long
            };
            before.push((at, tag_again(g)));
        }
        let r = Tags { long: self.long, from: self.from, own, before };
        proof {
            lemma_below(*self, r, k as int);
        }
        r
    }
}

/// **`some` are the tags of the values that are kept**, and of no others.
#[verifier::opaque]
pub open spec fn are_kept(some: Seq<Option<Tag>>, tags: Seq<Option<Tag>>, keep: Seq<bool>) -> bool {
    some.len() == tags.len() == keep.len() && forall|v: int|
        0 <= v < tags.len() ==> match #[trigger] some[v] {
            Some(g) => keep[v] && tags[v] is Some && is_again(g, tags[v]->0),
            None => keep[v] ==> tags[v] is None,
        }
}

/// The second list has the first one's tags at the same places, but a value that is not kept is
/// named by no number of the text.
spec fn are_kept_before(a: Seq<(usize, Tag)>, b: Seq<(usize, Tag)>, keep: Seq<bool>) -> bool {
    a.len() == b.len() && forall|n: int|
        0 <= n < a.len() ==> is_again((#[trigger] b[n]).1, a[n].1) && b[n].0 == if a[n].0
            < keep.len() && keep[a[n].0 as int] {
            a[n].0 as int
        } else {
            keep.len() as int
        }
}

proof fn lemma_kept_before(
    (a, b): (Seq<(usize, Tag)>, Seq<(usize, Tag)>),
    keep: Seq<bool>,
    n: int,
    v: int,
)
    requires
        are_kept_before(a, b, keep) && 0 <= v < keep.len() && 0 <= n,
    ensures
        match named_from(b, n, v) {
            Some(g) => keep[v] && named_from(a, n, v) is Some && is_again(
                g,
                named_from(a, n, v)->0,
            ),
            None => keep[v] ==> named_from(a, n, v) is None,
        },
    decreases a.len() - n,
{
    if n < a.len() {
        assert(is_again(b[n].1, a[n].1));
        lemma_kept_before((a, b), keep, n + 1, v);
    }
}

/// The second has the tags of the first that are kept, its own and the given ones, and no other.
proof fn lemma_kept(s: Tags, r: Tags, keep: Seq<bool>)
    requires
        keep.len() == s@.len() && r.long == s.long && r.from == s.from,
        r.own@.len() == s.own@.len(),
        forall|j: int|
            0 <= j < r.own@.len() && s.from + j < s.long ==> match #[trigger] r.own@[j] {
                Some(g) => keep[s.from + j] && s.own@[j] is Some && is_again(g, s.own@[j]->0),
                None => keep[s.from + j] ==> s.own@[j] is None,
            },
        are_kept_before(s.before@, r.before@, keep),
    ensures
        are_kept(r@, s@, keep),
{
    reveal(are_kept);
    assert forall|v: int| 0 <= v < s@.len() implies match #[trigger] r@[v] {
        Some(g) => keep[v] && s@[v] is Some && is_again(g, s@[v]->0),
        None => keep[v] ==> s@[v] is None,
    } by {
        lemma_kept_before((s.before@, r.before@), keep, 0, v);
        if s.from <= v < s.from + r.own@.len() {
            assert(r@[v] == r.own@[v - s.from]);
        }
    }
}

impl Tags {
    /// The tags of the values that are kept alone.
    pub fn kept(&self, keep: &Vec<bool>) -> (r: Tags)
        requires
            keep@.len() == self@.len(),
        ensures
            are_kept(r@, self@, keep@),
    {
        let mut own: Vec<Option<Tag>> = Vec::new();
        while own.len() < self.own.len()
            invariant
                own@.len() <= self.own@.len() && keep@.len() == self.long,
                forall|j: int|
                    0 <= j < own@.len() && self.from + j < self.long ==> match #[trigger] own@[j] {
                        Some(g) => keep@[self.from + j] && self.own@[j] is Some && is_again(
                            g,
                            self.own@[j]->0,
                        ),
                        None => keep@[self.from + j] ==> self.own@[j] is None,
                    },
            decreases self.own@.len() - own@.len(),
        {
            let j = own.len();
            let yes = self.from < keep.len() && j < keep.len() - self.from && keep[self.from + j];
            let one = match &self.own[j] {
                Some(g) if yes => Some(tag_again(g)),
                _ => None,
            };
            own.push(one);
        }
        let mut before: Vec<(usize, Tag)> = Vec::new();
        while before.len() < self.before.len()
            invariant
                before@.len() <= self.before@.len() && keep@.len() == self.long,
                forall|n: int|
                    0 <= n < before@.len() ==> is_again(
                        (#[trigger] before@[n]).1,
                        self.before@[n].1,
                    ) && before@[n].0 == if self.before@[n].0 < self.long
                        && keep@[self.before@[n].0 as int] {
                        self.before@[n].0
                    } else {
                        self.long
                    },
            decreases self.before@.len() - before@.len(),
        {
            let (v, g) = &self.before[before.len()];
            let at = if *v < self.long && keep[*v] {
                *v
            } else {
                self.long
            };
            before.push((at, tag_again(g)));
        }
        let r = Tags { long: self.long, from: self.from, own, before };
        proof {
            lemma_kept(*self, r, keep@);
        }
        r
    }
}

} // verus!
