//! **Linear maps between places.** A point of a value is the chip, then the place: one list of
//! whole numbers. Each line that moves elements reads its operand at a linear map of the point.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// `base + ks[0] * p[0] + ks[1] * p[1] + ..`
#[derive(Clone)]
pub struct PointMap {
    /// What is added.
    pub base: i64,
    /// A factor for each number of the point.
    pub ks: Vec<i64>,
}

pub(crate) open(crate) spec fn sum_to(ks: Seq<i64>, p: Seq<int>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        sum_to(ks, p, (n - 1) as nat) + ks[n - 1] * p[n - 1]
    }
}

pub(crate) open(crate) spec fn lin(l: PointMap, p: Seq<int>) -> int {
    l.base + sum_to(l.ks@, p, l.ks@.len())
}

/// The place that a list of them names.
pub(crate) open(crate) spec fn place(m: Seq<PointMap>, p: Seq<int>) -> Seq<int> {
    Seq::new(m.len(), |d: int| lin(m[d], p))
}

/// Each of them is a map of points with `w` numbers.
pub(crate) open(crate) spec fn wide(m: Seq<PointMap>, w: int) -> bool {
    forall|d: int| 0 <= d < m.len() ==> (#[trigger] m[d]).ks@.len() == w
}

proof fn lemma_scaled(a: Seq<i64>, k: int, b: Seq<i64>, r: Seq<i64>, p: Seq<int>, n: nat)
    requires
        n <= a.len() && n <= b.len() && n <= r.len(),
        forall|d: int| 0 <= d < n ==> #[trigger] r[d] == a[d] + k * b[d],
    ensures
        sum_to(r, p, n) == sum_to(a, p, n) + k * sum_to(b, p, n),
    decreases n,
{
    if n > 0 {
        let m = (n - 1) as nat;
        lemma_scaled(a, k, b, r, p, m);
        assert(r[n - 1] == a[n - 1] + k * b[n - 1]);
        let (x, y, q) = (a[n - 1] as int, b[n - 1] as int, p[n - 1]);
        let s = sum_to(b, p, m);
        lemma_mul_is_distributive_add_other_way(q, x, k * y);
        lemma_mul_is_associative(k, y, q);
        lemma_mul_is_distributive_add(k, s, y * q);
    }
}

proof fn lemma_zeros(ks: Seq<i64>, p: Seq<int>, n: nat)
    requires
        n <= ks.len(),
        forall|d: int| 0 <= d < n ==> #[trigger] ks[d] == 0,
    ensures
        sum_to(ks, p, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_zeros(ks, p, (n - 1) as nat);
        assert(ks[n - 1] == 0);
        assert(0 * p[n - 1] == 0);
    }
}

proof fn lemma_unit(ks: Seq<i64>, p: Seq<int>, at: int, n: nat)
    requires
        n <= ks.len(),
        forall|d: int|
            0 <= d < n ==> #[trigger] ks[d] == (if d == at {
                1int
            } else {
                0int
            }),
    ensures
        sum_to(ks, p, n) == (if 0 <= at < n {
            p[at]
        } else {
            0
        }),
    decreases n,
{
    if n > 0 {
        lemma_unit(ks, p, at, (n - 1) as nat);
        assert(ks[n - 1] == (if n - 1 == at {
            1int
        } else {
            0int
        }));
        assert(1 * p[n - 1] == p[n - 1]);
        assert(0 * p[n - 1] == 0);
    }
}

/// A map without factors is its base.
proof fn lemma_only_a_base(r: PointMap)
    requires
        forall|d: int| 0 <= d < r.ks@.len() ==> #[trigger] r.ks@[d] == 0,
    ensures
        forall|p: Seq<int>| #[trigger] lin(r, p) == r.base,
{
    assert forall|p: Seq<int>| #[trigger] lin(r, p) == r.base by {
        lemma_zeros(r.ks@, p, r.ks@.len());
    }
}

/// A plain number.
pub(crate) fn constant(base: i64, w: usize) -> (r: PointMap)
    ensures
        r.ks@.len() == w,
        forall|p: Seq<int>| #[trigger] lin(r, p) == base,
{
    let mut ks: Vec<i64> = Vec::new();
    while ks.len() < w
        invariant
            ks@.len() <= w,
            forall|d: int| 0 <= d < ks@.len() ==> #[trigger] ks@[d] == 0,
        decreases w - ks@.len(),
    {
        ks.push(0);
    }
    let r = PointMap { base, ks };
    proof {
        lemma_only_a_base(r);
    }
    r
}

/// A map with the one factor 1 is that number of the point and its base.
proof fn lemma_only_one_factor(r: PointMap, at: int)
    requires
        0 <= at < r.ks@.len(),
        forall|d: int|
            0 <= d < r.ks@.len() ==> #[trigger] r.ks@[d] == (if d == at {
                1int
            } else {
                0int
            }),
    ensures
        forall|p: Seq<int>| #[trigger] lin(r, p) == p[at] + r.base,
{
    assert forall|p: Seq<int>| #[trigger] lin(r, p) == p[at] + r.base by {
        lemma_unit(r.ks@, p, at, r.ks@.len());
    }
}

/// Number `at` of the point, and `base` more.
pub(crate) fn number(at: usize, base: i64, w: usize) -> (r: PointMap)
    requires
        at < w,
    ensures
        r.ks@.len() == w,
        forall|p: Seq<int>| #[trigger] lin(r, p) == p[at as int] + base,
{
    let mut ks: Vec<i64> = Vec::new();
    while ks.len() < w
        invariant
            ks@.len() <= w,
            forall|d: int|
                0 <= d < ks@.len() ==> #[trigger] ks@[d] == (if d == at {
                    1int
                } else {
                    0int
                }),
        decreases w - ks@.len(),
    {
        if ks.len() == at {
            ks.push(1);
        } else {
            ks.push(0);
        }
    }
    let r = PointMap { base, ks };
    proof {
        lemma_only_one_factor(r, at as int);
    }
    r
}

/// The map with the scaled factors added is the scaled map added.
proof fn lemma_scaled_map(a: PointMap, k: int, b: PointMap, x: PointMap)
    requires
        a.ks@.len() == b.ks@.len() == x.ks@.len() && x.base == a.base + k * b.base,
        forall|e: int| 0 <= e < x.ks@.len() ==> #[trigger] x.ks@[e] == a.ks@[e] + k * b.ks@[e],
    ensures
        forall|p: Seq<int>| #[trigger] lin(x, p) == lin(a, p) + k * lin(b, p),
{
    assert forall|p: Seq<int>| #[trigger] lin(x, p) == lin(a, p) + k * lin(b, p) by {
        lemma_scaled(a.ks@, k, b.ks@, x.ks@, p, a.ks@.len());
        lemma_mul_is_distributive_add(k, b.base as int, sum_to(b.ks@, p, b.ks@.len()));
    }
}

/// `a + k * b`, or none if a number grows too large.
pub(crate) fn add_scaled(a: &PointMap, k: i64, b: &PointMap) -> (r: Option<PointMap>)
    requires
        a.ks@.len() == b.ks@.len(),
    ensures
        r matches Some(x) ==> x.ks@.len() == a.ks@.len() && forall|p: Seq<int>| #[trigger]
            lin(x, p) == lin(*a, p) + k * lin(*b, p),
{
    let base = a.base.checked_add(k.checked_mul(b.base)?)?;
    let mut ks: Vec<i64> = Vec::new();
    let mut d: usize = 0;
    while d < a.ks.len()
        invariant
            d <= a.ks@.len() && a.ks@.len() == b.ks@.len() && ks@.len() == d,
            forall|e: int| 0 <= e < d ==> #[trigger] ks@[e] == a.ks@[e] + k * b.ks@[e],
        decreases a.ks@.len() - d,
    {
        ks.push(a.ks[d].checked_add(k.checked_mul(b.ks[d])?)?);
        d += 1;
    }
    let x = PointMap { base, ks };
    proof {
        lemma_scaled_map(*a, k as int, *b, x);
    }
    Some(x)
}

/// One number of the place more.
proof fn lemma_one_further(
    (all, next): (PointMap, PointMap),
    (l, m): (PointMap, Seq<PointMap>),
    d: int,
)
    requires
        0 <= d < m.len(),
        forall|p: Seq<int>| #[trigger] lin(all, p) == l.base + sum_to(l.ks@, place(m, p), d as nat),
        forall|p: Seq<int>| #[trigger] lin(next, p) == lin(all, p) + l.ks@[d] * lin(m[d], p),
    ensures
        forall|p: Seq<int>| #[trigger]
            lin(next, p) == l.base + sum_to(l.ks@, place(m, p), (d + 1) as nat),
{
    assert forall|p: Seq<int>| #[trigger]
        lin(next, p) == l.base + sum_to(l.ks@, place(m, p), (d + 1) as nat) by {
        assert(lin(all, p) == l.base + sum_to(l.ks@, place(m, p), d as nat));
        assert(place(m, p)[d] == lin(m[d], p));
    }
}

/// `l` behind the map `m`.
pub(crate) fn behind(l: &PointMap, m: &Vec<PointMap>, w: usize) -> (r: Option<PointMap>)
    requires
        l.ks@.len() == m@.len() && wide(m@, w as int),
    ensures
        r matches Some(x) ==> x.ks@.len() == w && forall|p: Seq<int>| #[trigger]
            lin(x, p) == lin(*l, place(m@, p)),
{
    let mut all = constant(l.base, w);
    let mut d: usize = 0;
    while d < m.len()
        invariant
            d <= m@.len() && l.ks@.len() == m@.len() && wide(m@, w as int) && all.ks@.len() == w,
            forall|p: Seq<int>| #[trigger]
                lin(all, p) == l.base + sum_to(l.ks@, place(m@, p), d as nat),
        decreases m@.len() - d,
    {
        assert(m@[d as int].ks@.len() == w);
        let next = add_scaled(&all, l.ks[d], &m[d])?;
        proof {
            lemma_one_further((all, next), (*l, m@), d as int);
        }
        all = next;
        d += 1;
    }
    Some(all)
}

/// Maps that are each that of `ls` behind `m` name the place that the two name.
proof fn lemma_places_behind(all: Seq<PointMap>, ls: Seq<PointMap>, m: Seq<PointMap>)
    requires
        all.len() == ls.len(),
        forall|e: int, p: Seq<int>|
            0 <= e < ls.len() ==> #[trigger] lin(all[e], p) == lin(ls[e], place(m, p)),
    ensures
        forall|p: Seq<int>| #[trigger] place(all, p) == place(ls, place(m, p)),
{
    assert forall|p: Seq<int>| #[trigger] place(all, p) == place(ls, place(m, p)) by {
        assert(place(all, p) =~= place(ls, place(m, p)));
    }
}

/// One map behind another.
pub(crate) fn all_behind(ls: &Vec<PointMap>, m: &Vec<PointMap>, w: usize) -> (r: Option<
    Vec<PointMap>,
>)
    requires
        wide(ls@, m@.len() as int) && wide(m@, w as int),
    ensures
        r matches Some(x) ==> x@.len() == ls@.len() && wide(x@, w as int) && forall|p: Seq<int>|
         #[trigger]
            place(x@, p) == place(ls@, place(m@, p)),
{
    let mut all: Vec<PointMap> = Vec::new();
    let mut d: usize = 0;
    while d < ls.len()
        invariant
            d <= ls@.len() && all@.len() == d && wide(ls@, m@.len() as int) && wide(m@, w as int),
            wide(all@, w as int),
            forall|e: int, p: Seq<int>|
                0 <= e < d ==> #[trigger] lin(all@[e], p) == lin(ls@[e], place(m@, p)),
        decreases ls@.len() - d,
    {
        assert(ls@[d as int].ks@.len() == m@.len());
        let one = behind(&ls[d], m, w)?;
        all.push(one);
        d += 1;
    }
    proof {
        lemma_places_behind(all@, ls@, m@);
    }
    Some(all)
}

/// The two are one map, number for number.
pub(crate) fn alike(a: &PointMap, b: &PointMap) -> (r: bool)
    ensures
        r ==> a.ks@ == b.ks@ && a.base == b.base && forall|p: Seq<int>| #[trigger]
            lin(*a, p) == lin(*b, p),
{
    if a.base != b.base || a.ks.len() != b.ks.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < a.ks.len()
        invariant
            d <= a.ks@.len() && a.ks@.len() == b.ks@.len(),
            forall|e: int| 0 <= e < d ==> a.ks@[e] == b.ks@[e],
        decreases a.ks@.len() - d,
    {
        if a.ks[d] != b.ks[d] {
            return false;
        }
        d += 1;
    }
    assert(a.ks@ =~= b.ks@);
    true
}

// ---------------------------------------------------------------- Inside a box
/// Each number of the point is below its length.
pub(crate) open(crate) spec fn boxed(sizes: Seq<u64>, p: Seq<int>) -> bool {
    p.len() == sizes.len() && forall|d: int| 0 <= d < p.len() ==> 0 <= #[trigger] p[d] < sizes[d]
}

/// The two maps differ at most where the box has the length 1.
proof fn lemma_alike_in(a: Seq<i64>, b: Seq<i64>, sizes: Seq<u64>, p: Seq<int>, n: nat)
    requires
        n <= a.len() && a.len() == b.len() && a.len() == sizes.len() && boxed(sizes, p),
        forall|d: int| 0 <= d < a.len() ==> #[trigger] a[d] == b[d] || sizes[d] == 1,
    ensures
        sum_to(a, p, n) == sum_to(b, p, n),
    decreases n,
{
    if n > 0 {
        lemma_alike_in(a, b, sizes, p, (n - 1) as nat);
        assert(a[n - 1] == b[n - 1] || sizes[n - 1] == 1);
        assert(0 <= p[n - 1] < sizes[n - 1]);
        if sizes[n - 1] == 1 {
            assert(a[n - 1] * 0 == 0 && b[n - 1] * 0 == 0);
        }
    }
}

/// Two such maps are one everywhere in the box.
proof fn lemma_one_in_the_box(a: PointMap, b: PointMap, sizes: Seq<u64>)
    requires
        a.base == b.base && a.ks@.len() == b.ks@.len() && a.ks@.len() == sizes.len(),
        forall|e: int| 0 <= e < a.ks@.len() ==> #[trigger] a.ks@[e] == b.ks@[e] || sizes[e] == 1,
    ensures
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> lin(a, p) == lin(b, p),
{
    assert forall|p: Seq<int>| #[trigger] boxed(sizes, p) implies lin(a, p) == lin(b, p) by {
        lemma_alike_in(a.ks@, b.ks@, sizes, p, a.ks@.len());
    }
}

/// **The two are one map in the box.** Where its length is 1 the place is 0, so the factor there
/// does not count: a broadcast has 0 and a tag may have 1.
pub(crate) fn alike_in(a: &PointMap, b: &PointMap, sizes: &Vec<u64>) -> (r: bool)
    ensures
        r ==> forall|p: Seq<int>| #[trigger] boxed(sizes@, p) ==> lin(*a, p) == lin(*b, p),
{
    if a.base != b.base || a.ks.len() != b.ks.len() || a.ks.len() != sizes.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < a.ks.len()
        invariant
            d <= a.ks@.len() && a.ks@.len() == b.ks@.len() && a.ks@.len() == sizes@.len(),
            forall|e: int| 0 <= e < d ==> #[trigger] a.ks@[e] == b.ks@[e] || sizes@[e] == 1,
        decreases a.ks@.len() - d,
    {
        if a.ks[d] != b.ks[d] && sizes[d] != 1 {
            return false;
        }
        d += 1;
    }
    proof {
        lemma_one_in_the_box(*a, *b, sizes@);
    }
    true
}

/// So are two lists of such maps.
proof fn lemma_all_one_in_the_box(a: Seq<PointMap>, b: Seq<PointMap>, sizes: Seq<u64>)
    requires
        a.len() == b.len(),
        forall|e: int, p: Seq<int>|
            0 <= e < a.len() && #[trigger] boxed(sizes, p) ==> #[trigger] lin(a[e], p) == lin(
                b[e],
                p,
            ),
    ensures
        forall|p: Seq<int>| #[trigger] boxed(sizes, p) ==> place(a, p) == place(b, p),
{
    assert forall|p: Seq<int>| #[trigger] boxed(sizes, p) implies place(a, p) == place(b, p) by {
        assert(place(a, p) =~= place(b, p));
    }
}

/// Whether two lists of maps name the same place everywhere in the box.
pub(crate) fn all_alike_in(a: &Vec<PointMap>, b: &Vec<PointMap>, sizes: &Vec<u64>) -> (r: bool)
    ensures
        r ==> a@.len() == b@.len() && forall|p: Seq<int>| #[trigger]
            boxed(sizes@, p) ==> place(a@, p) == place(b@, p),
{
    if a.len() != b.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < a.len()
        invariant
            d <= a@.len() && a@.len() == b@.len(),
            forall|e: int, p: Seq<int>|
                0 <= e < d && #[trigger] boxed(sizes@, p) ==> #[trigger] lin(a@[e], p) == lin(
                    b@[e],
                    p,
                ),
        decreases a@.len() - d,
    {
        if !alike_in(&a[d], &b[d], sizes) {
            return false;
        }
        d += 1;
    }
    proof {
        lemma_all_one_in_the_box(a@, b@, sizes@);
    }
    true
}

/// No point is in a box with a length of 0.
proof fn lemma_not_in_it(sizes: Seq<u64>, d: int, p: Seq<int>)
    requires
        0 <= d < sizes.len() && sizes[d] == 0,
    ensures
        !boxed(sizes, p),
{
    if p.len() == sizes.len() {
        let x = p[d];
        assert(!(0 <= x < sizes[d]));
    }
}

/// A box with a length of 0 has no point.
proof fn lemma_no_point(sizes: Seq<u64>, d: int)
    requires
        0 <= d < sizes.len() && sizes[d] == 0,
    ensures
        forall|p: Seq<int>| !#[trigger] boxed(sizes, p),
{
    assert forall|p: Seq<int>| !#[trigger] boxed(sizes, p) by {
        lemma_not_in_it(sizes, d, p);
    }
}

/// A factor times a number below the length lies between 0 and the factor times the last one.
proof fn lemma_between_ends(k: int, x: int, last: int)
    requires
        0 <= x <= last,
    ensures
        k >= 0 ==> 0 <= k * x <= k * last,
        k <= 0 ==> k * last <= k * x <= 0,
{
    lemma_mul_is_commutative(k, x);
    lemma_mul_is_commutative(k, last);
    if k >= 0 {
        lemma_mul_nonnegative(k, x);
        lemma_mul_inequality(x, last, k);
    }
    if k <= 0 {
        lemma_mul_unary_negation(x, -k);
        lemma_mul_unary_negation(last, -k);
        lemma_mul_nonnegative(x, -k);
        lemma_mul_inequality(x, last, -k);
    }
}

/// Two numbers of 32 bits have a product of 64.
proof fn lemma_far_fits(k: int, last: int)
    requires
        -0x7fff_ffff <= k <= 0x7fff_ffff && 0 <= last <= 0x7fff_ffff,
    ensures
        -0x3fff_ffff_0000_0001 <= k * last <= 0x3fff_ffff_0000_0001,
{
    lemma_between_ends(k, last, 0x7fff_ffff);
}

/// One dimension more: the sum goes no further than the factor times the dimension's last number.
proof fn lemma_one_wider(
    (l, sizes): (PointMap, Seq<u64>),
    (d, after): (int, int),
    (low, high): (int, int),
    (next_low, next_high): (int, int),
)
    requires
        after == d + 1 && 0 <= d < l.ks@.len() && l.ks@.len() == sizes.len() && sizes[d] > 0,
        forall|p: Seq<int>| #[trigger]
            boxed(sizes, p) ==> low <= l.base + sum_to(l.ks@, p, d as nat) <= high,
        next_low <= low && next_low <= low + l.ks@[d] * (sizes[d] - 1),
        next_high >= high && next_high >= high + l.ks@[d] * (sizes[d] - 1),
    ensures
        forall|p: Seq<int>| #[trigger]
            boxed(sizes, p) ==> next_low <= l.base + sum_to(l.ks@, p, after as nat) <= next_high,
{
    assert forall|p: Seq<int>| #[trigger] boxed(sizes, p) implies next_low <= l.base + sum_to(
        l.ks@,
        p,
        after as nat,
    ) <= next_high by {
        assert(0 <= p[d] < sizes[d]);
        lemma_between_ends(l.ks@[d] as int, p[d], sizes[d] - 1);
    }
}

/// The map stays from 0 to below `most`, everywhere in the box.
pub(crate) fn stays(l: &PointMap, sizes: &Vec<u64>, most: u64) -> (r: bool)
    requires
        l.ks@.len() == sizes@.len(),
    ensures
        r ==> forall|p: Seq<int>| #[trigger] boxed(sizes@, p) ==> 0 <= lin(*l, p) < most,
{
    let (mut low, mut high) = (l.base as i128, l.base as i128);
    let mut d: usize = 0;
    while d < l.ks.len()
        invariant
            d <= l.ks@.len() && l.ks@.len() == sizes@.len(),
            forall|p: Seq<int>| #[trigger]
                boxed(sizes@, p) ==> low <= l.base + sum_to(l.ks@, p, d as nat) <= high,
        decreases l.ks@.len() - d,
    {
        let (k, n) = (l.ks[d], sizes[d]);
        if n == 0 {
            proof {
                lemma_no_point(sizes@, d as int);
            }
            return true;
        }
        if n > 0x7fff_ffff || !(-0x7fff_ffff <= k && k <= 0x7fff_ffff) {
            return false;
        }
        proof {
            lemma_far_fits(k as int, n - 1);
        }
        let far = k * ((n - 1) as i64);
        let (a, b) = if far < 0 {
            (far as i128, 0i128)
        } else {
            (0i128, far as i128)
        };
        let (next_low, next_high) = (low.checked_add(a), high.checked_add(b));
        let (Some(next_low), Some(next_high)) = (next_low, next_high) else {
            return false;
        };
        proof {
            lemma_one_wider(
                (*l, sizes@),
                (d as int, d + 1),
                (low as int, high as int),
                (next_low as int, next_high as int),
            );
        }
        low = next_low;
        high = next_high;
        d += 1;
    }
    0 <= low && high < most as i128
}

/// The place that the map names is one of an array with these lengths.
pub(crate) fn all_stay(m: &Vec<PointMap>, sizes: &Vec<u64>, most: &Vec<u64>) -> (r: bool)
    requires
        wide(m@, sizes@.len() as int),
    ensures
        r ==> m@.len() == most@.len() && forall|p: Seq<int>| #[trigger]
            boxed(sizes@, p) ==> boxed(most@, place(m@, p)),
{
    if m.len() != most.len() {
        return false;
    }
    let mut d: usize = 0;
    while d < m.len()
        invariant
            d <= m@.len() && m@.len() == most@.len() && wide(m@, sizes@.len() as int),
            forall|e: int, p: Seq<int>|
                0 <= e < d && #[trigger] boxed(sizes@, p) ==> 0 <= #[trigger] lin(m@[e], p)
                    < most@[e],
        decreases m@.len() - d,
    {
        assert(m@[d as int].ks@.len() == sizes@.len());
        if !stays(&m[d], sizes, most[d]) {
            return false;
        }
        d += 1;
    }
    true
}

} // verus!
