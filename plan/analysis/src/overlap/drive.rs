//! **The rounds**: which facts are asked, and at which points. Nothing here is proved of the
//! choice; each step is one of `facts` or `search`.
//!
//! A fact speaks of a table's word by its own coordinates. It is asked where that word is one that
//! the accesses read: the entry is taken apart by the strides of the fact's index, which gives the
//! coordinates (`point_at_entry`). A coordinate that the index does not name, as the place in a
//! page, is tried as each coordinate of the accesses, and as the one at which the fact's value is a
//! value in question (`fill_open`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::collapsible_if,
    clippy::collapsible_match,
    clippy::len_zero,
    clippy::manual_map,
    clippy::manual_unwrap_or,
    clippy::match_like_matches_macro,
    clippy::vec_init_then_push,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
use crate::follows::*;
use crate::overlap::facts::*;
use crate::overlap::known::*;
use crate::overlap::search::*;
use crate::overlap::terms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::{kind_eq, linear_eq};
use vstd::prelude::*;

verus! {

/// How many unknowns, rows and points of one fact a question may come to. A wrong plan's question
/// has no end of its own: each fact names words of which other facts speak. Past this it is
/// refused, so that a start says no in the place of standing still.
const MOST_UNKNOWNS: usize = 200;

/// See `MOST_UNKNOWNS`.
const MOST_ROWS: usize = 6000;

/// See `MOST_UNKNOWNS`.
const MOST_POINTS: usize = 96;

/// Whether the question has grown past what is asked.
pub fn too_large(k: &Known) -> (r: bool) {
    k.us.len() > MOST_UNKNOWNS || k.rows.len() > MOST_ROWS
}

/// Rounds of one step.
const ROUNDS: usize = 12;

/// A point of a fact: a row a coordinate.
type At = Vec<Inequality>;

/// A fact and one point or two at which it was asked.
pub struct FactAsked {
    /// The fact's place in the list.
    pub fact: usize,
    /// The first point.
    pub p: Vec<Inequality>,
    /// The second, for a fact about two.
    pub q: Vec<Inequality>,
}

fn holds_at(ps: &Vec<At>, p: &At) -> (r: bool) {
    let mut i: usize = 0;
    while i < ps.len()
        decreases ps@.len() - i,
    {
        if same_rows(&ps[i], p) {
            return true;
        }
        i += 1;
    }
    false
}

fn was_done(ds: &Vec<FactAsked>, fact: usize, p: &At, q: &At) -> (r: bool) {
    let mut i: usize = 0;
    while i < ds.len()
        decreases ds@.len() - i,
    {
        if ds[i].fact == fact && same_rows(&ds[i].p, p) && same_rows(&ds[i].q, q) {
            return true;
        }
        i += 1;
    }
    false
}

/// The point at which a word with the index `index` is the entry `entry`: by the strides of the
/// index, the largest first, each coordinate is the part of the entry on its stride. Of coordinates
/// with one stride, as of `r + N * h` where `N` is 1, the last has that part and the others are 0.
/// A coordinate that the index does not name has no row.
fn point_at_entry(index: &LinearData, rank: usize, entry: &Inequality) -> (r: Option<
    Vec<Option<Inequality>>,
>) {
    if index.stride_terms.len() != 0 {
        return None;
    }
    let mut at: Vec<Option<Inequality>> = Vec::new();
    while at.len() < rank
        decreases rank - at.len(),
    {
        at.push(None);
    }
    let mut left = copy_row(entry);
    left.constant = match left.constant.checked_sub(index.constant as i128) {
        Some(c) => c,
        None => return None,
    };
    let mut than = i64::MAX;
    let mut n: usize = index.terms.len();
    while n > 0
        decreases n,
    {
        n -= 1;
        // The largest stride below the last one.
        let mut stride: i64 = 0;
        let mut dim: u64 = 0;
        let mut i: usize = 0;
        while i < index.terms.len()
            decreases index.terms@.len() - i,
        {
            match &index.terms[i].1 {
                VarData::Dim(d) => {
                    let c = index.terms[i].0;
                    if c <= 0 {
                        return None;
                    }
                    if c < than && c >= stride {
                        if c == stride && dim < at.len() as u64 {
                            at.set(
                                dim as usize,
                                Some(Inequality { terms: Vec::new(), constant: 0 }),
                            );
                        }
                        stride = c;
                        dim = *d;
                    }
                },
                _ => return None,
            }
            i += 1;
        }
        if stride == 0 {
            // Each coordinate has its part: fewer strides than terms.
            break;
        }
        if dim >= at.len() as u64 {
            return None;
        }
        than = stride;
        let s = stride as i128;
        let mut part: Vec<(i128, usize)> = Vec::new();
        let mut rest: Vec<(i128, usize)> = Vec::new();
        let mut j: usize = 0;
        while j < left.terms.len()
            decreases left.terms@.len() - j,
        {
            let (c, x) = left.terms[j];
            match (c.checked_rem(s), c.checked_div(s)) {
                (Some(m), Some(d)) => {
                    if m == 0 {
                        part.push((d, x));
                    } else {
                        rest.push((c, x));
                    }
                },
                _ => return None,
            }
            j += 1;
        }
        let whole = match left.constant.checked_div_euclid(s) {
            Some(w) => w,
            None => return None,
        };
        let over = match whole.checked_mul(s) {
            Some(t) => match left.constant.checked_sub(t) {
                Some(o) => o,
                None => return None,
            },
            None => return None,
        };
        left = Inequality { terms: rest, constant: over };
        at.set(dim as usize, Some(Inequality { terms: part, constant: whole }));
    }
    if left.terms.len() != 0 || left.constant != 0 {
        return None;
    }
    Some(at)
}

/// The points of a fact's family that a word in question names.
fn points_of(k: &Known, rank: usize, value: &AffineData, own: &At, want: &Vec<Inequality>) -> (r:
    Vec<At>) {
    let mut to: Vec<At> = Vec::new();
    if rank == 0 {
        // A family of one value has one point, whether it names a word or not.
        to.push(Vec::new());
        return to;
    }
    let mut w: usize = 0;
    while w < value.words.len()
        decreases value.words@.len() - w,
    {
        let word = &value.words[w].1;
        w += 1;
        let mut u: usize = 0;
        while u < k.us.len()
            decreases k.us@.len() - u,
        {
            let entry = match &k.us[u] {
                Unknown::Word { buffer, kind, entry } => if *buffer == word.buffer.0 && kind_eq(
                    kind,
                    &word.kind,
                ) {
                    entry
                } else {
                    u += 1;
                    continue;
                },
                _ => {
                    u += 1;
                    continue;
                },
            };
            u += 1;
            if to.len() >= MOST_POINTS {
                return to;
            }
            let mut found = point_at_entry(&word.index, rank, entry);
            if found.is_none() {
                if let Some(e) = plain(k, entry) {
                    found = point_at_entry(&word.index, rank, &e);
                }
            }
            if let Some(at) = found {
                fill_open(k, at, value, own, want, &mut to);
            }
        }
    }
    to
}

/// The points that `at` gives: whole as it is, or with the one coordinate that is open.
fn fill_open(
    k: &Known,
    at: Vec<Option<Inequality>>,
    value: &AffineData,
    own: &At,
    want: &Vec<Inequality>,
    to: &mut Vec<At>,
) {
    let mut open: Option<usize> = None;
    let mut base: At = Vec::new();
    let mut i: usize = 0;
    while i < at.len()
        decreases at@.len() - i,
    {
        match &at[i] {
            Some(r) => base.push(copy_row(r)),
            None => {
                if open.is_some() {
                    return;
                }
                open = Some(i);
                base.push(Inequality { terms: Vec::new(), constant: 0 });
            },
        }
        i += 1;
    }
    if !holds_at(to, &base) {
        to.push(copy_rows(&base));
    }
    let d = match open {
        Some(d) => d,
        None => return,
    };
    if d >= base.len() {
        return;
    }
    let mut j: usize = 0;
    while j < own.len()
        decreases own@.len() - j,
    {
        let mut p = copy_rows(&base);
        if d < p.len() {
            p.set(d, copy_row(&own[j]));
        }
        if !holds_at(to, &p) {
            to.push(p);
        }
        j += 1;
    }
    // The coordinate at which the value is a wanted one.
    if !check_point_in(&base, k.us.len()) {
        return;
    }
    let zero = match known_affine_row(k, value, &base, false) {
        Some(z) => z,
        None => return,
    };
    let c = coefficient(&value.linear, d);
    if c == 0 {
        return;
    }
    let mut v: usize = 0;
    while v < want.len()
        decreases want@.len() - v,
    {
        if let Some(gap) = row_sum(&want[v], &zero, -1) {
            if let Some(g) = plain(k, &gap) {
                if let Some(x) = divided(&g, c) {
                    let mut p = copy_rows(&base);
                    if d < p.len() {
                        p.set(d, x);
                    }
                    if !holds_at(to, &p) {
                        to.push(p);
                    }
                }
            }
        }
        v += 1;
    }
}

/// The coefficient of coordinate `d`.
fn coefficient(l: &LinearData, d: usize) -> (c: i128) {
    let mut i: usize = 0;
    while i < l.terms.len()
        decreases l.terms@.len() - i,
    {
        if let VarData::Dim(e) = &l.terms[i].1 {
            if *e == d as u64 {
                return l.terms[i].0 as i128;
            }
        }
        i += 1;
    }
    0
}

/// `r / c`, if it is whole.
fn divided(r: &Inequality, c: i128) -> (q: Option<Inequality>) {
    let mut terms: Vec<(i128, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < r.terms.len()
        decreases r.terms@.len() - i,
    {
        match (r.terms[i].0.checked_rem(c), r.terms[i].0.checked_div(c)) {
            (Some(m), Some(d)) => {
                if m != 0 {
                    return None;
                }
                terms.push((d, r.terms[i].1));
            },
            _ => return None,
        }
        i += 1;
    }
    match (r.constant.checked_rem(c), r.constant.checked_div(c)) {
        (Some(m), Some(constant)) => if m == 0 {
            Some(Inequality { terms, constant })
        } else {
            None
        },
        _ => None,
    }
}

/// The value at each point, as far as its words are known.
fn values_at(k: &Known, value: &AffineData, ps: &Vec<At>) -> (r: Vec<Inequality>) {
    let mut to: Vec<Inequality> = Vec::new();
    let mut i: usize = 0;
    while i < ps.len()
        decreases ps@.len() - i,
    {
        if check_point_in(&ps[i], k.us.len()) {
            if let Some(v) = known_affine_row(k, value, &ps[i], false) {
                to.push(v);
            }
        }
        i += 1;
    }
    to
}

/// Whether two terms look to be one value: true too where a word of one is not known yet.
fn may_be_same(k: &Known, x: (&AffineData, &At), y: (&AffineData, &At)) -> (r: bool) {
    if !check_point_in(x.1, k.us.len()) || !check_point_in(y.1, k.us.len()) {
        return false;
    }
    match (known_affine_row(k, x.0, x.1, false), known_affine_row(k, y.0, y.1, false)) {
        (Some(a), Some(b)) => match row_sum(&a, &b, -1) {
            Some(g) => match plain(k, &g) {
                Some(g) => g.terms.len() == 0 && g.constant == 0,
                None => false,
            },
            None => false,
        },
        _ => true,
    }
}

/// Whether an `AllHold` fact compares a word of one table with a word of another and says nothing
/// else: one half of "this table is a copy of that one".
fn compares_two_words(a: &AffineData) -> (r: bool) {
    a.words.len() == 2 && a.linear.terms.len() == 0 && a.linear.constant == 0
        && a.words[0].1.buffer.0 != a.words[1].1.buffer.0
}

/// Whether the two terms read one word, by the coordinates of their facts.
fn read_one_word(a: &AffineData, b: &AffineData) -> (r: bool) {
    let mut i: usize = 0;
    while i < a.words.len()
        decreases a.words@.len() - i,
    {
        let x = &a.words[i].1;
        let mut j: usize = 0;
        while j < b.words.len()
            decreases b.words@.len() - j,
        {
            let y = &b.words[j].1;
            if x.buffer.0 == y.buffer.0 && kind_eq(&x.kind, &y.kind) && linear_eq(
                &x.index,
                &y.index,
            ) {
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// Whether a guard of a `Distinct` fact reads a word that `a` speaks of.
fn read_by_a_guard(pre: &Vec<&AssertData>, a: &AffineData) -> (r: bool) {
    let mut f: usize = 0;
    while f < pre.len()
        decreases pre@.len() - f,
    {
        if let AssertData::Distinct { guards, .. } = pre[f] {
            let mut g: usize = 0;
            while g < guards.len()
                decreases guards@.len() - g,
            {
                if read_one_word(&guards[g], a) {
                    return true;
                }
                g += 1;
            }
        }
        f += 1;
    }
    false
}

/// Which `AllHold` facts are asked. A fact that names a word nobody asked for makes the question
/// larger, and with it all that comes after, so such facts are asked last.
#[derive(Clone, Copy)]
pub enum FactsWanted {
    /// Those that speak of known words alone, about a word that a guard of a `Distinct` fact reads:
    /// they are what lets that fact be asked.
    Guards,
    /// Those that say of two tables that they are one.
    Copies,
    /// Those that speak of known words alone.
    Known,
    /// All.
    All,
}

/// Every `AllHold` fact that is `wanted`, at every new point that a known word gives.
pub fn ask_all_hold(
    k: &mut Known,
    pre: &Vec<&AssertData>,
    done: &mut Vec<FactAsked>,
    wanted: FactsWanted,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (more: bool)
    requires
        known_in(*old(k), hyp),
        forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut more = false;
    let none: At = Vec::new();
    let nothing: Vec<Inequality> = Vec::new();
    let mut f: usize = 0;
    while f < pre.len()
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
            forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
        decreases pre@.len() - f,
    {
        if too_large(k) {
            return more;
        }
        if let AssertData::AllHold { bounds, conclusion, .. } = pre[f] {
            let (copies, known) = match wanted {
                FactsWanted::Copies => (true, false),
                FactsWanted::Guards | FactsWanted::Known => (false, true),
                FactsWanted::All => (false, false),
            };
            let ps = if copies && !compares_two_words(conclusion)
                || matches!(
                wanted,
                FactsWanted::Guards
            )
                && !read_by_a_guard(pre, conclusion) {
                Vec::new()
            } else {
                points_of(k, bounds.len(), conclusion, &none, &nothing)
            };
            let mut i: usize = 0;
            while i < ps.len()
                invariant
                    f < pre@.len(),
                    known_in(*k, hyp) && extends(*k, *old(k)),
                    forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
                decreases ps@.len() - i,
            {
                if check_point_in(&ps[i], k.us.len()) && (!known || known_affine_row(
                    k,
                    conclusion,
                    &ps[i],
                    false,
                ).is_some()) && !was_done(done, f, &ps[i], &none) {
                    if use_all_hold(k, pre[f], &ps[i], Ghost(hyp)) {
                        more = true;
                        done.push(FactAsked { fact: f, p: copy_rows(&ps[i]), q: Vec::new() });
                    }
                }
                i += 1;
            }
        }
        f += 1;
    }
    more
}

/// Every `Distinct` fact at every two points of one value.
pub fn ask_distinct(
    k: &mut Known,
    pre: &Vec<&AssertData>,
    own: &Vec<Inequality>,
    done: &mut Vec<FactAsked>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (more: bool)
    requires
        known_in(*old(k), hyp),
        forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut more = false;
    let nothing: Vec<Inequality> = Vec::new();
    let mut f: usize = 0;
    while f < pre.len()
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
            forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
        decreases pre@.len() - f,
    {
        if too_large(k) {
            return more;
        }
        if let AssertData::Distinct { bounds, value, .. } = pre[f] {
            let ps = points_of(k, bounds.len(), value, own, &nothing);
            let mut i: usize = 0;
            while i < ps.len()
                invariant
                    f < pre@.len(),
                    known_in(*k, hyp) && extends(*k, *old(k)),
                    forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
                decreases ps@.len() - i,
            {
                let mut j: usize = 0;
                while j < i
                    invariant
                        f < pre@.len() && i < ps@.len(),
                        known_in(*k, hyp) && extends(*k, *old(k)),
                        forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
                    decreases i - j,
                {
                    if may_be_same(k, (value, &ps[i]), (value, &ps[j])) && !was_done(
                        done,
                        f,
                        &ps[i],
                        &ps[j],
                    ) {
                        if check_point_in(&ps[i], k.us.len()) && check_point_in(&ps[j], k.us.len())
                            && use_distinct(k, pre[f], &ps[i], &ps[j], Ghost(hyp)) {
                            more = true;
                            done.push(
                                FactAsked { fact: f, p: copy_rows(&ps[i]), q: copy_rows(&ps[j]) },
                            );
                        }
                    }
                    j += 1;
                }
                i += 1;
            }
        }
        f += 1;
    }
    more
}

/// Whether an `Apart` fact says that there is no such world.
pub fn ask_apart(
    k: &mut Known,
    pre: &Vec<&AssertData>,
    own: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (none: bool)
    requires
        known_in(*old(k), hyp),
        forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
        none ==> forall|w: World| !#[trigger] hyp(w),
{
    let nothing: Vec<Inequality> = Vec::new();
    let mut f: usize = 0;
    while f < pre.len()
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
            forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
        decreases pre@.len() - f,
    {
        if too_large(k) {
            return false;
        }
        if let AssertData::Apart { left, right } = pre[f] {
            let first = points_of(k, left.bounds.len(), &left.value, own, &nothing);
            let vl = values_at(k, &left.value, &first);
            let rs = points_of(k, right.bounds.len(), &right.value, own, &vl);
            let vr = values_at(k, &right.value, &rs);
            let ls = points_of(k, left.bounds.len(), &left.value, own, &vr);
            let mut i: usize = 0;
            while i < ls.len()
                invariant
                    f < pre@.len(),
                    known_in(*k, hyp) && extends(*k, *old(k)),
                    forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
                decreases ls@.len() - i,
            {
                let mut j: usize = 0;
                while j < rs.len()
                    invariant
                        f < pre@.len() && i < ls@.len(),
                        known_in(*k, hyp) && extends(*k, *old(k)),
                        forall|i: int| 0 <= i < pre@.len() ==> given(hyp, *#[trigger] pre@[i]),
                    decreases rs@.len() - j,
                {
                    if may_be_same(k, (&left.value, &ls[i]), (&right.value, &rs[j]))
                        && check_point_in(&ls[i], k.us.len()) && check_point_in(
                        &rs[j],
                        k.us.len(),
                    ) {
                        if use_apart(k, pre[f], &ls[i], &rs[j], Ghost(hyp)) {
                            return true;
                        }
                    }
                    j += 1;
                }
                i += 1;
            }
        }
        f += 1;
    }
    false
}

/// Words of one table whose entries are seen to be one.
fn ask_same_entry(k: &mut Known, Ghost(hyp): Ghost<spec_fn(World) -> bool>) -> (more: bool)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let n = k.us.len();
    let mut more = false;
    let mut x: usize = 0;
    while x < n
        invariant
            n == old(k).us@.len(),
            known_in(*k, hyp) && extends(*k, *old(k)),
        decreases n - x,
    {
        let mut y: usize = 0;
        while y < x
            invariant
                x < n == old(k).us@.len(),
                known_in(*k, hyp) && extends(*k, *old(k)),
            decreases x - y,
        {
            if may_be_one_word(k, x, y) {
                if use_same_entry(k, x, y, Ghost(hyp)) {
                    more = true;
                }
            }
            y += 1;
        }
        x += 1;
    }
    more
}

/// Whether unknowns `x` and `y` are words of one table at one entry, and not yet known to be one.
fn may_be_one_word(k: &Known, x: usize, y: usize) -> (r: bool) {
    if x >= k.us.len() || y >= k.us.len() {
        return false;
    }
    match (&k.us[x], &k.us[y]) {
        (
            Unknown::Word { buffer: b, kind: c, entry: e },
            Unknown::Word { buffer: d, kind: f, entry: g },
        ) => {
            if *b != *d || !kind_eq(c, f) {
                return false;
            }
            let zero = |r: Option<Inequality>| -> (z: bool)
                {
                    match r {
                        Some(r) => match plain(k, &r) {
                            Some(p) => p.terms.len() == 0 && p.constant == 0,
                            None => false,
                        },
                        None => false,
                    }
                };
            let mut terms: Vec<(i128, usize)> = Vec::new();
            terms.push((1, x));
            terms.push((-1, y));
            zero(row_sum(e, g, -1)) && !zero(Some(Inequality { terms, constant: 0 }))
        },
        _ => false,
    }
}

/// The unknown that a coordinate's row is.
fn unknown_of(r: &Inequality) -> (x: Option<usize>) {
    if r.terms.len() == 1 {
        Some(r.terms[0].1)
    } else {
        None
    }
}

/// The coordinates of both points, one list behind the other.
pub fn all_coordinates(p: &Vec<Inequality>, q: &Vec<Inequality>) -> (own: Vec<Inequality>) {
    let mut own = copy_rows(p);
    let mut i: usize = 0;
    while i < q.len()
        decreases q@.len() - i,
    {
        own.push(copy_row(&q[i]));
        i += 1;
    }
    own
}

/// **Without a fact:** what is new is taken up, sums are split by their strides, a coordinate whose
/// difference has one value left is fixed, and one entry of a table is one word, until nothing more
/// comes.
pub fn drive_plain(
    k: &mut Known,
    p: &Vec<Inequality>,
    q: &Vec<Inequality>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut left: usize = ROUNDS;
    take_up(k, Ghost(hyp));
    while left > 0 && k.hints.never.is_none() && !too_large(k)
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
        decreases left,
    {
        left -= 1;
        let mut more = false;
        if split_again(k, Ghost(hyp)) {
            more = true;
            take_up(k, Ghost(hyp));
        }
        let mut d: usize = 0;
        while d < p.len() && d < q.len()
            invariant
                known_in(*k, hyp) && extends(*k, *old(k)),
            decreases p@.len() - d,
        {
            if let (Some(x), Some(y)) = (unknown_of(&p[d]), unknown_of(&q[d])) {
                if one_value(k, x, y, Ghost(hyp)) {
                    more = true;
                    take_up(k, Ghost(hyp));
                }
            }
            d += 1;
        }
        if ask_same_entry(k, Ghost(hyp)) {
            more = true;
            take_up(k, Ghost(hyp));
        }
        if !more {
            left = 0;
        }
    }
}

} // verus!
