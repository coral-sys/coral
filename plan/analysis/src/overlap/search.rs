//! **Which steps to take**: nothing here is proved of the choice, only that each step stands
//! (`Known::derive`).
//!
//! - *A bound* of a sum is looked for by taking away its last unknown with a row that bounds it,
//!   again and again (`bound_by`); the factors that come out are added up by `follows`.
//! - *Two rows that hold a sum between two numbers* are split by a stride of the sum
//!   (`split_pair`): the terms on the stride are `s` times a whole number, and if the rest is
//!   narrower than `s` that number is one alone. This is where the rows of a page, the columns of a
//!   row and the elements of a block come apart, and none of them is named.
//! - *An equality* that no stride splits is solved for its coarsest unknown (`solve`), and the rows
//!   that name it are written without it.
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
use crate::overlap::known::*;
use vstd::prelude::*;

verus! {

/// How many rows a search may try for one bound.
const TRIES: u64 = 40;

/// How deep it goes: unknowns taken away one after the other.
const DEPTH: usize = 24;

/// `cs . x + c`, which is `scale` times the sum asked and the rows of `parts` with their factors.
struct Sum {
    cs: Vec<i128>,
    c: i128,
    scale: i128,
    parts: Vec<(usize, i128)>,
}

fn copy_parts(ps: &Vec<(usize, i128)>, by: i128, to: &mut Vec<(usize, i128)>) -> (ok: bool) {
    let mut i: usize = 0;
    while i < ps.len()
        decreases ps.len() - i,
    {
        match ps[i].1.checked_mul(by) {
            Some(m) => to.push((ps[i].0, m)),
            None => return false,
        }
        i += 1;
    }
    true
}

fn magnitude(x: i128) -> (r: i128) {
    if x < 0 {
        match 0i128.checked_sub(x) {
            Some(y) => y,
            None => i128::MAX,
        }
    } else {
        x
    }
}

fn gcd(a: i128, b: i128) -> (r: i128) {
    let (mut x, mut y) = (magnitude(a), magnitude(b));
    // Most coefficients are 1, and a division of such wide numbers costs much.
    if x == 1 || y == 1 {
        return 1;
    }
    let mut left: u32 = 200;
    while y != 0 && left > 0
        decreases left,
    {
        match x.checked_rem(y) {
            Some(r) => {
                x = y;
                y = r;
            },
            None => return 1,
        }
        left -= 1;
    }
    x
}

impl Sum {
    fn new(n: usize) -> (s: Sum) {
        let mut cs: Vec<i128> = Vec::with_capacity(n);
        while cs.len() < n
            decreases n - cs.len(),
        {
            cs.push(0);
        }
        Sum { cs, c: 0, scale: 1, parts: Vec::new() }
    }

    fn again(&self) -> (s: Sum) {
        Sum { cs: self.cs.clone(), c: self.c, scale: self.scale, parts: self.parts.clone() }
    }

    /// Adds `m` times row `r`, a part of the answer.
    fn add(&mut self, k: &Known, r: usize, m: i128) -> (ok: bool) {
        if r >= k.rows.len() {
            return false;
        }
        match add_row(&mut self.cs, self.c, &k.rows[r], m) {
            Some(c) => {
                self.c = c;
                self.parts.push((r, m));
                true
            },
            None => false,
        }
    }

    /// All of it `m` times.
    fn stretch(&mut self, m: i128) -> (ok: bool) {
        if m == 1 {
            return true;
        }
        let mut i: usize = 0;
        while i < self.cs.len()
            decreases self.cs.len() - i,
        {
            match self.cs[i].checked_mul(m) {
                Some(x) => self.cs.set(i, x),
                None => return false,
            }
            i += 1;
        }
        let mut parts: Vec<(usize, i128)> = Vec::new();
        if !copy_parts(&self.parts, m, &mut parts) {
            return false;
        }
        self.parts = parts;
        match (self.c.checked_mul(m), self.scale.checked_mul(m)) {
            (Some(c), Some(s)) => {
                self.c = c;
                self.scale = s;
                true
            },
            _ => false,
        }
    }

    /// The last unknown that it names, with its coefficient.
    fn last(&self) -> (r: Option<(usize, i128)>) {
        let mut i: usize = self.cs.len();
        while i > 0
            invariant
                i <= self.cs@.len(),
            decreases i,
        {
            i -= 1;
            if self.cs[i] != 0 {
                return Some((i, self.cs[i]));
            }
        }
        None
    }

    /// Without the solved unknowns.
    fn reduce(&mut self, k: &Known) -> (ok: bool) {
        let mut i: usize = 0;
        while i < k.hints.solved.len()
            decreases k.hints.solved.len() - i,
        {
            let (x, above, below) = k.hints.solved[i];
            if x < self.cs.len() && self.cs[x] != 0 {
                let a = self.cs[x];
                let ok = if a > 0 {
                    self.add(k, below, a)
                } else {
                    self.add(k, above, magnitude(a))
                };
                if !ok {
                    return false;
                }
            }
            i += 1;
        }
        true
    }

    /// Whether it is a smaller number than `o`, both without unknowns.
    fn below(&self, o: &Sum) -> (r: bool) {
        match (self.c.checked_mul(o.scale), o.c.checked_mul(self.scale)) {
            (Some(x), Some(y)) => x < y,
            _ => false,
        }
    }
}

/// The coefficient of the row's last unknown, where that is `x`. The search's own rows have their
/// terms in the order of the unknowns.
fn last_coefficient(r: &Inequality, x: usize) -> (c: i128) {
    if r.terms.len() == 0 {
        return 0;
    }
    let t = r.terms[r.terms.len() - 1];
    if t.1 == x {
        t.0
    } else {
        0
    }
}

/// `s` without unknowns, by rows that bound them from above: the least that is found, or the first
/// below 1 where `first` is set.
fn bound_by(k: &Known, s: &Sum, first: bool, depth: usize, tries: &mut u64) -> (r: Option<Sum>)
    decreases depth,
{
    let (x, a) = match s.last() {
        Some(t) => t,
        None => return Some(s.again()),
    };
    if depth == 0 {
        return None;
    }
    let mut best: Option<Sum> = None;
    let mut i: usize = 0;
    while i < k.hints.active.len()
        invariant
            depth > 0,
        decreases k.hints.active@.len() - i,
    {
        let at = k.hints.active[i];
        i += 1;
        if at >= k.rows.len() {
            continue;
        }
        let b = last_coefficient(&k.rows[at], x);
        if b == 0 || (b > 0) == (a > 0) {
            continue;
        }
        if *tries == 0 {
            return best;
        }
        *tries -= 1;
        let g = gcd(a, b);
        let (up, m) = if g == 1 {
            (magnitude(b), magnitude(a))
        } else {
            match (magnitude(b).checked_div(g), magnitude(a).checked_div(g)) {
                (Some(u), Some(m)) => (u, m),
                _ => continue,
            }
        };
        let mut t = s.again();
        if !t.stretch(up) || !t.add(k, at, m) {
            continue;
        }
        if let Some(u) = bound_by(k, &t, first, depth - 1, tries) {
            if first && u.c < u.scale {
                return Some(u);
            }
            let better = match &best {
                Some(b) => u.below(b),
                None => true,
            };
            if better {
                best = Some(u);
            }
        }
    }
    best
}

/// Whether `r` is 0 or more in every world that `k` fits.
pub fn show(k: &Known, r: &Inequality) -> (ok: bool)
    ensures
        ok ==> forall|w: World, at: spec_fn(int) -> int| #[trigger]
            fits(*k, w, at) ==> r.value(at) >= 0,
{
    let mut s = Sum::new(k.us.len());
    match add_row(&mut s.cs, 0, r, -1) {
        Some(c) => {
            s.c = c;
        },
        None => return false,
    }
    if !s.reduce(k) {
        return false;
    }
    let mut tries = TRIES;
    match bound_by(k, &s, true, DEPTH, &mut tries) {
        Some(u) => {
            // The sum of a row that is seen to be negative: there is nothing to check.
            if u.c >= u.scale {
                return false;
            }
            let by = Factors { scale: u.scale, parts: u.parts };
            check_factors(&k.rows, r, &by, k.us.len())
        },
        None => false,
    }
}

/// The row that `parts` add up to, divided by the divisor of its coefficients: known from now on,
/// at the number that comes back. A sum without unknowns is kept only if it cannot hold.
fn combine(
    k: &mut Known,
    parts: Vec<(usize, i128)>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (r: Option<usize>)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut s = Sum::new(k.us.len());
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            *k == *old(k) && known_in(*k, hyp),
        decreases parts.len() - i,
    {
        if !s.add(k, parts[i].0, parts[i].1) {
            return None;
        }
        i += 1;
    }
    let mut g: i128 = 0;
    let mut x: usize = 0;
    while x < s.cs.len()
        invariant
            *k == *old(k) && known_in(*k, hyp),
        decreases s.cs.len() - x,
    {
        g = gcd(g, s.cs[x]);
        x += 1;
    }
    if g == 0 {
        if s.c >= 0 {
            return None;
        }
        g = 1;
    }
    let mut terms: Vec<(i128, usize)> = Vec::new();
    let mut y: usize = 0;
    while y < s.cs.len()
        invariant
            *k == *old(k) && known_in(*k, hyp),
        decreases s.cs.len() - y,
    {
        if s.cs[y] != 0 {
            match s.cs[y].checked_div(g) {
                Some(c) => terms.push((c, y)),
                None => return None,
            }
        }
        y += 1;
    }
    let constant = match s.c.checked_div_euclid(g) {
        Some(c) => c,
        None => return None,
    };
    let never = terms.len() == 0;
    let at = k.rows.len();
    let by = Factors { scale: g, parts };
    if !k.derive(Inequality { terms, constant }, &by, Ghost(hyp)) {
        return None;
    }
    if never {
        let ghost before = *k;
        k.hints.never = Some(at);
        proof {
            lemma_other_hints(*k, before, hyp);
        }
    }
    Some(at)
}

/// Whether the two rows have the same terms, those of the second with the other sign if `turned`.
fn same_terms(a: &Inequality, b: &Inequality, turned: bool) -> (r: bool) {
    if a.terms.len() != b.terms.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.terms.len()
        decreases a.terms.len() - i,
    {
        if i >= b.terms.len() || a.terms[i].1 != b.terms[i].1 {
            return false;
        }
        let c = if turned {
            0i128.checked_sub(b.terms[i].0)
        } else {
            Some(b.terms[i].0)
        };
        if c != Some(a.terms[i].0) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether the row is in the search's own form already: its terms are in the order of the unknowns,
/// each once, and one has the coefficient 1 or -1, so that nothing divides them all.
fn is_lowest_form(r: &Inequality) -> (y: bool) {
    let mut one = false;
    let mut i: usize = 0;
    while i < r.terms.len()
        decreases r.terms.len() - i,
    {
        let (c, x) = r.terms[i];
        if c == 0 || i > 0 && r.terms[i - 1].1 >= x {
            return false;
        }
        if c == 1 || c == -1 {
            one = true;
        }
        i += 1;
    }
    one
}

/// Whether the row names an unknown that is solved.
fn names_solved(k: &Known, r: &Inequality) -> (y: bool) {
    let mut i: usize = 0;
    while i < r.terms.len()
        decreases r.terms.len() - i,
    {
        let mut j: usize = 0;
        while j < k.hints.solved.len()
            invariant
                i < r.terms.len(),
            decreases k.hints.solved.len() - j,
        {
            if k.hints.solved[j].0 == r.terms[i].1 {
                return true;
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// Inequality `i` without its solved unknowns, as a row of its own.
fn reduced(k: &mut Known, i: usize, Ghost(hyp): Ghost<spec_fn(World) -> bool>) -> (r: Option<usize>)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    if i < k.rows.len() && !names_solved(k, &k.rows[i]) && is_lowest_form(&k.rows[i]) {
        return Some(i);
    }
    let mut s = Sum::new(k.us.len());
    if !s.add(k, i, 1) || !s.reduce(k) {
        return None;
    }
    combine(k, s.parts, Ghost(hyp))
}

/// The bound of the terms of row `a` that `stride` does not divide, times `sign`: the factors and
/// their scale.
fn rest_bound(k: &Known, a: usize, stride: i128, sign: i128) -> (r: Option<Sum>) {
    if a >= k.rows.len() {
        return None;
    }
    let mut s = Sum::new(k.us.len());
    let mut i: usize = 0;
    while i < k.rows[a].terms.len()
        invariant
            a < k.rows.len(),
        decreases k.rows@[a as int].terms@.len() - i,
    {
        let (c, x) = k.rows[a].terms[i];
        i += 1;
        match (c.checked_rem(stride), c.checked_mul(sign)) {
            (Some(m), Some(v)) => {
                if m != 0 && x < s.cs.len() {
                    s.cs.set(x, v);
                }
            },
            _ => return None,
        }
    }
    let mut tries = TRIES;
    bound_by(k, &s, false, DEPTH, &mut tries)
}

/// The next smaller stride than `than` among the coefficients of row `a`, above 1; 0 for none.
fn next_stride(k: &Known, a: usize, than: i128) -> (s: i128) {
    let mut best: i128 = 0;
    if a >= k.rows.len() {
        return 0;
    }
    let mut i: usize = 0;
    while i < k.rows[a].terms.len()
        invariant
            a < k.rows.len(),
        decreases k.rows@[a as int].terms@.len() - i,
    {
        let c = magnitude(k.rows[a].terms[i].0);
        if c > 1 && c < than && c > best {
            best = c;
        }
        i += 1;
    }
    best
}

/// `a.constant + b.constant`: how many values more than one the pair leaves; below 0 none.
fn slack(k: &Known, a: usize, b: usize) -> (r: Option<i128>) {
    if a >= k.rows.len() || b >= k.rows.len() {
        return None;
    }
    k.rows[a].constant.checked_add(k.rows[b].constant)
}

/// Rows `a` and `b` have the same terms with opposite signs, so they hold a sum between two
/// numbers. By a stride of it, if the rest leaves the whole one value: four rows, the whole's two
/// and the rest's two.
fn split_pair(k: &mut Known, a: usize, b: usize, Ghost(hyp): Ghost<spec_fn(World) -> bool>) -> (r:
    Option<(usize, usize, Option<usize>, Option<usize>)>)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut than = i128::MAX;
    let mut left: usize = if a < k.rows.len() {
        k.rows[a].terms.len()
    } else {
        0
    };
    while left > 0
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
        decreases left,
    {
        left -= 1;
        let s = next_stride(k, a, than);
        if s == 0 {
            return None;
        }
        than = s;
        // a: whole + rest - lo >= 0, b: hi - whole - rest >= 0
        let (up, down) = match (rest_bound(k, a, s, 1), rest_bound(k, a, s, -1)) {
            (Some(u), Some(d)) => (u, d),
            _ => continue,
        };
        if up.parts.len() == 0 || down.parts.len() == 0 {
            continue;
        }
        let mut low: Vec<(usize, i128)> = Vec::new();
        low.push((a, up.scale));
        let mut high: Vec<(usize, i128)> = Vec::new();
        high.push((b, down.scale));
        if !copy_parts(&up.parts, 1, &mut low) || !copy_parts(&down.parts, 1, &mut high) {
            continue;
        }
        let (lo, hi) = match (combine(k, low, Ghost(hyp)), combine(k, high, Ghost(hyp))) {
            (Some(l), Some(h)) => (l, h),
            _ => continue,
        };
        match slack(k, lo, hi) {
            Some(w) => {
                if w > 0 {
                    continue;
                }
                if w < 0 {
                    let mut never: Vec<(usize, i128)> = Vec::new();
                    never.push((lo, 1));
                    never.push((hi, 1));
                    let _ = combine(k, never, Ghost(hyp));
                    return Some((lo, hi, None, None));
                }
            },
            None => continue,
        }
        // The whole is divided by more than `s` where its coefficients have a divisor: the factor
        // is what one of them lost.
        let f = whole_factor(k, a, lo, s);
        let mut one: Vec<(usize, i128)> = Vec::new();
        one.push((a, 1));
        one.push((hi, f));
        let mut two: Vec<(usize, i128)> = Vec::new();
        two.push((b, 1));
        two.push((lo, f));
        let x = combine(k, one, Ghost(hyp));
        let y = combine(k, two, Ghost(hyp));
        return Some((lo, hi, x, y));
    }
    None
}

/// How often the whole's row `lo` goes into row `a`, by its first term.
fn whole_factor(k: &Known, a: usize, lo: usize, stride: i128) -> (f: i128) {
    if a >= k.rows.len() || lo >= k.rows.len() || k.rows[lo].terms.len() == 0 {
        return stride;
    }
    let (c, x) = k.rows[lo].terms[0];
    let mut i: usize = 0;
    while i < k.rows[a].terms.len()
        invariant
            a < k.rows.len(),
        decreases k.rows@[a as int].terms@.len() - i,
    {
        let (d, y) = k.rows[a].terms[i];
        if x == y {
            return match d.checked_div(c) {
                Some(f) => f,
                None => stride,
            };
        }
        i += 1;
    }
    stride
}

/// The unknown with coefficient 1 or -1 in row `a` that can be the largest, and whether its
/// coefficient is 1. A word has no bound of its own.
fn coarsest(k: &Known, a: usize) -> (r: Option<(usize, bool)>) {
    if a >= k.rows.len() {
        return None;
    }
    let mut best: Option<(i128, usize, bool)> = None;
    let mut i: usize = 0;
    while i < k.rows[a].terms.len()
        invariant
            a < k.rows.len(),
        decreases k.rows@[a as int].terms@.len() - i,
    {
        let (c, x) = k.rows[a].terms[i];
        i += 1;
        if c != 1 && c != -1 || x >= k.us.len() {
            continue;
        }
        let is_word = match &k.us[x] {
            Unknown::Word { .. } => true,
            _ => false,
        };
        let most = if is_word {
            i128::MAX
        } else {
            let mut s = Sum::new(k.us.len());
            if x < s.cs.len() {
                s.cs.set(x, 1);
            }
            let mut tries = TRIES;
            match bound_by(k, &s, false, DEPTH, &mut tries) {
                Some(u) => match u.c.checked_div(u.scale) {
                    Some(v) => v,
                    None => i128::MAX - 1,
                },
                None => i128::MAX - 1,
            }
        };
        let better = match best {
            Some(b) => most > b.0 || most == b.0 && x > b.1,
            None => true,
        };
        if better {
            best = Some((most, x, c == 1));
        }
    }
    match best {
        Some(b) => Some((b.1, b.2)),
        None => None,
    }
}

/// Whether row `i` names unknown `x`.
fn names(k: &Known, i: usize, x: usize) -> (r: bool) {
    if i >= k.rows.len() {
        return false;
    }
    let mut j: usize = 0;
    while j < k.rows[i].terms.len()
        invariant
            i < k.rows.len(),
        decreases k.rows@[i as int].terms@.len() - j,
    {
        if k.rows[i].terms[j].1 == x {
            return true;
        }
        j += 1;
    }
    false
}

/// Rows `a` and `b` are an equality that no stride splits: solved for an unknown, if one has the
/// coefficient 1. The rows that name it go back to `todo`.
fn solve(
    k: &mut Known,
    a: usize,
    b: usize,
    todo: &mut Vec<usize>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let (x, one) = match coarsest(k, a) {
        Some(t) => t,
        None => return,
    };
    let ghost before = *k;
    k.hints.solved.push(
        if one {
            (x, a, b)
        } else {
            (x, b, a)
        },
    );
    let mut stay: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < k.hints.active.len()
        invariant
            k.us@ == before.us@ && k.rows@ == before.rows@,
        decreases k.hints.active.len() - i,
    {
        let r = k.hints.active[i];
        if names(k, r, x) {
            todo.push(r);
        } else {
            stay.push(r);
        }
        i += 1;
    }
    k.hints.active = stay;
    proof {
        lemma_other_hints(*k, before, hyp);
    }
}

/// Takes up row `i`: without its solved unknowns, beside the active rows, and with the one that it
/// is a pair with.
fn take_row(
    k: &mut Known,
    i: usize,
    todo: &mut Vec<usize>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let at = match reduced(k, i, Ghost(hyp)) {
        Some(j) => j,
        None => return,
    };
    if k.hints.never.is_some() || at >= k.rows.len() {
        return;
    }
    let mut twin: Option<usize> = None;
    let mut stay: Vec<usize> = Vec::new();
    let mut j: usize = 0;
    while j < k.hints.active.len()
        invariant
            at < k.rows@.len(),
            known_in(*k, hyp) && extends(*k, *old(k)),
        decreases k.hints.active.len() - j,
    {
        let r = k.hints.active[j];
        j += 1;
        if r >= k.rows.len() {
            continue;
        }
        if same_terms(&k.rows[at], &k.rows[r], false) {
            if k.rows[r].constant <= k.rows[at].constant {
                return;
            }
            continue;
        }
        if same_terms(&k.rows[at], &k.rows[r], true) {
            twin = Some(r);
        }
        stay.push(r);
    }
    stay.push(at);
    let ghost before = *k;
    k.hints.active = stay;
    proof {
        lemma_other_hints(*k, before, hyp);
    }
    if let Some(r) = twin {
        take_pair(k, at, r, todo, Ghost(hyp));
    }
}

/// Whether the bounds of its unknowns leave row `a` below 0: one access ends before the other
/// begins. Then a row is known that cannot hold.
fn cannot_hold(k: &mut Known, a: usize, Ghost(hyp): Ghost<spec_fn(World) -> bool>) -> (never: bool)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut s = Sum::new(k.us.len());
    if !s.add(k, a, 1) {
        return false;
    }
    let mut tries = TRIES;
    match bound_by(k, &s, false, DEPTH, &mut tries) {
        Some(u) => {
            if u.c < 0 {
                let _ = combine(k, u.parts, Ghost(hyp));
                return true;
            }
            false
        },
        None => false,
    }
}

/// A pair of rows: no value is left, or it splits by a stride, or it is an equality.
fn take_pair(
    k: &mut Known,
    a: usize,
    b: usize,
    todo: &mut Vec<usize>,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let w = match slack(k, a, b) {
        Some(w) => w,
        None => return,
    };
    if w < 0 {
        let mut never: Vec<(usize, i128)> = Vec::new();
        never.push((a, 1));
        never.push((b, 1));
        let _ = combine(k, never, Ghost(hyp));
        return;
    }
    if cannot_hold(k, a, Ghost(hyp)) || cannot_hold(k, b, Ghost(hyp)) {
        return;
    }
    if let Some((lo, hi, x, y)) = split_pair(k, a, b, Ghost(hyp)) {
        todo.push(lo);
        todo.push(hi);
        if let Some(x) = x {
            todo.push(x);
        }
        if let Some(y) = y {
            todo.push(y);
        }
        return;
    }
    if w == 0 {
        solve(k, a, b, todo, Ghost(hyp));
    }
}

/// How many rows one question may take up.
const ROWS: usize = 6000;

/// Takes up all rows that were learned since the last time.
pub fn take_up(k: &mut Known, Ghost(hyp): Ghost<spec_fn(World) -> bool>)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut todo: Vec<usize> = Vec::new();
    let end = k.rows.len();
    // The last one first, for the list is worked off from its end.
    let mut i: usize = end;
    while i > k.hints.taken && i > 0
        invariant
            k == old(k),
        decreases i,
    {
        i -= 1;
        todo.push(i);
    }
    let mut left: usize = ROWS;
    while left > 0 && k.hints.never.is_none()
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
        decreases left,
    {
        left -= 1;
        match todo.pop() {
            Some(r) => take_row(k, r, &mut todo, Ghost(hyp)),
            None => {
                left = 0;
            },
        }
    }
    let ghost before = *k;
    k.hints.taken = k.rows.len();
    proof {
        lemma_other_hints(*k, before, hyp);
    }
}

/// Tries each pair of active rows again, now that more is known; whether one of them gave
/// something.
pub fn split_again(k: &mut Known, Ghost(hyp): Ghost<spec_fn(World) -> bool>) -> (more: bool)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let mut i: usize = 0;
    let n = k.hints.active.len();
    while i < n
        invariant
            known_in(*k, hyp) && extends(*k, *old(k)),
        decreases n - i,
    {
        let mut j: usize = 0;
        while j < i
            invariant
                known_in(*k, hyp) && extends(*k, *old(k)),
            decreases i - j,
        {
            if i < k.hints.active.len() && j < k.hints.active.len() {
                let (a, b) = (k.hints.active[i], k.hints.active[j]);
                if a < k.rows.len() && b < k.rows.len() && k.rows[a].terms.len() > 1 && same_terms(
                    &k.rows[a],
                    &k.rows[b],
                    true,
                ) {
                    if split_pair(k, a, b, Ghost(hyp)).is_some() {
                        return true;
                    }
                }
            }
            j += 1;
        }
        i += 1;
    }
    false
}

/// The difference of two unknowns, if it has one value left: two rows more, which `take_up` takes
/// up.
pub fn one_value(
    k: &mut Known,
    x: usize,
    y: usize,
    Ghost(hyp): Ghost<spec_fn(World) -> bool>,
) -> (more: bool)
    requires
        known_in(*old(k), hyp),
    ensures
        known_in(*final(k), hyp) && extends(*final(k), *old(k)),
{
    let n = k.us.len();
    if x >= n || y >= n || x == y {
        return false;
    }
    let (mut s, mut t) = (Sum::new(n), Sum::new(n));
    if x >= s.cs.len() || y >= s.cs.len() || x >= t.cs.len() || y >= t.cs.len() {
        return false;
    }
    s.cs.set(x, 1);
    s.cs.set(y, -1);
    t.cs.set(x, -1);
    t.cs.set(y, 1);
    if !s.reduce(k) || !t.reduce(k) || s.last().is_none() {
        return false;
    }
    let (mut p, mut q) = (TRIES, TRIES);
    let (u, v) = match (
        bound_by(k, &s, false, DEPTH, &mut p),
        bound_by(k, &t, false, DEPTH, &mut q),
    ) {
        (Some(u), Some(v)) => (u, v),
        _ => return false,
    };
    // x - y <= c / scale, y - x <= c' / scale'
    match (u.c.checked_div_euclid(u.scale), v.c.checked_div_euclid(v.scale)) {
        (Some(c), Some(d)) => match c.checked_add(d) {
            Some(w) => if w > 0 {
                return false;
            },
            None => return false,
        },
        _ => return false,
    }
    let a = combine(k, u.parts, Ghost(hyp));
    let b = combine(k, v.parts, Ghost(hyp));
    a.is_some() || b.is_some()
}

/// Inequality `r` without the solved unknowns, its terms in the order of the unknowns: for the
/// search alone, nothing is said of it.
pub fn plain(k: &Known, r: &Inequality) -> (p: Option<Inequality>) {
    let mut s = Sum::new(k.us.len());
    match add_row(&mut s.cs, 0, r, 1) {
        Some(c) => {
            s.c = c;
        },
        None => return None,
    }
    if !s.reduce(k) {
        return None;
    }
    let mut terms: Vec<(i128, usize)> = Vec::new();
    let mut y: usize = 0;
    while y < s.cs.len()
        decreases s.cs@.len() - y,
    {
        if s.cs[y] != 0 {
            terms.push((s.cs[y], y));
        }
        y += 1;
    }
    Some(Inequality { terms, constant: s.c })
}

} // verus!
