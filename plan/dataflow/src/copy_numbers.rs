//! **What a record of a plan that copies writes: two numbers a page, and one batched request for
//! all pages** ([`copy_numbers`]), read off the plan once, when the session opens.
//!
//! Such a plan says of each thing that it reads on the card by which of the record's numbers it
//! finds it (`page_copies::copies_page_of`, `recurrent_state_copies::copies_state_of`). There are
//! many facts, one for each layer of each page, and few numbers: the facts of page `i` all go by
//! the same three. So the numbers are listed here, page by page, and a record that writes them has
//! said it of every fact at once.
//!
//! A state is a page of one row: its number `first` is the position of the step whose state it is.
//!
//! No two of these parameters are one: else a record could not write both.
#![allow(
    clippy::len_zero,
    clippy::ptr_arg,
    reason = "Verus specifies Vec::len, which the proofs read; and the plan data holds Vecs, whose views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::page_copies::{page_by_params, copies_page_of};
use crate::page_copies::{check_moved_value, page_by_params_x, find_device_page_params, CopyAt};
use crate::kept_covers::paged_x;
use crate::kept_stated::check_same_buffers;
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::{lemma_unit_of, state_by_params, copies_state_of};
use crate::recurrent_state_copies::{state_by_params_x, find_device_state_params};
#[cfg(verus_keep_ghost)]
use crate::kept_states::read_kept;
use crate::kept_states::{states_read, StateRead};
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::UnitFacts;
use crate::kept_cache_writes::{cache_of, PagedCacheLayoutData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
use coral_plan_ir::data::*;
use coral_graph_ir::steps::count;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The numbers that a record of the plan writes.
pub struct PlanNumbers {
    /// By page: the parameters that say its place on the card, its batched request, and the
    /// position of its first row.
    pub pages: Vec<CopyAt>,
    /// The caches whose pages they are, each once. None for a plan that copies a state.
    pub caches: Vec<PagedCacheLayoutData>,
    /// The rows of a page.
    pub rows: i64,
}

/// Why a plan that copies has no such numbers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NoNumbers {
    /// Entry fact `fact` names its row by a parameter, and is about no whole page and no whole
    /// state that a plan which serves reads.
    Fact {
        /// The fact.
        fact: usize,
    },
    /// It is about a page of another length than those before it, or a state beside pages.
    Rows {
        /// The fact.
        fact: usize,
    },
    /// Parameter `param` says two things, or is none of the plan's.
    Param {
        /// The parameter.
        param: u64,
    },
    /// The plan reads no page and no state by a number.
    Nothing,
}

/// Entry fact `x` of plan `q` is about page `i` of `n`, in one of its caches.
// verus-lint: allow(no-new-open-spec): one named fact, which the record's proof reads
pub open spec fn page_at(
    d: DeploymentData,
    q: int,
    x: int,
    n: PlanNumbers,
    w: ((int, int), int, int),
) -> bool {
    let (of, c, i) = w;
    0 <= c < n.caches@.len() && 0 <= i < n.pages@.len() && copies_page_of(
        d,
        (q, x),
        of,
        n.caches@[c].den(),
        n.pages@[i],
    )
}

/// It is about state `i` of `n`.
// verus-lint: allow(no-new-open-spec): the same for a state
pub open spec fn state_at(
    d: DeploymentData,
    q: int,
    x: int,
    n: PlanNumbers,
    w: ((int, int), UnitFacts, int),
) -> bool {
    let (of, f, i) = w;
    0 <= i < n.pages@.len() && copies_state_of(d, (q, x), of, f, n.pages@[i])
}

/// The three parameters of a page.
// verus-lint: allow(no-new-open-spec): a list of three
pub open spec fn three(k: CopyAt) -> Seq<u64> {
    seq![k.row, k.first, k.device_unit]
}

/// **Parameter `j` of page `i` is a parameter of the plan, and no other page or name has it**, but
/// for the batched request, which all share.
#[verifier::opaque]
pub open spec fn params_apart(n: Seq<CopyAt>, params: nat) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < n.len() && 0 <= j < 3 ==> (#[trigger] three(n[i])[j]) < params
    &&& forall|i: int, j: int, i2: int, j2: int|
        0 <= i < n.len() && 0 <= j < 3 && 0 <= i2 < n.len() && 0 <= j2 < 3 && #[trigger] three(
            n[i],
        )[j] == #[trigger] three(n[i2])[j2] ==> j == j2 && (j == 0 || i == i2)
    &&& forall|i: int, i2: int|
        0 <= i < n.len() && 0 <= i2 < n.len() ==> (#[trigger] n[i]).row == (#[trigger] n[i2]).row
}

/// **`n` are the numbers of plan `q`**: each entry fact that names its row by a parameter is about
/// one of its pages, by just that page's numbers.
#[verifier::opaque]
pub open spec fn numbers_of(d: DeploymentData, q: int, n: PlanNumbers) -> bool {
    let es = d.plans@[q].entry@;
    &&& 0 < n.pages@.len() && 0 < n.rows && params_apart(n.pages@, d.plans@[q].frame.params@.len())
    &&& forall|c: int|
        0 <= c < n.caches@.len() ==> (#[trigger] n.caches@[c]).rows_per_page == n.rows
    &&& forall|x: int|
        0 <= x < es.len() && page_by_params(#[trigger] es[x]) ==> exists|w: ((int, int), int, int)|
         #[trigger]
            page_at(d, q, x, n, w)
    &&& forall|x: int|
        0 <= x < es.len() && state_by_params(#[trigger] es[x]) ==> n.rows == 1 && exists|
            w: ((int, int), UnitFacts, int),
        | #[trigger]
            state_at(d, q, x, n, w)
}

// ---------------------------------------------------------------- One fact
/// The page that an entry fact is about.
struct PageOf {
    /// The cache of its value.
    cache: PagedCacheLayoutData,
    /// The numbers that name it.
    at: CopyAt,
    /// The plan and the entry fact that read the value.
    of: Ghost<(int, int)>,
}

/// The first paged value that entry fact `at.1` of plan `at.0` is a whole page of.
fn page_of(d: &DeploymentData, at: (usize, usize), steps: &mut u64) -> (r: Option<PageOf>)
    requires
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len(),
    ensures
        r matches Some(x) ==> x.cache.wf() && copies_page_of(
            *d,
            (at.0 as int, at.1 as int),
            x.of@,
            x.cache.den(),
            x.at,
        ),
{
    let a = &d.plans[at.0].entry[at.1];
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len() && at.0 < d.plans@.len() && at.1
                < d.plans@[at.0 as int].entry@.len() && *a
                == d.plans@[at.0 as int].entry@[at.1 as int],
        decreases d.plans@.len() - p,
    {
        let mut y: usize = 0;
        while y < d.plans[p].entry.len()
            invariant
                p < d.plans@.len() && y <= d.plans@[p as int].entry@.len(),
                at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len() && *a
                    == d.plans@[at.0 as int].entry@[at.1 as int],
            decreases d.plans@[p as int].entry@.len() - y,
        {
            count(steps, 1);
            let a0 = &d.plans[p].entry[y];
            if paged_x(a0) && check_moved_value(a, a0) {
                if let Some(c) = cache_of(a0) {
                    if let Some(k) = find_device_page_params(a, &c) {
                        if check_same_buffers(d, p, at.0, a, steps) {
                            let ghost of = (p as int, y as int);
                            proof {
                                assert(*a0 == d.plans@[of.0].entry@[of.1]);
                                assert(copies_page_of(
                                    *d,
                                    (at.0 as int, at.1 as int),
                                    of,
                                    c.den(),
                                    k,
                                )) by {
                                    reveal(copies_page_of);
                                }
                            }
                            return Some(PageOf { cache: c, at: k, of: Ghost(of) });
                        }
                    }
                }
            }
            y += 1;
        }
        p += 1;
    }
    None
}

/// The state that such numbers are of, by name.
proof fn lemma_a_state(d: DeploymentData, at: (int, int), k: CopyAt) -> (w: ((int, int), UnitFacts))
    requires
        exists|w: ((int, int), UnitFacts)| copies_state_of(d, at, w.0, w.1, k),
    ensures
        copies_state_of(d, at, w.0, w.1, k),
{
    choose|w: ((int, int), UnitFacts)| copies_state_of(d, at, w.0, w.1, k)
}

/// The first kept state of `l` that it is a whole unit of.
fn state_of(d: &DeploymentData, at: (usize, usize), l: &Vec<StateRead>, steps: &mut u64) -> (r:
    Option<CopyAt>)
    requires
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len(),
        forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
    ensures
        r matches Some(k) ==> exists|w: ((int, int), UnitFacts)|
            copies_state_of(*d, (at.0 as int, at.1 as int), w.0, w.1, k),
{
    let a = &d.plans[at.0].entry[at.1];
    let mut i: usize = 0;
    while i < l.len()
        invariant
            at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len() && *a
                == d.plans@[at.0 as int].entry@[at.1 as int],
            forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
        decreases l@.len() - i,
    {
        count(steps, 1);
        let r = &l[i];
        assert(read_kept(*d, *r));
        assert(r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len()
            && r.units.wf()) by {
            reveal(read_kept);
        }
        if let Some(k) = find_device_state_params(a, &d.plans[r.plan].entry[r.fact], &r.units) {
            if check_same_buffers(d, r.plan, at.0, a, steps) {
                proof {
                    let w = (
                        (r.plan as int, r.fact as int),
                        lemma_unit_of(*d, (at.0 as int, at.1 as int), *r, k),
                    );
                    assert(copies_state_of(*d, (at.0 as int, at.1 as int), w.0, w.1, k));
                }
                return Some(k);
            }
        }
        i += 1;
    }
    None
}

// ---------------------------------------------------------------- The lists
/// `k` has its place in the list, at the end if it is new.
fn page_place(pages: &mut Vec<CopyAt>, k: CopyAt) -> (i: usize)
    ensures
        i < final(pages)@.len() && final(pages)@[i as int] == k,
        old(pages)@.is_prefix_of(final(pages)@),
{
    let mut i: usize = pages.len();
    // The facts of one page stand together, so the last one is asked first.
    while i > 0
        invariant
            i <= pages@.len() && pages@ == old(pages)@,
        decreases i,
    {
        i -= 1;
        let p = pages[i];
        if p.device_unit == k.device_unit && p.row == k.row && p.first == k.first {
            assert(pages@.is_prefix_of(pages@));
            return i;
        }
    }
    pages.push(k);
    pages.len() - 1
}

/// The same of a cache.
fn cache_place(caches: &mut Vec<PagedCacheLayoutData>, c: PagedCacheLayoutData) -> (i: usize)
    ensures
        i < final(caches)@.len() && final(caches)@[i as int].den() == c.den(),
        old(caches)@.is_prefix_of(final(caches)@),
        forall|j: int| old(caches)@.len() <= j < final(caches)@.len() ==> final(caches)@[j] == c,
{
    let mut i: usize = 0;
    while i < caches.len()
        invariant
            i <= caches@.len() && caches@ == old(caches)@,
        decreases caches@.len() - i,
    {
        if caches[i].same(&c) {
            assert(caches@.is_prefix_of(caches@));
            return i;
        }
        i += 1;
    }
    caches.push(c);
    caches.len() - 1
}

/// Parameter `p` is marked in `seen`, if it is one of the plan's and nobody has it.
fn takes(seen: &mut Vec<bool>, p: u64) -> (ok: bool)
    ensures
        final(seen)@.len() == old(seen)@.len(),
        ok ==> p < old(seen)@.len() && !old(seen)@[p as int] && final(seen)@ == old(seen)@.update(
            p as int,
            true,
        ),
{
    let i = p as usize;
    if i as u64 != p || i >= seen.len() || seen[i] {
        return false;
    }
    seen.set(i, true);
    true
}

/// `params_apart`, or the parameter that says two things.
fn check_apart(n: &Vec<CopyAt>, params: usize) -> (r: Result<(), NoNumbers>)
    ensures
        r is Ok ==> params_apart(n@, params as nat),
{
    let mut seen: Vec<bool> = Vec::new();
    while seen.len() < params
        invariant
            seen@.len() <= params && forall|p: int| 0 <= p < seen@.len() ==> !#[trigger] seen@[p],
        decreases params - seen@.len(),
    {
        seen.push(false);
    }
    if n.is_empty() {
        proof {
            reveal(params_apart);
        }
        return Ok(());
    }
    let row = n[0].row;
    if !takes(&mut seen, row) {
        return Err(NoNumbers::Param { param: row });
    }
    let mut i: usize = 0;
    while i < n.len()
        invariant
            i <= n@.len() && seen@.len() == params && row < params && seen@[row as int],
            forall|a: int|
                0 <= a < i ==> (#[trigger] n@[a]).row == row && n@[a].first < params
                    && n@[a].device_unit < params && seen@[n@[a].first as int]
                    && seen@[n@[a].device_unit as int],
            forall|a: int|
                0 <= a < i ==> (#[trigger] n@[a]).first != row && n@[a].device_unit != row
                    && n@[a].first != n@[a].device_unit,
            forall|a: int, b: int|
                0 <= a < i && 0 <= b < i && a != b ==> (#[trigger] n@[a]).first != (
                #[trigger] n@[b]).first && n@[a].device_unit != n@[b].device_unit && n@[a].first
                    != n@[b].device_unit,
        decreases n@.len() - i,
    {
        let k = n[i];
        if k.row != row {
            return Err(NoNumbers::Param { param: k.row });
        }
        let ghost was = seen@;
        if !takes(&mut seen, k.first) {
            return Err(NoNumbers::Param { param: k.first });
        }
        if !takes(&mut seen, k.device_unit) {
            return Err(NoNumbers::Param { param: k.device_unit });
        }
        i += 1;
    }
    proof {
        reveal(params_apart);
        assert forall|a: int, j: int| 0 <= a < n@.len() && 0 <= j < 3 implies (#[trigger] three(
            n@[a],
        )[j]) < params by {
            assert(n@[a].row == row);
        }
        assert forall|a: int, j: int, b: int, j2: int|
            0 <= a < n@.len() && 0 <= j < 3 && 0 <= b < n@.len() && 0 <= j2 < 3 && #[trigger] three(
                n@[a],
            )[j] == #[trigger] three(n@[b])[j2] implies j == j2 && (j == 0 || a == b) by {
            assert(n@[a].row == row && n@[b].row == row);
            assert(three(n@[a])[j] == if j == 0 {
                n@[a].row
            } else if j == 1 {
                n@[a].first
            } else {
                n@[a].device_unit
            });
            assert(three(n@[b])[j2] == if j2 == 0 {
                n@[b].row
            } else if j2 == 1 {
                n@[b].first
            } else {
                n@[b].device_unit
            });
        }
    }
    Ok(())
}

/// What the loop over the facts has found of the first `x`.
#[verifier::opaque]
spec fn found_to(d: DeploymentData, q: int, x: int, n: PlanNumbers) -> bool {
    let es = d.plans@[q].entry@;
    &&& 0 <= n.rows && (n.pages@.len() > 0 ==> 0 < n.rows)
    &&& forall|c: int|
        0 <= c < n.caches@.len() ==> (#[trigger] n.caches@[c]).rows_per_page == n.rows
    &&& forall|y: int|
        0 <= y < x && page_by_params(#[trigger] es[y]) ==> exists|w: ((int, int), int, int)|
         #[trigger]
            page_at(d, q, y, n, w)
    &&& forall|y: int|
        0 <= y < x && state_by_params(#[trigger] es[y]) ==> n.rows == 1 && exists|
            w: ((int, int), UnitFacts, int),
        | #[trigger]
            state_at(d, q, y, n, w)
}

/// Longer lists keep it.
proof fn lemma_found_more(d: DeploymentData, q: int, x: int, a: PlanNumbers, b: PlanNumbers)
    requires
        found_to(d, q, x, a),
        a.pages@.is_prefix_of(b.pages@) && a.caches@.is_prefix_of(b.caches@) && 0 < b.rows && (
        a.rows == b.rows || a.pages@.len() == 0),
        forall|c: int|
            0 <= c < b.caches@.len() ==> (#[trigger] b.caches@[c]).rows_per_page == b.rows,
    ensures
        found_to(d, q, x, b),
{
    reveal(found_to);
    let es = d.plans@[q].entry@;
    assert forall|y: int| 0 <= y < x && page_by_params(#[trigger] es[y]) implies exists|
        w: ((int, int), int, int),
    | #[trigger]
        page_at(d, q, y, b, w) by {
        let w = choose|w: ((int, int), int, int)| #[trigger] page_at(d, q, y, a, w);
        assert(b.pages@[w.2] == a.pages@[w.2] && b.caches@[w.1] == a.caches@[w.1]);
        assert(page_at(d, q, y, b, w));
    }
    assert forall|y: int| 0 <= y < x && state_by_params(#[trigger] es[y]) implies b.rows == 1
        && exists|w: ((int, int), UnitFacts, int)| #[trigger] state_at(d, q, y, b, w) by {
        let w = choose|w: ((int, int), UnitFacts, int)| #[trigger] state_at(d, q, y, a, w);
        assert(b.pages@[w.2] == a.pages@[w.2]);
        assert(state_at(d, q, y, b, w));
    }
}

/// **The states that every plan of a deployment keeps**, read once for all its plans that copy:
/// each state is held against every plan.
pub struct DeploymentStates {
    list: Vec<StateRead>,
}

impl DeploymentStates {
    /// They are states that every plan of `d` keeps.
    pub closed spec fn kept_in(&self, d: DeploymentData) -> bool {
        forall|i: int| 0 <= i < self.list@.len() ==> read_kept(d, #[trigger] self.list@[i])
    }

    /// The states of `d`; none if a plan of `d` does not keep one of them.
    pub fn read(d: &DeploymentData, steps: &mut u64) -> (r: Self)
        requires
            input_bounds_ok(*d),
        ensures
            r.kept_in(*d),
    {
        DeploymentStates {
            list: match states_read(d, steps) {
                Ok(x) => x.1,
                Err(_) => Vec::new(),
            },
        }
    }
}

/// **The numbers of plan `q`, which copies.** The caller asks once a plan, when the session opens,
/// with the deployment's states read once for all of them.
///
/// # Errors
/// [`NoNumbers`].
pub fn copy_numbers(d: &DeploymentData, q: usize, states: &DeploymentStates, steps: &mut u64) -> (r:
    Result<PlanNumbers, NoNumbers>)
    requires
        q < d.plans@.len() && states.kept_in(*d),
    ensures
        r matches Ok(n) ==> numbers_of(*d, q as int, n),
{
    let states = &states.list;
    let mut n = PlanNumbers { pages: Vec::new(), caches: Vec::new(), rows: 0 };
    let mut x: usize = 0;
    proof {
        reveal(found_to);
    }
    while x < d.plans[q].entry.len()
        invariant
            q < d.plans@.len() && x <= d.plans@[q as int].entry@.len() && found_to(
                *d,
                q as int,
                x as int,
                n,
            ),
            forall|i: int| 0 <= i < states@.len() ==> read_kept(*d, #[trigger] states@[i]),
            n.caches@.len() > 0 ==> n.pages@.len() > 0,
        decreases d.plans@[q as int].entry@.len() - x,
    {
        let a = &d.plans[q].entry[x];
        let ghost was = n;
        if page_by_params_x(a) {
            let page = match page_of(d, (q, x), steps) {
                Some(page) => page,
                None => return Err(NoNumbers::Fact { fact: x }),
            };
            let ghost of = page.of@;
            let (c, k) = (page.cache, page.at);
            if n.pages.len() > 0 && n.rows != c.rows_per_page {
                return Err(NoNumbers::Rows { fact: x });
            }
            n.rows = c.rows_per_page;
            let i = page_place(&mut n.pages, k);
            let j = cache_place(&mut n.caches, c);
            proof {
                assert forall|e: int| 0 <= e < n.caches@.len() implies (
                #[trigger] n.caches@[e]).rows_per_page == n.rows by {
                    if e < was.caches@.len() {
                        assert(n.caches@[e] == was.caches@[e]);
                        reveal(found_to);
                    }
                }
                lemma_found_more(*d, q as int, x as int, was, n);
                assert(page_at(*d, q as int, x as int, n, (of, j as int, i as int)));
                assert(!state_by_params(*a)) by {
                    reveal(page_by_params);
                    reveal(state_by_params);
                }
                reveal(found_to);
            }
        } else if state_by_params_x(a) {
            let k = match state_of(d, (q, x), states, steps) {
                Some(k) => k,
                None => return Err(NoNumbers::Fact { fact: x }),
            };
            if n.pages.len() > 0 && n.rows != 1 {
                return Err(NoNumbers::Rows { fact: x });
            }
            n.rows = 1;
            let i = page_place(&mut n.pages, k);
            proof {
                let w = lemma_a_state(*d, (q as int, x as int), k);
                assert(n.caches@.is_prefix_of(n.caches@));
                assert forall|e: int| 0 <= e < n.caches@.len() implies (
                #[trigger] n.caches@[e]).rows_per_page == n.rows by {
                    reveal(found_to);
                }
                lemma_found_more(*d, q as int, x as int, was, n);
                assert(state_at(*d, q as int, x as int, n, (w.0, w.1, i as int)));
                reveal(found_to);
            }
        } else {
            proof {
                reveal(found_to);
            }
        }
        x += 1;
    }
    if n.pages.is_empty() {
        return Err(NoNumbers::Nothing);
    }
    check_apart(&n.pages, d.plans[q].frame.params.len())?;
    proof {
        reveal(found_to);
        reveal(numbers_of);
    }
    Ok(n)
}

} // verus!
