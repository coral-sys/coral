//! **What the check of the kept buffers asks once**: which allocations lie in each place
//! (`InPlaces`), listed in one pass over all plans, and which plan's buffer was found right
//! (`FoundRight`), for a plan that has the same buffer needs no other answer (`lemma_kept_alike`).
use super::*;
use coral_collections::nested_lists::NestedLists;

verus! {

// ---------------------------------------------------------------- Who lies in a place
/// Allocation `a` of plan `p` is on the list.
spec fn has(l: Seq<(usize, usize)>, p: int, a: int) -> bool {
    exists|k: int| 0 <= k < l.len() && (#[trigger] l[k]).0 == p && l[k].1 == a
}

/// Each allocation of the first `n` plans, and each of the first `m` of the next, is on the list of
/// its place, if there is a list for it: one without a place is left out. And every list names
/// plans alone.
#[verifier::opaque]
spec fn placed_listed(l: NestedLists<(usize, usize)>, ats: Ragged<usize>, n: int, m: int) -> bool {
    &&& forall|p: int, a: int|
        0 <= p < ats@.len() && 0 <= a < ats@[p].len() && (p < n || p == n && a < m) && (
        #[trigger] ats@[p][a]) < l@.len() ==> has(l@[ats@[p][a] as int], p, a)
    &&& forall|h: int, k: int|
        0 <= h < l@.len() && 0 <= k < l@[h].len() ==> (#[trigger] l@[h][k]).0 < ats@.len()
}

/// One allocation more, on the list of its place.
proof fn lemma_listed_more(
    l: NestedLists<(usize, usize)>,
    r: NestedLists<(usize, usize)>,
    ats: Ragged<usize>,
    p: usize,
    a: usize,
)
    requires
        placed_listed(l, ats, p as int, a as int),
        p < ats@.len() && a < ats@[p as int].len() && ats@[p as int][a as int] < l@.len(),
        ({
            let h = ats@[p as int][a as int] as int;
            r@ == l@.update(h, l@[h].push((p, a)))
        }),
    ensures
        placed_listed(r, ats, p as int, a + 1),
{
    reveal(placed_listed);
    let h = ats@[p as int][a as int] as int;
    assert(r@[h][l@[h].len() as int] == (p, a));
    assert forall|p2: int, a2: int|
        0 <= p2 < ats@.len() && 0 <= a2 < ats@[p2].len() && (p2 < p || p2 == p && a2 < a + 1) && (
        #[trigger] ats@[p2][a2]) < r@.len() implies has(r@[ats@[p2][a2] as int], p2, a2) by {
        let g = ats@[p2][a2] as int;
        if p2 < p || a2 < a {
            assert(has(l@[g], p2, a2));
            let k = choose|k: int|
                0 <= k < l@[g].len() && (#[trigger] l@[g][k]).0 == p2 && l@[g][k].1 == a2;
            assert(r@[g][k] == l@[g][k]);
        }
    }
    assert forall|g: int, k: int| 0 <= g < r@.len() && 0 <= k < r@[g].len() implies (
    #[trigger] r@[g][k]).0 < ats@.len() by {
        if g != h || k < l@[h].len() {
            assert(r@[g][k] == l@[g][k]);
        }
    }
}

/// For each place the allocations that lie in it, by plan and number.
pub(super) struct InPlaces {
    of: NestedLists<(usize, usize)>,
}

impl InPlaces {
    /// These are the places of `ats`.
    pub(super) closed spec fn of(self, ats: Ragged<usize>) -> bool {
        placed_listed(self.of, ats, ats@.len() as int, 0)
    }

    /// One pass over the allocations of all plans, for a session with so many places. An allocation
    /// whose number is none of theirs has no place yet, and lies on no list.
    pub(super) fn list(ats: &Ragged<usize>, places: usize) -> (r: Self)
        ensures
            r.of(*ats),
    {
        let mut of: NestedLists<(usize, usize)> = NestedLists::with_lists(places);
        assert(placed_listed(of, *ats, 0, 0)) by {
            reveal(placed_listed);
        }
        let mut p: usize = 0;
        while p < ats.rows()
            invariant
                p <= ats@.len(),
                placed_listed(of, *ats, p as int, 0),
            decreases ats@.len() - p,
        {
            let at = ats.row(p);
            let mut a: usize = 0;
            while a < at.len()
                invariant
                    p < ats@.len() && at@ == ats@[p as int] && a <= at@.len(),
                    placed_listed(of, *ats, p as int, a as int),
                decreases at@.len() - a,
            {
                let h = at[a];
                let ghost before = of;
                let _put = of.push(h, (p, a));
                proof {
                    if h < before@.len() {
                        lemma_listed_more(before, of, *ats, p, a);
                    } else {
                        reveal(placed_listed);
                    }
                }
                a += 1;
            }
            assert(placed_listed(of, *ats, p + 1, 0)) by {
                reveal(placed_listed);
            }
            p += 1;
        }
        InPlaces { of }
    }

    /// The allocations in place `h`: all of them, each of a plan. None if there is no such place.
    fn list_at(&self, h: usize, Ghost(ats): Ghost<Ragged<usize>>) -> (r: Option<&[(usize, usize)]>)
        requires
            self.of(ats),
        ensures
            r matches Some(l) ==> forall|p: int, a: int|
                0 <= p < ats@.len() && 0 <= a < ats@[p].len() && #[trigger] ats@[p][a] == h ==> has(
                    l@,
                    p,
                    a,
                ),
            r matches Some(l) ==> forall|k: int|
                0 <= k < l@.len() ==> (#[trigger] l@[k]).0 < ats@.len(),
    {
        proof {
            reveal(placed_listed);
        }
        let r = self.of.list(h);
        assert(r matches Some(l) ==> forall|k: int|
            0 <= k < l@.len() ==> #[trigger] l@[k] == self.of@[h as int][k]);
        r
    }
}

// ---------------------------------------------------------------- One answer for all plans that
// have the buffer
/// **A buffer that has one home in a plan has it in each plan with the same buffer.**
proof fn lemma_kept_alike(d: DeploymentData, ats: Ragged<usize>, q0: int, q: int, b: u64)
    requires
        0 <= q0 < d.plans@.len() && 0 <= q < d.plans@.len() && ats@.len() == d.plans@.len(),
        kept_allocation_range_ok(d, ats, q0, b) && same_buffer(d, q0, q, b),
    ensures
        kept_allocation_range_ok(d, ats, q, b),
{
    reveal(kept_allocation_range_ok);
    let (f0, f) = (d.plans@[q0].frame, d.plans@[q].frame);
    let x = f.buffers@[b as int];
    let a = x.alloc as int;
    let (s, t) = (f0.allocs@[a].tiles@, f.allocs@[a].tiles@);
    assert(linears_den(s) == linears_den(t)) by {
        assert(f0.allocs@[a].den().tiles == f.allocs@[a].den().tiles);
    }
    assert(s.len() == t.len()) by {
        assert(linears_den(s).len() == s.len() && linears_den(t).len() == t.len());
    }
    assert(span_fixed(f, b as int)) by {
        reveal(span_fixed);
        assert forall|k: int|
            0 <= k < t.len() && constant_size(s[k]) implies #[trigger] constant_size(t[k]) by {
            assert(linears_den(s)[k] == s[k].den() && linears_den(t)[k] == t[k].den());
            assert(s[k].den().terms.len() == s[k].terms@.len() && t[k].den().terms.len()
                == t[k].terms@.len());
            assert(s[k].den().stride_terms.len() == s[k].stride_terms@.len()
                && t[k].den().stride_terms.len() == t[k].stride_terms@.len());
        }
        let y = f0.buffers@[b as int];
        assert(y == x);
        assert forall|k: int| 0 <= k < x.first implies #[trigger] constant_size(t[k]) by {
            assert(constant_size(s[k]));
        }
        if x.first + x.count != t.len() {
            assert forall|k: int| x.first <= k < x.first + x.count implies #[trigger] constant_size(
                t[k],
            ) by {
                assert(constant_size(s[k]));
            }
        }
    }
    assert(a < ats@[q].len() && ats@[q][a] == ats@[q0][a] && sizes_agree(f0, f, b as int));
    assert forall|p: int| 0 <= p < d.plans@.len() && #[trigger] same_buffer(d, q, p, b) implies a
        < ats@[p].len() && ats@[p][a] == ats@[q][a] && sizes_agree(
        f,
        d.plans@[p].frame,
        b as int,
    ) by {
        let g = d.plans@[p].frame;
        assert(same_buffer(d, q0, p, b));
        assert(sizes_agree(f0, g, b as int));
        lemma_sizes_agree(f0, f, g, b as int);
    }
    assert forall|p: int, a2: int|
        0 <= p < d.plans@.len() && 0 <= a2 < ats@[p].len() && #[trigger] ats@[p][a2]
            == ats@[q][a] implies a2 == a && same_buffer(d, q, p, b) by {
        assert(ats@[p][a2] == ats@[q0][a]);
        assert(same_buffer(d, q0, p, b));
    }
}

/// Sizes that `f0` has as `f` and as `g` are alike in `f` and `g`.
proof fn lemma_sizes_agree(f0: FrameData, f: FrameData, g: FrameData, b: int)
    requires
        sizes_agree(f0, f, b) && sizes_agree(f0, g, b),
        f0.buffers@[b] == f.buffers@[b],
        linears_den(f0.allocs@[f0.buffers@[b].alloc as int].tiles@) == linears_den(
            f.allocs@[f.buffers@[b].alloc as int].tiles@,
        ),
    ensures
        sizes_agree(f, g, b),
{
    reveal(sizes_agree);
    let x = f.buffers@[b];
    let ts = linears_den(f.allocs@[x.alloc as int].tiles@);
    assert forall|k: int| 0 <= k < x.first + x.count && k < ts.len() implies one_size(
        f,
        g,
        #[trigger] ts[k],
    ) by {
        assert(one_size(f0, f, ts[k]) && one_size(f0, g, ts[k]));
        reveal(one_size);
        assert forall|t: int| 0 <= t < ts[k].terms.len() implies one_term(
            f,
            g,
            (#[trigger] ts[k].terms[t]).1,
        ) by {
            let v = ts[k].terms[t].1;
            assert(one_term(f0, f, v) && one_term(f0, g, v));
        }
    }
}

/// For each buffer's number the last plan whose buffer was found right, if there is one.
pub(super) struct FoundRight {
    by: Vec<Option<usize>>,
}

impl FoundRight {
    /// Each of these plans has its buffer in one home.
    pub(super) closed spec fn of(self, d: DeploymentData, ats: Ragged<usize>) -> bool {
        forall|b: int|
            0 <= b < self.by@.len() ==> (#[trigger] self.by@[b] matches Some(q) ==> q
                < d.plans@.len() && kept_allocation_range_ok(d, ats, q as int, b as u64))
    }

    /// Nothing was asked yet.
    pub(super) fn nothing(Ghost(d): Ghost<DeploymentData>, Ghost(ats): Ghost<Ragged<usize>>) -> (r:
        Self)
        ensures
            r.of(d, ats),
    {
        FoundRight { by: Vec::new() }
    }

    /// Whether an answer is there for buffer `b` of plan `q`: its own, or that of a plan with the
    /// same buffer.
    fn knows(&self, d: &DeploymentData, q: usize, b: u64, Ghost(ats): Ghost<Ragged<usize>>) -> (r:
        bool)
        requires
            q < d.plans@.len() && ats@.len() == d.plans@.len(),
            self.of(*d, ats),
        ensures
            r ==> kept_allocation_range_ok(*d, ats, q as int, b),
    {
        if b >= self.by.len() as u64 {
            return false;
        }
        match self.by[b as usize] {
            Some(q0) => if q0 == q {
                true
            } else if same_buffer_x(d, q0, q, b) {
                proof {
                    lemma_kept_alike(*d, ats, q0 as int, q as int, b);
                }
                true
            } else {
                false
            },
            None => false,
        }
    }

    /// Buffer `b` of plan `q` was found right.
    fn keep(&mut self, d: &DeploymentData, q: usize, b: usize, Ghost(ats): Ghost<Ragged<usize>>)
        requires
            q < d.plans@.len() && kept_allocation_range_ok(*d, ats, q as int, b as u64),
            old(self).of(*d, ats),
        ensures
            final(self).of(*d, ats),
    {
        while self.by.len() <= b
            invariant
                self.of(*d, ats),
            decreases b + 1 - self.by@.len(),
        {
            self.by.push(None);
        }
        self.by.set(b, Some(q));
    }
}

// ---------------------------------------------------------------- The two questions
/// `kept_allocation_range_ok` for buffer `b` of plan `q`, or the refusal by name.
pub(super) fn check_kept_buffer(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    places: &InPlaces,
    asked: &mut FoundRight,
    q: usize,
    b: u64,
) -> (r: Result<(), FrameFault>)
    requires
        q < d.plans@.len(),
        ats@.len() == d.plans@.len(),
        places.of(*ats) && old(asked).of(*d, *ats),
    ensures
        final(asked).of(*d, *ats),
        r is Ok ==> kept_allocation_range_ok(*d, *ats, q as int, b),
{
    if asked.knows(d, q, b, Ghost(*ats)) {
        return Ok(());
    }
    let f = &d.plans[q].frame;
    if b >= f.buffers.len() as u64 || !check_span_fixed(f, b as usize) {
        return Err(FrameFault::KeptMoves(q, b));
    }
    let bx = b as usize;
    let a64 = f.buffers[bx].alloc;
    if a64 >= ats.row(q).len() as u64 {
        return Err(FrameFault::KeptMoves(q, b));
    }
    let a = a64 as usize;
    let h = ats.row(q)[a];
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            q < d.plans@.len(),
            ats@.len() == d.plans@.len(),
            asked.of(*d, *ats),
            p <= d.plans@.len(),
            a == d.plans@[q as int].frame.buffers@[b as int].alloc,
            a < ats@[q as int].len() && h == ats@[q as int][a as int],
            *f == d.plans@[q as int].frame,
            bx == b && b < f.buffers@.len() && span_fixed(*f, b as int),
            forall|p2: int|
                0 <= p2 < p && #[trigger] same_buffer(*d, q as int, p2, b) ==> a < ats@[p2].len()
                    && ats@[p2][a as int] == h && sizes_agree(*f, d.plans@[p2].frame, b as int),
        decreases d.plans@.len() - p,
    {
        if same_buffer_x(d, q, p, b) {
            let at = ats.row(p);
            if a >= at.len() || at[a] != h {
                return Err(FrameFault::KeptElsewhere(p, b));
            }
            if !check_sizes_agree(f, &d.plans[p].frame, bx) {
                return Err(FrameFault::KeptSize(p, b));
            }
        }
        p += 1;
    }
    let Some(there) = places.list_at(h, Ghost(*ats)) else {
        return Err(FrameFault::KeptMoves(q, b));
    };
    let mut k: usize = 0;
    while k < there.len()
        invariant
            q < d.plans@.len() && ats@.len() == d.plans@.len() && k <= there@.len(),
            asked.of(*d, *ats),
            forall|i: int| 0 <= i < there@.len() ==> (#[trigger] there@[i]).0 < ats@.len(),
            forall|i: int|
                0 <= i < k ==> (#[trigger] there@[i]).1 == a && same_buffer(
                    *d,
                    q as int,
                    there@[i].0 as int,
                    b,
                ),
        decreases there@.len() - k,
    {
        let (p2, a2) = there[k];
        if a2 != a || !same_buffer_x(d, q, p2, b) {
            return Err(FrameFault::KeptRangeShared(p2, a2));
        }
        k += 1;
    }
    proof {
        reveal(kept_allocation_range_ok);
        assert forall|p2: int, a2: int|
            0 <= p2 < d.plans@.len() && 0 <= a2 < ats@[p2].len() && #[trigger] ats@[p2][a2]
                == ats@[q as int][a as int] implies a2 == a && same_buffer(*d, q as int, p2, b) by {
            assert(has(there@, p2, a2));
        }
    }
    asked.keep(d, q, bx, Ghost(*ats));
    Ok(())
}

/// `file_allocation_range_ok` for buffer `b` of plan `q`, or the refusal by name.
pub(super) fn check_file_buffer(
    d: &DeploymentData,
    ats: &Ragged<usize>,
    places: &InPlaces,
    q: usize,
    b: u64,
) -> (r: Result<(), FrameFault>)
    requires
        q < d.plans@.len(),
        ats@.len() == d.plans@.len(),
        places.of(*ats),
    ensures
        r is Ok ==> file_allocation_range_ok(*d, *ats, q as int, b),
{
    let f = &d.plans[q].frame;
    if b >= f.buffers.len() as u64 || !check_span_fixed(f, b as usize) {
        return Err(FrameFault::KeptMoves(q, b));
    }
    let a64 = f.buffers[b as usize].alloc;
    if a64 >= ats.row(q).len() as u64 {
        return Err(FrameFault::KeptMoves(q, b));
    }
    let a = a64 as usize;
    let h = ats.row(q)[a];
    let Some(there) = places.list_at(h, Ghost(*ats)) else {
        return Err(FrameFault::KeptMoves(q, b));
    };
    let mut k: usize = 0;
    while k < there.len()
        invariant
            k <= there@.len(),
            forall|i: int| 0 <= i < k ==> (#[trigger] there@[i]).0 == q && there@[i].1 == a,
        decreases there@.len() - k,
    {
        let (p2, a2) = there[k];
        if p2 != q || a2 != a {
            return Err(FrameFault::KeptRangeShared(p2, a2));
        }
        k += 1;
    }
    proof {
        reveal(file_allocation_range_ok);
        assert forall|p2: int, a2: int|
            0 <= p2 < d.plans@.len() && 0 <= a2 < ats@[p2].len() && #[trigger] ats@[p2][a2]
                == ats@[q as int][a as int] implies p2 == q && a2 == a by {
            assert(has(there@, p2, a2));
        }
    }
    Ok(())
}

} // verus!
