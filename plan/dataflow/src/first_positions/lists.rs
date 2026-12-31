//! The lists of a plan's writes and reads, each entry with the event that it stands for.
#[cfg(verus_keep_ghost)]
use super::{
    at_den, cell_there, cell_valid, cells_listed, cells_of, event_at, lemma_lens, on_list,
    units_listed,
};
use coral_graph_ir::steps::count;
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// One cell more.
pub(super) proof fn lemma_cell_listed(
    vs: Seq<ViewData>,
    of_writes: bool,
    at: (usize, usize),
    l0: Seq<(usize, usize, usize, usize)>,
    was: Seq<(usize, usize, usize, usize)>,
    c: (usize, usize),
)
    requires
        cells_listed(vs, of_writes, at, l0, was, c.0 as int, c.1 as int) && c.0 < vs.len() && c.1
            < cells_of(vs[c.0 as int], of_writes).len(),
    ensures
        cells_listed(vs, of_writes, at, l0, was.push((at.0, at.1, c.0, c.1)), c.0 as int, c.1 + 1),
{
    reveal(cells_listed);
    let l = was.push((at.0, at.1, c.0, c.1));
    assert(at_den(l[was.len() as int]) == (at.0 as int, at.1 as int, c.0 as int, c.1 as int));
    assert forall|n: int| 0 <= n < was.len() implies #[trigger] l[n] == was[n] by {}
    assert forall|x: int, y: int|
        0 <= x < vs.len() && 0 <= y < cells_of(vs[x], of_writes).len() && (x < c.0 || (x == c.0 && y
            < c.1 + 1)) implies #[trigger] on_list(l, at, x, y) by {
        if x < c.0 || y < c.1 {
            assert(on_list(was, at, x, y));
            let n = choose|n: int|
                0 <= n < was.len() && at_den(#[trigger] was[n]) == (at.0 as int, at.1 as int, x, y);
            assert(l[n] == was[n]);
        }
    }
    assert forall|n: int| l0.len() <= n < l.len() implies cell_valid(
        vs,
        of_writes,
        at,
        #[trigger] l[n],
    ) by {
        if n < was.len() {
            assert(l[n] == was[n]);
        }
    }
}

/// With all the cells of view `v`, the next view begins.
pub(super) proof fn lemma_view_listed(
    vs: Seq<ViewData>,
    of_writes: bool,
    at: (usize, usize),
    l0: Seq<(usize, usize, usize, usize)>,
    l: Seq<(usize, usize, usize, usize)>,
    v: int,
)
    requires
        0 <= v < vs.len() && cells_listed(
            vs,
            of_writes,
            at,
            l0,
            l,
            v,
            cells_of(vs[v], of_writes).len() as int,
        ),
    ensures
        cells_listed(vs, of_writes, at, l0, l, v + 1, 0),
{
    reveal(cells_listed);
}

/// Lists the cells of one event's views.
pub(super) fn list_cells(
    vs: &Vec<ViewData>,
    of_writes: bool,
    at: (usize, usize),
    l: &mut Vec<(usize, usize, usize, usize)>,
)
    ensures
        cells_listed(vs@, of_writes, at, old(l)@, final(l)@, vs@.len() as int, 0),
{
    let ghost l0 = l@;
    let mut v: usize = 0;
    proof {
        reveal(cells_listed);
    }
    while v < vs.len()
        invariant
            v <= vs@.len() && cells_listed(vs@, of_writes, at, l0, l@, v as int, 0),
        decreases vs@.len() - v,
    {
        let cs = if of_writes {
            &vs[v].write_units
        } else {
            &vs[v].cells
        };
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                v < vs@.len() && c <= cs@.len() && cs@ == cells_of(vs@[v as int], of_writes)
                    && cells_listed(vs@, of_writes, at, l0, l@, v as int, c as int),
            decreases cs@.len() - c,
        {
            let ghost was = l@;
            l.push((at.0, at.1, v, c));
            proof {
                lemma_cell_listed(vs@, of_writes, at, l0, was, (v, c));
            }
            c += 1;
        }
        proof {
            lemma_view_listed(vs@, of_writes, at, l0, l@, v as int);
        }
        v += 1;
    }
}

/// One event more.
pub(super) proof fn lemma_event_listed(
    d: DeploymentData,
    q: int,
    of_writes: bool,
    l0: Seq<(usize, usize, usize, usize)>,
    l: Seq<(usize, usize, usize, usize)>,
    u: usize,
    j: usize,
)
    requires
        0 <= q < d.plans@.len() && u < d.plans@[q].units@.len()
            && d.plans@[q].units@[u as int].contract.0 < d.contracts@.len(),
        j < d.contracts@[d.plans@[q].units@[u as int].contract.0 as int].events@.len(),
        units_listed(d, q, of_writes, l0, u as int, j as int),
        ({
            let e = event_at(d, q, (u as int, j as int));
            let vs = if of_writes {
                e.writes@
            } else {
                e.reads@
            };
            cells_listed(vs, of_writes, (u, j), l0, l, vs.len() as int, 0) && vs.len() <= usize::MAX
                && forall|x: int|
                0 <= x < vs.len() ==> cells_of(#[trigger] vs[x], of_writes).len() <= usize::MAX
        }),
    ensures
        units_listed(d, q, of_writes, l, u as int, j + 1),
{
    reveal(units_listed);
    reveal(cells_listed);
    let e = event_at(d, q, (u as int, j as int));
    let vs = if of_writes {
        e.writes@
    } else {
        e.reads@
    };
    assert forall|w: (int, int, int, int)| #[trigger]
        cell_there(d, q, of_writes, w) && (w.0 < u || (w.0 == u && w.1 < j + 1)) implies exists|
        n: int,
    |
        0 <= n < l.len() && at_den(#[trigger] l[n]) == w by {
        if w.0 == u && w.1 == j {
            assert(on_list(l, (u, j), w.2, w.3));
            let n = choose|n: int|
                0 <= n < l.len() && at_den(#[trigger] l[n]) == (u as int, j as int, w.2, w.3);
            assert(at_den(l[n]) == w);
        } else {
            let n = choose|n: int| 0 <= n < l0.len() && at_den(#[trigger] l0[n]) == w;
            assert(l[n] == l0[n]);
        }
    }
    assert forall|n: int| 0 <= n < l.len() implies cell_there(
        d,
        q,
        of_writes,
        at_den(#[trigger] l[n]),
    ) by {
        if n < l0.len() {
            assert(l[n] == l0[n]);
        } else {
            assert(cell_valid(vs, of_writes, (u, j), l[n]));
        }
    }
}

/// The cells that plan `q` writes, or reads, each by its unit, event, view and cell, in this order.
/// `None`: a unit names a contract that there is not.
pub(super) fn list_plan(d: &DeploymentData, q: usize, of_writes: bool, steps: &mut u64) -> (r:
    Option<Vec<(usize, usize, usize, usize)>>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Some(l) ==> units_listed(
            *d,
            q as int,
            of_writes,
            l@,
            d.plans@[q as int].units@.len() as int,
            0,
        ),
        r matches Some(l) ==> forall|u: int|
            0 <= u < d.plans@[q as int].units@.len() ==> (
            #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len(),
{
    let us = &d.plans[q].units;
    let mut l: Vec<(usize, usize, usize, usize)> = Vec::new();
    let mut u: usize = 0;
    proof {
        reveal(units_listed);
    }
    while u < us.len()
        invariant
            q < d.plans@.len() && *us == d.plans@[q as int].units && u <= us@.len() && units_listed(
                *d,
                q as int,
                of_writes,
                l@,
                u as int,
                0,
            ),
            forall|x: int| 0 <= x < u ==> (#[trigger] us@[x]).contract.0 < d.contracts@.len(),
        decreases us@.len() - u,
    {
        let k = us[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return None;
        }
        let es = &d.contracts[k as usize].events;
        count(steps, es.len() as u64);
        let mut j: usize = 0;
        while j < es.len()
            invariant
                q < d.plans@.len() && *us == d.plans@[q as int].units && u < us@.len() && k
                    == us@[u as int].contract.0 && k < d.contracts@.len() && *es
                    == d.contracts@[k as int].events,
                j <= es@.len() && units_listed(*d, q as int, of_writes, l@, u as int, j as int),
            decreases es@.len() - j,
        {
            let ghost l0 = l@;
            let vs = if of_writes {
                &es[j].writes
            } else {
                &es[j].reads
            };
            list_cells(vs, of_writes, (u, j), &mut l);
            proof {
                lemma_lens(vs, of_writes);
                lemma_event_listed(*d, q as int, of_writes, l0, l@, u, j);
            }
            j += 1;
        }
        proof {
            reveal(units_listed);
        }
        u += 1;
    }
    Some(l)
}

} // verus!
