//! **Two buffers of a kernel that stand in turns** (`in_turns`): columns of the same rows, as the
//! queries and the gates of a recurrent layer are. As ranges they lie on each other, and no byte is
//! of both. What a kernel loads is told by the declaration itself, cell by cell, in its views; put
//! where the plan puts the two buffers, no cell of the one meets one of the other, at any row and
//! any legal count (`boxed_cells::never_meet`). Nobody says a step or a width beside them.
//!
//! Not taken: a buffer that the kernel stores into, a place that hangs on a parameter, a cell whose
//! place a word tells, and a buffer of which no view has a cell, such as a table that is only told
//! of in facts.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::words::NoWord;
use super::*;
use crate::contract_bytes::placed::RolePlace;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::boxed_cells::{boxed, never_meet, Boxed};
use coral_plan_analysis::boxed_cells::{boxed_ref, check_never_meet};
use coral_plan_analysis::overlap::answered::Answers;

verus! {

/// Cell `c` is one of view `v`, or one that a write through `v` stores.
spec fn in_view(v: ViewData, c: CellData) -> bool {
    v.cells@.contains(c) || v.write_units@.contains(c)
}

/// `v` is the view of `k` that `at` names. `at.0` says where it stands: 0 is read `at.2` of event
/// `at.1`, 1 is write `at.2` of that event, 2 is the view of input `at.1`, and 3 that of output
/// `at.1`.
spec fn view_at(k: ContractData, at: (int, int, int), v: ViewData) -> bool {
    ||| at.0 == 0 && 0 <= at.1 < k.events@.len() && 0 <= at.2 < k.events@[at.1].reads@.len() && v
        == k.events@[at.1].reads@[at.2]
    ||| at.0 == 1 && 0 <= at.1 < k.events@.len() && 0 <= at.2 < k.events@[at.1].writes@.len() && v
        == k.events@[at.1].writes@[at.2]
    ||| at.0 == 2 && 0 <= at.1 < k.inputs@.len() && v == k.inputs@[at.1].view
    ||| at.0 == 3 && 0 <= at.1 < k.outputs@.len() && v == k.outputs@[at.1].view
}

/// Some view of `k` has cell `c` of view `v`, which is of buffer `i`.
spec fn touches(k: ContractData, i: int, v: ViewData, c: CellData) -> bool {
    c.buffer.0 == i && in_view(v, c) && exists|at: (int, int, int)| #[trigger] view_at(k, at, v)
}

/// No event of `k` writes into buffer `i`, and no output lies there.
spec fn never_stored(k: ContractData, i: int) -> bool {
    forall|at: (int, int, int), v: ViewData, c: CellData|
        (at.0 == 1 || at.0 == 3) && #[trigger] view_at(k, at, v) && #[trigger] in_view(v, c)
            ==> c.buffer.0 != i
}

/// Cell `c` over the box of view `v`, whose buffer begins at `p` in the plan's.
spec fn put_at(p: RolePlace, v: ViewData, c: CellData) -> Boxed {
    Boxed { by: p.at.constant as int, ..boxed(v, c) }
}

/// No word tells where the two cells lie, each has a byte, and they share none at any two rows, for
/// every legal value of the kernel's parameters: the overlap rule says it of the declaration alone,
/// with no fact and no guard.
spec fn share_no_byte(
    ps: Seq<(i64, i64)>,
    p: RolePlace,
    v: ViewData,
    c: CellData,
    q: RolePlace,
    w: ViewData,
    d: CellData,
) -> bool {
    c.width > 0 && d.width > 0 && never_meet(ps, put_at(p, v, c), put_at(q, w, d))
}

/// The place hangs on nothing.
spec fn plain(p: RolePlace) -> bool {
    p.at.terms@.len() == 0 && p.at.stride_terms@.len() == 0
}

/// **Buffers `i` and `j` of the kernel, which begin at `p` and `q`, stand in turns**: the kernel
/// only reads both, no word of the contract lies in either, its views have cells of both, and no
/// cell of the one shares a byte with one of the other.
pub(super) closed spec fn in_turns(
    x: DeclaredKernel,
    i: int,
    p: RolePlace,
    j: int,
    q: RolePlace,
) -> bool {
    &&& plain(p) && plain(q)
    &&& !x.roles@[i].scratch && !x.roles@[j].scratch && never_stored(x.contract, i) && never_stored(
        x.contract,
        j,
    )
    &&& x.contract.no_word(i as u64) && x.contract.no_word(j as u64)
    &&& exists|v: ViewData, c: CellData| touches(x.contract, i, v, c)
    &&& exists|v: ViewData, c: CellData| touches(x.contract, j, v, c)
    &&& forall|v: ViewData, c: CellData, w: ViewData, d: CellData| #[trigger]
        touches(x.contract, i, v, c) && #[trigger] touches(x.contract, j, w, d) ==> share_no_byte(
            x.params@,
            p,
            v,
            c,
            q,
            w,
            d,
        )
}

/// `s` has cell `c` of view `v`.
spec fn has(s: Seq<(&ViewData, &CellData)>, v: ViewData, c: CellData) -> bool {
    exists|n: int| 0 <= n < s.len() && *(#[trigger] s[n]).0 == v && *s[n].1 == c
}

/// `t` is `s` and more.
spec fn goes_on(s: Seq<(&ViewData, &CellData)>, t: Seq<(&ViewData, &CellData)>) -> bool {
    s.len() <= t.len() && forall|n: int| 0 <= n < s.len() ==> #[trigger] t[n] == s[n]
}

proof fn lemma_goes_on(
    s: Seq<(&ViewData, &CellData)>,
    t: Seq<(&ViewData, &CellData)>,
    v: ViewData,
    c: CellData,
)
    requires
        goes_on(s, t) && has(s, v, c),
    ensures
        has(t, v, c),
{
    let n = choose|n: int| 0 <= n < s.len() && *(#[trigger] s[n]).0 == v && *s[n].1 == c;
    assert(t[n] == s[n]);
}

/// What holds of each two that are listed holds of each two cells.
proof fn lemma_listed_share_no_byte(
    ps: Seq<(i64, i64)>,
    us: Seq<(&ViewData, &CellData)>,
    p: RolePlace,
    vs: Seq<(&ViewData, &CellData)>,
    q: RolePlace,
    x: (ViewData, CellData),
    y: (ViewData, CellData),
)
    requires
        has(us, x.0, x.1) && has(vs, y.0, y.1),
        forall|m: int, n: int|
            0 <= m < us.len() && 0 <= n < vs.len() ==> share_no_byte(
                ps,
                p,
                *(#[trigger] us[m]).0,
                *us[m].1,
                q,
                *(#[trigger] vs[n]).0,
                *vs[n].1,
            ),
    ensures
        share_no_byte(ps, p, x.0, x.1, q, y.0, y.1),
{
    let m = choose|m: int| 0 <= m < us.len() && *(#[trigger] us[m]).0 == x.0 && *us[m].1 == x.1;
    let n = choose|n: int| 0 <= n < vs.len() && *(#[trigger] vs[n]).0 == y.0 && *vs[n].1 == y.1;
    assert(share_no_byte(ps, p, *us[m].0, *us[m].1, q, *vs[n].0, *vs[n].1));
}

/// Adds the cells of `cs`, which are of view `v`, that lie in buffer `i`.
fn put_cells<'a>(
    v: &'a ViewData,
    cs: &'a Vec<CellData>,
    i: u64,
    out: &mut Vec<(&'a ViewData, &'a CellData)>,
)
    ensures
        goes_on(old(out)@, final(out)@),
        forall|m: int|
            0 <= m < cs@.len() && (#[trigger] cs@[m]).buffer.0 == i ==> has(
                final(out)@,
                *v,
                cs@[m],
            ),
        forall|n: int|
            old(out)@.len() <= n < final(out)@.len() ==> *(#[trigger] final(out)@[n]).0 == *v
                && final(out)@[n].1.buffer.0 == i && cs@.contains(*final(out)@[n].1),
{
    let ghost o0 = out@;
    let mut m: usize = 0;
    while m < cs.len()
        invariant
            m <= cs@.len(),
            goes_on(o0, out@),
            forall|a: int|
                0 <= a < m && (#[trigger] cs@[a]).buffer.0 == i ==> has(out@, *v, cs@[a]),
            forall|n: int|
                o0.len() <= n < out@.len() ==> *(#[trigger] out@[n]).0 == *v && out@[n].1.buffer.0
                    == i && cs@.contains(*out@[n].1),
        decreases cs@.len() - m,
    {
        let c = &cs[m];
        if c.buffer.0 == i {
            let ghost before = out@;
            out.push((v, c));
            proof {
                assert(goes_on(before, out@));
                assert(cs@[m as int] == *c);
                assert(*out@[before.len() as int].0 == *v && *out@[before.len() as int].1 == *c);
                assert forall|a: int|
                    0 <= a < m + 1 && (#[trigger] cs@[a]).buffer.0 == i implies has(
                    out@,
                    *v,
                    cs@[a],
                ) by {
                    if a < m {
                        lemma_goes_on(before, out@, *v, cs@[a]);
                    }
                }
            }
        }
        m += 1;
    }
}

/// Adds the cells of view `v` that lie in buffer `i`.
fn put_view<'a>(v: &'a ViewData, i: u64, out: &mut Vec<(&'a ViewData, &'a CellData)>)
    ensures
        goes_on(old(out)@, final(out)@),
        forall|c: CellData| #[trigger]
            in_view(*v, c) && c.buffer.0 == i ==> has(final(out)@, *v, c),
        forall|n: int|
            old(out)@.len() <= n < final(out)@.len() ==> *(#[trigger] final(out)@[n]).0 == *v
                && final(out)@[n].1.buffer.0 == i && in_view(*v, *final(out)@[n].1),
{
    let ghost start = out@;
    put_cells(v, &v.cells, i, out);
    let ghost cells = out@;
    put_cells(v, &v.write_units, i, out);
    proof {
        assert forall|c: CellData| #[trigger] in_view(*v, c) && c.buffer.0 == i implies has(
            out@,
            *v,
            c,
        ) by {
            lemma_put(*v, i, cells, out@, c);
        }
        assert forall|n: int| start.len() <= n < out@.len() implies *(#[trigger] out@[n]).0 == *v
            && out@[n].1.buffer.0 == i && in_view(*v, *out@[n].1) by {
            if n < cells.len() {
                assert(out@[n] == cells[n]);
            }
        }
    }
}

/// A cell of `v` in buffer `i` is among those put: of its cells into `s`, of its write units into
/// `t`, which goes on from `s`.
proof fn lemma_put(
    v: ViewData,
    i: u64,
    s: Seq<(&ViewData, &CellData)>,
    t: Seq<(&ViewData, &CellData)>,
    c: CellData,
)
    requires
        in_view(v, c) && c.buffer.0 == i && goes_on(s, t),
        forall|m: int|
            0 <= m < v.cells@.len() && (#[trigger] v.cells@[m]).buffer.0 == i ==> has(
                s,
                v,
                v.cells@[m],
            ),
        forall|m: int|
            0 <= m < v.write_units@.len() && (#[trigger] v.write_units@[m]).buffer.0 == i ==> has(
                t,
                v,
                v.write_units@[m],
            ),
    ensures
        has(t, v, c),
{
    if v.cells@.contains(c) {
        let m = choose|m: int| 0 <= m < v.cells@.len() && v.cells@[m] == c;
        assert(v.cells@[m].buffer.0 == i);
        lemma_goes_on(s, t, v, c);
    } else {
        let m = choose|m: int| 0 <= m < v.write_units@.len() && v.write_units@[m] == c;
        assert(v.write_units@[m].buffer.0 == i);
    }
}

/// Whether one of `cs` lies in buffer `i`.
fn some_in(cs: &Vec<CellData>, i: u64) -> (r: bool)
    ensures
        !r ==> forall|c: CellData| #[trigger] cs@.contains(c) ==> c.buffer.0 != i,
{
    let mut m: usize = 0;
    while m < cs.len()
        invariant
            m <= cs@.len(),
            forall|a: int| 0 <= a < m ==> (#[trigger] cs@[a]).buffer.0 != i,
        decreases cs@.len() - m,
    {
        if cs[m].buffer.0 == i {
            return true;
        }
        m += 1;
    }
    false
}

/// The cells that `k` has of buffer `i`; `None` if an event writes there, or an output lies there.
fn cells_of(k: &ContractData, i: u64) -> (r: Option<Vec<(&ViewData, &CellData)>>)
    ensures
        r matches Some(l) ==> {
            &&& never_stored(*k, i as int)
            &&& forall|v: ViewData, c: CellData| #[trigger]
                touches(*k, i as int, v, c) ==> has(l@, v, c)
            &&& forall|n: int|
                0 <= n < l@.len() ==> touches(*k, i as int, *(#[trigger] l@[n]).0, *l@[n].1)
        },
{
    let mut out: Vec<(&ViewData, &CellData)> = Vec::new();
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|at: (int, int, int), v: ViewData, c: CellData|
                at.0 == 0 && at.1 < e && #[trigger] view_at(*k, at, v) && #[trigger] in_view(v, c)
                    && c.buffer.0 == i ==> has(out@, v, c),
            forall|at: (int, int, int), v: ViewData, c: CellData|
                at.0 == 1 && at.1 < e && #[trigger] view_at(*k, at, v) && #[trigger] in_view(v, c)
                    ==> c.buffer.0 != i,
            forall|n: int|
                0 <= n < out@.len() ==> touches(*k, i as int, *(#[trigger] out@[n]).0, *out@[n].1),
        decreases k.events@.len() - e,
    {
        let ev = &k.events[e];
        let mut n: usize = 0;
        while n < ev.writes.len()
            invariant
                e < k.events@.len() && *ev == k.events@[e as int],
                n <= ev.writes@.len(),
                forall|a: int, c: CellData|
                    0 <= a < n && #[trigger] in_view(ev.writes@[a], c) ==> c.buffer.0 != i,
            decreases ev.writes@.len() - n,
        {
            if some_in(&ev.writes[n].cells, i) || some_in(&ev.writes[n].write_units, i) {
                return None;
            }
            n += 1;
        }
        let ghost start = out@;
        let mut n: usize = 0;
        while n < ev.reads.len()
            invariant
                e < k.events@.len() && *ev == k.events@[e as int],
                n <= ev.reads@.len(),
                goes_on(start, out@),
                forall|a: int, c: CellData|
                    0 <= a < n && #[trigger] in_view(ev.reads@[a], c) && c.buffer.0 == i ==> has(
                        out@,
                        ev.reads@[a],
                        c,
                    ),
                forall|n: int|
                    0 <= n < out@.len() ==> touches(
                        *k,
                        i as int,
                        *(#[trigger] out@[n]).0,
                        *out@[n].1,
                    ),
            decreases ev.reads@.len() - n,
        {
            let ghost before = out@;
            put_view(&ev.reads[n], i, &mut out);
            proof {
                assert(view_at(*k, (0, e as int, n as int), ev.reads@[n as int]));
                assert forall|a: int, c: CellData|
                    0 <= a < n + 1 && #[trigger] in_view(ev.reads@[a], c) && c.buffer.0
                        == i implies has(out@, ev.reads@[a], c) by {
                    if a < n {
                        lemma_goes_on(before, out@, ev.reads@[a], c);
                    }
                }
                assert forall|b: int| 0 <= b < out@.len() implies touches(
                    *k,
                    i as int,
                    *(#[trigger] out@[b]).0,
                    *out@[b].1,
                ) by {
                    if b < before.len() {
                        assert(out@[b] == before[b]);
                    }
                }
            }
            n += 1;
        }
        proof {
            assert forall|at: (int, int, int), v: ViewData, c: CellData|
                at.0 == 0 && at.1 < e + 1 && #[trigger] view_at(*k, at, v) && #[trigger] in_view(
                    v,
                    c,
                ) && c.buffer.0 == i implies has(out@, v, c) by {
                if at.1 < e {
                    lemma_goes_on(start, out@, v, c);
                }
            }
        }
        e += 1;
    }
    let ghost events = out@;
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len(),
            goes_on(events, out@),
            forall|at: (int, int, int), v: ViewData, c: CellData|
                at.0 == 2 && at.1 < p && #[trigger] view_at(*k, at, v) && #[trigger] in_view(v, c)
                    && c.buffer.0 == i ==> has(out@, v, c),
            forall|n: int|
                0 <= n < out@.len() ==> touches(*k, i as int, *(#[trigger] out@[n]).0, *out@[n].1),
        decreases k.inputs@.len() - p,
    {
        let ghost before = out@;
        put_view(&k.inputs[p].view, i, &mut out);
        proof {
            assert(view_at(*k, (2, p as int, 0), k.inputs@[p as int].view));
            assert forall|at: (int, int, int), v: ViewData, c: CellData|
                at.0 == 2 && at.1 < p + 1 && #[trigger] view_at(*k, at, v) && #[trigger] in_view(
                    v,
                    c,
                ) && c.buffer.0 == i implies has(out@, v, c) by {
                if at.1 < p {
                    lemma_goes_on(before, out@, v, c);
                }
            }
            assert forall|b: int| 0 <= b < out@.len() implies touches(
                *k,
                i as int,
                *(#[trigger] out@[b]).0,
                *out@[b].1,
            ) by {
                if b < before.len() {
                    assert(out@[b] == before[b]);
                }
            }
        }
        p += 1;
    }
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len(),
            forall|a: int, c: CellData|
                0 <= a < o && #[trigger] in_view(k.outputs@[a].view, c) ==> c.buffer.0 != i,
        decreases k.outputs@.len() - o,
    {
        if some_in(&k.outputs[o].view.cells, i) || some_in(&k.outputs[o].view.write_units, i) {
            return None;
        }
        o += 1;
    }
    proof {
        assert forall|v: ViewData, c: CellData| #[trigger] touches(*k, i as int, v, c) implies has(
            out@,
            v,
            c,
        ) by {
            lemma_read(*k, i, events, out@, v, c);
        }
    }
    Some(out)
}

/// A cell that no write and no output has is one of an event's reads, in `s`, or of an input, in
/// `t`, which goes on from `s`.
proof fn lemma_read(
    k: ContractData,
    i: u64,
    s: Seq<(&ViewData, &CellData)>,
    t: Seq<(&ViewData, &CellData)>,
    v: ViewData,
    c: CellData,
)
    requires
        touches(k, i as int, v, c) && never_stored(k, i as int) && goes_on(s, t),
        forall|at: (int, int, int), v: ViewData, c: CellData|
            at.0 == 0 && #[trigger] view_at(k, at, v) && #[trigger] in_view(v, c) && c.buffer.0 == i
                ==> has(s, v, c),
        forall|at: (int, int, int), v: ViewData, c: CellData|
            at.0 == 2 && #[trigger] view_at(k, at, v) && #[trigger] in_view(v, c) && c.buffer.0 == i
                ==> has(t, v, c),
    ensures
        has(t, v, c),
{
    let at = choose|at: (int, int, int)| #[trigger] view_at(k, at, v);
    if at.0 == 0 {
        assert(has(s, v, c));
        lemma_goes_on(s, t, v, c);
    }
}

fn check_share_no_byte(
    ps: &Vec<(i64, i64)>,
    p: &RolePlace,
    x: (&ViewData, &CellData),
    q: &RolePlace,
    y: (&ViewData, &CellData),
    asked: &mut Answers,
) -> (r: bool)
    ensures
        r ==> share_no_byte(ps@, *p, *x.0, *x.1, *q, *y.0, *y.1),
{
    let ((v, c), (w, d)) = (x, y);
    c.width > 0 && d.width > 0 && check_never_meet(
        ps,
        boxed_ref(v, c, p.at.constant),
        boxed_ref(w, d, q.at.constant),
        asked,
        &mut 0,
    )
}

/// `share_no_byte` of each two that are listed.
fn check_all_share_no_byte(
    ps: &Vec<(i64, i64)>,
    p: &RolePlace,
    us: &Vec<(&ViewData, &CellData)>,
    q: &RolePlace,
    vs: &Vec<(&ViewData, &CellData)>,
) -> (r: bool)
    ensures
        r ==> forall|m: int, n: int|
            0 <= m < us@.len() && 0 <= n < vs@.len() ==> share_no_byte(
                ps@,
                *p,
                *(#[trigger] us@[m]).0,
                *us@[m].1,
                *q,
                *(#[trigger] vs@[n]).0,
                *vs@[n].1,
            ),
{
    let mut asked = Answers::new();
    let mut a: usize = 0;
    while a < us.len()
        invariant
            a <= us@.len(),
            forall|m: int, n: int|
                0 <= m < a && 0 <= n < vs@.len() ==> share_no_byte(
                    ps@,
                    *p,
                    *(#[trigger] us@[m]).0,
                    *us@[m].1,
                    *q,
                    *(#[trigger] vs@[n]).0,
                    *vs@[n].1,
                ),
        decreases us@.len() - a,
    {
        let mut b: usize = 0;
        while b < vs.len()
            invariant
                a < us@.len() && b <= vs@.len(),
                forall|n: int|
                    0 <= n < b ==> share_no_byte(
                        ps@,
                        *p,
                        *us@[a as int].0,
                        *us@[a as int].1,
                        *q,
                        *(#[trigger] vs@[n]).0,
                        *vs@[n].1,
                    ),
            decreases vs@.len() - b,
        {
            if !check_share_no_byte(ps, p, us[a], q, vs[b], &mut asked) {
                return false;
            }
            b += 1;
        }
        a += 1;
    }
    true
}

/// Whether `in_turns` holds.
pub(super) fn check_in_turns(
    x: &DeclaredKernel,
    i: usize,
    p: &RolePlace,
    j: usize,
    q: &RolePlace,
) -> (r: bool)
    requires
        i < x.roles@.len() && j < x.roles@.len(),
    ensures
        r ==> in_turns(*x, i as int, *p, j as int, *q),
{
    if !p.at.terms.is_empty() || !p.at.stride_terms.is_empty() || !q.at.terms.is_empty()
        || !q.at.stride_terms.is_empty() {
        return false;
    }
    if x.roles[i].scratch || x.roles[j].scratch {
        return false;
    }
    let (nth, other) = (i as u64, j as u64);
    if !x.contract.check_no_word(nth) || !x.contract.check_no_word(other) {
        return false;
    }
    let (us, vs) = match (cells_of(&x.contract, nth), cells_of(&x.contract, other)) {
        (Some(us), Some(vs)) => (us, vs),
        _ => return false,
    };
    if us.is_empty() || vs.is_empty() {
        return false;
    }
    proof {
        assert(touches(x.contract, i as int, *us@[0].0, *us@[0].1) && touches(
            x.contract,
            j as int,
            *vs@[0].0,
            *vs@[0].1,
        ));
    }
    if !check_all_share_no_byte(&x.params, p, &us, q, &vs) {
        return false;
    }
    proof {
        assert forall|v: ViewData, c: CellData, w: ViewData, d: CellData| #[trigger]
            touches(x.contract, i as int, v, c) && #[trigger] touches(
                x.contract,
                j as int,
                w,
                d,
            ) implies share_no_byte(x.params@, *p, v, c, *q, w, d) by {
            lemma_listed_share_no_byte(x.params@, us@, *p, vs@, *q, (v, c), (w, d));
        }
        assert(!x.roles@[i as int].scratch && !x.roles@[j as int].scratch);
        assert(never_stored(x.contract, i as int) && never_stored(x.contract, j as int));
    }
    true
}

} // verus!
