//! Small tile numbers for one kernel: its events' tiles, numbered through the plan, renumbered
//! `0..m` with `m` at most the number of accesses. A check that keeps a table per tile then costs
//! what the kernel names, not what the plan has.
//!
//! One pair of plan-wide arrays serves every kernel and is never cleared: a tile's number is valid
//! only when its stamp is the current turn. The renumbering is one to one, so it keeps every clash
//! (`lemma_same_clash`).
#![allow(
    clippy::question_mark,
    reason = "Verus reads the explicit match; `?` has no specification for Option here"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_graph_ir::steps::add_steps;
use crate::order::*;
use vstd::prelude::*;

verus! {

/// The plan-wide renumbering arrays: tile `t` has small number `no[t]` when `stamp[t]` is the
/// current turn.
pub struct LocalTileNumbers {
    /// The turn that last numbered each tile.
    pub stamp: Vec<usize>,
    /// Each tile's small number, valid in the turn of its stamp.
    pub no: Vec<usize>,
}

/// The arrays cover `nt` tiles and no stamp has reached `turn`.
#[verifier::opaque]
pub open spec fn fresh_for(n: LocalTileNumbers, nt: int, turn: int) -> bool {
    &&& n.stamp@.len() == nt && n.no@.len() == nt
    &&& forall|t: int| 0 <= t < nt ==> #[trigger] n.stamp@[t] < turn
}

/// Fresh arrays for `nt` tiles: no tile numbered yet.
pub fn new_local_tile_numbers(nt: usize) -> (n: LocalTileNumbers)
    ensures
        fresh_for(n, nt as int, 1),
{
    proof {
        reveal(fresh_for);
    }
    let mut stamp: Vec<usize> = Vec::new();
    let mut no: Vec<usize> = Vec::new();
    let mut t: usize = 0;
    while t < nt
        invariant
            t <= nt,
            stamp@.len() == t,
            no@.len() == t,
            forall|k: int| 0 <= k < t ==> #[trigger] stamp@[k] == 0,
        decreases nt - t,
    {
        proof {
            reveal(fresh_for);
        }
        stamp.push(0);
        no.push(0);
        t += 1;
    }
    LocalTileNumbers { stamp, no }
}

/// Tile `t` has a number this turn.
// verus-lint: allow(no-new-open-spec): a tile's stamp is the current turn; one index read every renumbering lemma unfolds
pub open spec fn numbered(n: LocalTileNumbers, turn: int, t: int) -> bool {
    0 <= t < n.stamp@.len() && n.stamp@[t] == turn
}

/// The numbers given this turn are below `m` and one to one.
#[verifier::opaque]
pub open spec fn local_numbers_distinct(n: LocalTileNumbers, turn: int, m: int) -> bool {
    &&& n.stamp@.len() == n.no@.len()
    &&& forall|t: int| 0 <= t < n.stamp@.len() ==> #[trigger] n.stamp@[t] <= turn
    &&& forall|t: int| #[trigger] numbered(n, turn, t) ==> n.no@[t] < m
    &&& forall|t1: int, t2: int| #[trigger]
        numbered(n, turn, t1) && #[trigger] numbered(n, turn, t2) && n.no@[t1] == n.no@[t2] ==> t1
            == t2
}

/// `n2` keeps every number `n1` has given this turn.
#[verifier::opaque]
pub open spec fn keeps(n1: LocalTileNumbers, n2: LocalTileNumbers, turn: int) -> bool {
    &&& n2.stamp@.len() == n1.stamp@.len()
    &&& forall|t: int| #[trigger]
        numbered(n1, turn, t) ==> numbered(n2, turn, t) && n2.no@[t] == n1.no@[t]
}

/// `out` is `ts` under the numbering.
#[verifier::opaque]
pub open spec fn renamed(n: LocalTileNumbers, turn: int, ts: Seq<usize>, out: Seq<usize>) -> bool {
    &&& out.len() == ts.len()
    &&& forall|i: int|
        0 <= i < ts.len() ==> numbered(n, turn, #[trigger] ts[i] as int) && out[i]
            == n.no@[ts[i] as int]
}

proof fn lemma_renamed_keeps(
    n1: LocalTileNumbers,
    n2: LocalTileNumbers,
    turn: int,
    ts: Seq<usize>,
    out: Seq<usize>,
)
    requires
        renamed(n1, turn, ts, out),
        keeps(n1, n2, turn),
    ensures
        renamed(n2, turn, ts, out),
{
    reveal(keeps);
    reveal(renamed);
    assert forall|i: int| 0 <= i < ts.len() implies numbered(n2, turn, #[trigger] ts[i] as int)
        && out[i] == n2.no@[ts[i] as int] by {
        assert(numbered(n1, turn, ts[i] as int));
    }
}

/// Renumber one list.
fn rename(
    n: &mut LocalTileNumbers,
    turn: usize,
    m: &mut usize,
    ts: &Vec<usize>,
    steps: &mut u64,
) -> (r: Option<Vec<usize>>)
    requires
        local_numbers_distinct(*old(n), turn as int, *old(m) as int),
        forall|i: int| 0 <= i < ts@.len() ==> #[trigger] ts@[i] < old(n).stamp@.len(),
    ensures
        local_numbers_distinct(*final(n), turn as int, *final(m) as int),
        keeps(*old(n), *final(n), turn as int),
        r matches Some(out) ==> renamed(*final(n), turn as int, ts@, out@),
{
    proof {
        reveal(keeps);
        reveal(local_numbers_distinct);
        reveal(renamed);
    }
    let mut out: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            local_numbers_distinct(*n, turn as int, *m as int),
            keeps(*old(n), *n, turn as int),
            forall|k: int| 0 <= k < ts@.len() ==> #[trigger] ts@[k] < old(n).stamp@.len(),
            out@.len() == i,
            forall|k: int|
                0 <= k < i ==> numbered(*n, turn as int, #[trigger] ts@[k] as int) && out@[k]
                    == n.no@[ts@[k] as int],
        decreases ts@.len() - i,
    {
        proof {
            reveal(keeps);
            reveal(local_numbers_distinct);
            reveal(renamed);
        }
        *steps = add_steps(*steps, 1);
        let t = ts[i];
        assert(ts@[i as int] < old(n).stamp@.len());
        if n.stamp[t] != turn {
            if *m == usize::MAX {
                return None;
            }
            let ghost n0 = *n;
            let c = *m;
            n.stamp.set(t, turn);
            n.no.set(t, c);
            *m += 1;
            proof {
                assert forall|x: int| #[trigger] numbered(*n, turn as int, x) implies n.no@[x]
                    < *m by {
                    if x != t {
                        assert(numbered(n0, turn as int, x));
                    }
                }
                assert forall|x: int, y: int| #[trigger]
                    numbered(*n, turn as int, x) && #[trigger] numbered(*n, turn as int, y)
                        && n.no@[x] == n.no@[y] implies x == y by {
                    if x != t {
                        assert(numbered(n0, turn as int, x));
                    }
                    if y != t {
                        assert(numbered(n0, turn as int, y));
                    }
                }
                assert forall|x: int| #[trigger] numbered(n0, turn as int, x) implies numbered(
                    *n,
                    turn as int,
                    x,
                ) && n.no@[x] == n0.no@[x] by {}
                assert forall|k: int| 0 <= k < i implies numbered(
                    *n,
                    turn as int,
                    #[trigger] ts@[k] as int,
                ) && out@[k] == n.no@[ts@[k] as int] by {
                    assert(numbered(n0, turn as int, ts@[k] as int));
                }
            }
        }
        out.push(n.no[t]);
        assert(numbered(*n, turn as int, t as int));
        i += 1;
    }
    Some(out)
}

/// `b` is `a` under the numbering, event by event.
#[verifier::opaque]
pub open spec fn all_renamed(
    n: LocalTileNumbers,
    turn: int,
    a: Seq<Access>,
    b: Seq<Access>,
) -> bool {
    &&& b.len() == a.len()
    &&& forall|v: int| 0 <= v < a.len() ==> #[trigger] access_renamed(n, turn, a[v], b[v])
}

// verus-lint: allow(no-new-open-spec): both lists of an access renamed; unfolded with renamed
pub open spec fn access_renamed(n: LocalTileNumbers, turn: int, x: Access, y: Access) -> bool {
    renamed(n, turn, x.reads@, y.reads@) && renamed(n, turn, x.writes@, y.writes@)
}

/// A tile is listed exactly when its number is.
proof fn lemma_has(n: LocalTileNumbers, turn: int, m: int, ts: Seq<usize>, out: Seq<usize>, t: int)
    requires
        local_numbers_distinct(n, turn, m),
        renamed(n, turn, ts, out),
        numbered(n, turn, t),
    ensures
        has(out, n.no@[t] as int) == has(ts, t),
{
    reveal(has);
    reveal(local_numbers_distinct);
    reveal(renamed);
    if has(ts, t) {
        let i = choose|i: int| 0 <= i < ts.len() && #[trigger] ts[i] == t;
        assert(out[i] == n.no@[t]);
    }
    if has(out, n.no@[t] as int) {
        let i = choose|i: int| 0 <= i < out.len() && #[trigger] out[i] == n.no@[t] as int;
        assert(numbered(n, turn, ts[i] as int));
        assert(ts[i] == t);
    }
}

/// Every listed number is some tile's.
proof fn lemma_from(n: LocalTileNumbers, turn: int, ts: Seq<usize>, out: Seq<usize>, c: int) -> (t:
    int)
    requires
        renamed(n, turn, ts, out),
        has(out, c),
    ensures
        numbered(n, turn, t),
        n.no@[t] == c,
{
    reveal(has);
    reveal(renamed);
    let i = choose|i: int| 0 <= i < out.len() && #[trigger] out[i] == c;
    assert(numbered(n, turn, ts[i] as int));
    ts[i] as int
}

/// **Renumbering keeps every clash**: events `u` and `v` clash on some tile exactly when they do on
/// some number.
pub proof fn lemma_same_clash(
    n: LocalTileNumbers,
    turn: int,
    m: int,
    a: Seq<Access>,
    b: Seq<Access>,
    u: int,
    v: int,
)
    requires
        local_numbers_distinct(n, turn, m),
        all_renamed(n, turn, a, b),
        0 <= u < a.len(),
        0 <= v < a.len(),
    ensures
        (exists|t: int| #[trigger] clash(a, u, v, t)) == (exists|c: int| #[trigger]
            clash(b, u, v, c)),
{
    reveal(all_renamed);
    reveal(has);
    reveal(local_numbers_distinct);
    reveal(renamed);
    assert(access_renamed(n, turn, a[u], b[u]) && access_renamed(n, turn, a[v], b[v]));
    if exists|t: int| #[trigger] clash(a, u, v, t) {
        let t = choose|t: int| #[trigger] clash(a, u, v, t);
        // A tile that clashes is listed, so it has a number.
        assert(numbered(n, turn, t)) by {
            let l = if has(a[u].writes@, t) {
                a[u].writes@
            } else {
                a[u].reads@
            };
            assert(has(l, t));
            let i = choose|i: int| 0 <= i < l.len() && #[trigger] l[i] == t;
            assert(numbered(n, turn, l[i] as int));
        }
        lemma_all_has(n, turn, m, a, b, u, t);
        lemma_all_has(n, turn, m, a, b, v, t);
        assert(clash(b, u, v, n.no@[t] as int));
    }
    if exists|c: int| #[trigger] clash(b, u, v, c) {
        let c = choose|c: int| #[trigger] clash(b, u, v, c);
        let t = if has(b[u].writes@, c) {
            lemma_from(n, turn, a[u].writes@, b[u].writes@, c)
        } else {
            lemma_from(n, turn, a[u].reads@, b[u].reads@, c)
        };
        lemma_all_has(n, turn, m, a, b, u, t);
        lemma_all_has(n, turn, m, a, b, v, t);
        assert(clash(a, u, v, t));
    }
}

proof fn lemma_all_has(
    n: LocalTileNumbers,
    turn: int,
    m: int,
    a: Seq<Access>,
    b: Seq<Access>,
    v: int,
    t: int,
)
    requires
        local_numbers_distinct(n, turn, m),
        all_renamed(n, turn, a, b),
        0 <= v < a.len(),
        numbered(n, turn, t),
    ensures
        has(b[v].reads@, n.no@[t] as int) == has(a[v].reads@, t),
        has(b[v].writes@, n.no@[t] as int) == has(a[v].writes@, t),
{
    reveal(all_renamed);
    reveal(has);
    reveal(local_numbers_distinct);
    assert(access_renamed(n, turn, a[v], b[v]));
    lemma_has(n, turn, m, a[v].reads@, b[v].reads@, t);
    lemma_has(n, turn, m, a[v].writes@, b[v].writes@, t);
}

/// **Renumber one kernel's lists.** The result's numbers are below the returned count; the arrays
/// are ready for the next turn.
pub fn rename_all(n: &mut LocalTileNumbers, turn: usize, a: &Vec<Access>, steps: &mut u64) -> (r:
    Option<(Vec<Access>, usize)>)
    requires
        fresh_for(*old(n), old(n).stamp@.len() as int, turn as int),
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i] < old(
                n,
            ).stamp@.len(),
        forall|v: int, i: int|
            0 <= v < a@.len() && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i] < old(
                n,
            ).stamp@.len(),
    ensures
        fresh_for(*final(n), old(n).stamp@.len() as int, turn + 1),
        r matches Some(x) ==> local_numbers_distinct(*final(n), turn as int, x.1 as int)
            && all_renamed(*final(n), turn as int, a@, x.0@),
{
    proof {
        reveal(all_renamed);
        reveal(fresh_for);
        reveal(has);
        reveal(local_numbers_distinct);
        reveal(renamed);
    }
    let ghost nt = n.stamp@.len();
    let mut b: Vec<Access> = Vec::new();
    let mut m: usize = 0;
    let mut v: usize = 0;
    proof {
        assert forall|t: int| !#[trigger] numbered(*n, turn as int, t) by {
            if 0 <= t < nt {
                assert(n.stamp@[t] < turn);
            }
        }
    }
    while v < a.len()
        invariant
            v <= a@.len(),
            nt == old(n).stamp@.len(),
            n.stamp@.len() == nt,
            local_numbers_distinct(*n, turn as int, m as int),
            forall|v: int, i: int|
                0 <= v < a@.len() && 0 <= i < a@[v].reads@.len() ==> #[trigger] a@[v].reads@[i]
                    < nt,
            forall|v: int, i: int|
                0 <= v < a@.len() && 0 <= i < a@[v].writes@.len() ==> #[trigger] a@[v].writes@[i]
                    < nt,
            b@.len() == v,
            forall|k: int| 0 <= k < v ==> #[trigger] access_renamed(*n, turn as int, a@[k], b@[k]),
        decreases a@.len() - v,
    {
        proof {
            reveal(all_renamed);
            reveal(fresh_for);
            reveal(has);
            reveal(local_numbers_distinct);
            reveal(renamed);
        }
        let ghost n0 = *n;
        let reads = match rename(n, turn, &mut m, &a[v].reads, steps) {
            Some(x) => x,
            None => {
                proof {
                    reveal(local_numbers_distinct);
                    reveal(keeps);
                    reveal(fresh_for);
                    assert(fresh_for(*n, nt as int, turn + 1));
                }
                return None;
            },
        };
        let ghost n1 = *n;
        proof {
            reveal(keeps);
            assert(n.stamp@.len() == nt);
        }
        let writes = match rename(n, turn, &mut m, &a[v].writes, steps) {
            Some(x) => x,
            None => {
                proof {
                    reveal(local_numbers_distinct);
                    reveal(keeps);
                    reveal(fresh_for);
                    assert(fresh_for(*n, nt as int, turn + 1));
                }
                return None;
            },
        };
        proof {
            reveal(keeps);
            assert(n.stamp@.len() == nt);
            lemma_renamed_keeps(n1, *n, turn as int, a@[v as int].reads@, reads@);
            assert forall|k: int| 0 <= k < v implies #[trigger] access_renamed(
                *n,
                turn as int,
                a@[k],
                b@[k],
            ) by {
                assert(access_renamed(n0, turn as int, a@[k], b@[k]));
                lemma_renamed_keeps(n0, n1, turn as int, a@[k].reads@, b@[k].reads@);
                lemma_renamed_keeps(n0, n1, turn as int, a@[k].writes@, b@[k].writes@);
                lemma_renamed_keeps(n1, *n, turn as int, a@[k].reads@, b@[k].reads@);
                lemma_renamed_keeps(n1, *n, turn as int, a@[k].writes@, b@[k].writes@);
            }
        }
        b.push(Access { reads, writes });
        v += 1;
    }
    proof {
        reveal(local_numbers_distinct);
        reveal(fresh_for);
        reveal(all_renamed);
        assert(fresh_for(*n, nt as int, turn + 1));
        assert(all_renamed(*n, turn as int, a@, b@));
    }
    Some((b, m))
}

} // verus!
