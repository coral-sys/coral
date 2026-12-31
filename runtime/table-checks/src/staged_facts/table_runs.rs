//! **Which rows of the block table a step sends** ([`build_runs_to_send`]): the rows that changed,
//! as at most [`RUNS_MOST`] runs of whole rows, a record each. A record's upload reads a staging
//! slot, and a slot serves one length for its life, so a run has one of few lengths: 1, 2, 4, 8
//! rows and so on, or the whole table (`slot_rows`).
//!
//! Neighbouring rows are one run. While there are more runs than may go out, the two with the
//! smallest gap become one. Each is then widened to the next length, moved up in the table if it
//! would pass its end; two that touch then become one, and are widened again. Each such step leaves
//! one run less, so it ends. A row that goes out again carries the words it already has.
use vstd::prelude::*;

verus! {

/// The most runs a step sends, a record each. One more record costs the host about as much as
/// checking and copying 10 to 20 rows more (measured with a fake driver, 32 requests), so a rule
/// that joins near runs earlier may be cheaper; what is proved here holds for any rule whose runs
/// have every changed row.
pub const RUNS_MOST: usize = 4;

/// `n` is 1, 2, 4, 8 and so on.
#[verifier::opaque]
pub open spec fn doubled(n: int) -> bool
    decreases n,
{
    n == 1 || (n > 1 && n % 2 == 0 && doubled(n / 2))
}

/// A staging slot may be `n` rows long, for a table of `total` rows.
// verus-lint: allow(no-new-open-spec): two cases of a length
pub open spec fn slot_rows(n: int, total: int) -> bool {
    n == total || (n < total && doubled(n))
}

/// Whether a staging slot may be `n` rows long, for a table of `total` rows (`slot_rows`).
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub fn slot_length_ok(n: usize, total: usize) -> (r: bool)
    ensures
        r == slot_rows(n as int, total as int),
{
    if n >= total {
        return n == total;
    }
    let mut m = n;
    while m > 1 && m % 2 == 0
        invariant
            doubled(m as int) == doubled(n as int),
        decreases m,
    {
        proof {
            reveal_with_fuel(doubled, 2);
        }
        m /= 2;
    }
    proof {
        reveal_with_fuel(doubled, 2);
    }
    m == 1
}

/// The runs, each `(first row, rows)`, lie in a table of `total` rows, in order, and no two meet.
#[verifier::opaque]
pub open spec fn runs_apart(runs: Seq<(usize, usize)>, total: int) -> bool {
    &&& forall|x: int|
        0 <= x < runs.len() ==> 0 < (#[trigger] runs[x]).1 && runs[x].0 + runs[x].1 <= total
    &&& forall|x: int, y: int|
        0 <= x < y < runs.len() ==> (#[trigger] runs[x]).0 + runs[x].1 <= (#[trigger] runs[y]).0
}

/// Row `r` is in one of the runs.
#[verifier::opaque]
pub open spec fn row_sent(runs: Seq<(usize, usize)>, r: int) -> bool {
    exists|x: int| 0 <= x < runs.len() && (#[trigger] runs[x]).0 <= r < runs[x].0 + runs[x].1
}

/// Every row of `rows` is in one of the runs.
#[verifier::opaque]
pub open spec fn all_sent(runs: Seq<(usize, usize)>, rows: Seq<usize>) -> bool {
    forall|k: int| 0 <= k < rows.len() ==> row_sent(runs, #[trigger] rows[k] as int)
}

/// The rows are in order, each once, in a table of `total`.
#[verifier::opaque]
pub open spec fn rows_in_order(rows: Seq<usize>, total: int) -> bool {
    &&& forall|k: int| 0 <= k < rows.len() ==> #[trigger] rows[k] < total
    &&& forall|k: int, l: int| 0 <= k < l < rows.len() ==> #[trigger] rows[k] < #[trigger] rows[l]
}

/// The next length for `n` rows.
fn slot_length(n: usize, total: usize) -> (l: usize)
    requires
        0 < n <= total,
    ensures
        n <= l <= total,
        slot_rows(l as int, total as int),
{
    let mut l: usize = 1;
    proof {
        reveal_with_fuel(doubled, 2);
    }
    while l < n
        invariant
            0 < l <= total,
            0 < n <= total,
            doubled(l as int),
        decreases total - l,
    {
        if l >= total - l {
            return total;
        }
        proof {
            reveal_with_fuel(doubled, 2);
            assert((2 * l) % 2 == 0 && (2 * l) / 2 == l as int);
        }
        l *= 2;
    }
    l
}

/// Run `r` widened to the next length, moved up in the table where it would pass its end.
fn widened(r: (usize, usize), total: usize) -> (w: (usize, usize))
    requires
        0 < r.1 && r.0 + r.1 <= total,
    ensures
        w.0 <= r.0 && r.0 + r.1 <= w.0 + w.1 <= total,
        slot_rows(w.1 as int, total as int),
{
    let n = slot_length(r.1, total);
    if r.0 > total - n {
        (total - n, n)
    } else {
        (r.0, n)
    }
}

/// Runs `i` and `i + 1` become one, with the rows between them.
fn join(runs: &mut Vec<(usize, usize)>, i: usize, total: Ghost<int>, rows: Ghost<Seq<usize>>)
    requires
        i + 1 < old(runs)@.len(),
        runs_apart(old(runs)@, total@) && all_sent(old(runs)@, rows@),
        total@ <= usize::MAX,
    ensures
        final(runs)@.len() == old(runs)@.len() - 1,
        runs_apart(final(runs)@, total@) && all_sent(final(runs)@, rows@),
{
    let ghost o = runs@;
    proof {
        reveal(runs_apart);
        assert(o[i as int].0 + o[i as int].1 <= o[i + 1].0);
    }
    let _ = runs.len();
    let (a, b) = (runs[i], runs.remove(i + 1));
    runs.set(i, (a.0, b.0 + b.1 - a.0));
    proof {
        lemma_joined(o, runs@, i as int, total@, rows@);
    }
}

/// `n` is `o` with runs `i` and `i + 1` as one.
proof fn lemma_joined(
    o: Seq<(usize, usize)>,
    n: Seq<(usize, usize)>,
    i: int,
    total: int,
    rows: Seq<usize>,
)
    requires
        0 <= i && i + 1 < o.len(),
        runs_apart(o, total) && all_sent(o, rows),
        n.len() == o.len() - 1,
        n[i].0 == o[i].0 && n[i].0 + n[i].1 == o[i + 1].0 + o[i + 1].1,
        forall|x: int| 0 <= x < i ==> #[trigger] n[x] == o[x],
        forall|x: int| i < x < n.len() ==> #[trigger] n[x] == o[x + 1],
    ensures
        runs_apart(n, total) && all_sent(n, rows),
{
    assert(runs_apart(n, total)) by {
        reveal(runs_apart);
        assert(o[i].0 + o[i].1 <= o[i + 1].0);
        assert forall|x: int, y: int| 0 <= x < y < n.len() implies (#[trigger] n[x]).0 + n[x].1 <= (
        #[trigger] n[y]).0 by {
            let ox = if x <= i {
                x
            } else {
                x + 1
            };
            let oy = if y <= i {
                y
            } else {
                y + 1
            };
            assert(o[ox].0 + o[ox].1 <= o[oy].0);
            assert(o[i + 1].0 + o[i + 1].1 <= total);
            if x == i {
                assert(o[i + 1].0 + o[i + 1].1 <= o[oy].0);
            }
        }
    }
    assert forall|x: int| 0 <= x < o.len() implies run_in(n, #[trigger] o[x]) by {
        if x < i {
            assert(n[x] == o[x]);
        } else if x > i + 1 {
            assert(n[x - 1] == o[x]);
        } else {
            reveal(runs_apart);
            assert(o[i].0 + o[i].1 <= o[i + 1].0);
            assert(n[i].0 <= o[x].0 && o[x].0 + o[x].1 <= n[i].0 + n[i].1);
        }
    }
    lemma_all_in(o, n, rows);
}

/// If each run of `o` lies in one of `n`, the rows that `o` sends `n` sends.
proof fn lemma_runs_in(o: Seq<(usize, usize)>, n: Seq<(usize, usize)>, r: int)
    requires
        row_sent(o, r),
        forall|x: int| 0 <= x < o.len() ==> run_in(n, #[trigger] o[x]),
    ensures
        row_sent(n, r),
{
    reveal(row_sent);
    let x = choose|x: int| 0 <= x < o.len() && (#[trigger] o[x]).0 <= r < o[x].0 + o[x].1;
    assert(run_in(n, o[x]));
    let y = choose|y: int|
        0 <= y < n.len() && (#[trigger] n[y]).0 <= o[x].0 && o[x].0 + o[x].1 <= n[y].0 + n[y].1;
    assert(n[y].0 <= r < n[y].0 + n[y].1);
}

/// The same for a list of rows.
proof fn lemma_all_in(o: Seq<(usize, usize)>, n: Seq<(usize, usize)>, rows: Seq<usize>)
    requires
        all_sent(o, rows),
        forall|x: int| 0 <= x < o.len() ==> run_in(n, #[trigger] o[x]),
    ensures
        all_sent(n, rows),
{
    reveal(all_sent);
    assert forall|k: int| 0 <= k < rows.len() implies row_sent(n, #[trigger] rows[k] as int) by {
        lemma_runs_in(o, n, rows[k] as int);
    }
}

/// Run `r` lies in one of `n`.
spec fn run_in(n: Seq<(usize, usize)>, r: (usize, usize)) -> bool {
    exists|y: int| 0 <= y < n.len() && (#[trigger] n[y]).0 <= r.0 && r.0 + r.1 <= n[y].0 + n[y].1
}

/// The rows as runs of neighbours.
fn neighbours(rows: &[usize], total: Ghost<int>) -> (runs: Vec<(usize, usize)>)
    requires
        rows_in_order(rows@, total@) && total@ <= usize::MAX,
    ensures
        runs_apart(runs@, total@) && all_sent(runs@, rows@),
        rows@.len() > 0 ==> runs@.len() > 0,
{
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut k: usize = 0;
    proof {
        reveal(runs_apart);
        reveal(all_sent);
    }
    while k < rows.len()
        invariant
            k <= rows@.len(),
            rows_in_order(rows@, total@) && total@ <= usize::MAX,
            runs_apart(runs@, total@) && all_sent(runs@, rows@.take(k as int)),
            k > 0 ==> runs@.len() > 0 && runs@.last().0 + runs@.last().1 == rows@[k - 1] + 1,
            k == 0 ==> runs@.len() == 0,
        decreases rows@.len() - k,
    {
        let r = rows[k];
        let ghost o = runs@;
        let n = runs.len();
        proof {
            reveal(rows_in_order);
            reveal(runs_apart);
            assert(k > 0 ==> rows@[k - 1] < rows@[k as int]);
        }
        if n > 0 && runs[n - 1].0 + runs[n - 1].1 == r {
            runs.set(n - 1, (runs[n - 1].0, runs[n - 1].1 + 1));
        } else {
            runs.push((r, 1));
        }
        proof {
            lemma_one_row(o, runs@, rows@, k as int, total@);
        }
        k += 1;
    }
    proof {
        assert(rows@.take(k as int) =~= rows@);
    }
    runs
}

/// Row `rows[k]` joins the last run or makes one of its own.
proof fn lemma_one_row(
    o: Seq<(usize, usize)>,
    n: Seq<(usize, usize)>,
    rows: Seq<usize>,
    k: int,
    total: int,
)
    requires
        0 <= k < rows.len() && rows_in_order(rows, total),
        runs_apart(o, total) && all_sent(o, rows.take(k)),
        o.len() > 0 ==> o.last().0 + o.last().1 <= rows[k],
        n == o.push((rows[k], 1)) || (o.len() > 0 && o.last().0 + o.last().1 == rows[k] && n
            == o.update(o.len() - 1, n.last()) && n.last().0 == o.last().0 && n.last().1
            == o.last().1 + 1),
    ensures
        runs_apart(n, total) && all_sent(n, rows.take(k + 1)),
{
    reveal(runs_apart);
    reveal(rows_in_order);
    let m = n.len() - 1;
    assert forall|x: int, y: int| 0 <= x < y < n.len() implies (#[trigger] n[x]).0 + n[x].1 <= (
    #[trigger] n[y]).0 by {
        assert(n[x] == o[x]);
        if y < o.len() {
            assert(o[x].0 + o[x].1 <= o[y].0);
        } else if x < o.len() - 1 {
            assert(o[x].0 + o[x].1 <= o[o.len() - 1].0);
        }
    }
    assert forall|x: int| 0 <= x < o.len() implies run_in(n, #[trigger] o[x]) by {
        assert(n[x].0 <= o[x].0 && o[x].0 + o[x].1 <= n[x].0 + n[x].1);
    }
    lemma_all_in(o, n, rows.take(k));
    reveal(all_sent);
    reveal(row_sent);
    assert forall|l: int| 0 <= l < k + 1 implies row_sent(
        n,
        #[trigger] rows.take(k + 1)[l] as int,
    ) by {
        if l == k {
            assert(n[m].0 <= rows[k] < n[m].0 + n[m].1);
        } else {
            assert(rows.take(k)[l] == rows.take(k + 1)[l]);
        }
    }
}

/// The run whose gap to the next one is the smallest.
fn nearest(runs: &[(usize, usize)], total: Ghost<int>) -> (i: usize)
    requires
        runs@.len() > 1,
        runs_apart(runs@, total@),
    ensures
        i + 1 < runs@.len(),
{
    let mut best: usize = 0;
    let mut k: usize = 0;
    let mut least: usize = usize::MAX;
    let n = runs.len();
    while k < n - 1
        invariant
            k < n == runs@.len(),
            best + 1 < runs@.len(),
            runs_apart(runs@, total@),
        decreases runs@.len() - k,
    {
        proof {
            reveal(runs_apart);
            assert(runs@[k as int].0 + runs@[k as int].1 <= runs@[k + 1].0);
        }
        let gap = runs[k + 1].0 - (runs[k].0 + runs[k].1);
        if gap < least {
            best = k;
            least = gap;
        }
        k += 1;
    }
    best
}

/// The runs widened. `Err`: run `i`, widened, touches the next one.
fn widen_all(runs: &[(usize, usize)], total: usize, rows: Ghost<Seq<usize>>) -> (r: Result<
    Vec<(usize, usize)>,
    usize,
>)
    requires
        runs_apart(runs@, total as int) && all_sent(runs@, rows@),
    ensures
        r matches Ok(w) ==> {
            &&& w@.len() == runs@.len()
            &&& runs_apart(w@, total as int) && all_sent(w@, rows@)
            &&& forall|x: int|
                0 <= x < w@.len() ==> slot_rows((#[trigger] w@[x]).1 as int, total as int)
        },
        r matches Err(i) ==> i + 1 < runs@.len(),
{
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut k: usize = 0;
    proof {
        reveal(runs_apart);
    }
    while k < runs.len()
        invariant
            k <= runs@.len() && out@.len() == k,
            runs_apart(runs@, total as int) && runs_apart(out@, total as int),
            forall|x: int|
                0 <= x < k ==> (#[trigger] out@[x]).0 <= runs@[x].0 && runs@[x].0 + runs@[x].1
                    <= out@[x].0 + out@[x].1,
            forall|x: int| 0 <= x < k ==> slot_rows((#[trigger] out@[x]).1 as int, total as int),
        decreases runs@.len() - k,
    {
        proof {
            reveal(runs_apart);
            assert(0 < runs@[k as int].1);
        }
        let w = widened(runs[k], total);
        let ghost o = out@;
        if k > 0 && out[k - 1].0 + out[k - 1].1 >= w.0 {
            return Err(k - 1);
        }
        out.push(w);
        proof {
            assert forall|x: int, y: int| 0 <= x < y < out@.len() implies (#[trigger] out@[x]).0
                + out@[x].1 <= (#[trigger] out@[y]).0 by {
                assert(out@[x] == o[x]);
                if y < k {
                    assert(o[x].0 + o[x].1 <= o[y].0);
                } else if x < k - 1 {
                    assert(o[x].0 + o[x].1 <= o[k - 1].0);
                }
            }
        }
        k += 1;
    }
    proof {
        assert forall|x: int| 0 <= x < runs@.len() implies run_in(out@, #[trigger] runs@[x]) by {
            assert(out@[x].0 <= runs@[x].0);
        }
        lemma_all_in(runs@, out@, rows@);
    }
    Ok(out)
}

/// **The runs that send the rows `rows`** of a table of `total`: at most [`RUNS_MOST`], in order,
/// no two meet, each has a length that a staging slot may have, and every row is in one.
pub fn build_runs_to_send(rows: &[usize], total: usize) -> (out: Vec<(usize, usize)>)
    requires
        rows_in_order(rows@, total as int),
    ensures
        runs_apart(out@, total as int) && all_sent(out@, rows@),
        out@.len() <= RUNS_MOST,
        forall|x: int|
            0 <= x < out@.len() ==> slot_rows((#[trigger] out@[x]).1 as int, total as int),
{
    let mut runs = neighbours(rows, Ghost(total as int));
    while runs.len() > RUNS_MOST
        invariant
            runs_apart(runs@, total as int) && all_sent(runs@, rows@),
        decreases runs@.len(),
    {
        let i = nearest(runs.as_slice(), Ghost(total as int));
        join(&mut runs, i, Ghost(total as int), Ghost(rows@));
    }
    loop
        invariant
            runs@.len() <= RUNS_MOST,
            runs_apart(runs@, total as int) && all_sent(runs@, rows@),
        decreases runs@.len(),
    {
        match widen_all(runs.as_slice(), total, Ghost(rows@)) {
            Ok(w) => return w,
            Err(i) => join(&mut runs, i, Ghost(total as int), Ghost(rows@)),
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{build_runs_to_send, RUNS_MOST};

    /// Every set of changed rows of a table of 12, and of one of 32 with up to 3 rows: the runs
    /// send them all, and are as stated.
    #[test]
    fn every_changed_row_goes_out_in_few_runs_of_slot_lengths() {
        let check = |rows: &[usize], total: usize| {
            let runs = build_runs_to_send(rows, total);
            assert!(
                runs.len() <= RUNS_MOST && runs.is_empty() == rows.is_empty(),
                "{rows:?}: {runs:?}"
            );
            assert!(
                runs.iter()
                    .all(|(a, n)| a + n <= total && (n.is_power_of_two() || *n == total)),
                "{runs:?}"
            );
            assert!(
                runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0),
                "{rows:?}: {runs:?}"
            );
            assert!(
                rows.iter()
                    .all(|r| runs.iter().any(|(a, n)| (*a..a + n).contains(r))),
                "{rows:?}: {runs:?}"
            );
        };
        for set in 0..1u32 << 12 {
            check(
                &(0..12).filter(|r| set >> r & 1 == 1).collect::<Vec<_>>(),
                12,
            );
        }
        for (a, b, c) in
            (0..32).flat_map(|a| (a..32).flat_map(move |b| (b..32).map(move |c| (a, b, c))))
        {
            let mut rows = vec![a, b, c];
            rows.dedup();
            check(&rows, 32);
        }
    }

    #[test]
    fn the_runs_by_name() {
        assert_eq!(build_runs_to_send(&[], 32), []);
        assert_eq!(build_runs_to_send(&[3, 20], 32), [(3, 1), (20, 1)]);
        assert_eq!(build_runs_to_send(&[7, 8], 32), [(7, 2)]);
        assert_eq!(
            build_runs_to_send(&[7, 8, 9], 32),
            [(7, 4)],
            "three rows take a slot of four"
        );
        assert_eq!(
            build_runs_to_send(&[29, 30, 31], 32),
            [(28, 4)],
            "moved up from the table's end"
        );
        // Six rows far apart: the nearest become one until four runs are left; 18 rows go out.
        assert_eq!(
            build_runs_to_send(&[1, 4, 9, 15, 22, 30], 32),
            [(1, 16), (22, 1), (30, 1)]
        );
    }
}
