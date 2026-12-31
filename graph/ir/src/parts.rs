//! Partitions in canonical form. A part list is
//! canonical when every part is one non-empty interval and the intervals are ascending and abut
//! from 0 to the extent. Canonical parts cover the extent and are contiguous, and two canonical
//! lists denote the same sets only when they are the same data, so the law table's partition lookup
//! (`find`, which returns the last matching entry) is a data scan.
//!
//! A limit: a certificate or parts table entry with a non-canonical part list is refused.
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::data::*;
use crate::ids::*;
use crate::steps::count;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The single interval of part `k`.
// verus-lint: allow(no-new-open-spec): an index read of the parts table, unfolded where the units' and the lens checks prove over it
pub open spec fn part_lo(parts: Seq<IntervalsData>, k: int) -> int {
    parts[k].ranges@[0].0 as int
}

// verus-lint: allow(no-new-open-spec): an index read of the parts table, unfolded where the units' and the lens checks prove over it
pub open spec fn part_hi(parts: Seq<IntervalsData>, k: int) -> int {
    parts[k].ranges@[0].1 as int
}

/// **Canonical parts** of `0..extent`.
#[verifier::opaque]
pub open spec fn parts_canonical(parts: Seq<IntervalsData>, extent: int) -> bool {
    &&& parts.len() >= 1
    &&& forall|k: int| 0 <= k < parts.len() ==> (#[trigger] parts[k]).ranges@.len() == 1
    &&& forall|k: int| 0 <= k < parts.len() ==> #[trigger] part_lo(parts, k) < part_hi(parts, k)
    &&& part_lo(parts, 0) == 0
    &&& forall|k: int|
        0 <= k < parts.len() - 1 ==> #[trigger] part_hi(parts, k) == part_lo(parts, k + 1)
    &&& part_hi(parts, parts.len() - 1) == extent
}

/// Part `k`'s set is its interval.
proof fn lemma_part_set(parts: Seq<IntervalsData>, k: int, x: nat)
    requires
        0 <= k < parts.len(),
        parts[k].ranges@.len() == 1,
    ensures
        parts_den(parts)[k].contains(x) == (part_lo(parts, k) <= x < part_hi(parts, k)),
{
    reveal(intervals_den);
    assert(parts_den(parts)[k] == intervals_den(parts[k].ranges@));
    if part_lo(parts, k) <= x < part_hi(parts, k) {
        assert(parts[k].ranges@[0].0 <= x < parts[k].ranges@[0].1);
    }
}

/// Lower bounds grow along canonical parts.
proof fn lemma_canon_mono(parts: Seq<IntervalsData>, extent: int, j: int, k: int)
    requires
        parts_canonical(parts, extent),
        0 <= j < k < parts.len(),
    ensures
        part_hi(parts, j) <= part_lo(parts, k),
    decreases k - j,
{
    reveal(parts_canonical);
    assert(part_hi(parts, k - 1) == part_lo(parts, k));
    if j < k - 1 {
        lemma_canon_mono(parts, extent, j, k - 1);
        assert(part_lo(parts, k - 1) < part_hi(parts, k - 1));
    }
}

/// Every index below `part_hi(k)` lies in some part up to `k`.
proof fn lemma_canon_reach(parts: Seq<IntervalsData>, extent: int, k: int, x: nat)
    requires
        parts_canonical(parts, extent),
        0 <= k < parts.len(),
        x < part_hi(parts, k),
    ensures
        in_some_part(parts_den(parts), x),
    decreases k,
{
    reveal(parts_canonical);
    reveal(in_some_part);
    if part_lo(parts, k) <= x {
        lemma_part_set(parts, k, x);
    } else {
        assert(k > 0);
        assert(part_hi(parts, k - 1) == part_lo(parts, k));
        lemma_canon_reach(parts, extent, k - 1, x);
    }
}

/// **Canonical parts cover the extent and are contiguous.**
pub proof fn lemma_canon_cover(parts: Seq<IntervalsData>, extent: int)
    requires
        parts_canonical(parts, extent),
    ensures
        parts_cover(extent as nat, parts_den(parts)),
        parts_contiguous(parts_den(parts)),
{
    reveal(parts_canonical);
    reveal(in_some_part);
    let ps = parts_den(parts);
    let n = parts.len() as int;
    assert forall|x: nat| x < extent implies #[trigger] in_some_part(ps, x) by {
        lemma_canon_reach(parts, extent, n - 1, x);
    }
    assert forall|k1: int, k2: int, x: nat|
        0 <= k1 < ps.len() && 0 <= k2 < ps.len() && #[trigger] ps[k1].contains(x)
            && #[trigger] ps[k2].contains(x) implies k1 == k2 by {
        lemma_part_set(parts, k1, x);
        lemma_part_set(parts, k2, x);
        if k1 < k2 {
            lemma_canon_mono(parts, extent, k1, k2);
        } else if k2 < k1 {
            lemma_canon_mono(parts, extent, k2, k1);
        }
    }
    assert forall|k: int, x: nat| 0 <= k < ps.len() && #[trigger] ps[k].contains(x) implies x
        < extent by {
        lemma_part_set(parts, k, x);
        if k < n - 1 {
            lemma_canon_mono(parts, extent, k, n - 1);
        }
    }
    assert forall|k: int, x: nat, y: nat, z: nat|
        0 <= k < ps.len() && ps[k].contains(x) && ps[k].contains(z) && x <= y
            <= z implies ps[k].contains(y) by {
        lemma_part_set(parts, k, x);
        lemma_part_set(parts, k, y);
        lemma_part_set(parts, k, z);
    }
    reveal(parts_cover);
    reveal(parts_contiguous);
}

/// **Two canonical part lists with the same sets are the same data.**
pub(crate) proof fn lemma_canon_eq(a: Seq<IntervalsData>, ea: int, b: Seq<IntervalsData>, eb: int)
    requires
        parts_canonical(a, ea),
        parts_canonical(b, eb),
        parts_den(a) == parts_den(b),
    ensures
        a.len() == b.len(),
        forall|k: int| 0 <= k < a.len() ==> (#[trigger] a[k]).ranges@ == b[k].ranges@,
{
    reveal(parts_canonical);
    assert(parts_den(a).len() == a.len());
    assert(parts_den(b).len() == b.len());
    assert(parts_den(a).len() == parts_den(b).len());
    assert forall|k: int| 0 <= k < a.len() implies (#[trigger] a[k]).ranges@ == b[k].ranges@ by {
        let (la, ha, lb, hb) = (part_lo(a, k), part_hi(a, k), part_lo(b, k), part_hi(b, k));
        assert(parts_den(a)[k] == parts_den(b)[k]);
        lemma_part_set(a, k, la as nat);
        lemma_part_set(b, k, la as nat);
        lemma_part_set(a, k, lb as nat);
        lemma_part_set(b, k, lb as nat);
        lemma_part_set(a, k, (ha - 1) as nat);
        lemma_part_set(b, k, (ha - 1) as nat);
        lemma_part_set(a, k, (hb - 1) as nat);
        lemma_part_set(b, k, (hb - 1) as nat);
        assert(la == lb && ha == hb);
        assert(a[k].ranges@[0] == b[k].ranges@[0]);
        assert(a[k].ranges@ =~= b[k].ranges@);
    }
}

// ---------------------------------------------------------------- Executable
/// `parts_canonical`, computed.
pub fn check_parts_canonical(parts: &[IntervalsData], extent: u64, steps: &mut u64) -> (r: bool)
    ensures
        r == parts_canonical(parts@, extent as int),
{
    proof {
        reveal(parts_canonical);
    }
    let n = parts.len();
    if n == 0 {
        return false;
    }
    let mut k: usize = 0;
    while k < n
        invariant
            n == parts@.len(),
            n >= 1,
            k <= n,
            forall|j: int| 0 <= j < k ==> (#[trigger] parts@[j]).ranges@.len() == 1,
            forall|j: int| 0 <= j < k ==> #[trigger] part_lo(parts@, j) < part_hi(parts@, j),
            k > 0 ==> part_lo(parts@, 0) == 0,
            forall|j: int|
                0 <= j < k - 1 ==> #[trigger] part_hi(parts@, j) == part_lo(parts@, j + 1),
        decreases n - k,
    {
        proof {
            reveal(parts_canonical);
        }
        count(steps, 1);
        if parts[k].ranges.len() != 1 {
            proof {
                assert(!((parts@[k as int]).ranges@.len() == 1));
            }
            return false;
        }
        let (lo, hi) = parts[k].ranges[0];
        if lo >= hi {
            proof {
                assert(!(part_lo(parts@, k as int) < part_hi(parts@, k as int)));
            }
            return false;
        }
        if k == 0 && lo != 0 {
            proof {
                assert(part_lo(parts@, 0) != 0);
            }
            return false;
        }
        if k > 0 && parts[k - 1].ranges[0].1 != lo {
            proof {
                assert(part_hi(parts@, k - 1) != part_lo(parts@, k as int));
            }
            return false;
        }
        k += 1;
    }
    parts[n - 1].ranges[0].1 == extent
}

/// The parts table, as the law environment sees it.
// verus-lint: allow(no-new-open-spec): an index read of the parts table, unfolded where the units' and the lens checks prove over it
pub open spec fn partition_table(q: Seq<PartUseData>) -> Seq<
    ((OpId, PartitionAxis, nat, Seq<ISet<nat>>), PartitionOps),
> {
    q.map_values(|p: PartUseData| (p.key(), p.den()))
}

/// Every parts table entry is canonical.
#[verifier::opaque]
pub open spec fn partition_table_canonical(q: Seq<PartUseData>) -> bool {
    forall|h: int| 0 <= h < q.len() ==> parts_canonical(#[trigger] q[h].parts@, q[h].extent as int)
}

/// `partition_table_canonical`, computed (sound).
pub fn check_partition_table_canonical(q: &[PartUseData], steps: &mut u64) -> (r: bool)
    ensures
        r ==> partition_table_canonical(q@),
{
    proof {
        reveal(parts_canonical);
        reveal(partition_table_canonical);
    }
    let mut h: usize = 0;
    while h < q.len()
        invariant
            h <= q@.len(),
            forall|h2: int|
                0 <= h2 < h ==> parts_canonical(#[trigger] q@[h2].parts@, q@[h2].extent as int),
        decreases q@.len() - h,
    {
        count(steps, 1);
        if !check_parts_canonical(q[h].parts.as_slice(), q[h].extent, steps) {
            return false;
        }
        h += 1;
    }
    true
}

fn axis_eq(a: &AxisData, b: &AxisData) -> (r: bool)
    ensures
        r == (a.den() == b.den()),
{
    matches!(
        (a, b),
        (AxisData::Output, AxisData::Output) | (AxisData::Reduction, AxisData::Reduction) | (AxisData::Expert, AxisData::Expert)
    )
}

/// Two canonical part lists, compared as data.
fn parts_eq(a: &[IntervalsData], b: &[IntervalsData]) -> (r: bool)
    requires
        forall|k: int| 0 <= k < a@.len() ==> (#[trigger] a@[k]).ranges@.len() == 1,
        forall|k: int| 0 <= k < b@.len() ==> (#[trigger] b@[k]).ranges@.len() == 1,
    ensures
        r == (a@.len() == b@.len() && forall|k: int|
            0 <= k < a@.len() ==> (#[trigger] a@[k]).ranges@ == b@[k].ranges@),
{
    if a.len() != b.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < a.len()
        invariant
            a@.len() == b@.len(),
            k <= a@.len(),
            forall|j: int| 0 <= j < a@.len() ==> (#[trigger] a@[j]).ranges@.len() == 1,
            forall|j: int| 0 <= j < b@.len() ==> (#[trigger] b@[j]).ranges@.len() == 1,
            forall|j: int| 0 <= j < k ==> (#[trigger] a@[j]).ranges@ == b@[j].ranges@,
        decreases a@.len() - k,
    {
        if a[k].ranges[0] != b[k].ranges[0] {
            proof {
                assert(a@[k as int].ranges@[0] != b@[k as int].ranges@[0]);
            }
            return false;
        }
        proof {
            assert(a@[k as int].ranges@ =~= b@[k as int].ranges@);
        }
        k += 1;
    }
    true
}

/// **The law environment's partition lookup**, as a scan from the table's end (`find` returns the
/// last match).
pub fn part_lookup(
    q: &[PartUseData],
    op: u64,
    axis: &AxisData,
    extent: u64,
    parts: &[IntervalsData],
    steps: &mut u64,
) -> (r: Option<usize>)
    requires
        partition_table_canonical(q@),
        parts_canonical(parts@, extent as int),
    ensures
        r matches Some(h) ==> h < q@.len() && find(
            partition_table(q@),
            (OpId(op as nat), axis.den(), extent as nat, parts_den(parts@)),
            partition_table(q@).len(),
        ) == Some(q@[h as int].den()),
        r is None ==> find(
            partition_table(q@),
            (OpId(op as nat), axis.den(), extent as nat, parts_den(parts@)),
            partition_table(q@).len(),
        ) is None,
{
    proof {
        reveal(parts_canonical);
        reveal(partition_table_canonical);
    }
    let ghost key = (OpId(op as nat), axis.den(), extent as nat, parts_den(parts@));
    let ghost t = partition_table(q@);
    let mut h: usize = q.len();
    while h > 0
        invariant
            h <= q@.len(),
            t == partition_table(q@),
            t.len() == q@.len(),
            partition_table_canonical(q@),
            parts_canonical(parts@, extent as int),
            key == (OpId(op as nat), axis.den(), extent as nat, parts_den(parts@)),
            find(t, key, t.len()) == find(t, key, h as nat),
        decreases h,
    {
        count(steps, 1);
        let e = &q[h - 1];
        proof {
            assert(parts_canonical(e.parts@, e.extent as int)) by {
                reveal(partition_table_canonical);
            }
            reveal(parts_canonical);
        }
        let same = e.op == op && axis_eq(&e.axis, axis) && e.extent == extent && parts_eq(
            e.parts.as_slice(),
            parts,
        );
        proof {
            assert(t[h - 1] == (e.key(), e.den()));
            if same {
                assert(parts_den(e.parts@) =~= parts_den(parts@)) by {
                    assert forall|k: int| 0 <= k < parts@.len() implies parts_den(e.parts@)[k]
                        == parts_den(parts@)[k] by {
                        assert(e.parts@[k].ranges@ == parts@[k].ranges@);
                    }
                }
                assert(e.key() == key);
            } else {
                if e.key() == key {
                    lemma_canon_eq(e.parts@, e.extent as int, parts@, extent as int);
                }
                assert(e.key() != key);
            }
        }
        if same {
            return Some(h - 1);
        }
        h -= 1;
    }
    None
}

// ---------------------------------------------------------------- Part sizes
/// The number of indices of canonical part `k`.
// verus-lint: allow(no-new-open-spec): an index read of the parts table, unfolded where the units' and the lens checks prove over it
pub open spec fn width(parts: Seq<IntervalsData>, k: int) -> int {
    part_hi(parts, k) - part_lo(parts, k)
}

pub(crate) open spec fn nat_range(lo: nat, hi: nat) -> ISet<nat> {
    ISet::new(|x: nat| lo <= x < hi)
}

proof fn lemma_nat_range(lo: nat, hi: nat)
    requires
        lo <= hi,
    ensures
        nat_range(lo, hi).finite(),
        nat_range(lo, hi).len() == hi - lo,
    decreases hi - lo,
{
    if lo == hi {
        assert(nat_range(lo, hi) =~= ISet::empty());
    } else {
        let top = (hi - 1) as nat;
        lemma_nat_range(lo, top);
        assert(nat_range(lo, top).insert(top) =~= nat_range(lo, hi));
    }
}

/// Part `k`'s set has `width(k)` indices.
pub proof fn lemma_part_len(parts: Seq<IntervalsData>, extent: int, k: int)
    requires
        parts_canonical(parts, extent),
        0 <= k < parts.len(),
    ensures
        parts_den(parts)[k].len() == width(parts, k),
        parts_den(parts).len() == parts.len(),
{
    reveal(parts_canonical);
    let (lo, hi) = (part_lo(parts, k), part_hi(parts, k));
    assert(lo < hi);
    assert(parts[k].ranges@.len() == 1);
    assert(parts_den(parts)[k] =~= nat_range(lo as nat, hi as nat)) by {
        reveal(intervals_den);
        assert forall|x: nat|
            intervals_den(parts[k].ranges@).contains(x) == nat_range(lo as nat, hi as nat).contains(
                x,
            ) by {
            if lo <= x < hi {
                assert(parts[k].ranges@[0].0 <= x < parts[k].ranges@[0].1);
            }
        }
    }
    lemma_nat_range(lo as nat, hi as nat);
}

pub proof fn lemma_canon_pos(parts: Seq<IntervalsData>, extent: int)
    requires
        parts_canonical(parts, extent),
    ensures
        extent > 0,
{
    reveal(parts_canonical);
    assert(part_lo(parts, parts.len() - 1) < part_hi(parts, parts.len() - 1));
}

/// Base `b`'s rewrite in the plan data's certificate.
pub proof fn lemma_rewrite_of_data(cert: Seq<RewriteData>, b: nat)
    ensures
        rewrite_of(cert_den(cert), nid(b, 0)) == if b < cert.len() {
            cert[b as int].den()
        } else {
            Rewrite::Identity
        },
        b < cert.len() ==> cert[b as int].den() == match cert[b as int] {
            RewriteData::Identity => Rewrite::Identity,
            RewriteData::Partition { axis, extent, parts } => Rewrite::Partition {
                axis: axis.den(),
                extent: extent as nat,
                parts: parts_den(parts@),
            },
            RewriteData::Replicate { copies, uses } => Rewrite::Replicate {
                copies: copies as nat,
                uses: imap_of(uses@.map_values(|u: UseData| u.den())),
            },
            RewriteData::ProvedLaw { law, added } => Rewrite::ProvedLaw {
                law: LawId(law as nat),
                added: added as nat,
            },
        },
{
    reveal(RewriteData::den);
}

} // verus!
