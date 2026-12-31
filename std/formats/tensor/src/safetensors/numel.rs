//! The number of elements of a shape, exec: `None` exactly when it exceeds `u64::MAX`.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::nats;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;

verus! {

/// `numel`, exec; `None` exactly when it exceeds `u64::MAX`. A zero dimension makes the count 0
/// whatever the others are, so the scan for one comes first.
pub(super) fn checked_numel(xs: &[u64]) -> (r: Option<u64>)
    ensures
        match r {
            Some(n) => n as nat == numel(nats(xs@)),
            None => numel(nats(xs@)) > u64::MAX,
        },
{
    let ghost s = nats(xs@);
    let mut z: usize = 0;
    while z < xs.len()
        invariant
            z <= xs.len(),
            s == nats(xs@),
            forall|k: int| 0 <= k < z ==> s[k] > 0,
        decreases xs.len() - z,
    {
        if xs[z] == 0 {
            proof {
                lemma_zero_factor(s, z as int);
            }
            return Some(0);
        }
        z += 1;
    }
    let mut n: u64 = 1;
    let mut i: usize = 0;
    while i < xs.len()
        invariant
            i <= xs.len(),
            s == nats(xs@),
            forall|k: int| 0 <= k < s.len() ==> s[k] > 0,
            n as nat == numel(s.take(i as int)),
        decreases xs.len() - i,
    {
        assert(s.take(i + 1).drop_last() =~= s.take(i as int));
        match n.checked_mul(xs[i]) {
            Some(m) => n = m,
            None => {
                proof {
                    lemma_prefix_le(s, i + 1);
                }
                return None;
            },
        }
        i += 1;
    }
    assert(s.take(xs.len() as int) =~= s);
    Some(n)
}

/// A zero dimension makes the count 0.
proof fn lemma_zero_factor(s: Seq<nat>, z: int)
    requires
        0 <= z < s.len(),
        s[z] == 0,
    ensures
        numel(s) == 0,
    decreases s.len(),
{
    if z == s.len() - 1 {
        assert(numel(s) == numel(s.drop_last()) * 0);
    } else {
        lemma_zero_factor(s.drop_last(), z);
        assert(numel(s) == 0 * s.last());
    }
}

/// With every dimension positive, a prefix's count is at most the whole count.
proof fn lemma_prefix_le(s: Seq<nat>, k: int)
    requires
        0 <= k <= s.len(),
        forall|i: int| 0 <= i < s.len() ==> s[i] > 0,
    ensures
        numel(s.take(k)) <= numel(s),
    decreases s.len(),
{
    if k == s.len() {
        assert(s.take(k) =~= s);
    } else {
        let t = s.drop_last();
        lemma_prefix_le(t, k);
        assert(t.take(k) =~= s.take(k));
        let (p, l) = (numel(t), s.last());
        vstd::arithmetic::mul::lemma_mul_inequality(1, l as int, p as int);
        assert(p * l == l * p) by {
            vstd::arithmetic::mul::lemma_mul_is_commutative(p as int, l as int);
        }
    }
}

} // verus!
