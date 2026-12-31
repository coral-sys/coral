//! **The byte order of tensor names**: one order for a format that lists its tensors by name and
//! for the loader that looks a name up.
#[cfg(verus_keep_ghost)]
use super::GhostTensorEntry;
use vstd::prelude::*;

verus! {

/// `a` sorts strictly before `b` in byte order.
// verus-lint: allow(bytes): a tensor's name is bytes of its file
#[verifier::opaque]
pub open spec fn bytes_before(a: Seq<u8>, b: Seq<u8>) -> bool
    decreases a.len(),
{
    if a.len() == 0 {
        b.len() > 0
    } else if b.len() == 0 {
        false
    } else if a[0] != b[0] {
        a[0] < b[0]
    } else {
        bytes_before(a.drop_first(), b.drop_first())
    }
}

/// The names strictly increase.
#[verifier::opaque]
pub open spec fn names_increase(ts: Seq<GhostTensorEntry>) -> bool {
    forall|i: int|
        0 <= i && i + 1 < ts.len() ==> #[trigger] bytes_before(ts[i].name, ts[i + 1].name)
}

/// No byte string sorts before itself.
pub proof fn lemma_before_irrefl(a: Seq<u8>)
    ensures
        !bytes_before(a, a),
    decreases a.len(),
{
    reveal(bytes_before);
    if a.len() > 0 {
        lemma_before_irrefl(a.drop_first());
    }
}

/// **Byte order is transitive.**
pub proof fn lemma_before_trans(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    requires
        bytes_before(a, b),
        bytes_before(b, c),
    ensures
        bytes_before(a, c),
    decreases a.len(),
{
    reveal(bytes_before);
    if a.len() > 0 && b.len() > 0 && c.len() > 0 && a[0] == b[0] && b[0] == c[0] {
        lemma_before_trans(a.drop_first(), b.drop_first(), c.drop_first());
    }
}

/// **Increasing names are sorted**: every earlier name sorts before every later one.
pub proof fn lemma_sorted(ts: Seq<GhostTensorEntry>, i: int, j: int)
    requires
        names_increase(ts),
        0 <= i < j < ts.len(),
    ensures
        bytes_before(ts[i].name, ts[j].name),
    decreases j - i,
{
    reveal(names_increase);
    if i + 1 < j {
        lemma_sorted(ts, i, j - 1);
        let k = j - 1;
        assert(bytes_before(ts[k].name, ts[k + 1].name));
        assert(ts[k + 1] == ts[j]);
        lemma_before_trans(ts[i].name, ts[j - 1].name, ts[j].name);
    } else {
        assert(bytes_before(ts[i].name, ts[i + 1].name));
    }
}

/// One equal byte off the front leaves the order unchanged.
proof fn lemma_before_step(a: Seq<u8>, b: Seq<u8>, k: int)
    requires
        0 <= k < a.len(),
        k < b.len(),
        a[k] == b[k],
    ensures
        bytes_before(a.skip(k), b.skip(k)) == bytes_before(a.skip(k + 1), b.skip(k + 1)),
{
    reveal(bytes_before);
    assert(a.skip(k)[0] == a[k]);
    assert(b.skip(k)[0] == b[k]);
    assert(a.skip(k).drop_first() =~= a.skip(k + 1));
    assert(b.skip(k).drop_first() =~= b.skip(k + 1));
}

/// The order after the common prefix `0..k`: decided by the first difference or by which runs out
/// first.
proof fn lemma_before_end(a: Seq<u8>, b: Seq<u8>, k: int)
    requires
        0 <= k <= a.len(),
        k <= b.len(),
        k == a.len() || k == b.len() || a[k] != b[k],
    ensures
        bytes_before(a.skip(k), b.skip(k)) == if k == a.len() {
            k < b.len()
        } else if k == b.len() {
            false
        } else {
            a[k] < b[k]
        },
{
    reveal(bytes_before);
    assert(a.skip(k).len() == a.len() - k);
    assert(b.skip(k).len() == b.len() - k);
    if k < a.len() && k < b.len() {
        assert(a.skip(k)[0] == a[k]);
        assert(b.skip(k)[0] == b[k]);
    }
}

/// `bytes_before`, exec.
pub fn check_bytes_before(a: &[u8], b: &[u8]) -> (r: bool)
    ensures
        r == bytes_before(a@, b@),
{
    let mut k: usize = 0;
    proof {
        assert(a@.skip(0) =~= a@);
        assert(b@.skip(0) =~= b@);
    }
    while k < a.len() && k < b.len() && a[k] == b[k]
        invariant
            k <= a.len(),
            k <= b.len(),
            bytes_before(a@, b@) == bytes_before(a@.skip(k as int), b@.skip(k as int)),
        decreases a.len() - k,
    {
        proof {
            lemma_before_step(a@, b@, k as int);
        }
        k += 1;
    }
    proof {
        lemma_before_end(a@, b@, k as int);
    }
    if k == a.len() {
        k < b.len()
    } else if k == b.len() {
        false
    } else {
        a[k] < b[k]
    }
}

} // verus!
