//! **The channel: how the steps' entries of one GPU's log deliver the bytes of one region**
//! (`channel`), and what they left there (`lemma_left`).
//!
//! A region is a range of bytes on one GPU, such as the device buffer of a record's block part or a
//! table that runs of rows update. An entry of the steps' queue sends a patch to it (`sent`): it
//! staged exactly the patch's bytes at the patch's place, and nothing else of the region. A channel
//! up to entry `hi` is a list of patches in log order, and after the first patch every other entry
//! before `hi` leaves the region alone (`last_stager::leaves`: it runs on the copy stream, or it
//! stages none of the region's bytes and, if it is no upload, may store to none). What the patches
//! leave (`content`) is known once one patch covers the whole region: each later patch overwrites
//! its own bytes.
//!
//! A caller builds a channel along the log: `lemma_start` at any entry, then `lemma_send` for an
//! entry that sends a patch and `lemma_rest` (or `lemma_rests`, for several) for one that leaves
//! the region. Like `log_left`, a channel asks nothing of the log's length. `lemma_grows` carries
//! it to a longer run whose log starts the same. `lemma_left` reads the region off `log_left`.
//! A caller that compares the content with its own bytes reads it byte by byte: the last patch
//! that covers a byte gives it (`lemma_last_cover`), and one whole patch makes it known
//! (`lemma_whole_content`).
//!
//! Nothing here names a table, a page or a store, and the crate's layer forbids the crates that
//! do. Copies on the copy stream and restores out of host cache slots are not patches: `sent`
//! takes entries of the steps' queue alone, and a restore stages no host fill.
#[cfg(verus_keep_ghost)]
use crate::log::last_stager::{leaves, lemma_left_leaves, spares, stages};
#[cfg(verus_keep_ghost)]
use crate::log::{lemma_left_staged, lemma_stores_stay, log_left, log_stays};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::{Addr, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

mod controls;

verus! {

/// `len` bytes of GPU `gpu` from `at` on.
pub ghost struct StagedRegion {
    /// The GPU, whose log the channel reads.
    pub gpu: DeviceId,
    /// The region's first byte. A channel asks that it lies on `gpu`.
    pub at: Addr,
    /// The region's length in bytes.
    pub len: nat,
}

/// The bytes `bytes`, sent by log entry `entry` to the region at byte `first` of it.
pub ghost struct Patch {
    /// The entry of the GPU's log.
    pub entry: int,
    /// Where in the region the bytes start, in bytes.
    pub first: int,
    /// The bytes.
    pub bytes: Seq<u8>,
}

/// Byte `k` of the region lies in what patch `p` sent.
// verus-lint: allow(no-new-open-spec): one comparison, which `content`'s users read off
pub open spec fn covers(p: Patch, k: int) -> bool {
    p.first <= k < p.first + p.bytes.len()
}

/// **Log entry `p.entry` of the region's GPU sent patch `p`**: it is an upload of the steps' queue
/// that staged exactly `p.bytes` at `p.first`, and no other byte of the region. The patch lies in
/// the region.
pub closed spec fn sent(r: Run, g: StagedRegion, p: Patch) -> bool {
    let s = r.logs[g.gpu][p.entry];
    let a = addr_plus(g.at, p.first);
    &&& 0 <= p.entry
    &&& g.at.device == g.gpu && 0 <= p.first && p.first + p.bytes.len() <= g.len
    &&& s is Op && !off_step_stream(s) && s->Op_staged is Some
    &&& forall|k: int|
        0 <= k < g.len ==> (#[trigger] s->Op_staged->Some_0.bytes.contains_key(addr_plus(g.at, k))
            <==> covers(p, k))
    &&& read_bytes(s->Op_staged->Some_0, a, p.bytes.len()) == Some(p.bytes)
}

/// **What it takes to send a patch**: `sent`'s clauses, stated by the caller from the upload's
/// staged bytes.
pub proof fn lemma_sent(r: Run, g: StagedRegion, p: Patch)
    requires
        0 <= p.entry,
        g.at.device == g.gpu && 0 <= p.first && p.first + p.bytes.len() <= g.len,
        ({
            let s = r.logs[g.gpu][p.entry];
            &&& s is Op && !off_step_stream(s) && s->Op_staged is Some
            &&& forall|k: int|
                0 <= k < g.len ==> (#[trigger] s->Op_staged->Some_0.bytes.contains_key(
                    addr_plus(g.at, k),
                ) <==> covers(p, k))
            &&& read_bytes(s->Op_staged->Some_0, addr_plus(g.at, p.first), p.bytes.len()) == Some(
                p.bytes,
            )
        }),
    ensures
        sent(r, g, p),
{
}

/// `b` with `bytes` written over it from byte `first` on, as long as `b`.
// verus-lint: allow(no-new-open-spec): one patch's effect, read by `content`'s users
pub open spec fn overwrite(b: Seq<u8>, first: int, bytes: Seq<u8>) -> Seq<u8> {
    Seq::new(
        b.len(),
        |k: int|
            if first <= k < first + bytes.len() {
                bytes[k - first]
            } else {
                b[k]
            },
    )
}

/// **What the patches leave in a region of `len` bytes**: `None` until one patch covers the whole
/// region, then each later patch written over it in order.
// verus-lint: allow(no-new-open-spec): the result, compared with the users' own bytes
pub open spec fn content(ps: Seq<Patch>, len: nat) -> Option<Seq<u8>>
    decreases ps.len(),
{
    if ps.len() == 0 {
        None
    } else if ps.last().first == 0 && ps.last().bytes.len() == len {
        Some(ps.last().bytes)
    } else {
        match content(ps.drop_last(), len) {
            Some(b) => Some(overwrite(b, ps.last().first, ps.last().bytes)),
            None => None,
        }
    }
}

/// Some patch of `ps` came from entry `n`.
spec fn sends(ps: Seq<Patch>, n: int) -> bool {
    exists|i: int| 0 <= i < ps.len() && (#[trigger] ps[i]).entry == n
}

/// **The patches `ps` are all that the entries of the region's GPU before `hi` sent to it, after
/// the first patch.** Each is sent (`sent`) by an entry before `hi`, in log order. Every other
/// entry after the first patch's and before `hi` leaves each byte of the region alone. What the
/// entries before the first patch did is not said.
pub closed spec fn channel(
    d: Deployment,
    r: Run,
    g: StagedRegion,
    hi: int,
    ps: Seq<Patch>,
) -> bool {
    &&& 0 <= hi && g.at.device == g.gpu
    &&& forall|i: int| 0 <= i < ps.len() ==> sent(r, g, #[trigger] ps[i]) && ps[i].entry < hi
    &&& forall|i: int, j: int|
        0 <= i < j < ps.len() ==> (#[trigger] ps[i]).entry < (#[trigger] ps[j]).entry
    &&& ps.len() > 0 ==> forall|n: int, k: int|
        ps[0].entry < n < hi && !sends(ps, n) && 0 <= k < g.len ==> leaves(
            d,
            r,
            #[trigger] r.logs[g.gpu][n],
            #[trigger] addr_plus(g.at, k),
        )
}

/// **A channel with no patch** starts at any entry of the region's GPU.
pub proof fn lemma_start(d: Deployment, r: Run, g: StagedRegion, hi: int)
    requires
        0 <= hi && g.at.device == g.gpu,
    ensures
        channel(d, r, g, hi, Seq::empty()),
{
}

/// **An entry that sends a patch adds it** to the channel, as its last.
pub proof fn lemma_send(d: Deployment, r: Run, g: StagedRegion, hi: int, ps: Seq<Patch>, p: Patch)
    requires
        channel(d, r, g, hi, ps),
        sent(r, g, p),
        p.entry == hi,
    ensures
        channel(d, r, g, hi + 1, ps.push(p)),
{
    let qs = ps.push(p);
    assert forall|i: int| 0 <= i < qs.len() implies sent(r, g, #[trigger] qs[i]) && qs[i].entry < hi
        + 1 by {
        if i < ps.len() {
            assert(qs[i] == ps[i]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < qs.len() implies (#[trigger] qs[i]).entry < (
    #[trigger] qs[j]).entry by {
        assert(qs[i] == ps[i]);
        if j < ps.len() {
            assert(qs[j] == ps[j]);
        }
    }
    if ps.len() > 0 {
        assert(qs[0] == ps[0]);
        assert forall|n: int, k: int|
            qs[0].entry < n < hi + 1 && !sends(qs, n) && 0 <= k < g.len implies leaves(
            d,
            r,
            #[trigger] r.logs[g.gpu][n],
            #[trigger] addr_plus(g.at, k),
        ) by {
            assert(qs[ps.len() as int] == p);
            if sends(ps, n) {
                let i = choose|i: int| 0 <= i < ps.len() && (#[trigger] ps[i]).entry == n;
                assert(qs[i] == ps[i]);
            }
        }
    }
}

/// **An entry that leaves the region alone adds nothing** to the channel.
pub proof fn lemma_rest(d: Deployment, r: Run, g: StagedRegion, hi: int, ps: Seq<Patch>)
    requires
        channel(d, r, g, hi, ps),
        forall|k: int|
            0 <= k < g.len ==> leaves(d, r, r.logs[g.gpu][hi], #[trigger] addr_plus(g.at, k)),
    ensures
        channel(d, r, g, hi + 1, ps),
{
    if ps.len() > 0 {
        assert forall|n: int, k: int|
            ps[0].entry < n < hi + 1 && !sends(ps, n) && 0 <= k < g.len implies leaves(
            d,
            r,
            #[trigger] r.logs[g.gpu][n],
            #[trigger] addr_plus(g.at, k),
        ) by {}
    }
}

/// **Entries that each leave the region alone add nothing**, from `lo` up to `hi`.
pub proof fn lemma_rests(d: Deployment, r: Run, g: StagedRegion, lo: int, hi: int, ps: Seq<Patch>)
    requires
        channel(d, r, g, lo, ps),
        lo <= hi,
        forall|m: int, k: int|
            lo <= m < hi && 0 <= k < g.len ==> leaves(
                d,
                r,
                #[trigger] r.logs[g.gpu][m],
                #[trigger] addr_plus(g.at, k),
            ),
    ensures
        channel(d, r, g, hi, ps),
    decreases hi - lo,
{
    if lo < hi {
        lemma_rest(d, r, g, lo, ps);
        lemma_rests(d, r, g, lo + 1, hi, ps);
    }
}

/// **A channel holds in a run whose log starts the same**, up to `hi`.
pub proof fn lemma_grows(d: Deployment, a: Run, b: Run, g: StagedRegion, hi: int, ps: Seq<Patch>)
    requires
        channel(d, a, g, hi, ps),
        log_stays(a, b, g.gpu, hi),
    ensures
        channel(d, b, g, hi, ps),
{
    assert forall|i: int| 0 <= i < ps.len() implies sent(b, g, #[trigger] ps[i]) && ps[i].entry
        < hi by {
        assert(b.logs[g.gpu][ps[i].entry] == a.logs[g.gpu][ps[i].entry]);
    }
    if ps.len() > 0 {
        assert forall|n: int, k: int|
            ps[0].entry < n < hi && !sends(ps, n) && 0 <= k < g.len implies leaves(
            d,
            b,
            #[trigger] b.logs[g.gpu][n],
            #[trigger] addr_plus(g.at, k),
        ) by {
            lemma_stores_stay(d, a, b, g.gpu, hi, n);
            assert(leaves(d, a, a.logs[g.gpu][n], addr_plus(g.at, k)));
        }
    }
}

/// A content has the region's length.
pub proof fn lemma_content_len(ps: Seq<Patch>, len: nat)
    requires
        content(ps, len) is Some,
    ensures
        content(ps, len)->Some_0.len() == len,
    decreases ps.len(),
{
    if ps.len() > 0 && !(ps.last().first == 0 && ps.last().bytes.len() == len) {
        lemma_content_len(ps.drop_last(), len);
    }
}

/// **Byte `k` of the content is that of the last patch that covers it.**
pub proof fn lemma_last_cover(ps: Seq<Patch>, len: nat, k: int) -> (j: int)
    requires
        content(ps, len) is Some,
        0 <= k < len,
    ensures
        0 <= j < ps.len() && covers(ps[j], k),
        content(ps, len)->Some_0[k] == ps[j].bytes[k - ps[j].first],
        forall|i: int| j < i < ps.len() ==> !covers(#[trigger] ps[i], k),
    decreases ps.len(),
{
    let p = ps.last();
    let n = ps.len() - 1;
    if p.first == 0 && p.bytes.len() == len {
        n
    } else {
        lemma_content_len(ps.drop_last(), len);
        if covers(p, k) {
            n
        } else {
            let j = lemma_last_cover(ps.drop_last(), len, k);
            assert forall|i: int| j < i < ps.len() implies !covers(#[trigger] ps[i], k) by {
                if i < n {
                    assert(ps[i] == ps.drop_last()[i]);
                }
            }
            assert(ps[j] == ps.drop_last()[j]);
            j
        }
    }
}

/// **A list of patches with one that covers the whole region has a content.**
pub proof fn lemma_whole_content(ps: Seq<Patch>, len: nat, i: int)
    requires
        0 <= i < ps.len() && ps[i].first == 0 && ps[i].bytes.len() == len,
    ensures
        content(ps, len) is Some,
    decreases ps.len(),
{
    if i < ps.len() - 1 && !(ps.last().first == 0 && ps.last().bytes.len() == len) {
        assert(ps.drop_last()[i] == ps[i]);
        lemma_whole_content(ps.drop_last(), len, i);
    }
}

/// An entry that sent patch `p` and does not cover byte `k` leaves that byte alone.
proof fn lemma_patch_leaves(d: Deployment, r: Run, g: StagedRegion, p: Patch, k: int)
    requires
        sent(r, g, p),
        0 <= k < g.len,
        !covers(p, k),
    ensures
        leaves(d, r, r.logs[g.gpu][p.entry], addr_plus(g.at, k)),
{
    let s = r.logs[g.gpu][p.entry];
    assert(!s->Op_staged->Some_0.bytes.contains_key(addr_plus(g.at, k)));
    assert(spares(d, r, s, addr_plus(g.at, k)));
}

/// **The byte `k` that patch `j` sent, and no later patch covers, is in what the log left**, from
/// right after its entry up to `n`. `jk` is `(j, k)`.
proof fn lemma_byte_kept(
    d: Deployment,
    r: Run,
    g: StagedRegion,
    hi: int,
    ps: Seq<Patch>,
    jk: (int, int),
    n: int,
)
    requires
        channel(d, r, g, hi, ps),
        0 <= jk.0 < ps.len() && 0 <= jk.1 < g.len && covers(ps[jk.0], jk.1),
        forall|i: int| jk.0 < i < ps.len() ==> !covers(#[trigger] ps[i], jk.1),
        ps[jk.0].entry < n <= hi,
    ensures
        log_left(d, r, g.gpu, n).bytes.contains_key(addr_plus(g.at, jk.1)),
        log_left(d, r, g.gpu, n).bytes[addr_plus(g.at, jk.1)] == ps[jk.0].bytes[jk.1
            - ps[jk.0].first],
    decreases n,
{
    let (j, k) = jk;
    let p = ps[j];
    let x = addr_plus(g.at, k);
    let s = r.logs[g.gpu][p.entry];
    assert(sent(r, g, p));
    if n == p.entry + 1 {
        let a = addr_plus(g.at, p.first);
        assert(addr_plus(a, k - p.first) == x);
        assert(s->Op_staged->Some_0.bytes.contains_key(x));
        assert(read_bytes(s->Op_staged->Some_0, a, p.bytes.len())->Some_0[k - p.first]
            == s->Op_staged->Some_0.bytes[addr_plus(a, k - p.first)]);
        lemma_left_staged(d, r, g.gpu, p.entry, x);
    } else {
        lemma_byte_kept(d, r, g, hi, ps, (j, k), n - 1);
        let m = n - 1;
        if sends(ps, m) {
            let i = choose|i: int| 0 <= i < ps.len() && (#[trigger] ps[i]).entry == m;
            if i <= j {
                if i < j {
                    assert(ps[i].entry < ps[j].entry);
                }
                assert(false);
            }
            lemma_patch_leaves(d, r, g, ps[i], k);
        } else {
            if j > 0 {
                assert(ps[0].entry < ps[j].entry);
            }
            assert(leaves(d, r, r.logs[g.gpu][m], x));
        }
        lemma_left_leaves(d, r, g.gpu, m, x);
    }
}

/// **What the log left in the region is what the patches leave**, once one covers it whole.
pub proof fn lemma_left(d: Deployment, r: Run, g: StagedRegion, hi: int, ps: Seq<Patch>)
    requires
        channel(d, r, g, hi, ps),
        content(ps, g.len) is Some,
    ensures
        read_bytes(log_left(d, r, g.gpu, hi), g.at, g.len) == content(ps, g.len),
{
    let b = content(ps, g.len)->Some_0;
    let m = log_left(d, r, g.gpu, hi);
    lemma_content_len(ps, g.len);
    assert forall|k: int| 0 <= k < g.len implies #[trigger] m.bytes.contains_key(addr_plus(g.at, k))
        && m.bytes[addr_plus(g.at, k)] == b[k] by {
        let j = lemma_last_cover(ps, g.len, k);
        lemma_byte_kept(d, r, g, hi, ps, (j, k), hi);
    }
    let s = Seq::new(g.len, |k: int| m.bytes[addr_plus(g.at, k)]);
    assert(read_bytes(m, g.at, g.len) == Some(s));
    assert forall|k: int| 0 <= k < g.len implies #[trigger] s[k] == b[k] by {
        assert(m.bytes.contains_key(addr_plus(g.at, k)));
    }
    assert(s =~= b);
}

} // verus!
