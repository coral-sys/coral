//! **No record is collected before its counts were seen to be 0** (`compared_right`). If several
//! devices each make the same decision, the record's plan compares what they took, and the counts
//! of the places where they differ reach the host after the step's words (`startup::counts`). Once
//! the host has read the record, the session checks each count ([`are_zero`]) before it notes any
//! of the record's words. A count that is not 0 ends the session.
//!
//! This holds for every collected record, not only for those that give a client a token. A piece of
//! a prompt and a record that only proposes tokens give no output, but they leave pages on which a
//! later output may depend.
#[cfg(verus_keep_ghost)]
use crate::session::host_read::{listed_read, row_grew};
#[cfg(verus_keep_ghost)]
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use crate::session::startup::counts::{counts_right, plan_counted, plans_counted};
#[cfg(verus_keep_ghost)]
use super::emit::read_bytes;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::EventRef;
use vstd::prelude::*;

verus! {

/// 32-bit word `x` of the bytes `b` exists and is 0.
// verus-lint: allow(bytes, no-new-open-spec): four bytes of what a host read returned, as `HostWorkEntry` keeps them
pub open spec fn zero_word(b: Seq<u8>, x: u64) -> bool {
    4 * x + 4 <= b.len() && b[4 * x as int] == 0 && b[4 * x + 1] == 0 && b[4 * x + 2] == 0 && b[4
        * x + 3] == 0
}

/// Each of the 32-bit words `xs` of the bytes `b` exists and is 0.
// verus-lint: allow(bytes): the bytes a host read returned, as `HostWorkEntry` keeps them
#[verifier::opaque]
pub open spec fn zeros_there(b: Seq<u8>, xs: Seq<u64>) -> bool {
    forall|i: int| 0 <= i < xs.len() ==> zero_word(b, #[trigger] xs[i])
}

/// Decides `zeros_there`: whether the devices decided alike, according to the bytes `b` of a
/// record's read.
// verus-lint: allow(bytes): the bytes a host read returned, as `HostWorkEntry` keeps them
pub fn are_zero(b: &[u8], xs: &[u64]) -> (r: bool)
    ensures
        r == zeros_there(b@, xs@),
{
    let n = b.len();
    let words = n / 4;
    let mut i: usize = 0;
    proof {
        reveal(zeros_there);
    }
    while i < xs.len()
        invariant
            i <= xs@.len(),
            n == b@.len() && words == n / 4,
            forall|j: int| 0 <= j < i ==> zero_word(b@, #[trigger] xs@[j]),
        decreases xs@.len() - i,
    {
        let x = xs[i];
        proof {
            reveal(zeros_there);
        }
        if x >= words as u64 {
            assert(!zero_word(b@, xs@[i as int]));
            return false;
        }
        let at = 4 * (x as usize);
        let zero = b[at] == 0 && b[at + 1] == 0 && b[at + 2] == 0 && b[at + 3] == 0;
        if !zero {
            assert(!zero_word(b@, xs@[i as int]));
            return false;
        }
        i += 1;
    }
    true
}

/// Some host read of the list is record `k`'s read at unit `u`, and the words `xs` of what it
/// returned are 0.
#[verifier::opaque]
pub open spec fn zeros_read<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    k: int,
    u: int,
    xs: Seq<u64>,
) -> bool {
    exists|n: int| 0 <= n < p.lists.1.len() && read_zeros(p, k, u, xs, n)
}

/// `zeros_read` for the read with index `n`.
#[verifier::opaque]
pub open spec fn read_zeros<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    k: int,
    u: int,
    xs: Seq<u64>,
    n: int,
) -> bool {
    &&& listed_read(p.sides, p.lists.1[n]) && p.lists.1[n].at == (EventRef {
        step: k as nat,
        unit: u as nat,
        local: 0,
    })
    &&& zeros_there(read_bytes(p.sides, p.lists.1[n]), xs)
}

/// **Every count of record `k` was read, and was 0.** The places come from its plan
/// (`counts_right`), so there is one for each comparison that the plan needs. A plan whose devices
/// make no separate decisions has none.
#[verifier::opaque]
pub open spec fn counts_seen<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    k: int,
) -> bool {
    let q = w.r.invocations[k].plan as int;
    let po = p.opened.0.spec_plans()[q];
    exists|xs: Seq<u64>| #[trigger]
        counts_right(p.opened.1.raw, p.opened.1.policy_env, q, po, xs) && (xs.len() > 0
            ==> zeros_read(p, k, po.spec_plan_host_reads()[0].0 as int, xs))
}

/// **`counts_seen` holds for every collected record.** `collected`: the number of the first record
/// that was not collected. An emitted output is of a record below it (`emit::emitted_right`), so
/// this covers the output's own record and each one before.
#[verifier::opaque]
pub open spec fn compared_right<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    collected: nat,
) -> bool {
    collected <= w.r.invocations.len() && forall|k: int|
        0 <= k < collected ==> #[trigger] counts_seen(p, w, k)
}

/// **What was seen stays seen** in a longer session: the bytes of a read never change, since a host
/// 's log only grows.
pub proof fn lemma_seen_later<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    p2: SessionParts<'a, B, K>,
    w: Served,
    w2: Served,
    k: int,
)
    requires
        counts_seen(p, w, k),
        p2.opened == p.opened && p.lists.1.is_prefix_of(p2.lists.1),
        p2.sides.hosts().len() == p.sides.hosts().len(),
        forall|j: int| 0 <= j < p.sides.hosts().len() ==> #[trigger] row_grew(p.sides, p2.sides, j),
        w2.r.invocations[k].plan == w.r.invocations[k].plan,
    ensures
        counts_seen(p2, w2, k),
{
    reveal(counts_seen);
    let q = w.r.invocations[k].plan as int;
    let po = p.opened.0.spec_plans()[q];
    let xs = choose|xs: Seq<u64>| #[trigger]
        counts_right(p.opened.1.raw, p.opened.1.policy_env, q, po, xs) && (xs.len() > 0
            ==> zeros_read(p, k, po.spec_plan_host_reads()[0].0 as int, xs));
    if xs.len() > 0 {
        reveal(zeros_read);
        let u = po.spec_plan_host_reads()[0].0 as int;
        let n = choose|n: int| 0 <= n < p.lists.1.len() && read_zeros(p, k, u, xs, n);
        assert(read_zeros(p2, k, u, xs, n)) by {
            reveal(read_zeros);
            reveal(listed_read);
            let x = p.lists.1[n];
            assert(p2.lists.1[n] == x);
            assert(row_grew(p.sides, p2.sides, x.j as int));
        }
    }
}

/// **`counts_seen` holds without any read for a record of a plan that reads nothing**: the load,
/// and an update of the block table.
pub proof fn lemma_none_to_see<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    k: int,
)
    requires
        plans_counted(p.opened.1.raw, p.opened.1.policy_env, p.opened.0.spec_plans()),
        w.r.invocations[k].plan < p.opened.0.spec_plans().len(),
        p.opened.0.spec_plans()[w.r.invocations[k].plan as int].spec_plan_invocation_kind() is Load
            || p.opened.0.spec_plans()[w.r.invocations[k].plan as int].spec_plan_invocation_kind() is Update,
    ensures
        counts_seen(p, w, k),
{
    reveal(plans_counted);
    reveal(counts_seen);
    let q = w.r.invocations[k].plan as int;
    assert(plan_counted(p.opened.1.raw, p.opened.1.policy_env, q, p.opened.0.spec_plans()[q]));
    reveal(plan_counted);
    let xs = choose|xs: Seq<u64>| #[trigger]
        counts_right(p.opened.1.raw, p.opened.1.policy_env, q, p.opened.0.spec_plans()[q], xs);
    assert(xs.len() == 0) by {
        reveal(counts_right);
    }
}

/// **`counts_seen` holds if the record's read returned zeros at each place of its plan's counts.**
/// `n`: the index of the read in the list.
pub proof fn lemma_seen<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    k: int,
    xs: Seq<u64>,
    n: int,
)
    requires
        counts_right(
            p.opened.1.raw,
            p.opened.1.policy_env,
            w.r.invocations[k].plan as int,
            p.opened.0.spec_plans()[w.r.invocations[k].plan as int],
            xs,
        ),
        xs.len() > 0 ==> 0 <= n < p.lists.1.len() && read_zeros(
            p,
            k,
            p.opened.0.spec_plans()[w.r.invocations[k].plan as int].spec_plan_host_reads()[0].0 as int,
            xs,
            n,
        ),
    ensures
        counts_seen(p, w, k),
{
    reveal(counts_seen);
    reveal(zeros_read);
}

/// Control: a count whose highest byte is 1 is not 0, whatever its other bytes are.
proof fn lemma_one_place_is_heard(b: Seq<u8>, xs: Seq<u64>, i: int)
    requires
        0 <= i < xs.len(),
        4 * xs[i] + 4 <= b.len(),
        b[4 * xs[i] + 3] == 1,
    ensures
        !zeros_there(b, xs),
{
    reveal(zeros_there);
    assert(!zero_word(b, xs[i]));
}

/// Control: a read that ends before the count is refused, since it says nothing about the count.
proof fn lemma_short_read_refused(b: Seq<u8>, xs: Seq<u64>, i: int)
    requires
        0 <= i < xs.len(),
        b.len() < 4 * xs[i] + 4,
    ensures
        !zeros_there(b, xs),
{
    reveal(zeros_there);
    assert(!zero_word(b, xs[i]));
}

} // verus!
#[cfg(test)]
mod tests {
    use super::are_zero;

    /// The words of a step and then its counts, as the block has them.
    fn block(words: &[i32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Only the counts are checked: the words before them are a step's tokens.
    #[test]
    fn counts_of_0_pass_whatever_the_words_are() {
        let b = block(&[7, 128_000, 0, 0]);
        assert!(are_zero(&b, &[2, 3]));
        assert!(are_zero(&b, &[]));
        assert!(are_zero(&[], &[]));
    }

    /// One place that differs, 256 of them (whose lowest byte is 0), and the last of several
    /// counts.
    #[test]
    fn one_count_that_is_not_0_is_heard() {
        assert!(!are_zero(&block(&[7, 1, 0]), &[1, 2]));
        assert!(!are_zero(&block(&[7, 0, 1]), &[1, 2]));
        assert!(!are_zero(&block(&[7, 0, 256]), &[1, 2]));
        assert!(!are_zero(&block(&[7, 0, i32::MIN]), &[1, 2]));
    }

    /// A count that lies outside the bytes of the read is not taken for 0.
    #[test]
    fn a_count_outside_the_bytes_is_not_0() {
        let b = block(&[0, 0]);
        assert!(!are_zero(&b, &[2]));
        assert!(!are_zero(&b[..7], &[1]));
        assert!(!are_zero(&b, &[u64::MAX]));
    }
}
