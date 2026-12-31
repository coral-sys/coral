//! What the release claim's sentence on the groups (`handles_cover_collectives`) says of a session
//! with one communicator, and three sessions of which it is false.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::execution::kernel_contract::{CommId, ContractId};
use coral_spec::execution::communicators::CommPlace;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::communicators::{
    handles_cover_collectives, groups_right, is_launch_on, has_member, has_rank, member,
    one_a_rank, launch_has_joined_handle, whole_group,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_map_size, set_int_range};

verus! {

/// `n` things with different ranks, and each rank `r` below `w` is that of thing `of(r)`: they are
/// `w`.
proof fn lemma_ranks_count(rank: spec_fn(int) -> int, of: spec_fn(int) -> int, n: nat, w: nat)
    requires
        forall|i: int| 0 <= i < n ==> 0 <= #[trigger] rank(i) < w,
        forall|i: int, j: int|
            0 <= i < n && 0 <= j < n && i != j ==> #[trigger] rank(i) != #[trigger] rank(j),
        forall|r: int| 0 <= r < w ==> 0 <= #[trigger] of(r) < n && rank(of(r)) == r,
    ensures
        n == w,
{
    broadcast use vstd::set::group_set_lemmas, vstd::set::Set::lemma_map_contains;

    let (x, y) = (set_int_range(0, n as int), set_int_range(0, w as int));
    lemma_int_range(0, n as int);
    lemma_int_range(0, w as int);
    assert(x.map(rank) =~= y) by {
        assert forall|r: int| #[trigger] y.contains(r) implies x.map(rank).contains(r) by {
            assert(x.contains(of(r)) && rank(of(r)) == r);
        }
    }
    lemma_map_size(x, y, rank);
}

/// Launch `l` of event `j` of contract `k` of `d` is a collective's half on communicator `c`.
// verus-lint: allow(no-new-open-spec-theorems): a name for one launch of a plan, which the lemmas below read as it stands
pub open spec fn collective_at(d: Deployment, k: ContractId, j: int, l: int, c: CommId) -> bool {
    d.contracts.contains_key(k) && 0 <= j < d.contracts[k].events.len() && is_launch_on(
        d.contracts[k].events[j].launches,
        c,
        l,
    )
}

/// **A session with one communicator.** If every GPU joined `c` and nothing else, and a plan runs a
/// collective, the sentence says: that collective is on `c`; the GPUs are one group with one unique
/// id, whose size is their number, all at different ranks below it; the launch has the handle of
/// its device, at its rank; and the event has one launch for each GPU's rank.
pub proof fn lemma_one_comm(
    d: Deployment,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
    c: CommId,
    at: (ContractId, int, int),
    x: CommId,
)
    requires
        handles_cover_collectives(d, devs, js),
        forall|i: int, y: CommId|
            0 <= i < js.len() ==> (#[trigger] js[i].contains_key(y) <==> y == c),
        collective_at(d, at.0, at.1, at.2, x),
    ensures
        x == c,
        js.len() > 0,
        forall|i: int|
            0 <= i < js.len() ==> (#[trigger] js[i])[c].group == js[0][c].group && js[i][c].world
                == js.len() && js[i][c].rank.0 < js.len(),
        forall|i: int, j: int|
            0 <= i < js.len() && 0 <= j < js.len() && i != j ==> (#[trigger] js[i])[c].rank != (
            #[trigger] js[j])[c].rank,
        exists|i: int|
            0 <= i < js.len() && i < devs.len() && DeviceId(devs[i] as nat)
                == d.contracts[at.0].events[at.1].launches[at.2].device && (
            #[trigger] js[i])[c].rank == d.contracts[at.0].events[at.1].launches[at.2].rank,
        one_a_rank(d.contracts[at.0].events[at.1].launches, c, js.len()),
{
    reveal(handles_cover_collectives);
    reveal(launch_has_joined_handle);
    reveal(groups_right);
    reveal(whole_group);
    reveal(has_member);
    let ls = d.contracts[at.0].events[at.1].launches;
    assert(launch_has_joined_handle(ls, at.2, devs, js));
    let i0 = choose|i: int| #[trigger]
        member(js, x, i) && i < devs.len() && DeviceId(devs[i] as nat) == ls[at.2].device
            && js[i][x].rank == ls[at.2].rank && one_a_rank(ls, x, js[i][x].world);
    assert(whole_group(js, c));
    assert forall|i: int| 0 <= i < js.len() implies #[trigger] member(js, c, i) by {
        assert(js[i].contains_key(c));
    }
    let rank = |i: int| js[i][c].rank.0 as int;
    let w = js[i0][c].world;
    assert forall|i: int| 0 <= i < js.len() implies 0 <= #[trigger] rank(i) < w by {
        assert(member(js, c, i) && member(js, c, i0));
    }
    assert forall|i: int, j: int|
        0 <= i < js.len() && 0 <= j < js.len() && i != j implies #[trigger] rank(i)
        != #[trigger] rank(j) by {
        assert(member(js, c, i) && member(js, c, j));
    }
    let of = |r: int| choose|i: int| #[trigger] member(js, c, i) && js[i][c].rank.0 == r as nat;
    assert forall|r: int| 0 <= r < w implies 0 <= #[trigger] of(r) < js.len() && rank(of(r))
        == r by {
        assert(member(js, c, i0) && has_member(js, c, r as nat));
    }
    lemma_ranks_count(rank, of, js.len(), w);
    assert forall|i: int| 0 <= i < js.len() implies (#[trigger] js[i])[c].group == js[0][c].group
        && js[i][c].world == js.len() && js[i][c].rank.0 < js.len() by {
        assert(member(js, c, i) && member(js, c, i0) && member(js, c, 0));
    }
    assert forall|i: int, j: int| 0 <= i < js.len() && 0 <= j < js.len() && i != j implies (
    #[trigger] js[i])[c].rank != (#[trigger] js[j])[c].rank by {
        assert(member(js, c, i) && member(js, c, j));
    }
}

/// **Refused: a GPU that a plan's collective needs is not in its group**, be it in none at all or
/// in another.
pub proof fn lemma_left_out_refused(
    d: Deployment,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
    c: CommId,
    at: (ContractId, int, int),
)
    requires
        collective_at(d, at.0, at.1, at.2, c),
        forall|i: int|
            0 <= i < js.len() && i < devs.len() && DeviceId(devs[i] as nat)
                == d.contracts[at.0].events[at.1].launches[at.2].device ==> !(
            #[trigger] js[i]).contains_key(c),
    ensures
        !handles_cover_collectives(d, devs, js),
{
    reveal(handles_cover_collectives);
    reveal(launch_has_joined_handle);
    if handles_cover_collectives(d, devs, js) {
        assert(launch_has_joined_handle(d.contracts[at.0].events[at.1].launches, at.2, devs, js));
    }
}

/// **Refused: two GPUs of one collective joined different communicators**: the handles of launch
/// `at.2`'s device and those of launch `m`'s have none in common.
pub proof fn lemma_apart_refused(
    d: Deployment,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
    c: CommId,
    at: (ContractId, int, int),
    m: int,
)
    requires
        collective_at(d, at.0, at.1, at.2, c) && collective_at(d, at.0, at.1, m, c),
        forall|i: int, j: int, y: CommId|
            0 <= i < devs.len() && 0 <= j < devs.len() && DeviceId(devs[i] as nat)
                == d.contracts[at.0].events[at.1].launches[at.2].device && DeviceId(devs[j] as nat)
                == d.contracts[at.0].events[at.1].launches[m].device ==> !(#[trigger] member(
                js,
                y,
                i,
            ) && #[trigger] member(js, y, j)),
    ensures
        !handles_cover_collectives(d, devs, js),
{
    reveal(handles_cover_collectives);
    reveal(launch_has_joined_handle);
    if handles_cover_collectives(d, devs, js) {
        assert(launch_has_joined_handle(d.contracts[at.0].events[at.1].launches, at.2, devs, js));
        assert(launch_has_joined_handle(d.contracts[at.0].events[at.1].launches, m, devs, js));
    }
}

/// **Refused: a communicator of another size than the plan's collective**: some GPU joined `c` in a
/// group of another size than the event has launches, which are all on `c`.
pub proof fn lemma_other_size_refused(
    d: Deployment,
    devs: Seq<u64>,
    js: Seq<IMap<CommId, CommPlace>>,
    c: CommId,
    at: (ContractId, int),
    i: int,
)
    requires
        collective_at(d, at.0, at.1, 0, c),
        forall|l: int|
            0 <= l < d.contracts[at.0].events[at.1].launches.len() ==> #[trigger] is_launch_on(
                d.contracts[at.0].events[at.1].launches,
                c,
                l,
            ),
        member(js, c, i),
        js[i][c].world != d.contracts[at.0].events[at.1].launches.len(),
    ensures
        !handles_cover_collectives(d, devs, js),
{
    let ls = d.contracts[at.0].events[at.1].launches;
    if handles_cover_collectives(d, devs, js) {
        reveal(handles_cover_collectives);
        reveal(launch_has_joined_handle);
        reveal(groups_right);
        reveal(whole_group);
        reveal(one_a_rank);
        reveal(has_rank);
        assert(launch_has_joined_handle(ls, 0, devs, js));
        let i0 = choose|i: int| #[trigger] member(js, c, i) && one_a_rank(ls, c, js[i][c].world);
        assert(whole_group(js, c));
        let w = js[i0][c].world;
        assert(js[i][c].world == w);
        let rank = |l: int| ls[l].rank.0 as int;
        assert forall|l: int| 0 <= l < ls.len() implies 0 <= #[trigger] rank(l) < w by {
            assert(is_launch_on(ls, c, l));
        }
        assert forall|l: int, m: int|
            0 <= l < ls.len() && 0 <= m < ls.len() && l != m implies #[trigger] rank(l)
            != #[trigger] rank(m) by {
            assert(is_launch_on(ls, c, l) && is_launch_on(ls, c, m));
        }
        let of = |r: int|
            choose|l: int| #[trigger] is_launch_on(ls, c, l) && ls[l].rank.0 == r as nat;
        assert forall|r: int| 0 <= r < w implies 0 <= #[trigger] of(r) < ls.len() && rank(of(r))
            == r by {
            assert(has_rank(ls, c, r as nat));
        }
        lemma_ranks_count(rank, of, ls.len(), w);
    }
}

} // verus!
