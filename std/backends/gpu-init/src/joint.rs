//! **When several GPUs may start together**: some plan must launch a collective over all of them
//! (`is_one_collective_over`, `plan_runs_collective_over`). Every kernel of a served plan is one
//! that the GPU's own kernel library declares, so a group starts only for a number of GPUs that a
//! declared collective was made for. The plan verifier does not check this: a plan may name GPUs
//! that it gives nothing to do.
//!
//! One such call is enough, even in the plan that loads the weights or in a plan that no request
//! uses: the question is whether a collective over that many GPUs is declared, not whether every
//! step uses it. Independent servers, one on each GPU with no call between them, are refused as one
//! verified startup.
use coral_plan_ir::data::{DeploymentData, LaunchData, UnitData};
use vstd::prelude::*;

verus! {

/// **The launches `ls` are one call over `gpus` GPUs**: that many launches, all on one
/// communicator, each on a different GPU. So calls over two of four GPUs do not count, however many
/// there are.
pub(crate) closed spec fn is_one_collective_over(ls: Seq<LaunchData>, gpus: nat) -> bool {
    &&& ls.len() == gpus > 0 && ls[0].comm is Some
    &&& forall|i: int| 0 <= i < ls.len() ==> (#[trigger] ls[i]).comm == ls[0].comm
    &&& forall|i: int, j: int|
        0 <= i < j < ls.len() ==> (#[trigger] ls[i]).device != (#[trigger] ls[j]).device
}

/// Unit `u` runs a contract of `d` with an event that is one call over `gpus` GPUs.
pub(crate) closed spec fn unit_runs_collective_over(
    d: DeploymentData,
    u: UnitData,
    gpus: nat,
) -> bool {
    let c = u.contract.0 as int;
    c < d.contracts@.len() && exists|e: int|
        0 <= e < d.contracts@[c].events@.len() && is_one_collective_over(
            (#[trigger] d.contracts@[c].events@[e]).launches@,
            gpus,
        )
}

/// **Some plan of `d` launches a collective over `gpus` GPUs.**
pub closed spec fn plan_runs_collective_over(d: DeploymentData, gpus: nat) -> bool {
    exists|p: int, u: int|
        0 <= p < d.plans@.len() && 0 <= u < d.plans@[p].units@.len() && unit_runs_collective_over(
            d,
            #[trigger] d.plans@[p].units@[u],
            gpus,
        )
}

/// Whether `ls` are one call over `gpus` GPUs.
fn check_one_collective_over(ls: &[LaunchData], gpus: usize) -> (r: bool)
    ensures
        r ==> is_one_collective_over(ls@, gpus as nat),
{
    if gpus == 0 || ls.len() != gpus {
        return false;
    }
    let comm = match ls[0].comm {
        Some(c) => c,
        None => return false,
    };
    let mut i: usize = 0;
    while i < ls.len()
        invariant
            i <= ls@.len() == gpus,
            gpus > 0,
            ls@[0].comm == Some(comm),
            forall|k: int| 0 <= k < i ==> (#[trigger] ls@[k]).comm == Some(comm),
            forall|k: int, m: int|
                0 <= k < m < i ==> (#[trigger] ls@[k]).device != (#[trigger] ls@[m]).device,
        decreases ls@.len() - i,
    {
        let same = match ls[i].comm {
            Some(c) => c == comm,
            None => false,
        };
        if !same {
            return false;
        }
        let mut k: usize = 0;
        while k < i
            invariant
                k <= i < ls@.len(),
                forall|m: int| 0 <= m < k ==> (#[trigger] ls@[m]).device != ls@[i as int].device,
            decreases i - k,
        {
            if ls[k].device == ls[i].device {
                return false;
            }
            k += 1;
        }
        i += 1;
    }
    true
}

/// Whether unit `u` runs a contract with one call over `gpus` GPUs.
fn check_unit_runs_collective_over(d: &DeploymentData, u: &UnitData, gpus: usize) -> (r: bool)
    ensures
        r ==> unit_runs_collective_over(*d, *u, gpus as nat),
{
    let c = u.contract.0;
    if c >= d.contracts.len() as u64 {
        return false;
    }
    let events = &d.contracts[c as usize].events;
    let mut e: usize = 0;
    while e < events.len()
        invariant
            c == u.contract.0,
            c < d.contracts@.len(),
            *events == d.contracts@[c as int].events,
            e <= events@.len(),
        decreases events@.len() - e,
    {
        if check_one_collective_over(events[e].launches.as_slice(), gpus) {
            assert(is_one_collective_over(
                d.contracts@[c as int].events@[e as int].launches@,
                gpus as nat,
            ));
            return true;
        }
        e += 1;
    }
    false
}

/// **Whether some plan of `d` launches a collective over `gpus` GPUs.** Stops at the first unit
/// that does.
pub(crate) fn check_plan_runs_collective_over(d: &DeploymentData, gpus: usize) -> (r: bool)
    ensures
        r ==> plan_runs_collective_over(*d, gpus as nat),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len(),
        decreases d.plans@.len() - p,
    {
        let units = &d.plans[p].units;
        let mut u: usize = 0;
        while u < units.len()
            invariant
                p < d.plans@.len(),
                *units == d.plans@[p as int].units,
                u <= units@.len(),
            decreases units@.len() - u,
        {
            if check_unit_runs_collective_over(d, &units[u], gpus) {
                assert(unit_runs_collective_over(
                    *d,
                    d.plans@[p as int].units@[u as int],
                    gpus as nat,
                ));
                return true;
            }
            u += 1;
        }
        p += 1;
    }
    false
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{check_one_collective_over, LaunchData};

    /// One launch for each pair of communicator and GPU in `of`.
    fn calls(of: &[(Option<u64>, u64)]) -> Vec<LaunchData> {
        let launch = |(rank, &(comm, device)): (u64, &(Option<u64>, u64))| LaunchData {
            kernel: 0,
            rank,
            device,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args: vec![],
            comm,
        };
        (0..).zip(of).map(launch).collect()
    }

    /// A call over four GPUs counts in any order of the GPUs. What only looks like one does not:
    /// two calls over two of the four, on one communicator or on two; one GPU too few or too many;
    /// three launches of a call beside a launch without a communicator; and four kernel launches.
    #[test]
    fn four_launches_are_a_call_over_four_gpus_only_on_one_communicator_and_each_on_its_own_gpu() {
        let (a, b) = (Some(0), Some(1));
        assert!(check_one_collective_over(
            &calls(&[(a, 11), (a, 12), (a, 13), (a, 14)]),
            4
        ));
        assert!(check_one_collective_over(
            &calls(&[(b, 14), (b, 12), (b, 13), (b, 11)]),
            4
        ));
        for wrong in [
            [(a, 11), (a, 12), (a, 11), (a, 12)].as_slice(),
            &[(a, 11), (a, 12), (b, 13), (b, 14)],
            &[(a, 11), (a, 12), (a, 13)],
            &[(a, 11), (a, 12), (a, 13), (a, 14), (a, 15)],
            &[(a, 11), (a, 12), (a, 13), (None, 14)],
            &[(None, 11), (None, 12), (None, 13), (None, 14)],
            &[],
        ] {
            assert!(!check_one_collective_over(&calls(wrong), 4), "{wrong:?}");
        }
        assert!(
            check_one_collective_over(&calls(&[(a, 11), (a, 12)]), 2),
            "control: a call over two is one for two"
        );
        assert!(!check_one_collective_over(&[], 0), "no launch is no call");
    }
}
