//! **The host units of a plan on every host**: opened, and which of them read what the GPUs give
//! back.
use super::*;

verus! {

/// Appending host `h` to a list that has every host below `h` gives a list that has every host up
/// to `h`.
proof fn lemma_listed_push(old: Seq<u64>, x: u64, devs: Seq<DeviceData>, h: int)
    requires
        x == h,
        devs[h].kind is Host,
        forall|g: int|
            0 <= g < h && (#[trigger] devs[g]).kind is Host ==> exists|i: int|
                0 <= i < old.len() && old[i] == g,
    ensures
        forall|g: int|
            0 <= g < h + 1 && (#[trigger] devs[g]).kind is Host ==> exists|i: int|
                0 <= i < old.push(x).len() && old.push(x)[i] == g,
{
    let new = old.push(x);
    assert forall|g: int| 0 <= g < h + 1 && (#[trigger] devs[g]).kind is Host implies exists|i: int|

        0 <= i < new.len() && new[i] == g by {
        if g < h {
            let i = choose|i: int| 0 <= i < old.len() && old[i] == g;
            assert(new[i] == g);
        } else {
            assert(new[old.len() as int] == g);
        }
    }
}

/// No unit runs on any of the hosts `hs`.
#[verifier::opaque]
pub open spec fn hosts_idle<U>(hs: Seq<HostUnits<U>>) -> bool {
    forall|i: int, u: int, w: HostWork<U>| 0 <= i < hs.len() ==> !(#[trigger] hs[i].has(u, w))
}

/// The hosts of the deployment, in device order.
pub(super) fn host_rows(d: &DeploymentData) -> (r: Vec<u64>)
    ensures
        hosts_are(*d, r@),
{
    let mut hosts: Vec<u64> = Vec::new();
    let mut h: usize = 0;
    while h < d.devices.len()
        invariant
            h <= d.devices@.len(),
            forall|i: int|
                0 <= i < hosts@.len() ==> (#[trigger] hosts@[i]) < h
                    && d.devices@[hosts@[i] as int].kind is Host,
            forall|g: int|
                0 <= g < h && (#[trigger] d.devices@[g]).kind is Host ==> exists|i: int|
                    0 <= i < hosts@.len() && hosts@[i] == g,
            forall|i: int, j: int| 0 <= i < j < hosts@.len() ==> hosts@[i] < hosts@[j],
        decreases d.devices@.len() - h,
    {
        if let DeviceKindData::Host = &d.devices[h].kind {
            let ghost old = hosts@;
            hosts.push(h as u64);
            proof {
                assert(hosts@ == old.push(h as u64));
                assert(hosts@[old.len() as int] == h as u64);
                lemma_listed_push(old, h as u64, d.devices@, h as int);
            }
        }
        h += 1;
    }
    proof {
        reveal(hosts_are);
    }
    hosts
}

/// The host units of plan `p` on every host.
pub(super) fn open_plan_hosts<
    'a,
    L: SessionLibrary,
    B: Backend,
    I,
    K: HostKernelIn<B, L::Ops, L::Codecs, I>,
>(v: &VerifiedDeployment<'a, L>, k: &K, p: usize, hosts: &[u64]) -> (r: Result<
    Vec<HostUnits<K::Unit>>,
    OpenRefusal,
>)
    requires
        p < v.d().plans.len(),
    ensures
        r matches Ok(hs) ==> hs@.len() == hosts@.len() && forall|i: int|
            #![trigger hs@[i]]
            0 <= i < hosts@.len() ==> {
                let hu = hs@[i];
                &&& hu.deployment() == v.d()
                &&& hu.plan() == p as nat
                &&& hu.host() == DeviceId(hosts@[i] as nat)
                &&& host_units_ok::<B, K>(hu, *k)
                &&& host_units_match_policy::<B, K>(hu, *k, v.pe().policy, v.pe().codecs)
                    && hu.unmoved() && bytes_proposed(hu, v.raw(), p as int)
            },
{
    let mut hs: Vec<HostUnits<K::Unit>> = Vec::new();
    let mut i: usize = 0;
    while i < hosts.len()
        invariant
            i <= hosts@.len(),
            p < v.d().plans.len(),
            hs@.len() == i,
            forall|j: int|
                #![trigger hs@[j]]
                0 <= j < i ==> {
                    let hu = hs@[j];
                    &&& hu.deployment() == v.d()
                    &&& hu.plan() == p as nat
                    &&& hu.host() == DeviceId(hosts@[j] as nat)
                    &&& host_units_ok::<B, K>(hu, *k)
                    &&& host_units_match_policy::<B, K>(hu, *k, v.pe().policy, v.pe().codecs)
                        && hu.unmoved() && bytes_proposed(hu, v.raw(), p as int)
                },
        decreases hosts@.len() - i,
    {
        match open_host_units::<L, B, I, K>(k, v, p, hosts[i]) {
            Ok(hu) => hs.push(hu),
            Err(why) => return Err(OpenRefusal::HostUnits { plan: p, host: hosts[i], why }),
        }
        i += 1;
    }
    Ok(hs)
}

/// Each of `reads` is done by a unit that host `host_indices[x]` lists as reading that.
pub(super) open spec fn reads_named<U>(
    host: Seq<HostUnits<U>>,
    reads: Seq<PlanRead>,
    host_indices: Seq<usize>,
) -> bool {
    &&& host_indices.len() == reads.len()
    &&& forall|x: int| 0 <= x < host_indices.len() ==> #[trigger] host_indices[x] < host.len()
    &&& forall|x: int|
        #![trigger reads[x]]
        0 <= x < reads.len() ==> host[host_indices[x] as int].has(
            reads[x].0 as int,
            HostWork::Read(reads[x].1),
        )
}

/// Appending a named read keeps every read named.
proof fn lemma_named_push<U>(
    host: Seq<HostUnits<U>>,
    reads: Seq<PlanRead>,
    host_indices: Seq<usize>,
    r: PlanRead,
    i: usize,
)
    requires
        reads_named(host, reads, host_indices),
        (i as int) < host.len(),
        host[i as int].has(r.0 as int, HostWork::Read(r.1)),
    ensures
        reads_named(host, reads.push(r), host_indices.push(i)),
{
    assert forall|y: int| 0 <= y < host_indices.push(i).len() implies #[trigger] host_indices.push(
        i,
    )[y] < host.len() by {
        if y < host_indices.len() {
            assert(host_indices.push(i)[y] == host_indices[y]);
        }
    }
    assert forall|y: int|
        #![trigger reads.push(r)[y]]
        0 <= y < reads.push(r).len() implies host[host_indices.push(i)[y] as int].has(
        reads.push(r)[y].0 as int,
        HostWork::Read(reads.push(r)[y].1),
    ) by {
        if y < reads.len() {
            assert(reads.push(r)[y] == reads[y]);
            assert(host_indices.push(i)[y] == host_indices[y]);
        } else {
            assert(reads.push(r)[y] == r);
            assert(host_indices.push(i)[y] == i);
        }
    }
}

/// The host's reads among a plan's host units, each with what it reads, and the host of each.
pub(super) fn host_reads_of<U>(host: &[HostUnits<U>], n: usize) -> (r: (Vec<PlanRead>, Vec<usize>))
    ensures
        reads_named(host@, r.0@, r.1@),
{
    let mut reads: Vec<PlanRead> = Vec::new();
    let mut host_indices: Vec<usize> = Vec::new();
    let mut u: usize = 0;
    while u < n
        invariant
            u <= n,
            reads_named(host@, reads@, host_indices@),
        decreases n - u,
    {
        let mut i: usize = 0;
        while i < host.len()
            invariant
                i <= host@.len(),
                reads_named(host@, reads@, host_indices@),
            decreases host@.len() - i,
        {
            let w = host[i].work(u);
            if let Some(HostWork::Read(x)) = w {
                let ghost r0 = reads@;
                let ghost w0 = host_indices@;
                let xv = x;
                proof {
                    assert(host@[i as int].has(u as int, HostWork::Read(xv)));
                    lemma_named_push(host@, r0, w0, (u, xv), i);
                }
                reads.push((u, xv));
                host_indices.push(i);
                proof {
                    assert(reads@ == r0.push((u, xv)));
                    assert(host_indices@ == w0.push(i));
                }
            }
            i += 1;
        }
        u += 1;
    }
    (reads, host_indices)
}

} // verus!
