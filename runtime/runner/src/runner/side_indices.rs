//! **The sides' devices and hosts by device index** (`side_indices`, made once at open): for each
//! index of the deployment's device table, which of the sides' devices or hosts it names. So a
//! record's builder looks one up instead of searching (`event_work::SideIndices`). It is made from
//! the sides' own ids, and an id that is there twice, or that lies past the table, is refused by
//! name.
use crate::runner::event_work::SideIndices;
#[cfg(verus_keep_ghost)]
use crate::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
use vstd::prelude::*;

verus! {

/// `m` names exactly the ids of `ids`: index `x` holds `Some(s)` exactly when `ids[s] == x`, and
/// every id is below `m`'s length.
#[verifier::opaque]
pub open spec fn ids_mapped(m: Seq<Option<usize>>, ids: Seq<u64>) -> bool {
    &&& forall|x: int|
        0 <= x < m.len() ==> ((#[trigger] m[x]) matches Some(s) ==> s < ids.len() && ids[s as int]
            == x)
    &&& forall|s: int|
        0 <= s < ids.len() ==> (#[trigger] ids[s]) < m.len() && m[ids[s] as int] == Some(s as usize)
}

/// The sides' device ids, in the order of their devices.
// verus-lint: allow(no-new-open-spec): the ids `indices_right` compares, one map over the sides' devices
pub open spec fn device_ids<B: Backend>(sides: Sides<B>) -> Seq<u64> {
    sides.devices().map_values(|b: B| b.view().device.0 as u64)
}

/// The sides' hosts, in their order.
// verus-lint: allow(no-new-open-spec): the ids `indices_right` compares, one map over the sides' hosts
pub open spec fn host_ids<B: Backend>(sides: Sides<B>) -> Seq<u64> {
    sides.hosts().map_values(|h: coral_runtime_plugin::plugin::host::HostSide| h.host().0 as u64)
}

/// **The map names the sides' owners**: `devices[x] == Some(s)` exactly when the sides' device `s`
/// is device `x` of the table, the same for the hosts; and every device and host of the sides is
/// some index of the table.
#[verifier::opaque]
pub open spec fn indices_right<B: Backend>(m: SideIndices, sides: Sides<B>) -> bool {
    &&& ids_mapped(m.devices@, device_ids(sides))
    &&& ids_mapped(m.hosts@, host_ids(sides))
}

/// Why the owners could not be mapped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndicesRefused {
    /// An id is past the table.
    PastTable,
    /// Two of the sides' devices, or two hosts, have one id.
    Twice,
}

/// One list of ids as a map over the table's `n` indexes.
fn map_ids(n: usize, ids: &[u64]) -> (r: Result<Vec<Option<usize>>, IndicesRefused>)
    ensures
        r matches Ok(m) ==> m@.len() == n && ids_mapped(m@, ids@),
{
    proof {
        reveal(ids_mapped);
    }
    let mut m: Vec<Option<usize>> = Vec::new();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            m@.len() == i,
            forall|x: int| 0 <= x < i ==> (#[trigger] m@[x]) is None,
        decreases n - i,
    {
        m.push(None);
        i += 1;
    }
    let mut s: usize = 0;
    while s < ids.len()
        invariant
            m@.len() == n,
            s <= ids@.len(),
            forall|x: int|
                0 <= x < n ==> ((#[trigger] m@[x]) matches Some(s2) ==> s2 < s && ids@[s2 as int]
                    == x),
            forall|s2: int|
                0 <= s2 < s ==> (#[trigger] ids@[s2]) < n && m@[ids@[s2] as int] == Some(
                    s2 as usize,
                ),
        decreases ids@.len() - s,
    {
        let x = ids[s];
        if x >= n as u64 {
            return Err(IndicesRefused::PastTable);
        }
        if m[x as usize].is_some() {
            return Err(IndicesRefused::Twice);
        }
        let ghost m0 = m@;
        m.set(x as usize, Some(s));
        proof {
            assert forall|s2: int| 0 <= s2 < s + 1 implies (#[trigger] ids@[s2]) < n
                && m@[ids@[s2] as int] == Some(s2 as usize) by {
                if s2 < s {
                    assert(m0[ids@[s2] as int] == Some(s2 as usize));
                    assert(ids@[s2] != x);
                }
            }
        }
        s += 1;
    }
    Ok(m)
}

/// **The sides' owners by device index of a table of `n` devices**, from the sides' device ids and
/// hosts in their order. Refused by name: an id past the table, or one id twice in one list.
pub fn side_indices(n: usize, devices: &[u64], hosts: &[u64]) -> (r: Result<
    SideIndices,
    IndicesRefused,
>)
    ensures
        r matches Ok(m) ==> m.devices@.len() == n && m.hosts@.len() == n && ids_mapped(
            m.devices@,
            devices@,
        ) && ids_mapped(m.hosts@, hosts@),
{
    Ok(SideIndices { devices: map_ids(n, devices)?, hosts: map_ids(n, hosts)? })
}

/// A map made from the sides' own ids names the sides' owners.
pub proof fn lemma_indices_right<B: Backend>(
    m: SideIndices,
    sides: Sides<B>,
    devices: Seq<u64>,
    hosts: Seq<u64>,
)
    requires
        ids_mapped(m.devices@, devices),
        ids_mapped(m.hosts@, hosts),
        devices == device_ids(sides),
        hosts == host_ids(sides),
    ensures
        indices_right(m, sides),
{
    reveal(indices_right);
}

} // verus!
