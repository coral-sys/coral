//! **What a chip is, by the library's own word** ([`target_of`]): the target that a plan names
//! comes from the chips that were opened, and from no constant.
use coral_driver_pjrt::client::PjrtDevice;
use coral_driver_pjrt::library::PluginCalls;
use coral_backend_compiled_driver::refusal::{DriverError, DriverWhy};
use vstd::prelude::*;

use crate::objects::device::{refusal, said};

verus! {

/// **The kinds of chip that are known**: the library's word for one, and the target that a plan is
/// made for. A kind stands here only once somebody has read its word from an open library: both
/// were read from libtpu 0.0.55 on eight chips, and JAX 0.12.2 has them too
/// (`jax/_src/tpu_info.py`, `chip_version_from_device_kind`).
// verus-lint: allow(no-new-open-spec): the table itself, which a reader has to see
pub open spec fn target_of(kind: Seq<char>) -> Option<Seq<char>> {
    if kind == "TPU v5 lite"@ {
        Some("tpu:v5e"@)
    } else if kind == "TPU v6 lite"@ {
        Some("tpu:v6e"@)
    } else {
        None
    }
}

/// The target of a kind.
fn known(kind: &str) -> (r: Option<&'static str>)
    ensures
        r matches Some(target) ==> target_of(kind@) == Some(target@),
        r is None ==> target_of(kind@) is None,
{
    if kind == "TPU v5 lite" {
        Some("tpu:v5e")
    } else if kind == "TPU v6 lite" {
        Some("tpu:v6e")
    } else {
        None
    }
}

/// The number of the device `id` in the library's list.
fn number_of(devices: &[PjrtDevice], id: i32) -> (r: Result<usize, DriverWhy>)
    ensures
        r matches Ok(at) ==> at < devices@.len() && devices@[at as int].id == id,
{
    let mut there: Vec<i32> = Vec::with_capacity(devices.len());
    let mut at = 0;
    while at < devices.len()
        decreases devices@.len() - at,
    {
        if devices[at].id == id {
            return Ok(at);
        }
        there.push(devices[at].id);
        at += 1;
    }
    Err(DriverWhy::ChipNotThere { id, there })
}

/// **The chips of one device**: their places in the library's list, and the target that they are.
/// They are all of one kind, and it is a known one.
pub(super) fn chips_taken<L: PluginCalls>(library: &L, chips: &[i32]) -> (r: Result<
    (Vec<usize>, &'static str),
    DriverError,
>)
    requires
        chips@.len() > 0,
    ensures
        r matches Ok(x) ==> x.0@.len() == chips@.len(),
        r matches Ok(x) ==> forall|i: int|
            0 <= i < chips@.len() ==> target_of(library.kind_of(#[trigger] chips@[i])) == Some(
                x.1@,
            ),
{
    let devices = match library.devices() {
        Ok(devices) => devices,
        Err(e) => return Err(said("listing the chips", e)),
    };
    let first = match number_of(&devices, chips[0]) {
        Ok(at) => at,
        Err(why) => return Err(refusal(why)),
    };
    let kind = devices[first].kind.as_str();
    let Some(target) = known(kind) else {
        let kind = kind.to_owned();
        return Err(refusal(DriverWhy::UnknownKind { id: chips[0], kind }));
    };
    let mut places: Vec<usize> = Vec::with_capacity(chips.len());
    let mut at = 0;
    while at < chips.len()
        invariant
            at == places@.len() <= chips@.len(),
            chips@.len() > 0,
            target_of(kind@) == Some(target@),
            forall|i: int|
                0 <= i < devices@.len() ==> (#[trigger] devices@[i]).kind@ == library.kind_of(
                    devices@[i].id,
                ),
            forall|i: int| 0 <= i < at ==> library.kind_of(#[trigger] chips@[i]) == kind@,
        decreases chips@.len() - at,
    {
        let number = match number_of(&devices, chips[at]) {
            Ok(number) => number,
            Err(why) => return Err(refusal(why)),
        };
        let own = devices[number].kind.as_str();
        if own != kind {
            let why = DriverWhy::OtherKind {
                id: chips[at],
                kind: own.to_owned(),
                first: chips[0],
                first_kind: kind.to_owned(),
            };
            return Err(refusal(why));
        }
        places.push(devices[number].at);
        at += 1;
    }
    Ok((places, target))
}

} // verus!
