//! Arguments that a kernel's build took for multiples of a number (a manifest's
//! `param <name> <kind> <n>`): the compiled code leaves out what only another value would need, so
//! with one that is no multiple it reads or writes elsewhere, with no fault. The rule is said of
//! every value that the parameters of the plan take (`arg_multiple`).
//!
//! A number passed by value is a multiple itself. A pointer's offset in its buffer is one, and the
//! buffer lies on a device: the two facts that make its start a multiple of 256 are those that
//! `verify_plan` proves of the plan (`frames_aligned`) and that the backend keeps of its
//! allocations (`lemma_pointer_multiple` names both). A buffer of a host has neither, so a pointer
//! into it is refused.
//!
//! The remainder is `aligned`'s, modulo the slot's number: a term counts when the number divides
//! its coefficient, or when its parameter has one value in the plan. So 16 x rows is a multiple of
//! 16 at any rows, and 8 x rows is refused where the rows change, though 8 x 2 is one. NULL is no
//! value and passes; where a launch may pass it is the slot's kind (`slot_asks`).
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
#[cfg(verus_keep_ghost)]
use crate::aligned::{alloc_start, frames_aligned, lemma_bases_aligned, rest_is};
use crate::aligned::tile_rest;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_mod_of_mod;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_add_mod_noop;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The argument has one remainder at every size of the plan, and it is no multiple of the slot's
/// number.
pub const CAUSE_NO_MULTIPLE: &'static str =
    "an argument is no multiple of the number that the kernel's build took for granted";

/// The argument's remainder changes with a size of the plan, or it is read from memory.
pub const CAUSE_REMAINDER: &'static str =
    "an argument is not shown to be a multiple of the number that the kernel's build took for granted";

/// The pointer's buffer is on no device, so nothing says where it starts.
pub const CAUSE_NO_DEVICE: &'static str =
    "a pointer that the kernel's build took for aligned is into a buffer on no device";

/// The number of a slot does not divide 256.
pub const CAUSE_NUMBER: &'static str = "a slot has a number that does not divide 256";

// ---------------------------------------------------------------- Statement
/// Where `l` has a value, `n` divides it, whatever values in their ranges the frame's parameters
/// take.
#[verifier::opaque]
pub open spec fn always_multiple(f: FrameData, l: Linear, n: int) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (eval_linear(args, Seq::empty(), l) matches Some(v) ==> v % n
            == 0)
}

/// Buffer `b` of `f` lies on a device that is listed and is no host.
#[verifier::opaque]
pub open spec fn on_device(devices: Seq<DeviceData>, f: FrameData, b: int) -> bool {
    &&& 0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len()
    &&& f.allocs@[f.buffers@[b].alloc as int].device < devices.len()
    &&& !(devices[f.allocs@[f.buffers@[b].alloc as int].device as int].kind is Host)
}

/// `a` is a multiple of `n`, or a pointer into a device's buffer whose offset is, or NULL.
// verus-lint: allow(no-new-open-spec): one case per form of argument, over the opaque `always_multiple`
pub open spec fn arg_multiple(devices: Seq<DeviceData>, f: FrameData, a: ArgData, n: u64) -> bool {
    n == 1 || match a {
        ArgData::Null => true,
        ArgData::Scalar { value, .. } => value.words@.len() == 0 && always_multiple(
            f,
            value.linear.den(),
            n as int,
        ),
        ArgData::Ptr { buffer, offset } => offset.words@.len() == 0 && always_multiple(
            f,
            offset.linear.den(),
            n as int,
        ) && on_device(devices, f, buffer.0 as int),
    }
}

/// `n` divides 256.
#[verifier::opaque]
pub open spec fn divides_256(n: u64) -> bool {
    n > 0 && 256int % (n as int) == 0
}

// ---------------------------------------------------------------- What it says of an address
/// **The address that a pointer argument denotes is a multiple of its slot's number**: the start of
/// its buffer is a multiple of 256, by `frames_aligned`, which `verify_plan` proves, and by the
/// starts of the allocations (`alloc_start`), which the backend keeps at multiples of 256; and the
/// offset is one of `n` (`arg_multiple`).
pub proof fn lemma_pointer_multiple(d: DeploymentData, q: nat, args: Args, a: ArgData, n: u64)
    requires
        q < d.plans@.len(),
        a is Ptr,
        divides_256(n) && arg_multiple(d.devices@, d.plans@[q as int].frame, a, n),
        frames_aligned(d.den()),
        args_ok(d.den(), q, args),
        forall|b: BufferId|
            d.den().plans[q as int].frame.buffers.contains_key(b) && !is_host(
                d.den().devices,
                d.den().plans[q as int].frame.allocs[d.den().plans[q as int].frame.buffers[b].alloc].device,
            ) ==> #[trigger] alloc_start(d.den(), q, args, b) % 256 == 0,
    ensures
        eval_linear(args, Seq::empty(), a->Ptr_offset.linear.den()) matches Some(o) ==> (
        args.base[BufferId(a->Ptr_buffer.0 as nat)].offset + o) % (n as int) == 0,
{
    reveal(divides_256);
    let (dd, f, b) = (d.den(), d.plans@[q as int].frame, BufferId(a->Ptr_buffer.0 as nat));
    let start = args.base[b].offset;
    if eval_linear(args, Seq::empty(), a->Ptr_offset.linear.den()) is Some {
        let o = eval_linear(args, Seq::empty(), a->Ptr_offset.linear.den())->Some_0;
        if n == 1 {
            assert((start + o) % 1 == 0);
        } else {
            assert(dd.plans.len() == d.plans@.len() && dd.plans[q as int].frame == f.den()
                && dd.devices.len() == d.devices@.len()) by {
                reveal(DeploymentData::den);
                reveal(PlanData::den);
            }
            lemma_frame_params(dd, q, args, f);
            assert(o % (n as int) == 0) by {
                reveal(always_multiple);
            }
            lemma_bases_aligned(dd, q, args);
            assert(start % 256 == 0) by {
                reveal(on_device);
                reveal(FrameData::den);
                reveal(DeploymentData::den);
                reveal(args_ok);
                reveal(bases_aligned);
                let x = f.buffers@[b.0 as int];
                assert(f.den().buffers.contains_key(b) && f.den().buffers[b] == x.den());
                assert(f.den().allocs.contains_key(AllocId(x.alloc as nat)));
                assert(f.den().allocs[AllocId(x.alloc as nat)] == f.allocs@[x.alloc as int].den());
                assert(dd.devices[f.allocs@[x.alloc as int].device as int]
                    == d.devices@[f.allocs@[x.alloc as int].device as int].den());
                assert(args.base.contains_key(b));
            }
            lemma_mod_of_mod(start, 256, n as int);
            lemma_add_mod_noop(start, o, n as int);
        }
    }
}

/// A number passed by value is a multiple of its slot's number.
pub proof fn lemma_scalar_multiple(d: DeploymentData, q: nat, args: Args, a: ArgData, n: u64)
    requires
        q < d.plans@.len(),
        a is Scalar,
        arg_multiple(d.devices@, d.plans@[q as int].frame, a, n),
        args_ok(d.den(), q, args),
    ensures
        eval_linear(args, Seq::empty(), a->Scalar_value.linear.den()) matches Some(v) ==> v % (
        n as int) == 0,
{
    let f = d.plans@[q as int].frame;
    assert(d.den().plans[q as int].frame == f.den()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_frame_params(d.den(), q, args, f);
    reveal(always_multiple);
}

// ---------------------------------------------------------------- The check
/// Why `l` is not shown to be a multiple of `n` at every size of the plan.
pub(crate) fn check_always_multiple(f: &FrameData, l: &LinearData, n: u64, steps: &mut u64) -> (r:
    Result<(), &'static str>)
    requires
        divides_256(n),
    ensures
        r is Ok ==> always_multiple(*f, l.den(), n as int),
{
    proof {
        reveal(divides_256);
    }
    match tile_rest(l, &f.params, n, steps) {
        None => Err(CAUSE_REMAINDER),
        Some(x) => {
            if x != 0 {
                return Err(CAUSE_NO_MULTIPLE);
            }
            proof {
                reveal(always_multiple);
            }
            Ok(())
        },
    }
}

/// Whether `n` divides 256.
pub(crate) fn check_divides_256(n: u64) -> (r: bool)
    ensures
        r == divides_256(n),
{
    proof {
        reveal(divides_256);
    }
    n != 0 && 256 % n == 0
}

/// Whether buffer `b` lies on a device that is no host.
fn check_buffer_on_device(devices: &[DeviceData], f: &FrameData, b: u64) -> (r: bool)
    ensures
        r ==> on_device(devices@, *f, b as int),
{
    proof {
        reveal(on_device);
    }
    if b >= f.buffers.len() as u64 || f.buffers[b as usize].alloc >= f.allocs.len() as u64 {
        return false;
    }
    let on = f.allocs[f.buffers[b as usize].alloc as usize].device;
    on < devices.len() as u64 && !matches!(devices[on as usize].kind, DeviceKindData::Host)
}

/// Why slot `a` breaks its number.
pub(crate) fn check_argument_multiple(
    devices: &[DeviceData],
    f: &FrameData,
    a: &ArgData,
    n: u64,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        divides_256(n),
    ensures
        r is Ok ==> arg_multiple(devices@, *f, *a, n),
{
    if n == 1 {
        return Ok(());
    }
    match a {
        ArgData::Null => Ok(()),
        ArgData::Scalar { value, .. } => {
            if !value.words.is_empty() {
                return Err(CAUSE_REMAINDER);
            }
            check_always_multiple(f, &value.linear, n, steps)
        },
        ArgData::Ptr { buffer, offset } => {
            if !offset.words.is_empty() {
                return Err(CAUSE_REMAINDER);
            }
            if !check_buffer_on_device(devices, f, buffer.0) {
                return Err(CAUSE_NO_DEVICE);
            }
            check_always_multiple(f, &offset.linear, n, steps)
        },
    }
}

} // verus!
