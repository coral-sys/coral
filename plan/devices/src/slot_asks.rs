//! What a kernel's build says of each argument of its launch (`ArgumentRequirement`): its kind, and
//! the number that it is a multiple of. The kind says whether the kernel takes an address there,
//! nothing, a number, or a number between two bounds. A plan that passes a number where the kernel
//! reads an address makes it read or write anywhere, with no fault of its own; a plan that passes
//! 256 for a flag of one byte passes another flag. Where a box starts at the address, how far the
//! kernel goes is said too: `boxes`.
//!
//! The rule is said of every size that the plan admits (`slot_takes`). What the numbers mean is the
//! contract's matter, and how far the kernel goes from any other address too. `marked_pointers`
//! asks the rule of each launch, and `argument_multiples` has the rule of the multiples.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
#![allow(
    clippy::manual_is_multiple_of,
    reason = "Verus has no specification for the method"
)]
#[cfg(verus_keep_ghost)]
use crate::argument_multiples::{arg_multiple, divides_256};
use crate::argument_multiples::{check_argument_multiple, check_divides_256, CAUSE_NUMBER};
#[cfg(verus_keep_ghost)]
use crate::boxes::box_takes;
use crate::boxes::{
    check_box_argument, TensorBoxSpec, CAUSE_BOXES, CAUSE_BOX_NUMBER, CAUSE_BOX_POINTER,
};
#[cfg(verus_keep_ghost)]
use crate::marked_pointers::pointer_in_range;
use crate::marked_pointers::{check_pointer_in_range, CAUSE_SLOTS};
use coral_plan_ir::data::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::always_in;
use coral_plan_analysis::ranges::check_always_in_range;
use vstd::prelude::*;

/// The enum with fields, apart so the lint exception below covers only Verus's generated accessors.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod kinds {
    use vstd::prelude::*;

    verus! {

/// What a kernel takes in one slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ArgumentKind {
    /// An address, or NULL.
    Pointer {
        /// The build keeps offsets from it in 32 bits.
        near: bool,
    },
    /// A pointer that the build never reads: always NULL.
    Unused,
    /// A number.
    Number {
        /// Its bytes in the launch, 4 or 8.
        width: u64,
    },
    /// A number between two bounds, both included.
    Bounded {
        /// Its bytes in the launch, 4 or 8.
        width: u64,
        /// The lowest.
        lo: i64,
        /// The highest.
        hi: i64,
    },
    /// The address where a box starts (`crate::boxes`). The code's entry lists its boxes in the
    /// order of the slots that take one (`boxes_to`).
    Box,
}

} // verus!
}
pub use kinds::ArgumentKind;

verus! {

/// A number stands where the kernel takes an address.
pub const CAUSE_NO_POINTER: &'static str = "a number is passed where the kernel takes a pointer";

/// Something stands where the kernel reads nothing.
pub const CAUSE_NOT_NULL: &'static str =
    "an argument is passed where the kernel reads none and takes NULL alone";

/// A pointer or NULL stands where the kernel takes a number.
pub const CAUSE_NO_SCALAR: &'static str =
    "a pointer or NULL is passed where the kernel takes a number";

/// The number has another width than the kernel's.
pub const CAUSE_WIDTH: &'static str = "a number is passed in another width than the kernel takes";

/// The number is read from memory, so the plan does not say what it is.
pub const CAUSE_LOADED: &'static str =
    "a number is read from memory where the kernel takes one that the plan says";

/// The number may lie outside the bounds at some size of the plan.
pub const CAUSE_BOUNDS: &'static str =
    "a number is not shown to lie between the bounds of its slot, as a flag's 0 and 1";

/// What a kernel's build says of one argument of its launch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ArgumentRequirement {
    /// What the kernel takes there.
    pub kind: ArgumentKind,
    /// The value is a multiple of this, which divides 256; 1 asks nothing.
    pub multiple_of: u64,
}

// ---------------------------------------------------------------- Statement
/// `a` is a number of `width` bytes that the plan itself says.
// verus-lint: allow(no-new-open-spec): one form of argument, its width and no loaded word
pub open spec fn number_of(a: ArgData, width: u64) -> bool {
    a matches ArgData::Scalar { value, width: w } && w == width && value.words@.len() == 0
}

/// **Argument `a` is of the kind that the build says**, at every size of the plan. No wildcard: a
/// new kind does not compile until it is said here.
#[verifier::opaque]
pub open spec fn slot_takes(f: FrameData, k: ArgumentKind, a: ArgData) -> bool {
    match k {
        ArgumentKind::Pointer { near } => (a is Ptr || a is Null) && (near ==> pointer_in_range(
            f,
            a,
        )),
        ArgumentKind::Unused => a is Null,
        ArgumentKind::Number { width } => number_of(a, width),
        ArgumentKind::Bounded { width, lo, hi } => number_of(a, width) && always_in(
            f,
            a->Scalar_value.linear.den(),
            lo as int,
            hi as int,
        ),
        ArgumentKind::Box => a is Ptr && a->Ptr_offset.words@.len() == 0,
    }
}

/// How many of the first `n` slots take a box.
// verus-lint: allow(no-new-open-spec): a count of one kind; its induction unfolds it
pub open spec fn boxes_to(asks: Seq<ArgumentRequirement>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        boxes_to(asks, n - 1) + if asks[n - 1].kind is Box {
            1nat
        } else {
            0nat
        }
    }
}

/// Argument `s` of the launch `args` of event `e` is of the kind of slot `s` and a multiple of its
/// number, which divides 256. **Where the slot takes a box, the number is one of 16, and the box,
/// the next of `boxes`, stays where the plan has a place for it** (`box_takes`), by the sizes that
/// this launch passes.
#[verifier::opaque]
pub open spec fn argument_met(
    devices: Seq<DeviceData>,
    f: FrameData,
    asks: Seq<ArgumentRequirement>,
    boxes: Seq<TensorBoxSpec>,
    e: EventData,
    args: Seq<ArgData>,
    s: int,
) -> bool {
    &&& slot_takes(f, asks[s].kind, args[s])
    &&& divides_256(asks[s].multiple_of) && arg_multiple(devices, f, args[s], asks[s].multiple_of)
    &&& asks[s].kind is Box ==> asks[s].multiple_of % 16 == 0 && box_takes(
        f,
        boxes,
        boxes_to(asks, s) as int,
        e,
        args,
        args[s],
    )
}

/// The arguments of a launch of `e` fill the slots of `asks`, as many of which take a box as there
/// are `boxes`, and each keeps what is said of its slot.
#[verifier::opaque]
pub open spec fn arguments_met(
    devices: Seq<DeviceData>,
    f: FrameData,
    asks: Seq<ArgumentRequirement>,
    boxes: Seq<TensorBoxSpec>,
    e: EventData,
    args: Seq<ArgData>,
) -> bool {
    &&& asks.len() == args.len() && boxes.len() == boxes_to(asks, asks.len() as int)
    &&& forall|s: int|
        0 <= s < args.len() ==> #[trigger] argument_met(devices, f, asks, boxes, e, args, s)
}

// ---------------------------------------------------------------- The check
/// Why an argument is refused, and the bytes past a pointer where they are what is wrong.
pub(crate) type SlotRefused = (&'static str, Option<i64>);

/// Why `a` is no number of `width` bytes that the plan says.
fn check_number_argument(a: &ArgData, width: u64) -> (r: Result<(), SlotRefused>)
    ensures
        r is Ok ==> number_of(*a, width),
{
    let ArgData::Scalar { value: v, width: w } = a else {
        return Err((CAUSE_NO_SCALAR, None));
    };
    if *w != width {
        return Err((CAUSE_WIDTH, None));
    }
    if !v.words.is_empty() {
        return Err((CAUSE_LOADED, None));
    }
    Ok(())
}

/// Why `a` is not of kind `k`.
fn check_argument_kind(f: &FrameData, k: &ArgumentKind, a: &ArgData, steps: &mut u64) -> (r: Result<
    (),
    SlotRefused,
>)
    ensures
        r is Ok ==> slot_takes(*f, *k, *a),
{
    proof {
        reveal(slot_takes);
    }
    match *k {
        ArgumentKind::Pointer { near } => {
            if matches!(a, ArgData::Scalar { .. }) {
                return Err((CAUSE_NO_POINTER, None));
            }
            if near {
                check_pointer_in_range(f, a, steps)?;
            }
            Ok(())
        },
        ArgumentKind::Unused => {
            if !matches!(a, ArgData::Null) {
                return Err((CAUSE_NOT_NULL, None));
            }
            Ok(())
        },
        ArgumentKind::Number { width } => check_number_argument(a, width),
        ArgumentKind::Bounded { width, lo, hi } => {
            check_number_argument(a, width)?;
            if let ArgData::Scalar { value, .. } = a {
                if !check_always_in_range(f, &value.linear, lo, hi) {
                    return Err((CAUSE_BOUNDS, None));
                }
            }
            Ok(())
        },
        ArgumentKind::Box => {
            if let ArgData::Ptr { offset, .. } = a {
                if offset.words.is_empty() {
                    return Ok(());
                }
            }
            Err((CAUSE_BOX_POINTER, None))
        },
    }
}

/// Where the arguments of a launch break what is asked of its slots: the cause, the slot, the bytes
/// past a pointer and the slot's number, each where it is what is wrong.
pub(crate) type ArgsRefused = (&'static str, Option<usize>, Option<i64>, Option<u64>);

/// Why the arguments `args` do not keep what `asks` says of their slots; no slot when they do not
/// fill the slots.
pub(crate) fn check_arguments(
    devices: &[DeviceData],
    f: &FrameData,
    asks: &[ArgumentRequirement],
    boxes: &[TensorBoxSpec],
    e: &EventData,
    args: &[ArgData],
    steps: &mut u64,
) -> (r: Result<(), ArgsRefused>)
    ensures
        r is Ok ==> arguments_met(devices@, *f, asks@, boxes@, *e, args@),
{
    if asks.len() != args.len() {
        return Err((CAUSE_SLOTS, None, None, None));
    }
    let mut s: usize = 0;
    let mut next: usize = 0;
    while s < args.len()
        invariant
            s <= args@.len() == asks@.len(),
            next == boxes_to(asks@, s as int) && next <= s,
            forall|k: int|
                0 <= k < s ==> #[trigger] argument_met(devices@, *f, asks@, boxes@, *e, args@, k),
        decreases args@.len() - s,
    {
        count(steps, 1);
        let k = &asks[s];
        if let Err((cause, bytes)) = check_argument_kind(f, &k.kind, &args[s], steps) {
            return Err((cause, Some(s), bytes, None));
        }
        if !check_divides_256(k.multiple_of) {
            return Err((CAUSE_NUMBER, Some(s), None, Some(k.multiple_of)));
        }
        if let Err(cause) = check_argument_multiple(devices, f, &args[s], k.multiple_of, steps) {
            return Err((cause, Some(s), None, Some(k.multiple_of)));
        }
        let boxed = matches!(k.kind, ArgumentKind::Box);
        if boxed {
            if k.multiple_of % 16 != 0 {
                return Err((CAUSE_BOX_NUMBER, Some(s), None, None));
            }
            if let Err((cause, bytes)) = check_box_argument(
                f,
                boxes,
                next,
                e,
                args,
                &args[s],
                steps,
            ) {
                return Err((cause, Some(s), bytes, None));
            }
        }
        assert(argument_met(devices@, *f, asks@, boxes@, *e, args@, s as int)) by {
            reveal(argument_met);
        }
        if boxed {
            next += 1;
        }
        s += 1;
    }
    if next != boxes.len() {
        return Err((CAUSE_BOXES, None, None, None));
    }
    proof {
        reveal(arguments_met);
    }
    Ok(())
}

} // verus!
