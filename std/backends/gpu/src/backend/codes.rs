//! **The vendor codes of this backend's refusals.** `backend` re-exports each, and
//! [`refusal`](super::refusal) says what each means. "The device layer" is `device.rs` and the
//! files under `device/`, which check before they call the vendor.
use coral_runtime_plugin::plugin::open_group::{JOIN_UNFINISHED, OTHER_RANK_REFUSED};
use vstd::prelude::*;

verus! {

/// The vendor code of a branch that is never reached.
pub const NOT_WRITTEN: i32 = -1;

/// The vendor code of a launch whose code the kernel table lacks.
pub const UNKNOWN_KERNEL: i32 = -3;

/// The vendor code of what has no code of its own: a kernel or pick whose file, sizes or library is
/// not the one expected, a pick on a device with no library open, a second join, a length that this
/// host cannot hold, and a staging range whose host bytes overlap one given before.
pub const UNFIT: i32 = -5;

/// A launch's block is not the block its kernel was registered with (a refusal code; see
/// [`refusal`](super::refusal)).
pub const REFUSED_BLOCK: i32 = -6;

/// A pointer word names a device other than this backend's.
pub const REFUSED_PTR_DEVICE: i32 = -7;

/// A launch's grid does not have three dimensions.
pub const REFUSED_GRID: i32 = -8;

/// A copy pair's source and destination lengths differ.
pub const REFUSED_COPY_LENGTH: i32 = -9;

/// A launch's code is not the digest of its table entry.
pub const REFUSED_CODE: i32 = -10;

/// A scalar word does not fit its width (4 or 8 bytes).
pub const REFUSED_SCALAR: i32 = -11;

/// A pick's or a collective's words do not have its form (their number, their kinds, a null
/// operand).
pub const REFUSED_WORDS: i32 = -12;

/// A kernel's slots do not pack against its registered sizes.
pub const REFUSED_SIZES: i32 = -13;

/// An op mixes a pick or a collective with other calls, or a collective comes without its
/// communicator.
pub const REFUSED_MIXED: i32 = -14;

/// A capture whose read-back graph is not its calls in order (another node, other bytes, a missing
/// or extra edge), or whose edges do not put each call before the next or name a node past the
/// last.
pub const REFUSED_READBACK: i32 = -15;

/// A host slot or buffer of another device (the device layer, before any vendor call), or a packed
/// op, graph, slot, ticket or communicator token of another handle.
pub const REFUSED_OTHER_DEVICE: i32 = -16;

/// A ticket of another device, or one whose event this device does not hold (the device layer).
pub const REFUSED_TICKET: i32 = -17;

/// Packed argument sizes other than the kernel's registered sizes (the device layer, before the
/// launch).
pub const REFUSED_KERNEL_SIZES: i32 = -18;

/// A BLASLt pick number that this device never admitted (the device layer).
pub const REFUSED_PICK: i32 = -19;

/// A library call or collective on a stream other than 0 (the device layer).
pub const REFUSED_LIB_STREAM: i32 = -20;

/// A BLASLt call before the library was opened (the device layer).
pub const REFUSED_NO_LIBRARY: i32 = -21;

/// A collective on another device's communicator or on one already ended, or the end of a
/// communicator that a live captured graph still uses (the device layer).
pub const REFUSED_COMM: i32 = -22;

/// A launch whose grid has a zero dimension, so it has no items. It is refused by name and never
/// skipped, since the record says that the call ran.
pub const REFUSED_ZERO_GRID: i32 = -23;

/// A copy pair of zero bytes.
pub const REFUSED_ZERO_COPY: i32 = -24;

/// A copy pair whose source and destination overlap.
pub const REFUSED_COPY_OVERLAP: i32 = -25;

/// A BLASLt workspace with an address but no length, or a length but no address.
pub const REFUSED_WORKSPACE: i32 = -26;

/// A BLASLt call with a null operand address.
pub const REFUSED_NULL_OPERAND: i32 = -27;

/// A BLASLt call whose row count lies outside its admitted pick's bucket `(lo, hi]` (`lo` itself is
/// outside).
pub const REFUSED_PICK_ROWS: i32 = -28;

/// A BLASLt call that is handed less workspace than its admitted pick's algorithm reported it
/// needs.
pub const REFUSED_WORKSPACE_SHORT: i32 = -29;

/// A collective of zero elements: it may return on one rank without waiting for the others.
pub const REFUSED_EMPTY_COLL: i32 = -32;

/// A device allocation whose base is not a multiple of 256 bytes. The plan verifier's alignment of
/// buffers rests on it.
pub const REFUSED_ALIGN: i32 = -30;

/// A device allocation that overlaps one that this handle was given before: the driver handed out
/// an address twice.
pub const REFUSED_OVERLAP: i32 = -31;

/// A copy range on a row that is neither this device's nor that of a live staging allocation that
/// holds the range.
pub const REFUSED_COPY_DEVICE: i32 = -36;

/// A call on a handle whose group began an abort: it submits nothing, and a wait or a query gives
/// no evidence.
pub const REFUSED_ABORTED: i32 = -43;

/// An abort that has not ended the device's work: the limit passed (`device::comm::ABORT_LIMIT`),
/// or its thread did not start.
pub const REFUSED_ABORT_UNFINISHED: i32 = -44;

/// A submitted call that asked for a ticket and got no event, or got one that it did not ask for.
/// Its work may run.
pub const REFUSED_NOT_AS_ASKED: i32 = -45;

/// A kernel that another handle loaded (the device layer, before any vendor call).
pub const REFUSED_KERNEL: i32 = -46;

/// A graph that another handle captured, or one already destroyed (the device layer, before any
/// vendor call).
pub const REFUSED_GRAPH: i32 = -47;

/// A join given up only because another rank's join was refused (`device::comm::join`).
pub const REFUSED_OTHER_RANKS_JOIN: i32 = OTHER_RANK_REFUSED;

/// A join that did not end: the limit passed (`device::comm::JOIN_LIMIT`), or its thread did not
/// start.
pub const REFUSED_JOIN_UNFINISHED: i32 = JOIN_UNFINISHED;

/// A drain with no abort begun that passed its limit (`device::comm::DRAIN_LIMIT`): the device's
/// work may still run.
pub const REFUSED_DRAIN_UNFINISHED: i32 = -50;

/// A kernel whose table of parameters passed by value is incomplete, or does not have the sizes
/// that the compiled kernel records.
pub const REFUSED_BY_VALUE: i32 = -51;

/// A kernel that takes a parameter by value on a device that packs none (any HIP device), or a
/// tensor map on one whose vendor has no tensor maps.
pub const REFUSED_BY_VALUE_HERE: i32 = -52;

/// A call that was not begun, because the thread that enforces its limit (`device/watch.rs`) did
/// not start.
pub const REFUSED_NO_WATCH: i32 = -53;

/// A call that the device does not answer: it was given up before, as after a join whose vendor
/// call had not returned, or copies that it had given tickets for did not reach the driver. A drain
/// waits for nothing then.
pub const REFUSED_GIVEN_UP: i32 = -54;

/// A join after which the pinned tuner plugin did not count the communicator, or its count could
/// not be read. The vendor's library would then choose its algorithms by itself (`device::comm`).
pub const REFUSED_UNTUNED: i32 = -55;

/// A collective in a capture for which its communicator made no first call outside a capture, or a
/// first call that cannot be made (`device::comm::FirstCalls`).
pub const REFUSED_COLD_COMM: i32 = -56;

/// A copy from the host's memory to the device's that has no event right behind it
/// (`device::Gpu::copy`).
pub const REFUSED_BARE_UPLOAD: i32 = -57;

/// A staging slot for one copy in a call other than the upload of the whole slot
/// (`device::Gpu::copy_once`).
pub const REFUSED_ONE_COPY: i32 = -58;

/// A capture whose order is of another number of calls, or has more lanes than the device layer
/// records (`device/lanes.rs`).
pub const REFUSED_LANES: i32 = -59;

/// A capture in an order that lets a collective run beside another op, or two library calls beside
/// each other (`capture/apart.rs`). The place is the later op's in the graph.
pub const REFUSED_BESIDE: i32 = -60;

} // verus!
