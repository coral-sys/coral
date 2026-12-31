//! Pointers that a kernel's build marks (Triton's `tt.pointer_range` 32, a manifest's `range32`):
//! the compiled code keeps the distance from such a pointer in 32 bits. From byte 2^31 - 2 on, a
//! load gives zeros or another page's bytes and a write is lost, with no fault. So the buffer
//! behind a marked pointer ends at most [`MAX_32_BIT_OFFSET_BYTES`] past it, at every argument the
//! plan's frame admits.
//!
//! The check counts to the end of the buffer and not to the last byte of the views: that every view
//! stays in the buffers it names is what `contract_check` shows of the same contract.
//! `lemma_views_near` puts the two together.
//!
//! The marks are the caller's word ([`CodeRequirements`]): nothing here says that a list has every
//! mark of a build. That is also why this is no part of `verify_plan`, which sees no file. Not
//! asked: how far *before* a marked pointer a view reaches in the same buffer.
//!
//! **The same walk asks the rest that a build says of its slots** (`launches_meet_code`): each
//! argument is of its slot's kind (`slot_asks`), and a multiple of the number that the build took
//! for granted (`argument_multiples`); and where a box starts at it, the box stays where the plan
//! has a place for it (`boxes`).
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
#[cfg(verus_keep_ghost)]
use crate::aligned::{alloc_start, frames_aligned};
#[cfg(verus_keep_ghost)]
use crate::argument_multiples::*;
#[cfg(verus_keep_ghost)]
use crate::devices::lemma_contract_den;
use coral_collections::same::same;
use crate::clusters::{check_block_is, check_in_clusters, check_grid_full, CAUSE_BLOCK};
#[cfg(verus_keep_ghost)]
use crate::clusters::{block_is, grid_full, in_clusters};
use crate::shared_need::{check_shared_need_met, SharedMemoryNeed};
#[cfg(verus_keep_ghost)]
use crate::shared_need::need_met;
#[cfg(verus_keep_ghost)]
use crate::slot_asks::{boxes_to, argument_met, slot_takes, arguments_met, ArgumentKind};
use crate::boxes::TensorBoxSpec;
#[cfg(verus_keep_ghost)]
use crate::boxes::{
    box_at, box_bytes, box_read, box_start, box_takes, lemma_box_in_buffer, sizes_ok,
    steps::numbers_of, written::box_written,
};
use crate::slot_asks::{
    check_arguments, ArgsRefused, ArgumentRequirement, SlotRefused, CAUSE_NO_POINTER,
};
use coral_plan_ir::data::*;
use coral_graph_ir::steps::count;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::contract_check::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::view_own::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The most bytes that a buffer has from a marked pointer on: 2^31 - 2.
pub const MAX_32_BIT_OFFSET_BYTES: i64 = 2_147_483_646;

/// The launch names code that the list does not have, and is no copy, no collective and no work of
/// a host.
pub const CAUSE_NOT_LISTED: &'static str = "no file that was opened has the code of a launch";

/// The launch passes more or fewer arguments than the kernel has slots.
pub const CAUSE_SLOTS: &'static str =
    "a launch passes another number of arguments than its kernel takes";

/// The buffer's bytes past the pointer have no number (`inside::find_bytes_to_buffer_end`), or the
/// pointer is read from memory.
pub const CAUSE_NO_NUMBER: &'static str =
    "the bytes past a pointer with 32-bit offsets cannot be counted";

/// The buffer ends more than [`MAX_32_BIT_OFFSET_BYTES`] past the pointer (`bytes`: how many).
pub const CAUSE_TOO_FAR: &'static str =
    "a buffer ends more than 2147483646 bytes past a pointer with 32-bit offsets";

/// The launch is of code with a parameter that is no pointer, no number and no null (`slot`: which
/// parameter).
pub const CAUSE_UNREAD: &'static str =
    "its kernel has a parameter that is no pointer, no number and no null, and nothing is said of its arguments";

/// The unit names no contract of the deployment.
pub const CAUSE_NO_CONTRACT: &'static str = "a unit names no contract";

/// What the build of one piece of code says of its slots. Two entries may have one digest (two
/// kernels of one source that compile to the same bytes): what both say is asked.
#[derive(Clone, Debug)]
pub struct CodeRequirements {
    /// The launch digest that finds it.
    pub digest: [u8; 32],
    /// Its name, for the words of a refusal.
    pub name: String,
    /// What it says of each slot, in the order of a launch's arguments. A call into a vendor's
    /// library has slots too, and no pointer of them is near: nobody states how the library's own
    /// kernels keep one. A list with fewer or more entries than a launch has arguments is refused,
    /// an empty one too.
    pub slots: Vec<ArgumentRequirement>,
    /// The boxes that its slots take, in the order of those slots (`ArgumentKind::Box`).
    pub boxes: Vec<TensorBoxSpec>,
    /// The first parameter that nothing is said of (a struct passed by value without a table), if
    /// the code has one. No launch of the code is taken then.
    pub first_unknown_param: Option<usize>,
    /// What a launch needs of the shared memory that the kernel is registered with, where the
    /// manifest says it. Of a kernel without that line nothing is asked.
    pub shared_memory_need: Option<SharedMemoryNeed>,
    /// The cluster of blocks that it is built for, x, y and z; 1, 1, 1 for code that is built for
    /// none.
    pub cluster: [u32; 3],
    /// The block that it is registered with, x, y and z; 1, 1, 1 for a call into the vendor's
    /// library.
    pub block: [u32; 3],
}

/// Where the check stopped, and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArgumentRefusal {
    /// Why, one of the causes above.
    pub cause: &'static str,
    /// The plan.
    pub plan: usize,
    /// The unit of that plan.
    pub unit: usize,
    /// The event of the unit's contract.
    pub event: usize,
    /// The launch of that event.
    pub launch: usize,
    /// The place of its code in the list, where it has one.
    pub code: Option<usize>,
    /// The slot.
    pub slot: Option<usize>,
    /// The bytes of the buffer past the pointer, where they are what is wrong.
    pub bytes: Option<i64>,
    /// The number of the slot, where the argument is not shown to be a multiple of it.
    pub multiple_of: Option<u64>,
}

// ---------------------------------------------------------------- Statement
/// What argument `a` points into ends at most [`MAX_32_BIT_OFFSET_BYTES`] past it, or it is NULL.
// verus-lint: allow(no-new-open-spec): one case per form of argument, over the opaque `past`
pub open spec fn pointer_in_range(f: FrameData, a: ArgData) -> bool {
    match a {
        ArgData::Null => true,
        ArgData::Ptr { buffer, offset } => offset.words@.len() == 0 && past(
            f,
            buffer.0 as int,
            offset.linear.den(),
            MAX_32_BIT_OFFSET_BYTES as int,
        ),
        ArgData::Scalar { .. } => false,
    }
}

/// Entry `c` is the code that `x` launches.
// verus-lint: allow(no-new-open-spec): one equality of digests
pub open spec fn names_code(c: CodeRequirements, x: LaunchData) -> bool {
    c.digest@ == x.digest@
}

/// `x` launches no code object: a copy, a call on a communicator, or work of a host.
// verus-lint: allow(no-new-open-spec): three flags of a launch
pub open spec fn no_code_object(devices: Seq<DeviceData>, x: LaunchData) -> bool {
    x.peer is Some || x.comm is Some || (x.device < devices.len()
        && devices[x.device as int].kind is Host)
}

/// `x`, a launch of `e`, is in the list by its digest and its block or launches no code object, and
/// keeps what every entry that has its digest says of its slots, of its shared memory and of its
/// grid.
#[verifier::opaque]
pub open spec fn launch_meets_code(
    devices: Seq<DeviceData>,
    f: FrameData,
    codes: Seq<CodeRequirements>,
    e: EventData,
    x: LaunchData,
) -> bool {
    &&& no_code_object(devices, x) || exists|i: int|
        0 <= i < codes.len() && names_code(#[trigger] codes[i], x) && block_is(
            codes[i].block@,
            x.block@,
        )
    &&& forall|i: int|
        0 <= i < codes.len() && names_code(#[trigger] codes[i], x)
            ==> codes[i].first_unknown_param is None && arguments_met(
            devices,
            f,
            codes[i].slots@,
            codes[i].boxes@,
            e,
            x.args@,
        ) && (codes[i].shared_memory_need matches Some(n) ==> need_met(f, n, x.args@))
            && in_clusters(f, codes[i].cluster@, x.grid@) && grid_full(f, x.grid@)
}

/// Every launch of `e` does.
#[verifier::opaque]
pub open spec fn event_meets_code(
    devices: Seq<DeviceData>,
    f: FrameData,
    codes: Seq<CodeRequirements>,
    e: EventData,
) -> bool {
    forall|l: int|
        0 <= l < e.launches@.len() ==> launch_meets_code(
            devices,
            f,
            codes,
            e,
            #[trigger] e.launches@[l],
        )
}

/// Unit `u` of plan `q` names a contract, and every event of it does.
#[verifier::opaque]
pub open spec fn unit_meets_code(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    q: int,
    u: int,
) -> bool {
    let c = d.plans@[q].units@[u].contract.0;
    c < d.contracts@.len() && forall|j: int|
        0 <= j < d.contracts@[c as int].events@.len() ==> event_meets_code(
            d.devices@,
            d.plans@[q].frame,
            codes,
            #[trigger] d.contracts@[c as int].events@[j],
        )
}

/// **Every launch of a plan passes what its kernel's build says of each slot**, by the list
/// `codes`: an argument of the slot's kind, whose buffer ends within the 32 bits of a pointer that
/// the build marks, and which is a multiple of the slot's number. No launch needs more shared
/// memory than its kernel is given, the grid of a kernel that is built for clusters of blocks is
/// whole clusters, a grid has three numbers of which none can be 0, and a launch's block is one
/// that its code is registered with.
#[verifier::opaque]
pub open spec fn launches_meet_code(d: DeploymentData, codes: Seq<CodeRequirements>) -> bool {
    forall|q: int, u: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_meets_code(
            d,
            codes,
            q,
            u,
        )
}

// ---------------------------------------------------------------- What it says of the views
/// No byte of `bytes` lies at offset `end` or past it.
#[verifier::opaque]
pub open spec fn ends_by(bytes: ISet<Addr>, end: int) -> bool {
    forall|x: Addr| #[trigger] bytes.contains(x) ==> x.offset < end
}

/// The words that `a` loads from buffer `b` end by `end`.
#[verifier::opaque]
pub open spec fn words_by(args: Args, pt: Point, a: Affine, b: BufferId, end: int) -> bool {
    forall|t: int|
        0 <= t < a.words.len() && (#[trigger] a.words[t]).1.buffer == b ==> ends_by(
            word_bytes(args, pt, a.words[t].1),
            end,
        )
}

/// The cells of `cs` in buffer `b` end by `end`.
#[verifier::opaque]
pub open spec fn cells_by(
    m: Mem,
    args: Args,
    pt: Point,
    cs: Seq<Cell>,
    b: BufferId,
    end: int,
) -> bool {
    forall|k: int|
        0 <= k < cs.len() && (#[trigger] cs[k]).buffer == b ==> ends_by(
            cell_bytes(m, args, pt, cs[k]),
            end,
        )
}

/// Everything that view `v` touches in buffer `b` ends by `end`: its index words at every point of
/// its box, and its cells and write units where its guards hold.
#[verifier::opaque]
pub open spec fn view_by(m: Mem, args: Args, v: View, b: BufferId, end: int) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) ==> {
            &&& forall|k: int|
                0 <= k < v.guards.len() ==> words_by(args, pt, #[trigger] v.guards[k], b, end)
            &&& forall|k: int|
                0 <= k < v.cells.len() ==> words_by(
                    args,
                    pt,
                    (#[trigger] v.cells[k]).offset,
                    b,
                    end,
                )
            &&& forall|k: int|
                0 <= k < v.write_units.len() ==> words_by(
                    args,
                    pt,
                    (#[trigger] v.write_units[k]).offset,
                    b,
                    end,
                )
            &&& guards_hold(m, args, pt, v.guards) ==> cells_by(m, args, pt, v.cells, b, end)
                && cells_by(m, args, pt, v.write_units, b, end)
        }
}

/// A buffer that `past` counts ends by the pointer's address and the count.
proof fn lemma_buffer_by(d: Deployment, q: nat, args: Args, f: FrameData, b: int, l: Linear, n: int)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        0 <= b < f.buffers@.len(),
        past(f, b, l, n),
    ensures
        eval_linear(args, Seq::empty(), l) is Some,
        ends_by(
            buffer_bytes(args, f.den(), BufferId(b as nat)),
            args.base[BufferId(b as nat)].offset + eval_linear(args, Seq::empty(), l)->Some_0 + n,
        ),
{
    lemma_frame_params(d, q, args, f);
    assert(buf_ready(args, f, b));
    reveal(past);
    reveal(ends_by);
}

/// A view that stays in its buffers ends in each where the buffer does.
proof fn lemma_view_by(m: Mem, args: Args, f: ArgFrame, v: View, b: BufferId, end: int)
    requires
        view_own(m, args, f, v),
        ends_by(buffer_bytes(args, f, b), end),
    ensures
        view_by(m, args, v, b, end),
{
    reveal(ends_by);
    reveal(view_own);
    reveal(view_by);
    reveal(words_own);
    reveal(words_by);
    reveal(cells_by);
}

/// One slot of a launch: slot `slot` of launch `launch` of event `event` of unit `unit` of plan
/// `plan`, of whose code entry `code` of the list speaks.
pub struct ArgumentSite {
    /// The plan.
    pub plan: nat,
    /// The unit of that plan.
    pub unit: nat,
    /// The event of the unit's contract.
    pub event: int,
    /// The launch of that event.
    pub launch: int,
    /// The slot.
    pub slot: int,
    /// The entry.
    pub code: int,
}

/// The contract of unit `u` of plan `q`.
// verus-lint: allow(no-new-open-spec): two look-ups in the plan data
pub open spec fn contract_data(d: DeploymentData, q: nat, u: nat) -> ContractData {
    d.contracts@[d.plans@[q as int].units@[u as int].contract.0 as int]
}

impl ArgumentSite {
    /// Its event.
    // verus-lint: allow(no-new-open-spec): a look-up in the plan data
    pub open spec fn event(self, d: DeploymentData) -> EventData {
        contract_data(d, self.plan, self.unit).events@[self.event]
    }

    /// The launch is one of `d`, and gives the slot a pointer.
    #[verifier::opaque]
    pub open spec fn gives_pointer(self, d: DeploymentData) -> bool {
        &&& self.is_launched(d)
        &&& self.event(d).launches@[self.launch].args@[self.slot] is Ptr
    }

    /// The launch is one of `d`, and its entry has its digest and says `k` of the slot.
    #[verifier::opaque]
    pub open spec fn has_requirement(
        self,
        d: DeploymentData,
        codes: Seq<CodeRequirements>,
        k: ArgumentRequirement,
    ) -> bool {
        &&& self.is_launched(d)
        &&& 0 <= self.code < codes.len() && names_code(
            codes[self.code],
            self.event(d).launches@[self.launch],
        )
        &&& 0 <= self.slot < codes[self.code].slots@.len() && codes[self.code].slots@[self.slot]
            == k
    }

    /// It is there, and its entry has the launch's digest and marks it.
    #[verifier::opaque]
    pub open spec fn is_marked(self, d: DeploymentData, codes: Seq<CodeRequirements>) -> bool {
        &&& self.gives_pointer(d)
        &&& self.has_requirement(d, codes, codes[self.code].slots@[self.slot])
            && codes[self.code].slots@[self.slot].kind == ArgumentKind::Pointer { near: true }
    }

    /// Which of its entry's boxes the slot takes, where it takes one.
    // verus-lint: allow(no-new-open-spec): the count of the slots before it that take one
    pub open spec fn box_ix(self, codes: Seq<CodeRequirements>) -> int {
        boxes_to(codes[self.code].slots@, self.slot) as int
    }

    /// That box.
    // verus-lint: allow(no-new-open-spec): a look-up in the list
    pub open spec fn of_box(self, codes: Seq<CodeRequirements>) -> TensorBoxSpec {
        codes[self.code].boxes@[self.box_ix(codes)]
    }

    /// The launch is one of `d`.
    // verus-lint: allow(no-new-open-spec): four places in range
    pub open spec fn is_launched(self, d: DeploymentData) -> bool {
        &&& self.plan < d.plans@.len() && self.unit < d.plans@[self.plan as int].units@.len()
        &&& 0 <= self.event < contract_data(d, self.plan, self.unit).events@.len()
        &&& 0 <= self.launch < self.event(d).launches@.len()
    }

    /// What the slot is given.
    // verus-lint: allow(no-new-open-spec): a look-up in the plan data
    pub open spec fn argument(self, d: DeploymentData) -> ArgData {
        self.event(d).launches@[self.launch].args@[self.slot]
    }

    /// The buffer that it points into.
    // verus-lint: allow(no-new-open-spec): a look-up in the plan data
    pub open spec fn buffer(self, d: DeploymentData) -> BufferId {
        BufferId(self.event(d).launches@[self.launch].args@[self.slot]->Ptr_buffer.0 as nat)
    }

    /// The pointer it is given, under `args`.
    // verus-lint: allow(no-new-open-spec): the address that a slot denotes, a base and one linear term
    pub open spec fn address(self, d: DeploymentData, args: Args) -> int {
        args.base[self.buffer(d)].offset + eval_linear(
            args,
            Seq::empty(),
            self.event(d).launches@[self.launch].args@[self.slot]->Ptr_offset.linear.den(),
        )->Some_0
    }
}

/// The check's word on one launch.
proof fn lemma_launch_kept(d: DeploymentData, codes: Seq<CodeRequirements>, at: ArgumentSite)
    requires
        launches_meet_code(d, codes),
        at.is_launched(d),
    ensures
        launch_meets_code(
            d.devices@,
            d.plans@[at.plan as int].frame,
            codes,
            at.event(d),
            at.event(d).launches@[at.launch],
        ),
{
    let (f, e) = (d.plans@[at.plan as int].frame, at.event(d));
    assert(unit_meets_code(d, codes, at.plan as int, at.unit as int)) by {
        reveal(launches_meet_code);
    }
    assert(event_meets_code(d.devices@, f, codes, e)) by {
        reveal(unit_meets_code);
    }
    reveal(event_meets_code);
}

/// The launch keeps what its entry says.
proof fn lemma_launch_asked(d: DeploymentData, codes: Seq<CodeRequirements>, at: ArgumentSite)
    requires
        launches_meet_code(d, codes),
        at.is_launched(d) && 0 <= at.code < codes.len() && names_code(
            codes[at.code],
            at.event(d).launches@[at.launch],
        ),
    ensures
        codes[at.code].first_unknown_param is None,
        arguments_met(
            d.devices@,
            d.plans@[at.plan as int].frame,
            codes[at.code].slots@,
            codes[at.code].boxes@,
            at.event(d),
            at.event(d).launches@[at.launch].args@,
        ),
        codes[at.code].shared_memory_need matches Some(n) ==> need_met(
            d.plans@[at.plan as int].frame,
            n,
            at.event(d).launches@[at.launch].args@,
        ),
        in_clusters(
            d.plans@[at.plan as int].frame,
            codes[at.code].cluster@,
            at.event(d).launches@[at.launch].grid@,
        ),
        grid_full(d.plans@[at.plan as int].frame, at.event(d).launches@[at.launch].grid@),
{
    lemma_launch_kept(d, codes, at);
    reveal(launch_meets_code);
}

/// **The slot is given what its entry says of it**: an argument of the kind, and a multiple of the
/// number. The code has no parameter that nothing is said of, so a slot is one argument's.
pub proof fn lemma_slot_asked(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
    k: ArgumentRequirement,
)
    requires
        launches_meet_code(d, codes),
        at.has_requirement(d, codes, k),
    ensures
        slot_takes(d.plans@[at.plan as int].frame, k.kind, at.argument(d)),
        divides_256(k.multiple_of) && arg_multiple(
            d.devices@,
            d.plans@[at.plan as int].frame,
            at.argument(d),
            k.multiple_of,
        ),
        codes[at.code].first_unknown_param is None,
        k.kind is Box ==> k.multiple_of % 16 == 0 && box_takes(
            d.plans@[at.plan as int].frame,
            codes[at.code].boxes@,
            boxes_to(codes[at.code].slots@, at.slot) as int,
            at.event(d),
            at.event(d).launches@[at.launch].args@,
            at.argument(d),
        ),
{
    reveal(ArgumentSite::has_requirement);
    let (f, e) = (d.plans@[at.plan as int].frame, at.event(d));
    let x = e.launches@[at.launch];
    lemma_launch_asked(d, codes, at);
    reveal(arguments_met);
    assert(names_code(codes[at.code], x));
    assert(argument_met(
        d.devices@,
        f,
        codes[at.code].slots@,
        codes[at.code].boxes@,
        e,
        x.args@,
        at.slot,
    ));
    reveal(argument_met);
}

/// The launch stays within the shared memory that its entry says the kernel is given.
pub proof fn lemma_launch_need(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
    n: SharedMemoryNeed,
)
    requires
        launches_meet_code(d, codes),
        at.is_launched(d) && 0 <= at.code < codes.len() && names_code(
            codes[at.code],
            at.event(d).launches@[at.launch],
        ),
        codes[at.code].shared_memory_need == Some(n),
    ensures
        need_met(d.plans@[at.plan as int].frame, n, at.event(d).launches@[at.launch].args@),
{
    lemma_launch_asked(d, codes, at);
}

/// The launch's grid is whole clusters of the blocks that its entry is built for.
pub proof fn lemma_launch_clusters(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
)
    requires
        launches_meet_code(d, codes),
        at.is_launched(d) && 0 <= at.code < codes.len() && names_code(
            codes[at.code],
            at.event(d).launches@[at.launch],
        ),
    ensures
        in_clusters(
            d.plans@[at.plan as int].frame,
            codes[at.code].cluster@,
            at.event(d).launches@[at.launch].grid@,
        ),
{
    lemma_launch_asked(d, codes, at);
}

/// **A launch of a code object runs the block of an entry that has its digest**: which one is said.
pub proof fn lemma_launch_block(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
) -> (i: int)
    requires
        launches_meet_code(d, codes),
        at.is_launched(d) && !no_code_object(d.devices@, at.event(d).launches@[at.launch]),
    ensures
        0 <= i < codes.len() && names_code(codes[i], at.event(d).launches@[at.launch]),
        block_is(codes[i].block@, at.event(d).launches@[at.launch].block@),
{
    lemma_launch_kept(d, codes, at);
    reveal(launch_meets_code);
    let x = at.event(d).launches@[at.launch];
    choose|i: int|
        0 <= i < codes.len() && names_code(#[trigger] codes[i], x) && block_is(
            codes[i].block@,
            x.block@,
        )
}

/// The launch's grid has three numbers, and none can be 0.
pub proof fn lemma_launch_full(d: DeploymentData, codes: Seq<CodeRequirements>, at: ArgumentSite)
    requires
        launches_meet_code(d, codes),
        at.is_launched(d) && 0 <= at.code < codes.len() && names_code(
            codes[at.code],
            at.event(d).launches@[at.launch],
        ),
    ensures
        grid_full(d.plans@[at.plan as int].frame, at.event(d).launches@[at.launch].grid@),
{
    lemma_launch_asked(d, codes, at);
}

/// The slot is near its buffer's end.
pub proof fn lemma_slot_near(d: DeploymentData, codes: Seq<CodeRequirements>, at: ArgumentSite)
    requires
        launches_meet_code(d, codes),
        at.is_marked(d, codes),
    ensures
        pointer_in_range(
            d.plans@[at.plan as int].frame,
            at.event(d).launches@[at.launch].args@[at.slot],
        ),
{
    reveal(ArgumentSite::is_marked);
    lemma_slot_asked(d, codes, at, codes[at.code].slots@[at.slot]);
    reveal(slot_takes);
}

/// **What the slot is given is a multiple of the slot's number**, for every argument the plan's
/// frame admits: a number itself, and the address that a pointer denotes. The start of the
/// pointer's buffer rests on two facts that are not this check's: `frames_aligned`, which
/// `verify_plan` proves, and the starts of the device allocations (`alloc_start`), which the
/// backend keeps at multiples of 256.
pub proof fn lemma_argument_multiple(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
    k: ArgumentRequirement,
    args: Args,
)
    requires
        launches_meet_code(d, codes),
        at.has_requirement(d, codes, k),
        frames_aligned(d.den()),
        args_ok(d.den(), at.plan, args),
        forall|b: BufferId|
            d.den().plans[at.plan as int].frame.buffers.contains_key(b) && !is_host(
                d.den().devices,
                d.den().plans[at.plan as int].frame.allocs[d.den().plans[at.plan as int].frame.buffers[b].alloc].device,
            ) ==> #[trigger] alloc_start(d.den(), at.plan, args, b) % 256 == 0,
    ensures
        at.argument(d) matches ArgData::Scalar { value, .. } ==> (eval_linear(
            args,
            Seq::empty(),
            value.linear.den(),
        ) matches Some(v) ==> v % (k.multiple_of as int) == 0),
        at.argument(d) matches ArgData::Ptr { buffer, offset } ==> (eval_linear(
            args,
            Seq::empty(),
            offset.linear.den(),
        ) matches Some(o) ==> (args.base[BufferId(buffer.0 as nat)].offset + o) % (
        k.multiple_of as int) == 0),
{
    lemma_slot_asked(d, codes, at, k);
    assert(at.plan < d.plans@.len()) by {
        reveal(ArgumentSite::has_requirement);
    }
    match at.argument(d) {
        ArgData::Scalar { .. } => lemma_scalar_multiple(
            d,
            at.plan,
            args,
            at.argument(d),
            k.multiple_of,
        ),
        ArgData::Ptr { .. } => lemma_pointer_multiple(
            d,
            at.plan,
            args,
            at.argument(d),
            k.multiple_of,
        ),
        ArgData::Null => {},
    }
}

/// **Box `k` stays where the plan has a place for it, at a launch that gives slot `at` its start**:
/// it has numbers that the driver may be asked for (`sizes_ok`), by the sizes that this launch
/// passes; every byte of it lies in the buffer that the slot names; and a written one lies in what
/// its event declares as written.
///
/// Of a read box nothing more is said: its event reads a cell of the buffer, and that the kernel
/// reads no other bytes of the box than its contract names is trusted (`device_safe`).
#[verifier::opaque]
pub open spec fn box_stays_at(
    d: DeploymentData,
    at: ArgumentSite,
    k: TensorBoxSpec,
    args: Args,
) -> bool {
    &&& at.argument(d) is Ptr
    &&& box_at(k, numbers_of(args, at.event(d).launches@[at.launch].args@)) matches Some(b)
        && sizes_ok(b) && {
        let bytes = box_bytes(box_start(args, at.argument(d)), b);
        &&& bytes.subset_of(buffer_bytes(args, d.den().plans[at.plan as int].frame, at.buffer(d)))
        &&& k.written ==> forall|m: Mem| #[trigger]
            ints_hold(at.event(d).den().int_pre, m, args) ==> bytes.subset_of(
                views_write_bytes(m, args, at.event(d).den().writes),
            )
    }
    &&& !k.written ==> box_read(at.event(d), at.buffer(d))
}

/// The same for every argument that the plan's frame admits.
#[verifier::opaque]
pub open spec fn box_stays(d: DeploymentData, at: ArgumentSite, k: TensorBoxSpec) -> bool {
    forall|args: Args| #[trigger] args_ok(d.den(), at.plan, args) ==> box_stays_at(d, at, k, args)
}

/// **A box stays where the plan has a place for it, for every argument that the plan's frame
/// admits** (`box_stays`), and the slot's number is one of 16: then its address is too
/// (`lemma_argument_multiple`). That the box ends below 2^64 is for the launch to ask, before the
/// driver is (`layout::check_map` of the backend): nothing in a plan bounds where a device puts its
/// memory.
pub proof fn theorem_box_stays(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
    k: ArgumentRequirement,
)
    requires
        launches_meet_code(d, codes),
        at.has_requirement(d, codes, k) && k.kind is Box,
    ensures
        at.box_ix(codes) < codes[at.code].boxes@.len() && k.multiple_of % 16 == 0,
        box_stays(d, at, at.of_box(codes)),
{
    lemma_slot_asked(d, codes, at, k);
    let f = d.plans@[at.plan as int].frame;
    assert(d.den().plans[at.plan as int].frame == f.den()) by {
        reveal(ArgumentSite::has_requirement);
        assert(d.den().plans[at.plan as int] == d.plans@[at.plan as int].den());
        reveal(PlanData::den);
    }
    reveal(box_takes);
    reveal(box_stays);
    reveal(box_stays_at);
    let (b, all, a) = (at.of_box(codes), at.event(d).launches@[at.launch].args@, at.argument(d));
    assert forall|args: Args| #[trigger] args_ok(d.den(), at.plan, args) implies box_stays_at(
        d,
        at,
        b,
        args,
    ) by {
        lemma_frame_params(d.den(), at.plan, args, f);
        assert(buf_ready(args, f, a->Ptr_buffer.0 as int));
        lemma_box_in_buffer(f, b, all, a->Ptr_buffer.0 as int, a->Ptr_offset.linear.den(), args);
        if b.written {
            reveal(box_written);
        }
    }
}

/// **Every byte that an event's views touch behind a marked pointer lies less than
/// [`MAX_32_BIT_OFFSET_BYTES`] past it**, for every argument the plan's frame admits and every
/// memory where the event's integer facts hold. `contract_safe` is what the plan verifier shows of
/// the unit (`check_contract`).
pub proof fn lemma_views_near(
    d: DeploymentData,
    codes: Seq<CodeRequirements>,
    at: ArgumentSite,
    args: Args,
    m: Mem,
)
    requires
        launches_meet_code(d, codes),
        at.is_marked(d, codes),
        contract_safe(d.den(), at.plan, at.unit),
        args_ok(d.den(), at.plan, args),
        ints_hold(at.event(d).den().int_pre, m, args),
    ensures
        forall|k: int|
            0 <= k < at.event(d).den().reads.len() ==> view_by(
                m,
                args,
                #[trigger] at.event(d).den().reads[k],
                at.buffer(d),
                at.address(d, args) + MAX_32_BIT_OFFSET_BYTES,
            ),
        forall|k: int|
            0 <= k < at.event(d).den().writes.len() ==> view_by(
                m,
                args,
                #[trigger] at.event(d).den().writes[k],
                at.buffer(d),
                at.address(d, args) + MAX_32_BIT_OFFSET_BYTES,
            ),
{
    lemma_slot_near(d, codes, at);
    let (dd, q, u) = (d.den(), at.plan, at.unit);
    let (f, c, e) = (d.plans@[q as int].frame, contract_data(d, q, u), at.event(d));
    let (b, end) = (at.buffer(d), at.address(d, args) + MAX_32_BIT_OFFSET_BYTES);
    assert(dd.plans[q as int].frame == f.den() && contract_of(dd, q, u as int) == c.den()) by {
        reveal(ArgumentSite::is_marked);
        reveal(ArgumentSite::gives_pointer);
        reveal(launches_meet_code);
        assert(unit_meets_code(d, codes, q as int, u as int));
        reveal(unit_meets_code);
        assert(dd.plans[q as int] == d.plans@[q as int].den());
        reveal(PlanData::den);
    }
    assert(event_safe(m, args, f.den(), e.den())) by {
        reveal(ArgumentSite::is_marked);
        reveal(ArgumentSite::gives_pointer);
        lemma_contract_den(c);
        reveal(contract_safe);
        assert(contract_of(dd, q, u as int).events[at.event] == e.den());
    }
    if b.0 < f.buffers@.len() {
        reveal(ArgumentSite::is_marked);
        reveal(ArgumentSite::gives_pointer);
        let l = e.launches@[at.launch].args@[at.slot]->Ptr_offset.linear.den();
        lemma_buffer_by(dd, q, args, f, b.0 as int, l, MAX_32_BIT_OFFSET_BYTES as int);
    }
    reveal(views_safe);
    assert forall|k: int| 0 <= k < e.den().reads.len() implies view_by(
        m,
        args,
        #[trigger] e.den().reads[k],
        b,
        end,
    ) by {
        lemma_event_view_by(m, args, f, e.den().reads[k], b.0 as int, end);
    }
    assert forall|k: int| 0 <= k < e.den().writes.len() implies view_by(
        m,
        args,
        #[trigger] e.den().writes[k],
        b,
        end,
    ) by {
        lemma_event_view_by(m, args, f, e.den().writes[k], b.0 as int, end);
    }
}

/// The same of a buffer that the frame may not have: a view that stays in the frame's buffers names
/// no such one.
proof fn lemma_event_view_by(m: Mem, args: Args, f: FrameData, v: View, b: int, end: int)
    requires
        0 <= b,
        view_own(m, args, f.den(), v),
        b < f.buffers@.len() ==> ends_by(buffer_bytes(args, f.den(), BufferId(b as nat)), end),
    ensures
        view_by(m, args, v, BufferId(b as nat), end),
{
    if b < f.buffers@.len() {
        lemma_view_by(m, args, f.den(), v, BufferId(b as nat), end);
    } else {
        assert(!f.den().buffers.contains_key(BufferId(b as nat))) by {
            reveal(FrameData::den);
        }
        reveal(view_own);
        reveal(view_by);
        reveal(words_own);
        reveal(words_by);
        reveal(cells_by);
    }
}

// ---------------------------------------------------------------- The check
/// Why slot `a` is not near its buffer's end, and by how many bytes where that is why.
pub(crate) fn check_pointer_in_range(f: &FrameData, a: &ArgData, steps: &mut u64) -> (r: Result<
    (),
    SlotRefused,
>)
    ensures
        r is Ok ==> pointer_in_range(*f, *a),
{
    match a {
        ArgData::Null => Ok(()),
        ArgData::Ptr { buffer, offset } => {
            if !offset.words.is_empty() {
                return Err((CAUSE_NO_NUMBER, None));
            }
            match find_bytes_to_buffer_end(f, buffer.0, &offset.linear, steps) {
                None => Err((CAUSE_NO_NUMBER, None)),
                Some(n) => {
                    if n > MAX_32_BIT_OFFSET_BYTES {
                        return Err((CAUSE_TOO_FAR, Some(n)));
                    }
                    proof {
                        reveal(past);
                    }
                    Ok(())
                },
            }
        },
        ArgData::Scalar { .. } => Err((CAUSE_NO_POINTER, None)),
    }
}

/// Whether device `x` of the table is a host.
fn on_host(devices: &[DeviceData], x: u64) -> (r: bool)
    ensures
        r ==> x < devices@.len() && devices@[x as int].kind is Host,
{
    x < devices.len() as u64 && matches!(devices[x as usize].kind, DeviceKindData::Host)
}

/// Why launch `x` of event `e` does not keep what the list says of its slots: the place of its code
/// in the list, and where in its arguments.
fn check_launch_slots(
    devices: &[DeviceData],
    f: &FrameData,
    codes: &[CodeRequirements],
    e: &EventData,
    x: &LaunchData,
    steps: &mut u64,
) -> (r: Result<(), (Option<usize>, ArgsRefused)>)
    ensures
        r is Ok ==> launch_meets_code(devices@, *f, codes@, *e, *x),
{
    let mut runs = false;
    // An entry of the launch's digest that is registered with another block.
    let mut other: Option<usize> = None;
    let mut i: usize = 0;
    while i < codes.len()
        invariant
            i <= codes@.len(),
            runs ==> exists|k: int|
                0 <= k < codes@.len() && names_code(#[trigger] codes@[k], *x) && block_is(
                    codes@[k].block@,
                    x.block@,
                ),
            forall|k: int|
                0 <= k < i && names_code(#[trigger] codes@[k], *x)
                    ==> codes@[k].first_unknown_param is None && arguments_met(
                    devices@,
                    *f,
                    codes@[k].slots@,
                    codes@[k].boxes@,
                    *e,
                    x.args@,
                ) && (codes@[k].shared_memory_need matches Some(n) ==> need_met(*f, n, x.args@))
                    && in_clusters(*f, codes@[k].cluster@, x.grid@) && grid_full(*f, x.grid@),
        decreases codes@.len() - i,
    {
        count(steps, 1);
        if same(codes[i].digest.as_slice(), x.digest.as_slice()) {
            assert(names_code(codes@[i as int], *x));
            if codes[i].first_unknown_param.is_some() {
                return Err((Some(i), (CAUSE_UNREAD, codes[i].first_unknown_param, None, None)));
            }
            if let Err(why) = check_arguments(
                devices,
                f,
                codes[i].slots.as_slice(),
                codes[i].boxes.as_slice(),
                e,
                x.args.as_slice(),
                steps,
            ) {
                return Err((Some(i), why));
            }
            if let Some(n) = &codes[i].shared_memory_need {
                if let Err((cause, bytes)) = check_shared_need_met(f, n, x.args.as_slice()) {
                    return Err((Some(i), (cause, n.argument, bytes, None)));
                }
            }
            if let Err((cause, number)) = check_in_clusters(
                f,
                &codes[i].cluster,
                x.grid.as_slice(),
                steps,
            ) {
                return Err((Some(i), (cause, None, None, number)));
            }
            if let Err(cause) = check_grid_full(f, x.grid.as_slice()) {
                return Err((Some(i), (cause, None, None, None)));
            }
            if check_block_is(&codes[i].block, x.block.as_slice()) {
                runs = true;
            } else {
                other = Some(i);
            }
        }
        i += 1;
    }
    if !runs && x.peer.is_none() && x.comm.is_none() && !on_host(devices, x.device) {
        let cause = if other.is_some() {
            CAUSE_BLOCK
        } else {
            CAUSE_NOT_LISTED
        };
        return Err((other, (cause, None, None, None)));
    }
    proof {
        reveal(launch_meets_code);
    }
    Ok(())
}

/// The same for every launch of unit `u` of plan `q`.
fn check_unit_slots(
    d: &DeploymentData,
    codes: &[CodeRequirements],
    q: usize,
    u: usize,
    steps: &mut u64,
) -> (r: Result<(), ArgumentRefusal>)
    requires
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        r is Ok ==> unit_meets_code(*d, codes@, q as int, u as int),
{
    let f = &d.plans[q].frame;
    let c = d.plans[q].units[u].contract.0;
    let refused = ArgumentRefusal {
        cause: CAUSE_NO_CONTRACT,
        plan: q,
        unit: u,
        event: 0,
        launch: 0,
        code: None,
        slot: None,
        bytes: None,
        multiple_of: None,
    };
    if c >= d.contracts.len() as u64 {
        return Err(refused);
    }
    let events = &d.contracts[c as usize].events;
    let mut j: usize = 0;
    while j < events.len()
        invariant
            j <= events@.len(),
            forall|k: int|
                0 <= k < j ==> event_meets_code(d.devices@, *f, codes@, #[trigger] events@[k]),
        decreases events@.len() - j,
    {
        let launches = &events[j].launches;
        let mut l: usize = 0;
        while l < launches.len()
            invariant
                j < events@.len() && launches@ == events@[j as int].launches@,
                l <= launches@.len(),
                forall|k: int|
                    0 <= k < l ==> launch_meets_code(
                        d.devices@,
                        *f,
                        codes@,
                        events@[j as int],
                        #[trigger] launches@[k],
                    ),
            decreases launches@.len() - l,
        {
            if let Err((code, (cause, slot, bytes, multiple_of))) = check_launch_slots(
                d.devices.as_slice(),
                f,
                codes,
                &events[j],
                &launches[l],
                steps,
            ) {
                return Err(
                    ArgumentRefusal {
                        cause,
                        event: j,
                        launch: l,
                        code,
                        slot,
                        bytes,
                        multiple_of,
                        ..refused
                    },
                );
            }
            l += 1;
        }
        assert(event_meets_code(d.devices@, *f, codes@, events@[j as int])) by {
            reveal(event_meets_code);
        }
        j += 1;
    }
    proof {
        reveal(unit_meets_code);
    }
    Ok(())
}

/// **Every launch of a plan passes what its kernel's build says of each slot**
/// (`launches_meet_code`): one pass over the units of every plan, each launch looked up in `codes`.
/// The first that fails is the refusal. A buffer that ends too far past a marked pointer is refused
/// even where no view reads its far end. `steps` only counts the work: it stops at its largest
/// value, and no answer depends on it.
pub fn check_marked_pointers(d: &DeploymentData, codes: &[CodeRequirements], steps: &mut u64) -> (r:
    Result<(), ArgumentRefusal>)
    ensures
        r is Ok ==> launches_meet_code(*d, codes@),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|k: int, u: int|
                0 <= k < q && 0 <= u < d.plans@[k].units@.len() ==> #[trigger] unit_meets_code(
                    *d,
                    codes@,
                    k,
                    u,
                ),
        decreases d.plans@.len() - q,
    {
        let mut u: usize = 0;
        while u < d.plans[q].units.len()
            invariant
                q < d.plans@.len(),
                u <= d.plans@[q as int].units@.len(),
                forall|k: int| 0 <= k < u ==> #[trigger] unit_meets_code(*d, codes@, q as int, k),
            decreases d.plans@[q as int].units@.len() - u,
        {
            check_unit_slots(d, codes, q, u, steps)?;
            u += 1;
        }
        q += 1;
    }
    proof {
        reveal(launches_meet_code);
    }
    Ok(())
}

} // verus!
