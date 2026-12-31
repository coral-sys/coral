//! **A box**: the bytes that a unit which copies blocks reaches from one address, by its sizes and
//! strides (a tensor map, where a vendor has them). A kernel's build says of a slot that a box
//! starts at its address ([`TensorBoxSpec`], `ArgumentKind::Box`). At every size that the plan
//! admits:
//!
//! - every size and stride has a number, from the build's own numbers and the launch's arguments
//!   ([`steps`]), and they are ones that the box may have (`sizes_ok`): no size of 0, strides at
//!   multiples of 16, no two elements on one byte;
//! - **the whole box lies in the buffer that the slot names** (`box_inside`);
//! - a box that the kernel writes lies in what the event declares as written (`box_written`,
//!   [`written`]); one that it reads is in a buffer that the event reads (`box_read`).
//!
//! `marked_pointers::theorem_box_stays` says what this gives of a byte. The check takes the largest
//! sizes together, so a box and a buffer that grow with one size are refused. A block that one copy
//! moves may be larger than the box: the hardware clips it. For a box that is only read: all of it
//! lies in the buffer; that the kernel reads only what the contract names is trusted
//! (`device_safe`), not checked here. `slot_asks` asks this of each slot of a launch, beside the
//! multiple of 16 that a box's address is.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
pub mod folded;
pub mod parts;
pub mod steps;
pub mod written;

#[cfg(verus_keep_ghost)]
use crate::boxes::written::box_written;
use crate::boxes::folded::check_folded_box_written;
use crate::boxes::parts::check_box_written_in_parts;
use crate::boxes::steps::*;
use crate::boxes::written::{check_box_written, Placed};
use crate::slot_asks::SlotRefused;
use coral_plan_ir::data::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::cells_in;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The code lists fewer or more boxes than its slots take: the two lists are matched by their
/// order, so neither may leave one out.
pub const CAUSE_BOXES: &'static str =
    "the code has another number of boxes than slots that take one";

/// NULL, a number or an address that is read from memory stands where a box starts.
pub const CAUSE_BOX_POINTER: &'static str =
    "a box starts at an argument that is no pointer that the plan says";

/// The slot asks for less than a multiple of 16.
pub const CAUSE_BOX_NUMBER: &'static str =
    "the address of a box is not asked to be a multiple of 16";

/// An element has another number of bytes than 1, 2 or 4.
pub const CAUSE_ELEMENT: &'static str = "a box has an element that is not 1, 2 or 4 bytes";

/// A box has no size, more than five, or not one stride for each size after the first.
pub const CAUSE_RANK: &'static str =
    "a box has not one to five sizes, with a stride for each but the first";

/// A size may be 0, or pass 2^31, the most that NVIDIA's driver takes for one (its texts of CUDA
/// 13.0 and 13.1 say 2^32).
pub const CAUSE_SIZE: &'static str =
    "a size of a box may be 0 or more than 2^31 at some size of the plan";

/// A stride may be 2^40 or more, or no multiple of 16.
pub const CAUSE_STRIDE: &'static str =
    "a stride of a box is not shown to be a multiple of 16 below 2^40";

/// Two elements may share a byte.
pub const CAUSE_OVERLAP: &'static str = "two elements of a box are not shown to lie apart";

/// The box starts before its buffer, or after its end.
pub const CAUSE_BOX_START: &'static str =
    "a box is not shown to start in the buffer that its slot names";

/// The box ends after its buffer (`bytes`: how many it reaches from its start).
pub const CAUSE_BOX_END: &'static str =
    "a buffer is not shown to hold the whole box that starts in it, which reaches";

/// No read of the event names the buffer.
pub const CAUSE_BOX_UNREAD: &'static str =
    "a kernel reads a box in a buffer that its event does not read";

/// No write of the event covers the box.
pub const CAUSE_BOX_UNWRITTEN: &'static str =
    "a kernel writes a box that its contract's writes are not shown to cover";

/// **A box as a kernel's build states it.** A size is named by its step, so that nothing is said
/// twice.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TensorBoxSpec {
    /// The bytes of an element.
    pub element_bytes: u64,
    /// The steps that give the sizes and the strides.
    pub size_expressions: Vec<SizeExpr>,
    /// The sizes, innermost first.
    pub dims: Vec<u32>,
    /// The strides in bytes, of the second size and up. The first has its elements side by side.
    pub strides: Vec<u32>,
    /// The kernel writes through it; else it reads.
    pub written: bool,
}

/// A box at one launch.
pub ghost struct BoxAt {
    /// The bytes of an element.
    pub element_bytes: int,
    /// The sizes, innermost first.
    pub dims: Seq<int>,
    /// The strides in bytes, of the second size and up.
    pub strides: Seq<int>,
}

// ---------------------------------------------------------------- Statement
/// The bytes from one element to the next along size `i`.
// verus-lint: allow(no-new-open-spec): the element's bytes or an entry of the strides
pub open spec fn step_of(b: BoxAt, i: int) -> int {
    if i == 0 {
        b.element_bytes
    } else {
        b.strides[i - 1]
    }
}

/// Of sizes `i` and `j`, one lies inside one step of the other, or one is 1.
// verus-lint: allow(no-new-open-spec): two comparisons of products
pub open spec fn apart(b: BoxAt, i: int, j: int) -> bool {
    b.dims[i] > 1 && b.dims[j] > 1 ==> step_of(b, i) * b.dims[i] <= step_of(b, j) || step_of(b, j)
        * b.dims[j] <= step_of(b, i)
}

/// What a driver asks of sizes and strides, in numbers alone.
#[verifier::opaque]
pub open spec fn sizes_ok(b: BoxAt) -> bool {
    &&& b.element_bytes == 1 || b.element_bytes == 2 || b.element_bytes == 4
    &&& 1 <= b.dims.len() <= 5 && b.strides.len() == b.dims.len() - 1
    &&& forall|i: int| 0 <= i < b.dims.len() ==> 1 <= #[trigger] b.dims[i] <= 0x8000_0000
    &&& forall|i: int|
        0 <= i < b.strides.len() ==> 0 <= #[trigger] b.strides[i] < 0x100_0000_0000 && b.strides[i]
            % 16 == 0
    &&& forall|i: int| 0 < i < b.dims.len() && b.dims[i] > 1 ==> #[trigger] step_of(b, i) > 0
    &&& forall|i: int, j: int| 0 <= i < j < b.dims.len() ==> #[trigger] apart(b, i, j)
}

/// `ix` names an element of `b`.
#[verifier::opaque]
pub open spec fn box_index(b: BoxAt, ix: Seq<int>) -> bool {
    ix.len() == b.dims.len() && forall|i: int|
        0 <= i < ix.len() ==> 0 <= #[trigger] ix[i] < b.dims[i]
}

/// Where element `ix` starts, by its first `n` sizes.
// verus-lint: allow(no-new-open-spec): the sum of an index times its steps; its inductions unfold it
pub open spec fn place(b: BoxAt, ix: Seq<int>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        place(b, ix, (n - 1) as nat) + ix[n - 1] * step_of(b, n - 1)
    }
}

/// The bytes from the box's start to after its last element, by its first `n` sizes.
// verus-lint: allow(no-new-open-spec): the sum of the last index times its steps; its inductions unfold it
pub open spec fn reach(b: BoxAt, n: nat) -> int
    decreases n,
{
    if n == 0 {
        b.element_bytes
    } else {
        reach(b, (n - 1) as nat) + (b.dims[n - 1] - 1) * step_of(b, n - 1)
    }
}

/// The bytes of the elements of `b`, whose first is at `base`.
#[verifier::opaque]
pub open spec fn box_bytes(base: Addr, b: BoxAt) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            x.device == base.device && exists|ix: Seq<int>| #[trigger]
                box_index(b, ix) && base.offset + place(b, ix, b.dims.len()) <= x.offset
                    < base.offset + place(b, ix, b.dims.len()) + b.element_bytes,
    )
}

/// Every one of `at` is a place among `n`.
#[verifier::opaque]
pub open spec fn names(at: Seq<u32>, n: nat) -> bool {
    forall|i: int| 0 <= i < at.len() ==> (#[trigger] at[i]) < n
}

/// The box of `k` where its steps have the numbers `got`.
// verus-lint: allow(no-new-open-spec): the steps' numbers at the places of the sizes and the strides
pub open spec fn box_of(k: TensorBoxSpec, got: Seq<u64>) -> BoxAt {
    let at = |p: u32| got[p as int] as int;
    BoxAt {
        element_bytes: k.element_bytes as int,
        dims: k.dims@.map_values(at),
        strides: k.strides@.map_values(at),
    }
}

/// The box of `k` at a launch whose arguments are the numbers `nums`; `None` when a size or a
/// stride has none.
// verus-lint: allow(no-new-open-spec): `box_of` where every step has a number and every place is a step's
pub open spec fn box_at(k: TensorBoxSpec, nums: Seq<Option<u64>>) -> Option<BoxAt> {
    let got = steps_at(k.size_expressions@, nums, k.size_expressions@.len() as int);
    if got is Some && names(k.dims@, got->Some_0.len()) && names(k.strides@, got->Some_0.len()) {
        Some(box_of(k, got->Some_0))
    } else {
        None
    }
}

/// **At every size of the plan, every step of box `k` has a number, the box is one that the driver
/// may be asked for, and it lies in buffer `n` from byte `off` on.** It says nothing where the
/// buffer has no size, which is where one of its tiles would be shorter than 0 bytes. A plan that
/// runs has none (`args_ok`), so `theorem_box_stays` has the size of every buffer of the frame
/// (`buf_ready`).
#[verifier::opaque]
pub open spec fn box_inside(
    f: FrameData,
    k: TensorBoxSpec,
    all: Seq<ArgData>,
    n: int,
    off: Linear,
) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) && size_of(args, f.den(), BufferId(n as nat)) is Some ==> (
        box_at(k, numbers_of(args, all)) matches Some(b) && sizes_ok(b) && (eval_linear(
            args,
            Seq::empty(),
            off,
        ) matches Some(o) && 0 <= o && o + reach(b, b.dims.len()) <= size_of(
            args,
            f.den(),
            BufferId(n as nat),
        )->Some_0))
}

/// A cell of a view that event `e` reads is in buffer `b`. A view's write units do not count: a
/// read moves no byte through them. **This says less of a read box than `box_written` says of a
/// written one**: the box may hold bytes that the event does not declare as read, as where a kernel
/// is given a box over a whole pool of pages and reads some of them. That a kernel reads no byte
/// beyond its declared reads is trusted (`device_safe`), as it is for a plain pointer.
#[verifier::opaque]
pub open spec fn box_read(e: EventData, b: BufferId) -> bool {
    exists|i: int|
        0 <= i < e.reads@.len() && cells_in(cells_den((#[trigger] e.reads@[i]).cells@), b)
}

/// **Box `i` of `boxes` starts at `a`, one of the arguments `all` of a launch of `e`**, and stays
/// where the plan has a place for it.
#[verifier::opaque]
pub open spec fn box_takes(
    f: FrameData,
    boxes: Seq<TensorBoxSpec>,
    i: int,
    e: EventData,
    all: Seq<ArgData>,
    a: ArgData,
) -> bool {
    &&& 0 <= i < boxes.len()
    &&& a matches ArgData::Ptr { buffer, offset } && offset.words@.len() == 0 && buffer.0
        < f.buffers@.len() && box_inside(f, boxes[i], all, buffer.0 as int, offset.linear.den())
        && if boxes[i].written {
        box_written(f, boxes[i], all, e, buffer.0 as int, offset.linear.den())
    } else {
        box_read(e, BufferId(buffer.0 as nat))
    }
}

// ---------------------------------------------------------------- What it says of a byte
/// An element starts at or after the box's start, and ends by the box's end.
proof fn lemma_place(b: BoxAt, ix: Seq<int>, n: nat)
    requires
        sizes_ok(b),
        box_index(b, ix),
        n <= b.dims.len(),
    ensures
        0 <= place(b, ix, n) && place(b, ix, n) + b.element_bytes <= reach(b, n),
    decreases n,
{
    reveal(box_index);
    if n > 0 {
        lemma_place(b, ix, (n - 1) as nat);
        let (i, s) = (n - 1, step_of(b, n - 1));
        assert(s >= 0) by {
            reveal(sizes_ok);
        }
        assert(0 <= ix[i] <= b.dims[i] - 1);
        lemma_mul_inequality(0, ix[i], s);
        lemma_mul_inequality(ix[i], b.dims[i] - 1, s);
    }
}

/// **Box `k` from byte `off` of buffer `n` on has numbers, the driver may be asked for its sizes,
/// and every byte of it lies in that buffer.** The buffer has its size and its base (`buf_ready`),
/// as each buffer of a running plan has (`lemma_frame_params`).
pub proof fn lemma_box_in_buffer(
    f: FrameData,
    k: TensorBoxSpec,
    all: Seq<ArgData>,
    n: int,
    off: Linear,
    args: Args,
)
    requires
        params_in(args, f.params@) && buf_ready(args, f, n),
        box_inside(f, k, all, n, off),
    ensures
        eval_linear(args, Seq::empty(), off) matches Some(o) && box_at(
            k,
            numbers_of(args, all),
        ) matches Some(b) && sizes_ok(b) && box_bytes(
            addr_plus(args.base[BufferId(n as nat)], o),
            b,
        ).subset_of(buffer_bytes(args, f.den(), BufferId(n as nat))),
{
    reveal(box_inside);
    let b = box_at(k, numbers_of(args, all))->Some_0;
    let start = addr_plus(
        args.base[BufferId(n as nat)],
        eval_linear(args, Seq::empty(), off)->Some_0,
    );
    assert forall|x: Addr| #[trigger] box_bytes(start, b).contains(x) implies buffer_bytes(
        args,
        f.den(),
        BufferId(n as nat),
    ).contains(x) by {
        reveal(box_bytes);
        let ix = choose|ix: Seq<int>| #[trigger]
            box_index(b, ix) && start.offset + place(b, ix, b.dims.len()) <= x.offset < start.offset
                + place(b, ix, b.dims.len()) + b.element_bytes;
        lemma_place(b, ix, b.dims.len());
    }
}

/// The address that pointer `a` denotes under `args`: where its box starts.
// verus-lint: allow(no-new-open-spec): a buffer's base and one linear term
pub open spec fn box_start(args: Args, a: ArgData) -> Addr {
    addr_plus(
        args.base[BufferId(a->Ptr_buffer.0 as nat)],
        eval_linear(args, Seq::empty(), a->Ptr_offset.linear.den())->Some_0,
    )
}

// ---------------------------------------------------------------- What is known of a box at every
// size
/// What is known of the sizes of a box, and of the bytes from one element to the next along each.
pub(crate) struct Sides {
    /// Of the sizes.
    pub(crate) dims: Vec<StepFact>,
    /// Of the steps ([`step_of`]).
    pub(crate) steps: Vec<StepFact>,
}

/// It holds of `b`.
#[verifier::opaque]
pub(crate) open spec fn sides_say(x: Sides, b: BoxAt) -> bool {
    &&& b.dims.len() >= 1 && b.strides.len() == b.dims.len() - 1 && x.dims@.len() == b.dims.len()
        && x.steps@.len() == b.dims.len()
    &&& forall|i: int| 0 <= i < b.dims.len() ==> (#[trigger] x.dims@[i]).says(b.dims[i])
    &&& forall|i: int| 0 <= i < b.dims.len() ==> (#[trigger] x.steps@[i]).says(step_of(b, i))
}

/// **At every size of the plan the box has numbers, and `x` holds of them.**
#[verifier::opaque]
pub(crate) open spec fn sides_hold(
    f: FrameData,
    k: TensorBoxSpec,
    all: Seq<ArgData>,
    x: Sides,
) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (box_at(k, numbers_of(args, all)) matches Some(b)
            && sides_say(x, b))
}

/// The facts at the places `at`, after those of `out`.
fn append_named_facts(facts: &[StepFact], at: &[u32], out: &mut Vec<StepFact>) -> (r: bool)
    ensures
        r ==> names(at@, facts@.len()) && final(out)@.len() == old(out)@.len() + at@.len(),
        r ==> forall|i: int| 0 <= i < old(out)@.len() ==> final(out)@[i] == old(out)@[i],
        r ==> forall|i: int|
            0 <= i < at@.len() ==> final(out)@[old(out)@.len() + i]
                == facts@[#[trigger] at@[i] as int],
{
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len() && out@.len() == old(out)@.len() + i,
            forall|j: int| 0 <= j < i ==> (#[trigger] at@[j]) < facts@.len(),
            forall|j: int| 0 <= j < old(out)@.len() ==> out@[j] == old(out)@[j],
            forall|j: int|
                0 <= j < i ==> out@[old(out)@.len() + j] == facts@[#[trigger] at@[j] as int],
        decreases at@.len() - i,
    {
        if at[i] as usize >= facts.len() {
            return false;
        }
        out.push(facts[at[i] as usize]);
        i += 1;
    }
    proof {
        reveal(names);
    }
    true
}

/// What is known of box `k`.
fn compute_side_facts(f: &FrameData, k: &TensorBoxSpec, all: &[ArgData], steps: &mut u64) -> (r:
    Result<Sides, &'static str>)
    ensures
        r matches Ok(x) ==> sides_hold(*f, *k, all@, x) && 1 <= k.dims@.len() <= 5 && (
        k.element_bytes == 1 || k.element_bytes == 2 || k.element_bytes == 4) && x.dims@.len()
            == k.dims@.len() && x.steps@.len() == k.dims@.len(),
{
    if k.element_bytes != 1 && k.element_bytes != 2 && k.element_bytes != 4 {
        return Err(CAUSE_ELEMENT);
    }
    let rank = k.dims.len();
    if rank == 0 || rank > 5 || k.strides.len() != rank - 1 {
        return Err(CAUSE_RANK);
    }
    let facts = facts_of_steps(f, k.size_expressions.as_slice(), all, steps)?;
    let mut dims: Vec<StepFact> = Vec::new();
    let mut strides: Vec<StepFact> = Vec::new();
    strides.push(StepFact { lo: k.element_bytes, hi: k.element_bytes, divisor: 1 });
    if !append_named_facts(facts.as_slice(), k.dims.as_slice(), &mut dims) || !append_named_facts(
        facts.as_slice(),
        k.strides.as_slice(),
        &mut strides,
    ) {
        return Err(CAUSE_NO_STEP);
    }
    let x = Sides { dims, steps: strides };
    assert(sides_hold(*f, *k, all@, x)) by {
        reveal(sides_hold);
        reveal(facts_hold);
        assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (box_at(
            *k,
            numbers_of(args, all@),
        ) matches Some(b) && sides_say(x, b)) by {
            let got = steps_at(
                k.size_expressions@,
                numbers_of(args, all@),
                k.size_expressions@.len() as int,
            )->Some_0;
            reveal(all_say);
            reveal(names);
            let b = box_at(*k, numbers_of(args, all@))->Some_0;
            reveal(sides_say);
            assert forall|i: int| 0 <= i < b.dims.len() implies (#[trigger] x.dims@[i]).says(
                b.dims[i],
            ) by {
                assert(facts@[k.dims@[i] as int].says(got[k.dims@[i] as int] as int));
            }
            assert forall|i: int| 0 <= i < b.dims.len() implies (#[trigger] x.steps@[i]).says(
                step_of(b, i),
            ) by {
                if i > 0 {
                    let p = k.strides@[i - 1];
                    assert(x.steps@[1 + (i - 1)] == facts@[p as int]);
                    assert(facts@[p as int].says(got[p as int] as int));
                }
            }
        }
    }
    Ok(x)
}

// ---------------------------------------------------------------- Whether the driver may be asked
// for it
/// Stride `m` is the product of the size and the step before it, by the places that `k` names: the
/// box is packed there.
spec fn follows(k: TensorBoxSpec, m: int) -> bool {
    &&& 0 <= m < k.strides@.len() && m < k.dims@.len() && k.strides@[m] < k.size_expressions@.len()
    &&& k.size_expressions@[k.strides@[m] as int] matches SizeExpr::Times(p, q) && (p == k.dims@[m]
        && is_step(k, m, q) || q == k.dims@[m] && is_step(k, m, p))
}

/// Step `q` of `k` gives the bytes from one element to the next along size `m`.
spec fn is_step(k: TensorBoxSpec, m: int, q: u32) -> bool {
    if m == 0 {
        q < k.size_expressions@.len() && k.size_expressions@[q as int] == SizeExpr::Constant(
            k.element_bytes,
        )
    } else {
        q == k.strides@[m - 1]
    }
}

/// A stride that follows is that product.
proof fn lemma_follows(k: TensorBoxSpec, nums: Seq<Option<u64>>, m: int)
    requires
        box_at(k, nums) is Some,
        follows(k, m),
    ensures
        step_of(box_at(k, nums)->Some_0, m + 1) == step_of(box_at(k, nums)->Some_0, m) * box_at(
            k,
            nums,
        )->Some_0.dims[m],
{
    let b = box_at(k, nums)->Some_0;
    let p = k.strides@[m] as int;
    let (s, t) = (k.size_expressions@[p]->Times_0, k.size_expressions@[p]->Times_1);
    lemma_product(k.size_expressions@, nums, p, s, t);
    let q = if s == k.dims@[m] && is_step(k, m, t) {
        t
    } else {
        s
    };
    if m == 0 {
        lemma_fixed(k.size_expressions@, nums, q as int, k.element_bytes);
    }
    lemma_mul_is_commutative(step_of(b, m), b.dims[m]);
}

/// In a packed stretch each stride is at least the bytes of every size before it.
proof fn lemma_chain(k: TensorBoxSpec, nums: Seq<Option<u64>>, i: int, j: int)
    requires
        box_at(k, nums) matches Some(b) && b.element_bytes >= 0 && forall|m: int|
            0 <= m < b.dims.len() ==> #[trigger] b.dims[m] >= 1,
        0 <= i < j < k.dims@.len(),
        forall|m: int| i <= m < j ==> #[trigger] follows(k, m),
        step_of(box_at(k, nums)->Some_0, i) >= 0,
    ensures
        0 <= step_of(box_at(k, nums)->Some_0, i) * box_at(k, nums)->Some_0.dims[i] <= step_of(
            box_at(k, nums)->Some_0,
            j,
        ),
    decreases j - i,
{
    let b = box_at(k, nums)->Some_0;
    assert(follows(k, j - 1));
    lemma_follows(k, nums, j - 1);
    let s = step_of(b, j - 1);
    if j - 1 > i {
        lemma_chain(k, nums, i, j - 1);
        lemma_mul_inequality(1, b.dims[j - 1], s);
        lemma_mul_is_commutative(b.dims[j - 1], s);
    } else {
        lemma_mul_nonnegative(s, b.dims[i]);
    }
}

/// `follows`.
fn check_stride_follows(k: &TensorBoxSpec, m: usize) -> (r: bool)
    ensures
        r ==> follows(*k, m as int),
{
    if m >= k.strides.len() || m >= k.dims.len() || k.strides[m] as usize
        >= k.size_expressions.len() {
        return false;
    }
    let SizeExpr::Times(p, q) = k.size_expressions[k.strides[m] as usize] else {
        return false;
    };
    let d = k.dims[m];
    (p == d && check_is_stride_step(k, m, q)) || (q == d && check_is_stride_step(k, m, p))
}

/// `is_step`.
fn check_is_stride_step(k: &TensorBoxSpec, m: usize, q: u32) -> (r: bool)
    requires
        m < k.strides@.len(),
    ensures
        r ==> is_step(*k, m as int, q),
{
    if m > 0 {
        return q == k.strides[m - 1];
    }
    if q as usize >= k.size_expressions.len() {
        return false;
    }
    match k.size_expressions[q as usize] {
        SizeExpr::Constant(n) => n == k.element_bytes,
        _ => false,
    }
}

/// Whether sizes `i` and `j` are apart at every size of the plan: one is 1, all of one lies before
/// the next element of the other, or the box is packed from the one to the other.
fn check_elements_apart(k: &TensorBoxSpec, x: &Sides, i: usize, j: usize) -> (r: bool)
    requires
        i < j < k.dims@.len(),
        x.dims@.len() == k.dims@.len() && x.steps@.len() == k.dims@.len(),
    ensures
        r ==> forall|nums: Seq<Option<u64>>|
            (#[trigger] box_at(*k, nums) matches Some(b) && sides_say(*x, b) && forall|m: int|
                0 <= m < b.dims.len() ==> #[trigger] b.dims[m] >= 1) ==> apart(
                box_at(*k, nums)->Some_0,
                i as int,
                j as int,
            ),
{
    proof {
        reveal(sides_say);
    }
    let (d, s) = (&x.dims, &x.steps);
    if d[i].hi <= 1 || d[j].hi <= 1 {
        assert forall|nums: Seq<Option<u64>>| #[trigger]
            box_at(*k, nums) matches Some(b) && sides_say(*x, b) implies apart(
            box_at(*k, nums)->Some_0,
            i as int,
            j as int,
        ) by {
            let b = box_at(*k, nums)->Some_0;
            assert(x.dims@[i as int].says(b.dims[i as int]) && x.dims@[j as int].says(
                b.dims[j as int],
            ));
        }
        return true;
    }
    if check_product_at_most(&s[i], &d[i], &s[j]) || check_product_at_most(&s[j], &d[j], &s[i]) {
        assert forall|nums: Seq<Option<u64>>| #[trigger]
            box_at(*k, nums) matches Some(b) && sides_say(*x, b) implies apart(
            box_at(*k, nums)->Some_0,
            i as int,
            j as int,
        ) by {
            let b = box_at(*k, nums)->Some_0;
            assert(x.dims@[i as int].says(b.dims[i as int]) && x.dims@[j as int].says(
                b.dims[j as int],
            ));
            assert(x.steps@[i as int].says(step_of(b, i as int)) && x.steps@[j as int].says(
                step_of(b, j as int),
            ));
        }
        return true;
    }
    let mut m = i;
    while m < j
        invariant
            i <= m <= j,
            forall|t: int| i <= t < m ==> #[trigger] follows(*k, t),
        decreases j - m,
    {
        if !check_stride_follows(k, m) {
            return false;
        }
        m += 1;
    }
    assert forall|nums: Seq<Option<u64>>|
        (#[trigger] box_at(*k, nums) matches Some(b) && sides_say(*x, b) && forall|m: int|
            0 <= m < b.dims.len() ==> #[trigger] b.dims[m] >= 1) implies apart(
        box_at(*k, nums)->Some_0,
        i as int,
        j as int,
    ) by {
        let b = box_at(*k, nums)->Some_0;
        assert(x.steps@[i as int].says(step_of(b, i as int)));
        assert(x.steps@[0].says(step_of(b, 0)));
        lemma_chain(*k, nums, i as int, j as int);
    }
    true
}

/// Whether a size of `d` elements, `s` bytes each, always ends by the next element `t` bytes on.
fn check_product_at_most(s: &StepFact, d: &StepFact, t: &StepFact) -> (r: bool)
    ensures
        r ==> forall|a: int, n: int, c: int| #[trigger]
            s.says(a) && #[trigger] d.says(n) && #[trigger] t.says(c) ==> a * n <= c,
{
    match s.hi.checked_mul(d.hi) {
        Some(p) => {
            assert forall|a: int, n: int, c: int| #[trigger]
                s.says(a) && #[trigger] d.says(n) && #[trigger] t.says(c) && p <= t.lo implies a * n
                <= c by {
                lemma_mul_upper_bound(a, s.hi as int, n, d.hi as int);
            }
            p <= t.lo
        },
        None => false,
    }
}

/// Why the driver may not be asked for box `k` at some size of the plan.
fn check_sizes_ok(k: &TensorBoxSpec, x: &Sides) -> (r: Result<(), &'static str>)
    requires
        1 <= k.dims@.len() <= 5 && (k.element_bytes == 1 || k.element_bytes == 2 || k.element_bytes
            == 4),
        x.dims@.len() == k.dims@.len() && x.steps@.len() == k.dims@.len(),
    ensures
        r is Ok ==> forall|i: int| 0 <= i < x.dims@.len() ==> (#[trigger] x.dims@[i]).lo >= 1,
        r is Ok ==> forall|nums: Seq<Option<u64>>|
            (#[trigger] box_at(*k, nums) matches Some(b) && sides_say(*x, b)) ==> sizes_ok(
                box_at(*k, nums)->Some_0,
            ),
{
    let rank = k.dims.len();
    let mut i: usize = 0;
    while i < rank
        invariant
            i <= rank == k.dims@.len() == x.dims@.len() == x.steps@.len(),
            forall|m: int|
                0 <= m < i ==> #[trigger] x.dims@[m].lo >= 1 && x.dims@[m].hi <= 0x8000_0000,
            forall|m: int|
                0 < m < i ==> #[trigger] x.steps@[m].hi < 0x100_0000_0000 && x.steps@[m].divisor
                    == 16,
            forall|m: int| 0 < m < i ==> x.dims@[m].hi <= 1 || #[trigger] x.steps@[m].lo > 0,
        decreases rank - i,
    {
        let (d, s) = (&x.dims[i], &x.steps[i]);
        if d.lo < 1 || d.hi > 0x8000_0000 {
            return Err(CAUSE_SIZE);
        }
        if i > 0 && (s.hi >= 0x100_0000_0000 || s.divisor != 16) {
            return Err(CAUSE_STRIDE);
        }
        if i > 0 && d.hi > 1 && s.lo == 0 {
            return Err(CAUSE_OVERLAP);
        }
        i += 1;
    }
    let mut j: usize = 1;
    while j < rank
        invariant
            1 <= j,
            1 <= rank == k.dims@.len() == x.dims@.len() == x.steps@.len(),
            forall|a: int, c: int, nums: Seq<Option<u64>>|
                0 <= a < c < j && c < rank && (#[trigger] box_at(*k, nums) matches Some(b)
                    && sides_say(*x, b) && forall|m: int|
                    0 <= m < b.dims.len() ==> #[trigger] b.dims[m] >= 1) ==> #[trigger] apart(
                    box_at(*k, nums)->Some_0,
                    a,
                    c,
                ),
        decreases rank - j,
    {
        let mut a: usize = 0;
        while a < j
            invariant
                a <= j < rank,
                rank == k.dims@.len() == x.dims@.len() == x.steps@.len(),
                forall|c: int, nums: Seq<Option<u64>>|
                    0 <= c < a && (#[trigger] box_at(*k, nums) matches Some(b) && sides_say(*x, b)
                        && forall|m: int| 0 <= m < b.dims.len() ==> #[trigger] b.dims[m] >= 1)
                        ==> #[trigger] apart(box_at(*k, nums)->Some_0, c, j as int),
            decreases j - a,
        {
            if !check_elements_apart(k, x, a, j) {
                return Err(CAUSE_OVERLAP);
            }
            a += 1;
        }
        j += 1;
    }
    assert forall|nums: Seq<Option<u64>>|
        (#[trigger] box_at(*k, nums) matches Some(b) && sides_say(*x, b)) implies sizes_ok(
        box_at(*k, nums)->Some_0,
    ) by {
        let b = box_at(*k, nums)->Some_0;
        reveal(sides_say);
        assert forall|m: int| 0 <= m < b.dims.len() implies 1 <= #[trigger] b.dims[m]
            <= 0x8000_0000 by {
            assert(x.dims@[m].says(b.dims[m]));
        }
        assert forall|m: int| 0 <= m < b.strides.len() implies 0 <= #[trigger] b.strides[m]
            < 0x100_0000_0000 && b.strides[m] % 16 == 0 by {
            assert(x.steps@[m + 1].says(step_of(b, m + 1)));
        }
        assert forall|m: int| 0 < m < b.dims.len() && b.dims[m] > 1 implies #[trigger] step_of(b, m)
            > 0 by {
            assert(x.steps@[m].says(step_of(b, m)) && x.dims@[m].says(b.dims[m]));
        }
        reveal(sizes_ok);
    }
    Ok(())
}

// ---------------------------------------------------------------- Whether it stays in its buffer
/// The most bytes that the box reaches from its start, at any size of the plan.
fn find_reach_bound(x: &Sides) -> (r: Option<u64>)
    requires
        x.dims@.len() == x.steps@.len(),
        x.dims@.len() >= 1,
        forall|i: int| 0 <= i < x.dims@.len() ==> (#[trigger] x.dims@[i]).lo >= 1,
    ensures
        r matches Some(t) ==> forall|b: BoxAt| #[trigger]
            sides_say(*x, b) ==> reach(b, b.dims.len()) <= t,
{
    let mut most: u64 = x.steps[0].hi;
    let mut i: usize = 0;
    proof {
        reveal(sides_say);
        assert forall|b: BoxAt| #[trigger] sides_say(*x, b) implies reach(b, 0) <= most by {
            assert(x.steps@[0].says(step_of(b, 0)));
        }
    }
    while i < x.dims.len()
        invariant
            i <= x.dims@.len() == x.steps@.len(),
            forall|m: int| 0 <= m < x.dims@.len() ==> (#[trigger] x.dims@[m]).lo >= 1,
            forall|b: BoxAt| #[trigger] sides_say(*x, b) ==> reach(b, i as nat) <= most,
        decreases x.dims@.len() - i,
    {
        if x.dims[i].hi == 0 {
            return None;
        }
        most = most.checked_add((x.dims[i].hi - 1).checked_mul(x.steps[i].hi)?)?;
        assert forall|b: BoxAt| #[trigger] sides_say(*x, b) implies reach(b, (i + 1) as nat)
            <= most by {
            reveal(sides_say);
            assert(x.dims@[i as int].says(b.dims[i as int]) && x.steps@[i as int].says(
                step_of(b, i as int),
            ));
            lemma_mul_upper_bound(
                b.dims[i as int] - 1,
                x.dims@[i as int].hi - 1,
                step_of(b, i as int),
                x.steps@[i as int].hi as int,
            );
        }
        i += 1;
    }
    proof {
        reveal(sides_say);
    }
    Some(most)
}

/// **Why box `k` is not shown to lie in buffer `n` from byte `off` on, or what is known of it.**
/// Every step grows with the numbers that it takes, so the box reaches farthest at the largest of
/// each.
fn check_box_inside(
    f: &FrameData,
    k: &TensorBoxSpec,
    all: &[ArgData],
    n: u64,
    off: &LinearData,
    steps: &mut u64,
) -> (r: Result<Sides, SlotRefused>)
    ensures
        r matches Ok(x) ==> n < f.buffers@.len() && box_inside(*f, *k, all@, n as int, off.den())
            && sides_hold(*f, *k, all@, x) && x.dims@.len() == k.dims@.len() && x.steps@.len()
            == k.dims@.len(),
{
    let x = match compute_side_facts(f, k, all, steps) {
        Ok(x) => x,
        Err(cause) => return Err((cause, None)),
    };
    if let Err(cause) = check_sizes_ok(k, &x) {
        return Err((cause, None));
    }
    let Some(most) = find_reach_bound(&x) else {
        return Err((CAUSE_WRAPS, None));
    };
    let none: Vec<LinearData> = Vec::new();
    if n >= f.buffers.len() as u64 || !check_range_in_buffer(f, n, off, &none, 1, 0, steps) {
        return Err((CAUSE_BOX_START, None));
    }
    if !check_range_in_buffer(f, n, off, &none, 1, most, steps) {
        return Err(
            (
                CAUSE_BOX_END,
                if most <= i64::MAX as u64 {
                    Some(most as i64)
                } else {
                    None
                },
            ),
        );
    }
    proof {
        reveal(box_inside);
        reveal(sides_hold);
        reveal(fits);
        assert forall|args: Args| #[trigger]
            params_in(args, f.params@) && size_of(
                args,
                f.den(),
                BufferId(n as nat),
            ) is Some implies (box_at(*k, numbers_of(args, all@)) matches Some(b) && sizes_ok(b)
            && (eval_linear(args, Seq::empty(), off.den()) matches Some(o) && 0 <= o && o + reach(
            b,
            b.dims.len(),
        ) <= size_of(args, f.den(), BufferId(n as nat))->Some_0)) by {
            let b = box_at(*k, numbers_of(args, all@))->Some_0;
            assert(sides_say(x, b));
            assert(at_box(args, Seq::empty(), linears_den(none@)));
        }
    }
    Ok(x)
}

/// `box_read`.
fn check_box_read(e: &EventData, b: u64, steps: &mut u64) -> (r: bool)
    ensures
        r ==> box_read(*e, BufferId(b as nat)),
{
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len(),
        decreases e.reads@.len() - i,
    {
        let cells = &e.reads[i].cells;
        let mut c: usize = 0;
        while c < cells.len()
            invariant
                i < e.reads@.len() && cells == &e.reads@[i as int].cells,
                c <= cells@.len(),
            decreases cells@.len() - c,
        {
            coral_graph_ir::steps::count(steps, 1);
            if cells[c].buffer.0 == b {
                proof {
                    reveal(box_read);
                    assert(cells_den(e.reads@[i as int].cells@)[c as int]
                        == cells@[c as int].den());
                }
                return true;
            }
            c += 1;
        }
        i += 1;
    }
    false
}

/// **Why box `i` of `boxes` may not start at `a`**, one of the arguments `all` of a launch of `e`.
pub(crate) fn check_box_argument(
    f: &FrameData,
    boxes: &[TensorBoxSpec],
    i: usize,
    e: &EventData,
    all: &[ArgData],
    a: &ArgData,
    steps: &mut u64,
) -> (r: Result<(), SlotRefused>)
    ensures
        r is Ok ==> box_takes(*f, boxes@, i as int, *e, all@, *a),
{
    if i >= boxes.len() {
        return Err((CAUSE_BOXES, None));
    }
    let k = &boxes[i];
    let ArgData::Ptr { buffer: b, offset: o } = a else {
        return Err((CAUSE_BOX_POINTER, None));
    };
    if !o.words.is_empty() {
        return Err((CAUSE_BOX_POINTER, None));
    }
    let x = check_box_inside(f, k, all, b.0, &o.linear, steps)?;
    if k.written {
        let p = Placed {
            frame: f,
            spec: k,
            arguments: all,
            facts: &x,
            buffer: b.0,
            offset: &o.linear,
            folded: false,
        };
        if !check_box_written(&p, e, steps) && !check_folded_box_written(&p, e, steps)
            && !check_box_written_in_parts(&p, e, steps) {
            return Err((CAUSE_BOX_UNWRITTEN, None));
        }
    } else if !check_box_read(e, b.0, steps) {
        return Err((CAUSE_BOX_UNREAD, None));
    }
    proof {
        reveal(box_takes);
    }
    Ok(())
}

} // verus!
