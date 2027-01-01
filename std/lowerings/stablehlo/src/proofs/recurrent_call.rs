//! **What is believed of a pinned kernel that does a recurrent layer's step**, the convolution and
//! the memory of its heads for each row of each request, by the operators' own exact values.
//! Nothing is proved here of a kernel; the check of a module rests on them (`calls_keep`).
//!
//! The kernel takes the rows, the two gates, the inputs that each request kept, the store of
//! memories, the weights and the tables. It gives the inputs that each request keeps now, the store
//! in its own place, and what each row reads of the memory.
//!
//! **Four parts, each a hypothesis that is proved of no kernel**, and never an assumption in code:
//! - `kernel_keeps_the_other_memories`, in both readings: a memory that no request with rows leaves
//!   its state in comes back to the bit. Bytes rest on this one alone.
//! - `kernel_moves_the_inputs`: of the inputs that a request keeps, one that it had before is the
//!   same integer, in both readings, and one of a row holds that row's number, if it is known; so
//!   of those the reading that knows no float says nothing.
//! - `kernel_leaves_the_memories`, over the exact reals: a request's memory behind its last row is
//!   what the operators make of its rows, one after another.
//! - `kernel_reads_the_memories`, over the exact reals: each row reads its request's memory as it
//!   is behind that row.
//!
//! The last two speak of a request only if all numbers of the request are known, those of its later
//! rows among them: rows of one request are computed together, and a value that is no number may
//! spoil an earlier row. They ask nothing of other requests' numbers.
//!
//! **A number below the smallest normal one may be 0 on a chip**, in a kept input and in a memory.
//! That is rounding, as at every operator here.
//!
//! **Believed of the texts whose digests are listed, and of no other kernel** (`is_believed`). None
//! is listed, so nothing is believed of any.
//!
//! What all may rest on are the contract's facts about its tables (`tables_right`). That a unit
//! which one request leaves its state in is no other request's, neither to leave nor to start from,
//! is needed.
#[cfg(verus_keep_ghost)]
use crate::calls::{
    believed::{is_believed, BELIEVED_EPSILON},
    PinnedCall, PinnedKernel,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::rows::real_of;
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::{
    conv::{conv_shift_exact, conv_step_exact},
    delta::{gated_delta_exact, gated_delta_read_exact},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The call
/// The sizes of such a kernel.
pub ghost struct StepKernelSizes {
    /// The rows that it takes.
    pub rows: int,
    /// The requests that its tables speak of.
    pub requests: int,
    /// The memories of the store.
    pub units: int,
    /// Heads of queries and of keys.
    pub key_heads: int,
    /// Heads of values: each has a matrix.
    pub value_heads: int,
    /// Numbers of a query or key head.
    pub key: int,
    /// Numbers of a value head.
    pub value: int,
    /// Inputs of each channel that a request keeps.
    pub taps: int,
    /// What is added under the root of a length, as a quotient.
    pub epsilon: (int, int),
}

impl StepKernelSizes {
    /// The channels: the queries, the keys, then the values.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn channels(self) -> int {
        2 * (self.key_heads * self.key) + self.value_heads * self.value
    }

    /// The numbers of one head's matrix.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn matrix(self) -> int {
        self.value * self.key
    }

    /// The words of `coral/conv-shift`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn shift_words(self) -> Seq<nat> {
        seq![self.channels() as nat, self.taps as nat]
    }

    /// The words of `coral/conv-step`. The last is the format that a result is rounded to; the
    /// exact value does not read it.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn conv_words(self) -> Seq<nat> {
        self.shift_words().push(0)
    }

    /// The words of `coral/gated-delta`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn delta_words(self) -> Seq<nat> {
        seq![
            self.key_heads as nat,
            self.value_heads as nat,
            self.key as nat,
            self.value as nat,
            self.epsilon.0 as nat,
            self.epsilon.1 as nat,
        ]
    }

    /// The words of `coral/gated-delta-read`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn read_words(self) -> Seq<nat> {
        self.delta_words().push(0)
    }
}

/// What one chip gives the kernel, in the kernel's order: the rows `[rows, channels]`; the write
/// gate and the forget gate `[rows, value_heads]`; the kept inputs `[requests, taps, channels]` and
/// the memories `[units, value_heads, value, key]`, both integers; the convolution's weight
/// `[channels, taps + 1]`; the logarithm of the rate of forgetting and its bias `[value_heads]`;
/// and the tables `from`, `to`, `has` `[requests]` and `starts` `[requests + 1]`.
pub ghost struct RecurrentCall {
    /// The kernel's sizes.
    pub z: StepKernelSizes,
    /// The operands.
    pub xs: Seq<HloValue>,
    /// The chip.
    pub chip: int,
}

impl RecurrentCall {
    /// An element of an operand, on the chip.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn element(self, operand: int, i: HloIndex) -> HloNum {
        (self.xs[operand].at)(self.chip, i)
    }

    /// Element `[i, j]` of an operand of two dimensions.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn at2(self, operand: int, i: int, j: int) -> HloNum {
        self.element(operand, seq![i, j])
    }

    /// Element `i` of an operand of one.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn at1(self, operand: int, i: int) -> HloNum {
        self.element(operand, seq![i])
    }

    /// Word `r` of a table.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn entry(self, operand: int, r: int) -> int {
        self.at1(operand, r)->Int_0
    }

    /// The unit that request `r` starts from.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn from(self, r: int) -> int {
        self.entry(8, r)
    }

    /// The unit that request `r` leaves its state in; 0 is nobody's.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn to(self, r: int) -> int {
        self.entry(9, r)
    }

    /// Request `r` has a state from before.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn has(self, r: int) -> bool {
        self.entry(10, r) == 1
    }

    /// The first row of request `r`; its rows end where the next one's begin.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn start(self, r: int) -> int {
        self.entry(11, r)
    }

    /// How many rows request `r` has in this step.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn own(self, r: int) -> int {
        self.start(r + 1) - self.start(r)
    }

    /// Request `r` has a row in this step.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn runs(self, r: int) -> bool {
        0 <= r < self.z.requests && 0 < self.own(r)
    }

    /// Row `t` is one of request `r`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn is_row_of(self, t: int, r: int) -> bool {
        0 <= r < self.z.requests && self.start(r) <= t < self.start(r + 1)
    }

    // ------------------------------------------------------------ What the kernel may rest on
    /// The tables are integers.
    #[verifier::opaque]
    pub open spec fn tables_known(self) -> bool {
        forall|table: int, i: HloIndex|
            8 <= table < 12 && inside(self.xs[table].ty.shape, i) ==> (#[trigger] self.element(
                table,
                i,
            )) is Int
    }

    /// `run_starts` of the contract: the first `served` requests have the `live` rows between them,
    /// one behind the other, each at least one; the others have none.
    #[verifier::opaque]
    pub open spec fn rows_by_request(self, live: int, served: int) -> bool {
        &&& self.start(0) == 0 && self.start(served) == live && self.start(self.z.requests) == live
        &&& 0 < live <= self.z.rows && 0 < served <= self.z.requests
        &&& forall|r: int|
            0 <= r < self.z.requests ==> 0 <= #[trigger] self.start(r) <= self.start(r + 1)
        &&& forall|r: int| 0 <= r < served ==> #[trigger] self.start(r) < self.start(r + 1)
    }

    /// `written_rows` and `rows_started_from` of the contract: units of the store, not the first
    /// one; none is left a state by two requests; none that one starts from is left a state by
    /// another. A request past the served ones names unit 0.
    #[verifier::opaque]
    pub open spec fn units_right(self, served: int) -> bool {
        &&& forall|r: int|
            0 <= r < self.z.requests ==> 0 <= #[trigger] self.from(r) < self.z.units && 0
                <= self.to(r) < self.z.units && 0 <= self.entry(10, r) <= 1
        &&& forall|r: int| 0 <= r < served ==> 1 <= #[trigger] self.from(r) && 1 <= self.to(r)
        &&& forall|r: int|
            served <= r < self.z.requests ==> #[trigger] self.from(r) == 0 && self.to(r) == 0
        &&& forall|r: int, q: int|
            0 <= r < served && 0 <= q < served && r != q ==> #[trigger] self.to(r)
                != #[trigger] self.to(q)
        &&& forall|r: int, q: int|
            0 <= r < served && 0 <= q < served && r != q ==> #[trigger] self.to(r)
                != #[trigger] self.from(q)
    }

    /// **What the kernel may rest on**: the contract's facts about the tables.
    #[verifier::opaque]
    pub open spec fn tables_right(self, live: int, served: int) -> bool {
        self.tables_known() && self.rows_by_request(live, served) && self.units_right(served)
    }

    // ------------------------------------------------------------ The numbers of a request
    /// Number `x` of row `t`: channel `x`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn row(self, t: int) -> Tensor {
        Seq::new(self.z.channels() as nat, |x: int| real_of(self.at2(0, t, x)))
    }

    /// Row `t`'s numbers for the write gate (operand 1) or the forget gate (2), one a value head.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn gate(self, operand: int, t: int) -> Tensor {
        Seq::new(self.z.value_heads as nat, |h: int| real_of(self.at2(operand, t, h)))
    }

    /// The convolution's weight, for each channel the oldest input's first.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn weight(self) -> Tensor {
        let some = self.z.taps + 1;
        Seq::new(
            (self.z.channels() * some) as nat,
            |x: int| real_of(self.at2(5, x / some, x % some)),
        )
    }

    /// The logarithm of the rate of forgetting (operand 6) or its bias (7), one a value head.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn of_heads(self, operand: int) -> Tensor {
        Seq::new(self.z.value_heads as nat, |h: int| real_of(self.at1(operand, h)))
    }

    /// Number `x` of the inputs that request `r` had kept, the oldest input first: the bits of a
    /// bf16.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn kept(self, w: RunStart, r: int, x: int) -> HloNum {
        let wide = self.z.channels();
        rebitten(
            w.decode,
            self.element(3, seq![r, x / wide, x % wide]),
            Element::U16,
            Element::Bf16,
        )
    }

    /// The place of number `x` of the memory in unit `u`: a head by value, then by key.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn place(self, u: int, x: int) -> HloIndex {
        let in_head = x % self.z.matrix();
        seq![u, x / self.z.matrix(), in_head / self.z.key, in_head % self.z.key]
    }

    /// Number `x` of the memory that request `r` starts from: the bits of an f32.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn memory(self, w: RunStart, r: int, x: int) -> HloNum {
        rebitten(w.decode, self.element(4, self.place(self.from(r), x)), Element::U32, Element::F32)
    }

    /// How many numbers a request keeps of its inputs.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn kept_numbers(self) -> int {
        self.z.taps * self.z.channels()
    }

    /// How many numbers a memory has.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn memory_numbers(self) -> int {
        self.z.value_heads * self.z.matrix()
    }

    /// The weights are numbers.
    #[verifier::opaque]
    pub open spec fn weights_known(self) -> bool {
        &&& forall|c: int, k: int|
            0 <= c < self.z.channels() && 0 <= k <= self.z.taps ==> (#[trigger] self.at2(
                5,
                c,
                k,
            )) is Real
        &&& forall|operand: int, h: int|
            6 <= operand < 8 && 0 <= h < self.z.value_heads ==> (#[trigger] self.at1(
                operand,
                h,
            )) is Real
    }

    /// **All that the kernel computes request `r`'s rows from are numbers**: each of its rows and
    /// gates, and its state from before, if it has one. Of what stands in that state's place where
    /// it has none, nothing is asked.
    #[verifier::opaque]
    pub open spec fn request_whole(self, w: RunStart, r: int) -> bool {
        &&& self.weights_known()
        &&& forall|t: int, x: int|
            self.is_row_of(t, r) && 0 <= x < self.z.channels() ==> (#[trigger] self.at2(
                0,
                t,
                x,
            )) is Real
        &&& forall|operand: int, t: int, h: int|
            1 <= operand < 3 && self.is_row_of(t, r) && 0 <= h < self.z.value_heads ==> (
            #[trigger] self.at2(operand, t, h)) is Real
        &&& self.has(r) ==> forall|x: int|
            0 <= x < self.kept_numbers() ==> (#[trigger] self.kept(w, r, x)) is Real
        &&& self.has(r) ==> forall|x: int|
            0 <= x < self.memory_numbers() ==> (#[trigger] self.memory(w, r, x)) is Real
    }

    // ------------------------------------------------------------ Row after row
    /// The inputs that request `r` keeps behind its first `n` rows; behind none those that it had,
    /// or nothing, which the operators take for zeros.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn inputs_after(self, w: RunStart, r: int, n: nat) -> Seq<Tensor>
        decreases n,
    {
        if n > 0 {
            let before = self.inputs_after(w, r, (n - 1) as nat);
            let own = seq![self.row(self.start(r) + n - 1)];
            seq![conv_shift_exact(self.z.shift_words(), seq![before, own])->0]
        } else if self.has(r) {
            seq![Seq::new(self.kept_numbers() as nat, |x: int| real_of(self.kept(w, r, x)))]
        } else {
            Seq::empty()
        }
    }

    /// What the convolution makes of request `r`'s row number `n`: its queries, keys and values.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn mixed(self, w: RunStart, r: int, n: nat) -> Tensor {
        let own = seq![self.row(self.start(r) + n)];
        conv_step_exact(
            self.z.conv_words(),
            seq![self.inputs_after(w, r, n), own, seq![self.weight()]],
        )->0
    }

    /// The memory of request `r` behind its first `n` rows, as [`RecurrentCall::inputs_after`].
    #[verifier::opaque]
    pub open spec fn memory_after(self, w: RunStart, r: int, n: nat) -> Seq<Tensor>
        decreases n,
    {
        if n > 0 {
            let (last, t) = ((n - 1) as nat, self.start(r) + n - 1);
            seq![
                gated_delta_exact(
                    self.z.delta_words(),
                    seq![
                        self.memory_after(w, r, last),
                        seq![self.mixed(w, r, last)],
                        seq![self.gate(1, t)],
                        seq![self.gate(2, t)],
                        seq![self.of_heads(6)],
                        seq![self.of_heads(7)],
                    ],
                )->0,
            ]
        } else if self.has(r) {
            seq![Seq::new(self.memory_numbers() as nat, |x: int| real_of(self.memory(w, r, x)))]
        } else {
            Seq::empty()
        }
    }

    /// **What row number `n` of request `r` reads**: of the memory as it is behind that row.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn read(self, w: RunStart, r: int, n: nat) -> Tensor {
        gated_delta_read_exact(
            self.z.read_words(),
            seq![self.memory_after(w, r, n + 1), seq![self.mixed(w, r, n)]],
        )->0
    }

    // ------------------------------------------------------------ What the kernel gives
    /// Element `i` of its result `n`: 0 the kept inputs, 1 the memories, 2 what the rows read.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn given(self, w: RunStart, k: PinnedKernel, n: int, i: HloIndex) -> HloNum {
        (w.kernels)(k, self.xs, n)(self.chip, i)
    }

    /// Channel `c` of input `p` of those that request `r` keeps now.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn kept_now(
        self,
        w: RunStart,
        k: PinnedKernel,
        r: int,
        p: int,
        c: int,
    ) -> HloNum {
        self.given(w, k, 0, seq![r, p, c])
    }

    /// Number `e` of what row `t` reads.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn read_now(self, w: RunStart, k: PinnedKernel, t: int, e: int) -> HloNum {
        self.given(w, k, 2, seq![t, e])
    }

    /// The operands are of the types that the pinned call has.
    #[verifier::opaque]
    pub open spec fn typed(self, call: PinnedCall) -> bool {
        &&& self.xs.len() == call.inputs@.len()
        &&& forall|i: int|
            0 <= i < self.xs.len() ==> (#[trigger] self.xs[i]).ty == call.inputs@[i].spec()
    }
}

/// **The kernel is one of the listed ones for a recurrent layer's step**, by the digest of its
/// text; it takes the arrays of these sizes, and the call and the operators say the epsilon that
/// those texts have (`BELIEVED_EPSILON`), which no type shows. So nothing is ever believed of
/// another kernel, whatever its role and its operands are.
#[verifier::opaque]
pub open spec fn is_recurrent(call: PinnedCall, z: StepKernelSizes) -> bool {
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let elements = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().element);
    &&& call.role is RecurrentStep && is_believed(call.sha256@)
    &&& 0 < z.key_heads && 0 < z.value_heads && z.value_heads % z.key_heads == 0
    &&& 0 < z.key && 0 < z.value && 0 < z.taps && 0 < z.epsilon.0 && 0 < z.epsilon.1
    &&& shapes == seq![
        seq![z.rows, z.channels()],
        seq![z.rows, z.value_heads],
        seq![z.rows, z.value_heads],
        seq![z.requests, z.taps, z.channels()],
        seq![z.units, z.value_heads, z.value, z.key],
        seq![z.channels(), z.taps + 1],
        seq![z.value_heads],
        seq![z.value_heads],
        seq![z.requests],
        seq![z.requests],
        seq![z.requests],
        seq![z.requests + 1],
    ]
    &&& elements == seq![
        Element::Bf16,
        Element::Bf16,
        Element::Bf16,
        Element::U16,
        Element::U32,
        Element::Bf16,
        Element::Bf16,
        Element::Bf16,
        Element::I32,
        Element::I32,
        Element::I32,
        Element::I32,
    ]
    &&& call.constants@.len() == 1 && call.constants@[0].0@ == "epsilon"@
    &&& call.constants@[0].1 == BELIEVED_EPSILON.0 && call.constants@[0].2 == BELIEVED_EPSILON.1
    &&& z.epsilon == (BELIEVED_EPSILON.0 as int, BELIEVED_EPSILON.1 as int)
}

// ---------------------------------------------------------------- What is believed
/// What is asked before anything is said: the call is the kernel's, on a chip of the run, with
/// operands of its types and tables as the contract asks.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn may_step(
    x: RecurrentCall,
    w: RunStart,
    call: PinnedCall,
    live: int,
    served: int,
) -> bool {
    &&& is_recurrent(call, x.z) && x.typed(call) && 0 <= x.chip < w.chips
    &&& x.tables_right(live, served)
}

/// **The part that the bytes of a launch rest on**: an element of a memory that no request with
/// rows leaves its state in is the one that was there, to the bit.
#[verifier::opaque]
pub open spec fn kernel_keeps_the_other_memories(w: RunStart, call: PinnedCall) -> bool {
    forall|x: RecurrentCall, live: int, served: int, i: HloIndex|
        #![trigger x.tables_right(live, served), x.given(w, call.kernel(), 1, i)]
        may_step(x, w, call, live, served) && inside(x.xs[4].ty.shape, i) && (forall|r: int|
         #[trigger]
            x.runs(r) ==> x.to(r) != i[0]) ==> x.given(w, call.kernel(), 1, i) == x.element(4, i)
}

/// **The part about the inputs that a request with rows keeps.** Input `p` of them, the oldest
/// first, is input `p + own(r)` of those that it had and of its rows put together. One that it had
/// is the same integer; one of a row holds, read as a bf16, that row's number, if it is known.
///
/// Where the request had no state, the kernel writes the pattern 0, which is the number 0 of a
/// bf16. So over the exact reals the input holds that number; what the integer 0 is read as nobody
/// says. It is said where the request's first row has a number there, so of every whole request.
/// Else nothing could be said by `known_of`: a result that is no integer is said only where an
/// operand holds such a number. Without numbers nothing is said: a kernel gives one result for one
/// list of operands, whichever reading they stand in, so it cannot be asked for the integer 0
/// there.
#[verifier::opaque]
pub open spec fn kernel_moves_the_inputs(w: RunStart, call: PinnedCall) -> bool {
    forall|x: RecurrentCall, live: int, served: int, r: int, p: int, c: int|
        #![trigger x.tables_right(live, served), x.kept_now(w, call.kernel(), r, p, c)]
        may_step(x, w, call, live, served) && x.runs(r) && 0 <= p < x.z.taps && 0 <= c
            < x.z.channels() ==> {
            let (new, at) = (x.kept_now(w, call.kernel(), r, p, c), p + x.own(r));
            if at >= x.z.taps {
                x.at2(0, x.start(r) + at - x.z.taps, c) matches HloNum::Real(n) ==> new
                    == HloNum::Held(Element::Bf16, n)
            } else if x.has(r) {
                new == x.element(3, seq![r, at, c])
            } else {
                w.exact && x.at2(0, x.start(r), c) is Real ==> new == HloNum::Held(
                    Element::Bf16,
                    0real,
                )
            }
        }
}

/// **The part about the memories**: over the exact reals, the unit that a request with rows leaves
/// its state in holds, read as f32, its memory behind its last row.
#[verifier::opaque]
pub open spec fn kernel_leaves_the_memories(w: RunStart, call: PinnedCall) -> bool {
    forall|x: RecurrentCall, live: int, served: int, r: int, n: int|
        #![trigger x.tables_right(live, served), x.given(w, call.kernel(), 1, x.place(x.to(r), n))]
        w.exact && may_step(x, w, call, live, served) && x.runs(r) && x.request_whole(w, r) && 0
            <= n < x.memory_numbers() ==> x.given(w, call.kernel(), 1, x.place(x.to(r), n))
            == HloNum::Held(Element::F32, x.memory_after(w, r, x.own(r) as nat)[0][n])
}

/// **The part about the rows**: over the exact reals, each row of a request reads the request's
/// memory as it is behind that row.
#[verifier::opaque]
pub open spec fn kernel_reads_the_memories(w: RunStart, call: PinnedCall) -> bool {
    forall|x: RecurrentCall, live: int, served: int, r: int, t: int, e: int|
        #![trigger x.tables_right(live, served), x.is_row_of(t, r), x.read_now(w, call.kernel(), t, e)]
        w.exact && may_step(x, w, call, live, served) && x.is_row_of(t, r) && x.request_whole(w, r)
            && 0 <= e < x.z.value_heads * x.z.value ==> x.read_now(w, call.kernel(), t, e)
            == HloNum::Real(x.read(w, r, (t - x.start(r)) as nat)[e])
}

/// **Believed of the pinned kernel `call`, for each run.** The first two speak in both readings,
/// the last two over the exact reals alone.
#[verifier::opaque]
pub open spec fn kernel_does_the_step(w: RunStart, call: PinnedCall) -> bool {
    &&& kernel_keeps_the_other_memories(w, call)
    &&& kernel_moves_the_inputs(w, call)
    &&& kernel_leaves_the_memories(w, call)
    &&& kernel_reads_the_memories(w, call)
}

} // verus!
