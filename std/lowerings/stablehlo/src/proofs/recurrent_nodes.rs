//! **The nodes of a recurrent layer that live inside the kernel** ([`InStep`]): the inputs kept
//! behind a row, what the convolution makes of the row, the memory behind it. The contract has each
//! as a node with a row an item, and the text has none of them: it has one call, from which the
//! first and the third come out for a request's last row alone.
//!
//! So each is given a value that the call's own words define and that no operation makes
//! (`in_step`): row `t` of it is what [`crate::proofs::recurrent_call`] says of row `t`, known
//! where all is known that the words make it of. By these values each node is its operator of what
//! the contract hands it (`lemma_shift_there`, `lemma_mixed_there`, `lemma_memory_there`), and what
//! the rows read, which the text does have, is its operator of them (`lemma_read_there`). What the
//! row before left is a list of one tensor or none ([`crate::proofs::carried`]).
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    carried::carried, elements::lemma_row_is, lists::*, recurrent_call::*, recurrent_rows::*,
    recurrent_step::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::{
    conv::{conv_shift_exact, conv_step_exact, ConvShift, ConvStep},
    delta::{
        delta_heads_of, gated_delta_exact, gated_delta_read_exact, GatedDelta, GatedDeltaRead,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A node of the layer that no operation of the text makes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InStep {
    /// The inputs that the request keeps behind the row.
    Kept,
    /// The row's queries, keys and values behind the convolution.
    Mixed,
    /// The request's memory behind the row.
    Memory,
}

// ---------------------------------------------------------------- Which request, and what is known
/// The last of the first `n` requests that row `t` is one of; 0 if it is one of none.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn request_among(x: RecurrentCall, t: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else if x.is_row_of(t, n - 1) {
        n - 1
    } else {
        request_among(x, t, n - 1)
    }
}

/// The request that row `t` is one of. No row is one of two (`lemma_one_request`).
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn request_of(x: RecurrentCall, t: int) -> int {
    request_among(x, t, x.z.requests)
}

/// All that the kept inputs of request `r` are made of are numbers: its rows, and what it had kept.
#[verifier::opaque]
pub open spec fn inputs_whole(x: RecurrentCall, w: RunStart, r: int) -> bool {
    &&& forall|t: int, c: int|
        x.is_row_of(t, r) && 0 <= c < x.z.channels() ==> (#[trigger] x.at2(0, t, c)) is Real
    &&& x.has(r) ==> forall|n: int|
        0 <= n < x.kept_numbers() ==> (#[trigger] x.kept(w, r, n)) is Real
}

/// The convolution's weight is numbers.
#[verifier::opaque]
pub open spec fn weight_whole(x: RecurrentCall) -> bool {
    forall|c: int, k: int|
        0 <= c < x.z.channels() && 0 <= k <= x.z.taps ==> (#[trigger] x.at2(5, c, k)) is Real
}

impl InStep {
    /// The numbers of a row.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn long(self, z: StepKernelSizes) -> int {
        match self {
            InStep::Kept => z.taps * z.channels(),
            InStep::Mixed => z.channels(),
            InStep::Memory => z.value_heads * z.matrix(),
        }
    }

    /// All that the words make request `r`'s rows of are numbers. A node asks no more than it
    /// reads: the contract may have the gates behind the convolution.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn whole(self, x: RecurrentCall, w: RunStart, r: int) -> bool {
        match self {
            InStep::Kept => inputs_whole(x, w, r),
            InStep::Mixed => inputs_whole(x, w, r) && weight_whole(x),
            InStep::Memory => x.request_whole(w, r),
        }
    }

    /// The value for row number `n` of request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn row(self, x: RecurrentCall, w: RunStart, r: int, n: nat) -> Tensor {
        match self {
            InStep::Kept => x.inputs_after(w, r, n + 1)[0],
            InStep::Mixed => x.mixed(w, r, n),
            InStep::Memory => x.memory_after(w, r, n + 1)[0],
        }
    }

    /// The state behind the first `n` rows of request `r`: one tensor, or none.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn after(self, x: RecurrentCall, w: RunStart, r: int, n: nat) -> Seq<Tensor> {
        match self {
            InStep::Kept => x.inputs_after(w, r, n),
            InStep::Mixed => Seq::empty(),
            InStep::Memory => x.memory_after(w, r, n),
        }
    }

    /// The numbers of the state that request `r` had before the step.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn had(self, x: RecurrentCall, w: RunStart, r: int) -> TensorNumbers {
        let numbers = match self {
            InStep::Kept => Seq::new(x.kept_numbers() as nat, |n: int| x.kept(w, r, n)),
            InStep::Mixed => Seq::empty(),
            InStep::Memory => Seq::new(x.memory_numbers() as nat, |n: int| x.memory(w, r, n)),
        };
        TensorNumbers { numbers }
    }
}

// ---------------------------------------------------------------- The value
/// The type of such a value.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn in_step_type(z: StepKernelSizes, part: InStep) -> Ty {
    Ty { element: Element::F32, shape: seq![z.rows as u64, part.long(z) as u64] }
}

/// **The value of such a node**, on each chip by what the chip gives the kernel: a row a row of the
/// step, known where the request's numbers are.
#[verifier::opaque]
pub open spec fn in_step(z: StepKernelSizes, a: StepArrays, part: InStep) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty: in_step_type(z, part),
            at: |c: int, i: HloIndex|
                {
                    let x = the_step(z, a, w, c);
                    let r = request_of(x, i[0]);
                    if w.exact && x.is_row_of(i[0], r) && part.whole(x, w, r) {
                        HloNum::Real(part.row(x, w, r, (i[0] - x.start(r)) as nat)[i[1]])
                    } else {
                        HloNum::Unknown
                    }
                },
        }
}

/// The first row of row `t`'s request on chip `c`, by the chip's own table.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn first_on(z: StepKernelSizes, a: StepArrays, c: int) -> FirstRow {
    |w: RunStart, t: int|
        {
            let x = the_step(z, a, w, c);
            x.start(request_of(x, t))
        }
}

/// The state that a request had before the step, as its first row reads it: one list of numbers, or
/// none where the request had no state.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn had_before(z: StepKernelSizes, a: StepArrays, part: InStep) -> ListMeaning {
    |w: RunStart, c: int, t: int|
        {
            let x = the_step(z, a, w, c);
            let r = request_of(x, t);
            if x.has(r) && !(part is Mixed) {
                seq![part.had(x, w, r)]
            } else {
                Seq::empty()
            }
        }
}

/// **The state that row `t` starts from**, on chip `c`: what the row before left, or what the
/// request had.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn state_before(
    z: StepKernelSizes,
    a: StepArrays,
    part: InStep,
    c: int,
) -> OperandMeaning {
    OperandMeaning::List(
        Element::F32,
        carried(had_before(z, a, part), in_step(z, a, part), first_on(z, a, c)),
    )
}

/// It has its type.
pub(crate) proof fn lemma_in_step_typed(z: StepKernelSizes, a: StepArrays, part: InStep)
    ensures
        typed_as(in_step(z, a, part), in_step_type(z, part)),
{
    reveal(typed_as);
    reveal(in_step);
}

// ---------------------------------------------------------------- One request a row
/// The first rows go up with the requests.
pub(crate) proof fn lemma_starts_go_up(x: RecurrentCall, live: int, served: int, r: int, q: int)
    requires
        x.rows_by_request(live, served),
        0 <= r <= q <= x.z.requests,
    ensures
        x.start(r) <= x.start(q),
    decreases q - r,
{
    if r < q {
        lemma_starts_go_up(x, live, served, r, q - 1);
        reveal(RecurrentCall::rows_by_request);
        assert(x.start(q - 1) <= x.start(q - 1 + 1));
    }
}

/// So among the first `n` requests a row is found to be one of `r` alone.
proof fn lemma_among(x: RecurrentCall, (live, served): (int, int), t: int, r: int, n: int)
    requires
        x.rows_by_request(live, served) && x.is_row_of(t, r) && r < n <= x.z.requests,
    ensures
        request_among(x, t, n) == r,
    decreases n,
{
    if r < n - 1 {
        lemma_starts_go_up(x, live, served, r + 1, n - 1);
        lemma_among(x, (live, served), t, r, n - 1);
    }
}

/// So a row is one of one request alone.
pub(crate) proof fn lemma_one_request(x: RecurrentCall, (live, served): (int, int), t: int, r: int)
    requires
        x.tables_right(live, served) && x.is_row_of(t, r),
    ensures
        request_of(x, t) == r,
{
    reveal(RecurrentCall::tables_right);
    lemma_among(x, (live, served), t, r, x.z.requests);
}

// ---------------------------------------------------------------- What a row of it is
/// What is taken for granted of one row on one chip of an exact run: the text has the call there,
/// its tables are as the contract asks, and the row is one of request `r`.
// verus-lint: allow(no-new-open-spec): the premises of the lemmas below by one name
pub open spec fn row_there(
    (call, out): (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    (w, c): (RunStart, int),
    (live, served): (int, int),
    (t, r): (int, int),
) -> bool {
    let x = the_step(z, a, w, c);
    &&& w.exact && 0 <= c < w.chips && steps_by(call, z, a, out)
    &&& x.tables_right(live, served) && x.is_row_of(t, r)
}

/// The words' values have the lengths of the rows.
proof fn lemma_long(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
    part: InStep,
)
    requires
        row_there(of, z, a, at, tables, (t, r)),
    ensures
        ({
            let x = the_step(z, a, at.0, at.1);
            let n = (t - x.start(r)) as nat;
            &&& part.row(x, at.0, r, n).len() == part.long(z)
            &&& !(part is Mixed) ==> part.after(x, at.0, r, n + 1) == seq![part.row(x, at.0, r, n)]
        }),
{
    let x = the_step(z, a, at.0, at.1);
    let n = (t - x.start(r)) as nat;
    assert(sizes_right(z)) by {
        reveal(steps_by);
        reveal(is_recurrent);
        reveal(sizes_right);
    }
    lemma_products(z);
    match part {
        InStep::Kept => {
            lemma_inputs_fit(x, at.0, r, n + 1);
            assert(x.inputs_after(at.0, r, n + 1) =~= seq![x.inputs_after(at.0, r, n + 1)[0]]);
        },
        InStep::Mixed => lemma_mixed_fits(x, at.0, r, n),
        InStep::Memory => {
            lemma_memory_fits(x, at.0, r, n + 1);
            assert(x.memory_after(at.0, r, n + 1) =~= seq![x.memory_after(at.0, r, n + 1)[0]]);
        },
    }
}

/// **Row `t` of such a value is what the words say of it**, where the request's numbers are known.
pub(crate) proof fn lemma_in_step_row(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
    part: InStep,
)
    requires
        row_there(of, z, a, at, tables, (t, r)),
        part.whole(the_step(z, a, at.0, at.1), at.0, r),
        part.long(z) <= u64::MAX,
    ensures
        ({
            let (x, v) = (the_step(z, a, at.0, at.1), in_step(z, a, part)(at.0));
            &&& is_row(v, at.1, t)
            &&& row_of(v, at.1, t) == part.row(x, at.0, r, (t - x.start(r)) as nat)
        }),
{
    let (x, v) = (the_step(z, a, at.0, at.1), in_step(z, a, part)(at.0));
    let row = part.row(x, at.0, r, (t - x.start(r)) as nat);
    lemma_one_request(x, tables, t, r);
    lemma_long(of, z, a, at, tables, (t, r), part);
    reveal(in_step);
    assert forall|e: int| 0 <= e < row.len() implies #[trigger] cell(v, at.1, t, e) == HloNum::Real(
        row[e],
    ) by {}
    lemma_row_is(v, at.1, t, row);
}

/// **What row `t` starts from is the request's state behind its rows before**: as tensors, where
/// the numbers are known.
pub(crate) proof fn lemma_state_before(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
    part: InStep,
)
    requires
        !(part is Mixed) && row_there(of, z, a, at, tables, (t, r)),
        part.whole(the_step(z, a, at.0, at.1), at.0, r),
        part.long(z) <= u64::MAX,
    ensures
        ({
            let x = the_step(z, a, at.0, at.1);
            tensors_at(state_before(z, a, part, at.1), at.0, at.1, t) == Some(
                part.after(x, at.0, r, (t - x.start(r)) as nat),
            )
        }),
{
    reveal(tensors_at);
    let (w, c) = at;
    let (x, v) = (the_step(z, a, w, c), in_step(z, a, part)(w));
    let n = (t - x.start(r)) as nat;
    lemma_one_request(x, tables, t, r);
    let l = carried(had_before(z, a, part), in_step(z, a, part), first_on(z, a, c))(w, c, t);
    if n > 0 {
        let h = t - 1;
        assert(x.is_row_of(h, r));
        lemma_in_step_row(of, z, a, at, tables, (h, r), part);
        lemma_long(of, z, a, at, tables, (h, r), part);
        assert((h - x.start(r)) as nat + 1 == n);
        assert(l == seq![numbers_of_row(v, c, h)]);
        assert(v.ty.element is F32) by {
            reveal(in_step);
        }
        assert(is_list(Element::F32, l)) by {
            reveal(is_list);
            reveal(is_row);
        }
        assert(list_of(l) =~= seq![row_of(v, c, h)]) by {
            reveal(list_of);
            reveal(row_of);
            assert(list_of(l)[0] =~= row_of(v, c, h));
        }
    } else {
        // The list is as long as the kept numbers are many: a product, which has to be no less
        // than 0.
        assert(sizes_right(z)) by {
            reveal(steps_by);
            reveal(is_recurrent);
            reveal(sizes_right);
        }
        lemma_products(z);
        assert(0 <= x.kept_numbers() && 0 <= x.memory_numbers());
        assert(l == if x.has(r) && !(part is Mixed) {
            seq![part.had(x, w, r)]
        } else {
            Seq::empty()
        });
        assert(is_list(Element::F32, l)) by {
            assert forall|j: int, e: int| 0 <= j < l.len() && 0 <= e < l[j].len() implies is_known(
                Element::F32,
                #[trigger] l[j].get(e),
            ) by {
                if part is Kept {
                    reveal(inputs_whole);
                    assert(l[j].get(e) == x.kept(w, r, e));
                    assert(x.kept(w, r, e) is Real);
                } else {
                    reveal(RecurrentCall::request_whole);
                    assert(l[j].get(e) == x.memory(w, r, e));
                    assert(x.memory(w, r, e) is Real);
                }
            }
            reveal(is_list);
        }
        let want = part.after(x, w, r, 0);
        assert(list_of(l) =~= want) by {
            reveal(list_of);
            reveal(RecurrentCall::memory_after);
            if x.has(r) {
                assert(list_of(l)[0] =~= want[0]);
            }
        }
    }
}

// ---------------------------------------------------------------- Each node is its operator
/// The kept inputs are `coral/conv-shift` of those before and of the row.
pub(crate) proof fn lemma_shift_there(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
)
    requires
        row_there(of, z, a, at, tables, (t, r)),
        InStep::Kept.whole(the_step(z, a, at.0, at.1), at.0, r),
        InStep::Kept.long(z) <= u64::MAX,
    ensures
        lowers_at::<ConvShift>(
            z.shift_words(),
            seq![state_before(z, a, InStep::Kept, at.1), OperandMeaning::Rows(a.rows)],
            in_step(z, a, InStep::Kept),
            at.0,
            at.1,
            t,
        ),
{
    reveal(tensors_at);
    let (w, c) = at;
    let x = the_step(z, a, w, c);
    let n = (t - x.start(r)) as nat;
    let xs = seq![state_before(z, a, InStep::Kept, c), OperandMeaning::Rows(a.rows)];
    lemma_state_before(of, z, a, at, tables, (t, r), InStep::Kept);
    lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Kept);
    lemma_numbers_handed(of.0, z, a, of.1, (w, c, t));
    if all_known(xs, w, c, t) {
        let ts = tensors_of(xs, w, c, t);
        lemma_rows_tensor(a.rows, w, c, t, xs, 1);
        assert(ts =~= seq![x.inputs_after(w, r, n), seq![x.row(t)]]);
        assert(sizes_right(z)) by {
            reveal(steps_by);
            reveal(is_recurrent);
            reveal(sizes_right);
        }
        lemma_inputs_fit(x, w, r, n + 1);
        assert((n + 1 - 1) as nat == n && x.start(r) + (n + 1) - 1 == t);
    }
    reveal(lowers_at);
}

/// An operand of rows that is known is the one tensor that the row is.
proof fn lemma_rows_tensor(
    m: HloMeaning,
    w: RunStart,
    c: int,
    t: int,
    xs: Seq<OperandMeaning>,
    k: int,
)
    requires
        all_known(xs, w, c, t) && 0 <= k < xs.len() && xs[k] == OperandMeaning::Rows(m),
    ensures
        tensors_of(xs, w, c, t)[k] == seq![row_of(m(w), c, t)],
        is_row(m(w), c, t),
{
    reveal(tensors_at);
    reveal(all_known);
    reveal(tensor_of);
    assert(tensors_at(xs[k], w, c, t) is Some);
}

/// And one of an array that all rows share is all of it.
proof fn lemma_flat_tensor(
    m: HloMeaning,
    w: RunStart,
    c: int,
    t: int,
    xs: Seq<OperandMeaning>,
    k: int,
)
    requires
        all_known(xs, w, c, t) && 0 <= k < xs.len() && xs[k] == OperandMeaning::Flat(m),
    ensures
        tensors_of(xs, w, c, t)[k] == seq![flat_of(m(w), c)],
{
    reveal(tensors_at);
    reveal(all_known);
    reveal(tensor_of);
    assert(tensors_at(xs[k], w, c, t) is Some);
}

/// The mixed row is `coral/conv-step` of the kept inputs before it, of the row and of the weight.
/// The words' last one is the format that a result is rounded to; the exact value does not read it.
pub(crate) proof fn lemma_mixed_there(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
    words: Seq<nat>,
)
    requires
        row_there(of, z, a, at, tables, (t, r)),
        InStep::Mixed.whole(the_step(z, a, at.0, at.1), at.0, r),
        InStep::Mixed.long(z) <= u64::MAX && InStep::Kept.long(z) <= u64::MAX,
        words.len() == 3 && words[0] == z.channels() && words[1] == z.taps,
    ensures
        lowers_at::<ConvStep>(
            words,
            seq![
                state_before(z, a, InStep::Kept, at.1),
                OperandMeaning::Rows(a.rows),
                OperandMeaning::Flat(a.weight),
            ],
            in_step(z, a, InStep::Mixed),
            at.0,
            at.1,
            t,
        ),
{
    reveal(tensors_at);
    let (w, c) = at;
    let x = the_step(z, a, w, c);
    let n = (t - x.start(r)) as nat;
    let xs = seq![
        state_before(z, a, InStep::Kept, c),
        OperandMeaning::Rows(a.rows),
        OperandMeaning::Flat(a.weight),
    ];
    lemma_state_before(of, z, a, at, tables, (t, r), InStep::Kept);
    lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Mixed);
    lemma_numbers_handed(of.0, z, a, of.1, (w, c, t));
    lemma_weight_handed(of.0, z, a, of.1, (w, c));
    if all_known(xs, w, c, t) {
        let ts = tensors_of(xs, w, c, t);
        lemma_rows_tensor(a.rows, w, c, t, xs, 1);
        lemma_flat_tensor(a.weight, w, c, t, xs, 2);
        let ins = seq![x.inputs_after(w, r, n), seq![x.row(t)], seq![x.weight()]];
        assert(ts =~= ins);
        assert(sizes_right(z)) by {
            reveal(steps_by);
            reveal(is_recurrent);
            reveal(sizes_right);
        }
        lemma_mixed_fits(x, w, r, n);
        assert(x.start(r) + n == t);
        let own = z.conv_words();
        assert(own[0] == words[0] && own[1] == words[1]);
        assert(conv_step_exact(words, ins) == conv_step_exact(own, ins)) by {
            reveal(conv_step_exact);
        }
    }
    reveal(lowers_at);
}

/// The memory is `coral/gated-delta` of the one before, of the mixed row, of the row's two gates,
/// and of the rate and the bias of forgetting.
pub(crate) proof fn lemma_memory_there(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
)
    requires
        row_there(of, z, a, at, tables, (t, r)),
        InStep::Memory.whole(the_step(z, a, at.0, at.1), at.0, r),
        InStep::Mixed.whole(the_step(z, a, at.0, at.1), at.0, r),
        InStep::Mixed.long(z) <= u64::MAX && InStep::Memory.long(z) <= u64::MAX,
    ensures
        lowers_at::<GatedDelta>(
            z.delta_words(),
            memory_operands(z, a, at.1),
            in_step(z, a, InStep::Memory),
            at.0,
            at.1,
            t,
        ),
{
    reveal(tensors_at);
    let (w, c) = at;
    let x = the_step(z, a, w, c);
    let n = (t - x.start(r)) as nat;
    let xs = memory_operands(z, a, c);
    lemma_state_before(of, z, a, at, tables, (t, r), InStep::Memory);
    lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Memory);
    lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Mixed);
    lemma_numbers_handed(of.0, z, a, of.1, (w, c, t));
    lemma_heads_handed(of.0, z, a, of.1, (w, c));
    if all_known(xs, w, c, t) {
        let ts = tensors_of(xs, w, c, t);
        lemma_rows_tensor(in_step(z, a, InStep::Mixed), w, c, t, xs, 1);
        lemma_rows_tensor(a.write, w, c, t, xs, 2);
        lemma_rows_tensor(a.forget, w, c, t, xs, 3);
        lemma_flat_tensor(a.rate, w, c, t, xs, 4);
        lemma_flat_tensor(a.bias, w, c, t, xs, 5);
        assert(ts =~= seq![
            x.memory_after(w, r, n),
            seq![x.mixed(w, r, n)],
            seq![x.gate(1, t)],
            seq![x.gate(2, t)],
            seq![x.of_heads(6)],
            seq![x.of_heads(7)],
        ]);
        assert(sizes_right(z)) by {
            reveal(steps_by);
            reveal(is_recurrent);
            reveal(sizes_right);
        }
        lemma_memory_fits(x, w, r, n + 1);
        reveal(RecurrentCall::memory_after);
        assert((n + 1 - 1) as nat == n && x.start(r) + (n + 1) - 1 == t);
    }
    reveal(lowers_at);
}

/// The operands of the memory, in the operator's order. **The write gate stands before the forget
/// gate, and the rate before the bias**: each pair has one type, so nothing but these places tells
/// one from the other.
// verus-lint: allow(no-new-open-spec): the operands by name, which each proof about the node unfolds
pub open spec fn memory_operands(z: StepKernelSizes, a: StepArrays, c: int) -> Seq<OperandMeaning> {
    seq![
        state_before(z, a, InStep::Memory, c),
        OperandMeaning::Rows(in_step(z, a, InStep::Mixed)),
        OperandMeaning::Rows(a.write),
        OperandMeaning::Rows(a.forget),
        OperandMeaning::Flat(a.rate),
        OperandMeaning::Flat(a.bias),
    ]
}

/// **What the rows read, which the text has, is `coral/gated-delta-read`** of the memory behind the
/// row and of the mixed row. Here the kernel is believed.
pub(crate) proof fn lemma_read_there(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    at: (RunStart, int),
    tables: (int, int),
    (t, r): (int, int),
    words: Seq<nat>,
)
    requires
        row_there(of, z, a, at, tables, (t, r)) && kernel_reads_the_memories(at.0, of.0),
        InStep::Memory.whole(the_step(z, a, at.0, at.1), at.0, r),
        InStep::Mixed.whole(the_step(z, a, at.0, at.1), at.0, r),
        InStep::Mixed.long(z) <= u64::MAX && InStep::Memory.long(z) <= u64::MAX,
        words.len() == 7 && words.take(6) == z.delta_words(),
    ensures
        lowers_at::<GatedDeltaRead>(
            words,
            seq![
                OperandMeaning::Rows(in_step(z, a, InStep::Memory)),
                OperandMeaning::Rows(in_step(z, a, InStep::Mixed)),
            ],
            of.1.read,
            at.0,
            at.1,
            t,
        ),
{
    reveal(tensors_at);
    let (w, c) = at;
    let x = the_step(z, a, w, c);
    let n = (t - x.start(r)) as nat;
    let (memory, mixed) = (in_step(z, a, InStep::Memory), in_step(z, a, InStep::Mixed));
    let xs = seq![OperandMeaning::Rows(memory), OperandMeaning::Rows(mixed)];
    lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Memory);
    lemma_in_step_row(of, z, a, at, tables, (t, r), InStep::Mixed);
    lemma_long(of, z, a, at, tables, (t, r), InStep::Memory);
    lemma_row_read(of.0, z, a, of.1, (w, c), tables, (t, r));
    if all_known(xs, w, c, t) {
        let ts = tensors_of(xs, w, c, t);
        lemma_rows_tensor(memory, w, c, t, xs, 0);
        lemma_rows_tensor(mixed, w, c, t, xs, 1);
        let ins = seq![x.memory_after(w, r, n + 1), seq![x.mixed(w, r, n)]];
        assert(ts =~= ins);
        assert(sizes_right(z)) by {
            reveal(steps_by);
            reveal(is_recurrent);
            reveal(sizes_right);
        }
        lemma_read_fits(x, w, r, n);
        let own = z.read_words();
        assert(delta_heads_of(own) == delta_heads_of(words)) by {
            let six = z.delta_words();
            assert forall|k: int| 0 <= k < 6 implies own[k] == #[trigger] words[k] by {
                assert(words.take(6)[k] == six[k] && own[k] == six[k]);
            }
        }
        assert(gated_delta_read_exact(words, ins) == gated_delta_read_exact(own, ins)) by {
            reveal(gated_delta_read_exact);
        }
    }
    reveal(lowers_at);
}

} // verus!
