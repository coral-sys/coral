//! **What a lowering of the token's choice says of its value** (`is_chosen`), the same for the
//! whole sampler (`emit::dense::by_shared_rows`) and for the text of a step in which nobody draws
//! (`emit::dense::greedy`): it is the truth of the note that the check of a unit reads.
//!
//! The logits lie in parts on the chips, and the contract's node takes the settings and the
//! position on its own chip. The sampler takes them on the chip that has the row, so they have to
//! be alike on all chips, which the unit shows; the greedy text does not read them at all.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{drawn::reads_f32, greedy_parts::*, joins::parts_known, rows::*, shared_rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{lemma_exact_is_greedy, Sample};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// All chips have the same row `i` of `v`, whatever it is.
#[verifier::opaque]
pub(crate) open spec fn alike_on_chips(v: HloValue, chips: int, i: int) -> bool {
    forall|c: int, e: int|
        0 <= c < chips && 0 <= e < v.ty.shape[1] ==> #[trigger] cell(v, c, i, e) == cell(v, 0, i, e)
}

/// **The settings `s` leave a token**: seven words of 32 bits, with a top-p above 0 and at most 1
/// and a min-p of at most 1, by their bits (those of 1.0 are 1065353216). The contract of each
/// sampler asks it of every row.
pub(crate) open spec fn leaves_a_token(s: Tensor) -> bool {
    &&& s.len() == 7 && forall|q: int| 0 <= q < 7 ==> 0real <= #[trigger] s[q] < 4294967296real
    &&& 1real <= s[2] <= 1065353216real && s[3] <= 1065353216real
}

/// **And they ask for a draw at a temperature of 2^-126 or more**: its bits lie from 8388608 to
/// below 2139095040, which are those of an infinite one, and top-k is not 1.
pub(crate) open spec fn draws_by(s: Tensor) -> bool {
    &&& leaves_a_token(s)
    &&& 8388608real <= s[0] < 2139095040real && s[1] != 1real
}

/// The operator's inputs for row `i` on chip `c`: the logits of all parts, and the settings and the
/// position as this chip has them.
pub(crate) open spec fn choice_inputs(
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    n: int,
    w: RunStart,
    c: int,
    i: int,
) -> Seq<Seq<Tensor>> {
    seq![
        seq![row_of_parts(part, w, n, i)],
        seq![row_of(more.0(w), c, i)],
        seq![row_of(more.1(w), c, i)],
    ]
}

/// Row `i` on chip `c` in run `w`: where the operator has one value for it, the row's token is
/// that.
pub(crate) open spec fn chosen_at(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
    at: (RunStart, int, int),
) -> bool {
    let (chips, rows, n) = (size.0 as int, size.1 as int, size.2 as int);
    let (w, c, i) = at;
    w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows && parts_known(part, w, i)
        && is_row(more.0(w), c, i) && is_row(more.1(w), c, i) && alike_on_chips(more.0(w), chips, i)
        && alike_on_chips(more.1(w), chips, i) ==> {
        Sample::exact(
            seq![(size.0 * size.2) as nat],
            choice_inputs(part, more, n, w, c, i),
        ) matches Some(t) ==> is_row(out(w), c, i) && row_of(out(w), c, i) == t
    }
}

/// **Where the operator has one value for a row, the row's token is that, on every chip**: of the
/// logits that all chips have in parts, and of the settings and the position on that chip, where
/// all chips have these alike. `size`: the chips, the rows and the numbers of a part.
#[verifier::opaque]
pub(crate) open spec fn is_chosen(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
) -> bool {
    forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        #![trigger chosen_at(out, part, more, size, (w, c, i))]
        chosen_at(out, part, more, size, (w, c, i))
}

/// Row `i` on chip `c` in run `w`: where its settings ask for a draw at a temperature of 2^-126 or
/// more, the row's token is one that the operator accepts.
pub(crate) open spec fn drawn_at(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
    at: (RunStart, int, int),
) -> bool {
    let (chips, rows, n) = (size.0 as int, size.1 as int, size.2 as int);
    let (w, c, i) = at;
    w.exact && reads_f32(w.decode) && w.chips == chips && 0 <= c < chips && 0 <= i < rows
        && parts_known(part, w, i) && is_row(more.0(w), c, i) && is_row(more.1(w), c, i)
        && alike_on_chips(more.0(w), chips, i) && alike_on_chips(more.1(w), chips, i) && draws_by(
        row_of(more.0(w), c, i),
    ) ==> is_row(out(w), c, i) && Sample::decides(
        seq![(size.0 * size.2) as nat],
        choice_inputs(part, more, n, w, c, i),
        row_of(out(w), c, i),
    )
}

/// **Where a row is drawn, its token is one that the operator accepts, on every chip**, in each run
/// that reads the bits of an f32 as the format says: whatever the random numbers are.
#[verifier::opaque]
pub(crate) open spec fn is_well_drawn(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
) -> bool {
    forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        #![trigger drawn_at(out, part, more, size, (w, c, i))]
        drawn_at(out, part, more, size, (w, c, i))
}

/// [`is_chosen`] whatever the settings and the position are: what a text says that reads none.
///
/// It has a name since a `forall` that stands behind a pair in a statement (`let (a, b) = ..`) is
/// not found by who knows the parts of the pair by themselves.
#[verifier::opaque]
pub(crate) open spec fn is_chosen_unread(
    out: HloMeaning,
    part: HloMeaning,
    size: (u64, u64, u64),
) -> bool {
    forall|more: (HloMeaning, HloMeaning)| #[trigger] is_chosen(out, part, more, size)
}

/// **Every row's token is known**, also a drawn one's: an integer between the bounds, on each chip
/// and in both readings.
pub(crate) proof fn lemma_token_known(
    out: HloMeaning,
    chips: int,
    rows: u64,
    bounds: (int, int),
    w: RunStart,
    at: (int, int),
)
    requires
        between_on(out, chips, bounds.0, bounds.1),
        typed_as(out, Ty { element: Element::I64, shape: seq![rows, 1] }),
        w.chips == chips && 0 <= at.0 < chips,
    ensures
        is_row(out(w), at.0, at.1),
        row_of(out(w), at.0, at.1).len() == 1,
        bounds.0 as real <= row_of(out(w), at.0, at.1)[0] <= bounds.1 as real,
{
    let (c, i) = at;
    reveal(typed_as);
    assert(out(w).ty == (Ty { element: Element::I64, shape: seq![rows, 1] }));
    assert(cell(out(w), c, i, 0) is Int && bounds.0 <= cell(out(w), c, i, 0)->Int_0 <= bounds.1)
        by {
        reveal(between_on);
        assert((out(w).at)(c, seq![i, 0int]) is Int);
    }
    reveal(is_row);
    reveal(row_of);
}

/// A row that is alike on all chips is one row.
proof fn lemma_alike(v: HloValue, chips: int, i: int, c: int, d: int)
    requires
        alike_on_chips(v, chips, i),
        0 <= c < chips && 0 <= d < chips,
        is_row(v, c, i),
    ensures
        is_row(v, d, i),
        row_of(v, d, i) == row_of(v, c, i),
{
    reveal(is_row);
    reveal(row_of);
    assert forall|e: int| 0 <= e < v.ty.shape[1] implies #[trigger] cell(v, d, i, e) == cell(
        v,
        c,
        i,
        e,
    ) by {
        reveal(alike_on_chips);
        assert(cell(v, c, i, e) == cell(v, 0, i, e));
    }
    assert(row_of(v, d, i) =~= row_of(v, c, i));
}

/// **Of the sampler whose rows the chips share.**
pub(crate) proof fn lemma_shared_is_chosen(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
)
    requires
        chosen_of_parts(out, part, more, size),
        size.0 > 0 && size.1 % size.0 == 0,
    ensures
        is_chosen(out, part, more, size),
{
    let (chips, rows, n) = (size.0 as int, size.1 as int, size.2 as int);
    let own = rows / chips;
    reveal(is_chosen);
    assert forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        #![trigger chosen_at(out, part, more, size, (w, c, i))]
        chosen_at(out, part, more, size, (w, c, i)) by {
        if w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows && parts_known(part, w, i)
            && is_row(more.0(w), c, i) && is_row(more.1(w), c, i) && alike_on_chips(
            more.0(w),
            chips,
            i,
        ) && alike_on_chips(more.1(w), chips, i) {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows, chips);
            coral_math::index::lemma_index_digits(i as nat, chips as nat, own as nat);
            let d = i / own;
            lemma_alike(more.0(w), chips, i, c, d);
            lemma_alike(more.1(w), chips, i, c, d);
            reveal(chosen_of_parts);
        }
    }
}

/// **And of its rows that are drawn.**
pub(crate) proof fn lemma_shared_is_drawn(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
)
    requires
        drawn_of_parts(out, part, more, size),
        size.0 > 0 && size.1 % size.0 == 0,
    ensures
        is_well_drawn(out, part, more, size),
{
    let (chips, rows, n) = (size.0 as int, size.1 as int, size.2 as int);
    let own = rows / chips;
    reveal(is_well_drawn);
    assert forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        #![trigger drawn_at(out, part, more, size, (w, c, i))]
        drawn_at(out, part, more, size, (w, c, i)) by {
        if w.exact && reads_f32(w.decode) && w.chips == chips && 0 <= c < chips && 0 <= i < rows
            && parts_known(part, w, i) && is_row(more.0(w), c, i) && is_row(more.1(w), c, i)
            && alike_on_chips(more.0(w), chips, i) && alike_on_chips(more.1(w), chips, i)
            && draws_by(row_of(more.0(w), c, i)) {
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(rows, chips);
            coral_math::index::lemma_index_digits(i as nat, chips as nat, own as nat);
            let d = i / own;
            lemma_alike(more.0(w), chips, i, c, d);
            lemma_alike(more.1(w), chips, i, c, d);
            reveal(drawn_of_parts);
        }
    }
}

/// **Of the text in which nobody draws**: where the operator has one value the settings ask for
/// greedy decoding, and that value is the first of the largest logits.
pub(crate) proof fn lemma_first_is_chosen(
    out: HloMeaning,
    part: HloMeaning,
    more: (HloMeaning, HloMeaning),
    size: (u64, u64, u64),
)
    requires
        first_of_parts(out, part, size),
        typed_as(out, Ty { element: Element::I64, shape: seq![size.1, 1] }),
    ensures
        is_chosen(out, part, more, size),
{
    let (chips, rows, n) = (size.0 as int, size.1 as int, size.2 as int);
    reveal(is_chosen);
    assert forall|w: RunStart, c: int, i: int|
        #![trigger is_row(out(w), c, i)]
        #![trigger chosen_at(out, part, more, size, (w, c, i))]
        chosen_at(out, part, more, size, (w, c, i)) by {
        if w.exact && w.chips == chips && 0 <= c < chips && 0 <= i < rows && parts_known(part, w, i)
            && is_row(more.0(w), c, i) && is_row(more.1(w), c, i) && alike_on_chips(
            more.0(w),
            chips,
            i,
        ) && alike_on_chips(more.1(w), chips, i) {
            let vocab = (size.0 * size.2) as nat;
            let l = row_of_parts(part, w, n, i);
            lemma_exact_is_greedy(vocab, l, row_of(more.0(w), c, i), row_of(more.1(w), c, i));
            reveal(first_of_parts);
            reveal(typed_as);
            assert(out(w).ty == (Ty { element: Element::I64, shape: seq![size.1, 1] }));
            if Sample::exact(seq![vocab], choice_inputs(part, more, n, w, c, i)) is Some {
                let t = Sample::exact(seq![vocab], choice_inputs(part, more, n, w, c, i))->0;
                reveal(is_row);
                reveal(row_of);
                assert(cell(out(w), c, i, 0) is Int);
                assert(row_of(out(w), c, i) =~= t);
            }
        }
    }
}

} // verus!
