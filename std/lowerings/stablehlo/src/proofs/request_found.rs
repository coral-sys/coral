//! **The request of each row by the starts alone** (`requests_found`): how many requests end at or
//! before the row, as `requests_of` in [`crate::emit::lists`] counts them. Of a row that is no
//! request's nothing is said.
#[cfg(verus_keep_ghost)]
use super::rows_stand::*;
#[cfg(verus_keep_ghost)]
use super::rows::cell;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Fold, Number, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
use vstd::prelude::*;

verus! {

/// 1 for each request that ends at or before a row, else 0, `[rows, requests]`.
pub(crate) open spec fn ended_before(
    starts: HloMeaning,
    (rows, requests): (u64, u64),
) -> HloMeaning {
    let square = square_of(Element::I32, rows, requests);
    means::select(
        means::compare(
            Order::Le,
            means::broadcast(
                seq![1usize],
                means::slice(seq![1u64], starts, line_of_i32(requests)),
                square,
            ),
            means::iota(0, square),
            square_of(Element::Bool, rows, requests),
        ),
        means::constant(Number::Int(1), square),
        means::constant(Number::Int(0), square),
        square,
    )
}

/// The request of each row, `[rows]`.
// verus-lint: allow(no-new-open-spec): what the text makes of the starts, which a public promise names
pub open(crate) spec fn requests_found(
    starts: HloMeaning,
    (rows, requests): (u64, u64),
) -> HloMeaning {
    means::reduce(
        Fold::Add,
        seq![1usize],
        ended_before(starts, (rows, requests)),
        line_of_i32(rows),
    )
}

/// **A row between the start of request `r` and the next one's is of request `r`.**
pub(crate) proof fn lemma_request_found(
    starts: HloMeaning,
    (rows, requests): (u64, u64),
    (w, c): (RunStart, int),
    (t, r): (int, int),
)
    requires
        rows <= i32::MAX && requests <= i32::MAX && 0 <= t < rows && 0 <= r < requests,
        starts_rise(starts(w), c, requests as int),
        index_at(starts(w), c, r)->Int_0 <= t < index_at(starts(w), c, r + 1)->Int_0,
    ensures
        index_at(requests_found(starts, (rows, requests))(w), c, t) == HloNum::Int(r),
{
    let over = ended_before(starts, (rows, requests));
    let ends = means::slice(seq![1u64], starts, line_of_i32(requests));
    assert(over(w).ty.shape == seq![rows, requests]) by {
        reveal(select);
    }
    assert forall|q: int|
        0 <= q < requests && index_at(starts(w), c, q + 1) is Int implies #[trigger] cell(
        over(w),
        c,
        t,
        q,
    ) == HloNum::Int(
        if index_at(starts(w), c, q + 1)->Int_0 <= t {
            1
        } else {
            0
        },
    ) by {
        let (i, one) = (seq![t, q], seq![q]);
        assert(Seq::new(1, |d: int| i[seq![1usize][d] as int]) =~= one);
        assert(Seq::new(one.len(), |d: int| one[d] + seq![1u64][d]) =~= seq![q + 1]);
        assert(index_at(ends(w), c, q) == index_at(starts(w), c, q + 1));
        reveal(select);
        reveal(converted);
        reveal(compared);
        reveal(number);
    }
    lemma_counted_before(over, starts(w), (rows, requests), (w, c), (t, r));
}

} // verus!
