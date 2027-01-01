//! **The answer that is told of the attention over a window is the operator's** (`lemma_answer`):
//! [`super::block_told`] speaks of kept rows at positions of a request, `coral/attend-blocks` of
//! three lists, a row's numbers in a small format, a scale for each group of them, and the numbers
//! that are turned by the row's position. Where each row of the lists makes the kept row at its
//! position (`lists_make`), the two are one number.
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
use crate::meaning::{num::HloNum, RunStart};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{block_lines::*, block_rounds::scores, block_told::*, kept_bytes::*, rows::real_of};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_math::{field::pow2_real, index::row};
#[cfg(verus_keep_ghost)]
use coral_op_shaped::shaped::Meaning;
#[cfg(verus_keep_ghost)]
use coral_op_sparse_attention::attend::{kept_row, over_read, pull, AttendBlocks};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A chip in a run.
pub type ChipAt = (RunStart, int);

/// The operator's words are those of this attention over a window alone.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn words_of_window(a: WindowAsked, w: Seq<nat>) -> bool {
    &&& w.len() == 8 && w[0] == a.heads && w[1] == a.width && w[4] == a.window && w[5] == 0 && w[6]
        == 0
    &&& 0 < w[0] && 0 < w[1] <= u64::MAX && 0 < w[4]
}

/// **The three lists make the kept rows that row `t` of request `r` reads**, the oldest first and
/// its own last, and the other two inputs are its query, head behind head, and the sinks.
#[verifier::opaque]
pub open spec fn lists_make(
    a: WindowAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
) -> bool {
    let own = (a.calls)(at.0, at.1).position(t, r);
    let from = reads_from(own, a.window);
    &&& ins.len() == 5 && 0 <= own && ins[2].len() == own + 1 - from
    &&& forall|m: int|
        0 <= m < ins[2].len() ==> #[trigger] kept_row(w, ins, 2, m) == a.row(at, r, from + m)
    &&& forall|h: nat| h < a.heads ==> #[trigger] row(ins[0][0], w[1], h) == a.asks(at, t, h as int)
    &&& forall|h: int|
        0 <= h < a.heads ==> #[trigger] ins[1][0][h] == real_of(sink_at((a.sink)(at.0), at.1, h))
}

/// The query and the sink of one head, of inputs that make what is told.
pub(crate) proof fn lemma_head_asked(
    a: WindowAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    h: nat,
)
    requires
        lists_make(a, (w, ins), at, (t, r)) && h < a.heads,
    ensures
        row(ins[0][0], w[1], h) == a.asks(at, t, h as int),
        ins[1][0][h as int] == real_of(sink_at((a.sink)(at.0), at.1, h as int)),
{
    reveal(lists_make);
}

/// A sum over the window's rows of the lists is that over the positions which the row reads.
pub(crate) proof fn lemma_over_window(
    a: WindowAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    (f, g): (spec_fn(Tensor) -> real, spec_fn(int) -> real),
)
    requires
        words_of_window(a, w) && lists_make(a, (w, ins), at, (t, r)),
        forall|j: int| #[trigger] g(j) == f(a.row(at, r, j)),
    ensures
        ({
            let own = (a.calls)(at.0, at.1).position(t, r);
            over_read(w, ins, f) == sum_range(g, reads_from(own, a.window), own + 1)
        }),
{
    reveal(lists_make);
    reveal(over_read);
    let own = (a.calls)(at.0, at.1).position(t, r);
    let (from, n) = (reads_from(own, a.window), ins[2].len() as int);
    let of = |m: int| f(kept_row(w, ins, 2, m));
    assert(0 < n <= w[4]);
    assert forall|m: int| 0 <= m < n implies #[trigger] of(m) == g(m + from) by {
        assert(kept_row(w, ins, 2, m) == a.row(at, r, from + m));
        assert(from + m == m + from);
    }
    lemma_sum_range_shift(g, of, from, 0, n);
}

/// **The operator's number is the one that is told.**
pub proof fn lemma_answer(
    a: WindowAsked,
    (w, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    at: ChipAt,
    (t, r): (int, int),
    i: int,
)
    requires
        words_of_window(a, w) && lists_make(a, (w, ins), at, (t, r)),
        0 <= i < a.heads * a.width,
    ensures
        <AttendBlocks as Meaning>::at(w, ins, i) == a.answer(at, (t, r, i / a.width), i % a.width),
{
    let (h, e) = (i / a.width, i % a.width);
    assert(0 <= h < a.heads && 0 <= e < a.width) by {
        crate::proofs::last_rows::lemma_on_its_page(i, a.heads, a.width);
    }
    let q = row(ins[0][0], w[1], h as nat);
    lemma_head_asked(a, (w, ins), at, (t, r), h as nat);
    let (f, all) = (|x: Tensor| pull(q, x, w[1]) * x[e], |x: Tensor| pull(q, x, w[1]));
    let of = |j: int| a.pull(at, (t, r, h), j) * a.row(at, r, j)[e];
    let whole = |j: int| a.pull(at, (t, r, h), j);
    assert forall|x: Tensor| #[trigger]
        pull(q, x, w[1]) == coral_real_axioms::exp(scores(q, a.width as u64)(x)) by {}
    lemma_over_window(a, (w, ins), at, (t, r), (f, of));
    lemma_over_window(a, (w, ins), at, (t, r), (all, whole));
}

// ---------------------------------------------------------------- A kept row from its three parts
/// Where a row stands in the program's two arrays: its bytes, and the bits of its turned numbers.
pub type RowBytes = (spec_fn(int) -> HloNum, spec_fn(int) -> HloNum);

/// **Row `m` of the three lists is what the line says**: its codes, each byte read as a number of
/// the small format; its scales, `2^(byte - 127)`, no byte being 255; and its turned numbers.
#[verifier::opaque]
pub(crate) open spec fn parts_of_line(
    w: RunStart,
    of: RowBytes,
    (width, codes, group): (u64, u64, u64),
    (ins, m): (Seq<Seq<Tensor>>, int),
) -> bool {
    &&& forall|e: int|
        0 <= e < codes ==> rebitten(w.decode, #[trigger] (of.0)(e), Element::U8, Element::F8E4M3Fn)
            == HloNum::Real(ins[2][m][e])
    &&& forall|x: int|
        0 <= x < codes as int / group as int ==> is_power((of.0)(codes + x))
            && #[trigger] ins[3][m][x] == pow2_real((of.0)(codes + x)->Int_0 - 127)
    &&& forall|e: int|
        0 <= e < width - codes ==> rebitten(
            w.decode,
            #[trigger] (of.1)(e),
            Element::U16,
            Element::Bf16,
        ) == HloNum::Real(ins[4][m][e])
}

/// So each of its numbers is one, and it is the operator's kept row.
pub(crate) proof fn lemma_line_is_row(
    w: RunStart,
    of: RowBytes,
    (width, codes, group): (u64, u64, u64),
    (words, ins, m): (Seq<nat>, Seq<Seq<Tensor>>, int),
)
    requires
        parts_of_line(w, of, (width, codes, group), (ins, m)),
        bytes_laid((width, codes, group)).right(),
        words.len() == 8 && words[1] == width && words[2] == width - codes && words[3] == group,
    ensures
        forall|e: int|
            0 <= e < width ==> #[trigger] kept_number(w, of, bytes_laid((width, codes, group)), e)
                == HloNum::Real(kept_row(words, ins, 2, m)[e]),
        kept_row(words, ins, 2, m).len() == width,
{
    reveal(parts_of_line);
    let z = bytes_laid((width, codes, group));
    assert forall|e: int| 0 <= e < width implies #[trigger] kept_number(w, of, z, e)
        == HloNum::Real(kept_row(words, ins, 2, m)[e]) by {
        if e < codes {
            let x = e / group as int;
            assert(0 <= x < codes as int / group as int) by {
                vstd::arithmetic::div_mod::lemma_div_pos_is_pos(e, group as int);
                vstd::arithmetic::div_mod::lemma_fundamental_div_mod(codes as int, group as int);
                vstd::arithmetic::mul::lemma_mul_is_commutative(
                    group as int,
                    codes as int / group as int,
                );
                vstd::arithmetic::div_mod::lemma_multiply_divide_lt(
                    e,
                    group as int,
                    codes as int / group as int,
                );
            }
            assert(ins[3][m][x] == pow2_real((of.0)(codes + x)->Int_0 - 127));
        }
    }
}

/// The line of the two arrays at which position `j` of request `r` has its row.
pub(crate) open spec fn row_bytes(
    a: WindowAsked,
    (coded, turned): (HloMeaning, HloMeaning),
    (width, codes): (u64, u64),
    (at, r, j): (ChipAt, int, int),
) -> RowBytes {
    let line = line_at((a.calls)(at.0, at.1), r, j);
    (of_line(coded, width as int, at, line), of_line(turned, width - codes, at, line))
}

/// The three lists have, for the row at position `own` of request `r`, what the lines of its window
/// say, the oldest first and its own last.
pub(crate) open spec fn lines_listed(
    a: WindowAsked,
    arrays: (HloMeaning, HloMeaning),
    (width, codes, group): (u64, u64, u64),
    ins: Seq<Seq<Tensor>>,
    (at, t, r): (ChipAt, int, int),
) -> bool {
    let own = (a.calls)(at.0, at.1).position(t, r);
    let from = reads_from(own, a.window);
    &&& ins.len() == 5 && 0 <= own && ins[2].len() == own + 1 - from
    &&& forall|m: int|
        0 <= m < ins[2].len() ==> #[trigger] parts_of_line(
            at.0,
            row_bytes(a, arrays, (width, codes), (at, r, from + m)),
            (width, codes, group),
            (ins, m),
        )
}

/// **So they make the kept rows that are told of**, and every number of the window is one.
pub(crate) proof fn lemma_kept_rows(
    a: WindowAsked,
    arrays: (HloMeaning, HloMeaning),
    z: (u64, u64, u64),
    (words, ins): (Seq<nat>, Seq<Seq<Tensor>>),
    (at, t, r): (ChipAt, int, int),
)
    requires
        words_of_window(a, words) && a.width == z.0 && words[2] == z.0 - z.1 && words[3] == z.2,
        bytes_laid(z).right() && a.kept == lines_of_codes(arrays, z),
        lines_listed(a, arrays, z, ins, (at, t, r)),
    ensures
        ({
            let own = (a.calls)(at.0, at.1).position(t, r);
            let from = reads_from(own, a.window);
            &&& forall|m: int|
                0 <= m < ins[2].len() ==> #[trigger] kept_row(words, ins, 2, m) == a.row(
                    at,
                    r,
                    from + m,
                )
            &&& forall|j: int, e: int|
                from <= j <= own && 0 <= e < z.0 ==> #[trigger] a.number(at, r, j, e) is Real
        }),
{
    let own = (a.calls)(at.0, at.1).position(t, r);
    let from = reads_from(own, a.window);
    assert forall|m: int| 0 <= m < ins[2].len() implies #[trigger] kept_row(words, ins, 2, m)
        == a.row(at, r, from + m) by {
        let of = row_bytes(a, arrays, (z.0, z.1), (at, r, from + m));
        assert(parts_of_line(at.0, of, z, (ins, m)));
        lemma_line_is_row(at.0, of, z, (words, ins, m));
        assert forall|e: int| 0 <= e < z.0 implies kept_row(words, ins, 2, m)[e] == a.row(
            at,
            r,
            from + m,
        )[e] by {
            assert(kept_number(at.0, of, bytes_laid(z), e) == a.number(at, r, from + m, e));
        }
        assert(kept_row(words, ins, 2, m) =~= a.row(at, r, from + m));
    }
    assert forall|j: int, e: int| from <= j <= own && 0 <= e < z.0 implies #[trigger] a.number(
        at,
        r,
        j,
        e,
    ) is Real by {
        let m = j - from;
        let of = row_bytes(a, arrays, (z.0, z.1), (at, r, from + m));
        assert(parts_of_line(at.0, of, z, (ins, m)));
        lemma_line_is_row(at.0, of, z, (words, ins, m));
        assert(kept_number(at.0, of, bytes_laid(z), e) == a.number(at, r, j, e));
    }
}

} // verus!
