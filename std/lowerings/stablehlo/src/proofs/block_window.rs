//! **The window's one piece is the contract's window** (`lemma_window`): of the places that a row
//! is shown, those that it reads are one unbroken stretch, and in it stand the last rows that are
//! kept, the oldest first. Then a sum over the places read is the contract's sum over the window,
//! for any function of a kept row.
//!
//! So a reader has to say nothing but where its stretch begins (`stretch`). It may read whole
//! pages, and what stands beside the stretch may be anything.
#[cfg(verus_keep_ghost)]
use super::block_softmax::{over_all, ShownPlaces};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// **The places read are `rows.len()` in a row, from `first` on, and `rows` stand there.**
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn stretch(p: ShownPlaces, first: int, rows: Seq<Tensor>) -> bool {
    &&& 0 <= first && first + rows.len() <= p.many
    &&& forall|k: int|
        0 <= k < p.many ==> #[trigger] (p.sees)(k) == (first <= k < first + rows.len())
    &&& forall|k: int| first <= k < first + rows.len() ==> #[trigger] (p.key)(k) == rows[k - first]
}

/// How many rows a window reads: all, if there are no more than it has room for.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn in_window(count: nat, window: nat) -> nat {
    if count <= window {
        count
    } else {
        window
    }
}

/// The last rows of `count`, as many as the window reads.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn last_of(row: spec_fn(int) -> Tensor, count: nat, window: nat) -> Seq<Tensor> {
    let last = in_window(count, window);
    Seq::new(last, |m: int| row(count - last + m))
}

/// What a row reads is the sum over the rows of the stretch.
proof fn lemma_over_stretch(
    p: ShownPlaces,
    first: int,
    rows: Seq<Tensor>,
    f: spec_fn(Tensor) -> real,
)
    requires
        stretch(p, first, rows),
    ensures
        p.over(f) == sum_range(|m: int| f(rows[m]), 0, rows.len() as int),
{
    let by = |k: int|
        if (p.sees)(k) {
            f((p.key)(k))
        } else {
            0real
        };
    let of = |m: int| f(rows[m]);
    let (n, end) = (rows.len() as int, first + rows.len());
    assert(p.over(f) == sum_range(by, 0, p.many));
    lemma_sum_range_split(by, 0, first, p.many);
    lemma_sum_range_split(by, first, end, p.many);
    assert forall|k: int| 0 <= k < first implies #[trigger] by(k) == 0real by {
        assert(!(p.sees)(k));
    }
    lemma_sum_range_zero(by, 0, first);
    assert forall|k: int| end <= k < p.many implies #[trigger] by(k) == 0real by {
        assert(!(p.sees)(k));
    }
    lemma_sum_range_zero(by, end, p.many);
    assert forall|m: int| 0 <= m < n implies #[trigger] of(m) == by(m + first) by {
        let k = m + first;
        assert((p.sees)(k) && (p.key)(k) == rows[k - first]);
    }
    lemma_sum_range_shift(by, of, first, 0, n);
}

/// **The window's piece is the contract's window**: the sum over it is the sum over the last rows
/// of `count`, the first sum of `coral/attend-blocks`' `over_read`.
pub proof fn lemma_window(
    (p, first): (ShownPlaces, int),
    (row, count, window): (spec_fn(int) -> Tensor, nat, nat),
    f: spec_fn(Tensor) -> real,
)
    requires
        stretch(p, first, last_of(row, count, window)),
    ensures
        over_all(seq![p], f) == sum_range(
            |m: int| f(row(m)),
            count - in_window(count, window),
            count as int,
        ),
{
    let (rows, last) = (last_of(row, count, window), in_window(count, window));
    let (of, all) = (|m: int| f(rows[m]), |m: int| f(row(m)));
    lemma_over_stretch(p, first, rows, f);
    let before = count - last;
    assert forall|m: int| 0 <= m < last implies #[trigger] of(m) == all(m + before) by {
        assert(count - last + m == m + before);
    }
    lemma_sum_range_shift(all, of, before, 0, last as int);
    assert(seq![p].drop_last() =~= Seq::<ShownPlaces>::empty() && seq![p].last() == p);
    reveal_with_fuel(over_all, 2);
}

/// Three places of which a row reads the last two, for a window of two rows out of three; and a
/// piece that begins one place early is not that stretch.
proof fn example_window()
    ensures
        ({
            let (a, b, c) = (seq![1real], seq![2real], seq![3real]);
            let row = |m: int| seq![a, b, c][m];
            let p = ShownPlaces { many: 3, sees: |k: int| 1 <= k, key: |k: int| seq![a, b, c][k] };
            &&& stretch(p, 1, last_of(row, 3, 2))
            &&& !stretch(p, 0, last_of(row, 3, 2))
        }),
{
    let (a, b, c) = (seq![1real], seq![2real], seq![3real]);
    let p = ShownPlaces { many: 3, sees: |k: int| 1 <= k, key: |k: int| seq![a, b, c][k] };
    assert(!(p.sees)(0));
}

} // verus!
