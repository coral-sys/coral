//! **How many places before one are true** (`theorem_counts`): the calls of `count_before` give
//! that number. A row is cut into runs of 256, the last one filled up with 0. A run times the
//! triangle of ones is the count inside the run, and the runs' own counts times a triangle are the
//! count in the runs before it. Over the exact reals; that no number on the way is rounded on a
//! chip is the argument at `count_before`.
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Fold};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{cut::*, lines::*, sums::*},
    indices::lemma_two,
    moves::lemma_three,
    rows::cell,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Counting by runs
/// How many of the first `n` places are true.
pub(crate) open spec fn count_of(p: spec_fn(int) -> bool, n: int) -> int {
    sum_among(p, one_each_token(), n)
}

/// The places of run `j`.
spec fn of_run(p: spec_fn(int) -> bool, j: int) -> spec_fn(int) -> bool {
    |k: int| p(j * 256 + k)
}

/// How many of each run are true.
spec fn in_run(p: spec_fn(int) -> bool) -> spec_fn(int) -> int {
    |j: int| count_of(of_run(p, j), 256)
}

/// The runs before run `j`.
spec fn runs_before(j: int) -> spec_fn(int) -> bool {
    |i: int| i < j
}

/// All runs.
spec fn every_run() -> spec_fn(int) -> bool {
    |i: int| true
}

/// Those among them that stand before `q`.
spec fn below(p: spec_fn(int) -> bool, q: int) -> spec_fn(int) -> bool {
    |k: int| p(k) && k < q
}

/// What is counted is from 0 to all.
proof fn lemma_count_within(p: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
    ensures
        0 <= count_of(p, n) <= n,
    decreases n,
{
    if n > 0 {
        lemma_count_within(p, n - 1);
    }
}

/// Behind a place the count goes on with the places from there on.
proof fn lemma_goes_on(p: spec_fn(int) -> bool, a: int, from: spec_fn(int) -> bool, q: int)
    requires
        0 <= a && 0 <= q,
        forall|k: int| 0 <= k < q ==> (#[trigger] from(k) <==> p(a + k)),
    ensures
        count_of(p, a + q) == count_of(p, a) + count_of(from, q),
    decreases q,
{
    if q > 0 {
        lemma_goes_on(p, a, from, q - 1);
        assert(from(q - 1) <==> p(a + (q - 1)));
        assert(a + q - 1 == a + (q - 1));
    }
}

/// The count over a run stops at `q`.
proof fn lemma_stops(p: spec_fn(int) -> bool, q: int, n: int)
    requires
        0 <= q <= n,
    ensures
        count_of(below(p, q), n) == count_of(p, q),
    decreases n,
{
    if n > q {
        lemma_stops(p, q, n - 1);
    } else if n > 0 {
        lemma_same_places(p, below(p, q), one_each_token(), n);
    }
}

/// The sum over the first `j` of `n` numbers stops there.
proof fn lemma_sum_stops(f: spec_fn(int) -> int, j: int, n: int)
    requires
        0 <= j <= n,
    ensures
        sum_among(runs_before(j), f, n) == sum_among(every_run(), f, j),
    decreases n,
{
    if n > j {
        lemma_sum_stops(f, j, n - 1);
    } else if n > 0 {
        lemma_same_places(every_run(), runs_before(j), f, n);
    }
}

/// The runs before run `j` have together what stands before it.
proof fn lemma_runs_before(p: spec_fn(int) -> bool, j: int)
    requires
        0 <= j,
    ensures
        sum_among(every_run(), in_run(p), j) == count_of(p, j * 256),
    decreases j,
{
    if j > 0 {
        lemma_runs_before(p, j - 1);
        lemma_goes_on(p, (j - 1) * 256, of_run(p, j - 1), 256);
        assert((j - 1) * 256 + 256 == j * 256);
    }
}

/// **Before place `q` of run `j` stand the runs before it and `q` places of its own.**
proof fn lemma_count_by_runs(p: spec_fn(int) -> bool, runs: int, j: int, q: int)
    requires
        0 <= j < runs && 0 <= q < 256,
    ensures
        count_of(p, j * 256 + q) == sum_among(runs_before(j), in_run(p), runs) + count_of(
            below(of_run(p, j), q),
            256,
        ),
{
    lemma_goes_on(p, j * 256, of_run(p, j), q);
    lemma_runs_before(p, j);
    lemma_sum_stops(in_run(p), j, runs);
    lemma_stops(of_run(p, j), q, 256);
}

// ---------------------------------------------------------------- The calls
/// 1 or 0.
pub(crate) open spec fn one_or_none(b: bool) -> HloNum {
    HloNum::Real(
        if b {
            1real
        } else {
            0real
        },
    )
}

/// A number times 1 or 0.
pub(crate) proof fn lemma_term(a: real, b: bool)
    ensures
        term(HloNum::Real(a), one_or_none(b)) == HloNum::Real(
            if b {
                a
            } else {
                0real
            },
        ),
{
    reveal(two);
    reveal(two_reals);
    if b {
        assert(a * 1real == a);
    } else {
        assert(a * 0real == 0real);
    }
}

/// A fold of whole numbers as floats is their sum.
pub(crate) proof fn lemma_folded_whole(
    g: spec_fn(int) -> HloNum,
    p: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    n: int,
)
    requires
        0 <= n,
        forall|k: int|
            0 <= k < n ==> #[trigger] g(k) == HloNum::Real(
                if p(k) {
                    f(k) as real
                } else {
                    0real
                },
            ),
    ensures
        folded(Fold::Add, Element::F32, g, n) == HloNum::Real(sum_among(p, f, n) as real),
    decreases n,
{
    if n == 0 {
        reveal(neutral);
    } else {
        assert(g(n - 1) == HloNum::Real(
            if p(n - 1) {
                f(n - 1) as real
            } else {
                0real
            },
        ));
        lemma_folded_whole(g, p, f, n - 1);
        if n > 1 {
            reveal(two);
            reveal(two_reals);
        } else {
            assert(sum_among(p, f, 0) == 0);
        }
    }
}

/// The triangle of ones: above the diagonal.
proof fn lemma_triangle(n: u64, w: RunStart, c: int, k: int, t: int)
    requires
        w.exact && n <= 0x10_0000,
        0 <= k < n && 0 <= t < n,
    ensures
        cell(lower_ones_by(n)(w), c, k, t) == one_or_none(k < t),
{
    let ints = long_of(Element::I32, n, n);
    let i = seq![k, t];
    assert((means::iota(0, ints)(w).at)(c, i) == HloNum::Int(k) && (means::iota(1, ints)(w).at)(
        c,
        i,
    ) == HloNum::Int(t)) by {
        reveal(converted);
    }
    reveal(compared);
    reveal(converted);
}

/// The places of a row that are true, none past its end.
spec fn filled(p: spec_fn(int) -> bool, n: int) -> spec_fn(int) -> bool {
    |k: int| p(k) && k < n
}

/// The runs fill the row and no whole one more.
proof fn lemma_runs(n: u64)
    requires
        1 <= n <= 0x10_0000,
    ensures
        1 <= runs_of(n) <= 0x1000,
        n <= runs_of(n) * 256 < n + 256,
        n % 256 == 0 ==> runs_of(n) * 256 == n,
        n % 256 != 0 ==> runs_of(n) * 256 == n + (256 - n % 256),
{
}

/// What the row is.
spec fn is_truths(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
) -> bool {
    &&& w.exact && 1 <= size.1 <= 0x10_0000 && 0 <= at.1 < size.0
    &&& x(w).ty == long_of(Element::Bool, size.0, size.1)
    &&& forall|k: int| 0 <= k < size.1 ==> #[trigger] cell(x(w), at.0, at.1, k) == truth(p(k))
}

/// The row as 0 and 1, with 0 behind it.
proof fn lemma_padded(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
    k: int,
)
    requires
        is_truths(x, size, w, at, p),
        0 <= k < runs_of(size.1) * 256,
    ensures
        cell(padded_by(x, size)(w), at.0, at.1, k) == one_or_none(filled(p, size.1 as int)(k)),
        padded_by(x, size)(w).ty == long_of(Element::Bf16, size.0, (runs_of(size.1) * 256) as u64),
{
    let (rows, n) = size;
    let (c, r) = at;
    lemma_runs(n);
    let ones = means::convert(x, long_of(Element::Bf16, rows, n));
    if k < n {
        assert(cell(x(w), c, r, k) == truth(p(k)));
        assert(cell(ones(w), c, r, k) == one_or_none(p(k))) by {
            reveal(converted);
        }
    }
    let rest = n % 256;
    if rest != 0 {
        let more = same_everywhere(0, long_of(Element::Bf16, rows, (256 - rest) as u64));
        let parts = means::all_in(seq![ones, more], w);
        assert(parts =~= seq![ones(w), more(w)]);
        assert(parts.drop_first() =~= seq![more(w)]);
        reveal_with_fuel(behind, 3);
        let i = seq![r, k];
        if k >= n {
            assert(i.update(1, k - n) =~= seq![r, k - n]);
            assert((more(w).at)(c, seq![r, k - n]) == HloNum::Real(0real)) by {
                reveal(number);
            }
        }
    }
}

/// The runs side by side: place `q` of run `j`.
proof fn lemma_block(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
    j: int,
    q: int,
)
    requires
        is_truths(x, size, w, at, p),
        0 <= j < runs_of(size.1) && 0 <= q < 256,
    ensures
        deep(
            means::reshape(
                padded_by(x, size),
                deep_of(Element::Bf16, size.0, runs_of(size.1), 256),
            )(w),
            at.0,
            at.1,
            j,
            q,
        ) == one_or_none(of_run(filled(p, size.1 as int), j)(q)),
{
    let (rows, n) = size;
    let runs = runs_of(n);
    lemma_runs(n);
    lemma_padded(x, size, w, at, p, j * 256 + q);
    lemma_three(rows, runs, 256, at.1, j, q);
    lemma_two(rows, (runs * 256) as u64, at.1, j * 256 + q);
}

/// How many of run `j` are true before its place `q`.
proof fn lemma_in_run(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
    j: int,
    q: int,
)
    requires
        is_truths(x, size, w, at, p),
        0 <= j < runs_of(size.1) && 0 <= q < 256,
    ensures
        ({
            let (rows, runs) = (size.0, runs_of(size.1));
            let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
            let made = means::dot(
                (Seq::empty(), Seq::empty()),
                (seq![2usize], seq![0usize]),
                ones,
                lower_ones_by(256),
                deep_of(Element::F32, rows, runs, 256),
            );
            deep(made(w), at.0, at.1, j, q) == HloNum::Real(
                count_of(below(of_run(filled(p, size.1 as int), j), q), 256) as real,
            )
        }),
{
    let (rows, runs) = (size.0, runs_of(size.1));
    let (c, r) = at;
    let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
    let square = lower_ones_by(256);
    let mine = of_run(filled(p, size.1 as int), j);
    let g = |k: int| term(deep(ones(w), c, r, j, k), cell(square(w), c, k, q));
    assert forall|k: int| 0 <= k < 256 implies #[trigger] g(k) == HloNum::Real(
        if below(mine, q)(k) {
            one_each_token()(k) as real
        } else {
            0real
        },
    ) by {
        lemma_block(x, size, w, at, p, j, k);
        lemma_triangle(256, w, c, k, q);
        lemma_term(
            if mine(k) {
                1real
            } else {
                0real
            },
            k < q,
        );
    }
    lemma_folded_whole(g, below(mine, q), one_each_token(), 256);
    lemma_runs_product(
        (ones, square),
        deep_of(Element::F32, rows, runs, 256),
        (rows, runs, 256),
        w,
        (c, r, j, q),
    );
}

/// How many of run `j` are true.
proof fn lemma_of_run(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
    j: int,
)
    requires
        is_truths(x, size, w, at, p),
        0 <= j < runs_of(size.1),
    ensures
        ({
            let (rows, runs) = (size.0, runs_of(size.1));
            let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
            let made = means::reduce(
                Fold::Add,
                seq![2usize],
                means::convert(ones, deep_of(Element::F32, rows, runs, 256)),
                long_of(Element::F32, rows, runs),
            );
            cell(means::convert(made, long_of(Element::Bf16, rows, runs))(w), at.0, at.1, j)
                == HloNum::Real(in_run(filled(p, size.1 as int))(j) as real)
        }),
{
    let (rows, runs) = (size.0, runs_of(size.1));
    let (c, r) = at;
    let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
    let wide = means::convert(ones, deep_of(Element::F32, rows, runs, 256));
    let mine = of_run(filled(p, size.1 as int), j);
    let g = |k: int| deep(wide(w), c, r, j, k);
    assert forall|k: int| 0 <= k < 256 implies #[trigger] g(k) == HloNum::Real(
        if mine(k) {
            one_each_token()(k) as real
        } else {
            0real
        },
    ) by {
        lemma_block(x, size, w, at, p, j, k);
        reveal(converted);
    }
    lemma_folded_whole(g, mine, one_each_token(), 256);
    lemma_last_added(wide, long_of(Element::F32, rows, runs), (rows, runs, 256), w, (c, r, j));
    reveal(converted);
}

/// How many are true in the runs before run `j`.
proof fn lemma_in_front(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
    j: int,
)
    requires
        is_truths(x, size, w, at, p),
        0 <= j < runs_of(size.1),
    ensures
        ({
            let (rows, runs) = (size.0, runs_of(size.1));
            let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
            let of_run = means::reduce(
                Fold::Add,
                seq![2usize],
                means::convert(ones, deep_of(Element::F32, rows, runs, 256)),
                long_of(Element::F32, rows, runs),
            );
            let made = means::dot(
                (Seq::empty(), Seq::empty()),
                (seq![1usize], seq![0usize]),
                means::convert(of_run, long_of(Element::Bf16, rows, runs)),
                lower_ones_by(runs),
                long_of(Element::F32, rows, runs),
            );
            cell(made(w), at.0, at.1, j) == HloNum::Real(
                sum_among(runs_before(j), in_run(filled(p, size.1 as int)), runs as int) as real,
            )
        }),
{
    let (rows, runs) = (size.0, runs_of(size.1));
    let (c, r) = at;
    let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
    let sums = means::reduce(
        Fold::Add,
        seq![2usize],
        means::convert(ones, deep_of(Element::F32, rows, runs, 256)),
        long_of(Element::F32, rows, runs),
    );
    let sums = means::convert(sums, long_of(Element::Bf16, rows, runs));
    let square = lower_ones_by(runs);
    let f = in_run(filled(p, size.1 as int));
    let g = |i: int| term(cell(sums(w), c, r, i), cell(square(w), c, i, j));
    lemma_runs(size.1);
    let first = runs_before(j);
    assert forall|i: int| 0 <= i < runs implies #[trigger] g(i) == HloNum::Real(
        if first(i) {
            f(i) as real
        } else {
            0real
        },
    ) by {
        lemma_of_run(x, size, w, at, p, i);
        lemma_triangle(runs, w, c, i, j);
        lemma_term(f(i) as real, i < j);
    }
    lemma_folded_whole(g, first, f, runs as int);
    lemma_line_product(
        (sums, square),
        long_of(Element::F32, rows, runs),
        (rows, runs),
        w,
        (c, r, j),
    );
}

/// **Each place has the number of true ones before it.**
pub(crate) proof fn theorem_counts(
    x: HloMeaning,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
    p: spec_fn(int) -> bool,
    t: int,
)
    requires
        w.exact && 1 <= size.1 <= 0x10_0000 && 0 <= at.1 < size.0,
        x(w).ty == long_of(Element::Bool, size.0, size.1),
        forall|k: int| 0 <= k < size.1 ==> #[trigger] cell(x(w), at.0, at.1, k) == truth(p(k)),
        0 <= t < size.1,
    ensures
        cell(count_by(x, size)(w), at.0, at.1, t) == HloNum::Real(count_of(p, t) as real),
        0 <= count_of(p, t) <= t,
{
    let (rows, n) = size;
    let (c, r) = at;
    let runs = runs_of(n);
    let (j, q) = (t / 256, t % 256);
    let all_true = filled(p, n as int);
    let to = deep_of(Element::F32, rows, runs, 256);
    lemma_runs(n);
    assert(t == j * 256 + q && 0 <= j < runs);
    lemma_in_run(x, size, w, at, p, j, q);
    lemma_in_front(x, size, w, at, p, j);
    let ones = means::reshape(padded_by(x, size), deep_of(Element::Bf16, rows, runs, 256));
    let none = Seq::<usize>::empty();
    let own = means::dot((none, none), (seq![2usize], seq![0usize]), ones, lower_ones_by(256), to);
    let sums = means::reduce(
        Fold::Add,
        seq![2usize],
        means::convert(ones, to),
        long_of(Element::F32, rows, runs),
    );
    let before = means::dot(
        (none, none),
        (seq![1usize], seq![0usize]),
        means::convert(sums, long_of(Element::Bf16, rows, runs)),
        lower_ones_by(runs),
        long_of(Element::F32, rows, runs),
    );
    let both = both_counts_by(x, size);
    let (a, b) = (
        sum_among(runs_before(j), in_run(all_true), runs as int),
        count_of(below(of_run(all_true, j), q), 256),
    );
    assert(deep(both(w), c, r, j, q) == HloNum::Real((a + b) as real)) by {
        lemma_spread(before, to, w, (c, r, j, q));
        reveal(two);
        reveal(two_reals);
    }
    lemma_count_by_runs(all_true, runs as int, j, q);
    lemma_same_places(all_true, p, one_each_token(), t);
    lemma_count_within(p, t);
    // Back to one line, and without what was filled up.
    let flat_shape = long_of(Element::F32, rows, (runs * 256) as u64);
    let line = means::reshape(both, flat_shape);
    lemma_three(rows, runs, 256, r, j, q);
    assert(cell(line(w), c, r, t) == deep(both(w), c, r, j, q));
    let from = crate::builder::sliced_from(2, 1, 0);
    let i = seq![r, t];
    assert(Seq::new(i.len(), |d: int| i[d] + from[d]) =~= seq![r, t]);
}

} // verus!
