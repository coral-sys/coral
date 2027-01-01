//! A tensor of several rows, built one row at a time. An operator that treats every row alike only
//! states what it does to one row. Beside it stand the checks of formats and lengths that the
//! operators share.
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_index_digits, lemma_row, lemma_split_digits, row};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// `n` rows of `width`: row `p` is `f(p)`.
// verus-lint: allow(no-new-open-spec): what every row operator is stated with
#[verifier::opaque]
pub open spec fn by_row(n: nat, width: nat, f: spec_fn(nat) -> Tensor) -> Tensor {
    Seq::new(n * width, |i: int| f((i / width as int) as nat)[i % width as int])
}

/// There are `n` inputs, and each is one tensor.
#[verifier::opaque]
pub open spec fn single(ins: Seq<Seq<Tensor>>, n: nat) -> bool {
    ins.len() == n && forall|k: int| 0 <= k < n ==> (#[trigger] ins[k]).len() == 1
}

/// `n` inputs of which each is one tensor are `single`: for a proof elsewhere that an operator has
/// a value.
pub proof fn lemma_each_is_one(ins: Seq<Seq<Tensor>>, n: nat)
    requires
        ins.len() == n,
        forall|k: int| 0 <= k < n ==> (#[trigger] ins[k]).len() == 1,
    ensures
        single(ins, n),
{
    reveal(single);
}

/// The length of `n` rows of `width`.
pub proof fn lemma_by_row_len(n: nat, width: nat, f: spec_fn(nat) -> Tensor)
    ensures
        by_row(n, width, f).len() == n * width,
{
    reveal(by_row);
}

/// The length of every tensor built by rows, for proofs that need it of more than one.
pub proof fn lemma_by_row_lens()
    ensures
        forall|n: nat, width: nat, f: spec_fn(nat) -> Tensor|
            (#[trigger] by_row(n, width, f)).len() == n * width,
{
    reveal(by_row);
}

/// Whether `w` names a number format that a result is stored in: 0 is bf16, 1 is f32.
pub fn check_number_format(w: u64) -> (r: bool)
    ensures
        r == (w == 0 || w == 1),
{
    w == 0 || w == 1
}

/// `a * b`, or `None` if it overflows a `u64`.
pub fn product(a: u64, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> k == a * b,
{
    a.checked_mul(b)
}

/// Whether `lens` has exactly the lengths `want`, one for each input. A wanted length is `None` if
/// it overflows a `u64`; no length meets it.
pub fn lens_are(lens: &[u64], want: &[Option<u64>]) -> (r: bool)
    ensures
        r ==> lens@.len() == want@.len() && forall|i: int|
            0 <= i < lens@.len() ==> #[trigger] want@[i] == Some(lens@[i]),
{
    if lens.len() != want.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < lens.len()
        invariant
            i <= lens@.len() == want@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] want@[j] == Some(lens@[j]),
        decreases lens@.len() - i,
    {
        match want[i] {
            Some(n) => if n != lens[i] {
                return false;
            },
            None => return false,
        }
        i += 1;
    }
    true
}

/// Element `c` of row `p` of a tensor built by rows.
pub proof fn lemma_by_row_at(n: nat, width: nat, f: spec_fn(nat) -> Tensor, p: nat, c: nat)
    requires
        p < n,
        c < width,
    ensures
        p * width + c < n * width,
        by_row(n, width, f)[(p * width + c) as int] == f(p)[c as int],
{
    reveal(by_row);
    lemma_digits(p, n, c, width);
    lemma_split_digits(p, c, width);
}

/// Row `p` of a tensor built by rows is `f(p)`.
pub proof fn lemma_by_row(n: nat, width: nat, f: spec_fn(nat) -> Tensor, p: nat)
    requires
        p < n,
        f(p).len() == width,
    ensures
        row(by_row(n, width, f), width, p) == f(p),
{
    let t = by_row(n, width, f);
    lemma_by_row_len(n, width, f);
    lemma_row(t, n, width, p);
    assert forall|c: nat| c < width implies row(t, width, p)[c as int] == #[trigger] f(
        p,
    )[c as int] by {
        lemma_by_row_at(n, width, f, p, c);
    }
    assert(row(t, width, p) =~= f(p));
}

/// Two tensors built from the same rows are equal.
pub proof fn lemma_by_row_ext(
    n: nat,
    width: nat,
    f: spec_fn(nat) -> Tensor,
    g: spec_fn(nat) -> Tensor,
)
    requires
        forall|p: nat| p < n ==> #[trigger] f(p) == g(p),
    ensures
        by_row(n, width, f) == by_row(n, width, g),
{
    reveal(by_row);
    let (a, b) = (by_row(n, width, f), by_row(n, width, g));
    assert forall|i: int| 0 <= i < n * width implies a[i] == b[i] by {
        lemma_index_digits(i as nat, n, width);
        assert(f((i / width as int) as nat) == g((i / width as int) as nat));
    }
    assert(a =~= b);
}

} // verus!
