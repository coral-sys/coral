//! What each operator computes, over the real numbers. The formulas are those of the Mamba-2 paper
//! (arXiv 2405.21060) and of the authors' published step (state-spaces/mamba,
//! `mamba_ssm/modules/mamba2.py` at commit 6b72c122713bb769cc82c6b8e6d019c53d27d6a1,
//! `Mamba2.step`). A row holds the heads one after another, `size` numbers each. The state has
//! `states` numbers for each number of the row, so a head's matrix is `size` rows of `states`.
#[cfg(verus_keep_ghost)]
use coral::proof::math::index::{lemma_row, row};
#[cfg(verus_keep_ghost)]
use coral::proof::math::linalg::xdot;
#[cfg(verus_keep_ghost)]
use coral::proof::math::real::softplus;
#[cfg(verus_keep_ghost)]
use coral::proof::math::vector::silu;
#[cfg(verus_keep_ghost)]
use coral::author::library::conv::last_inputs;
#[cfg(verus_keep_ghost)]
use coral::author::library::delta::decay;
#[cfg(verus_keep_ghost)]
use coral::author::library::operator::attr_words;
#[cfg(verus_keep_ghost)]
use coral::spec::eval::Tensor;
#[cfg(verus_keep_ghost)]
use rwkv7_ops::shaped::{exact_of, filled, fits, input_fits};
use rwkv7_ops::shaped::{listed_sizes, Meaning, Op};
use vstd::prelude::*;

/// [`Conv`] as a library lists it.
pub type ConvOp = Op<Conv>;
/// [`StateStep`] as a library lists it.
pub type StateStepOp = Op<StateStep>;
/// [`StateRead`] as a library lists it.
pub type StateReadOp = Op<StateRead>;

verus! {

/// `a * b`, or `None` where it does not fit a word. A product of two sizes is a size.
fn product(a: u64, b: u64) -> (r: Option<u64>)
    requires
        a >= 1,
        b >= 1,
    ensures
        r matches Some(k) ==> k == a * b && k >= 1,
{
    proof {
        vstd::arithmetic::mul::lemma_mul_strictly_positive(a as int, b as int);
    }
    a.checked_mul(b)
}

// ---------------------------------------------------------------- conv
/// `external.mamba2/conv`. Words: channels, taps. Each channel by itself: the activation (`silu`)
/// of the weighted sum of its last `taps + 1` inputs, the step's own the last, and the channel's
/// bias. It is `coral/conv-step` with a bias, which the authors' layer has.
pub struct Conv;

impl Meaning for Conv {
    open spec fn name() -> Seq<char> {
        "external.mamba2/conv"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.mamba2/conv"
    }

    open spec fn begins() -> bool {
        true
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[1] * w[0], w[0], w[0] * (w[1] + 1), w[0]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        silu(
            xdot(last_inputs(ins[0], ins[1], w[1], i as nat), row(ins[2], w[1] + 1, i as nat))
                + ins[3][i],
        )
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 2 || w[0] < 1 || w[1] < 1 {
            return None;
        }
        let takes = listed_sizes(
            &[product(w[1], w[0])?, w[0], product(w[0], w[1].checked_add(1)?)?, w[0]],
        );
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[0]))
    }
}

// ---------------------------------------------------------------- state-step
/// The words are heads, size, states: the lengths of the state and of a row.
fn state_and_row(w: &[u64]) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some(x) ==> {
            let v = attr_words(w@);
            &&& v.len() == 3 && v[0] >= 1 && v[1] >= 1 && v[2] >= 1
            &&& x.0 == v[0] * v[1] * v[2] && x.1 == v[0] * v[1] && x.0 >= 1 && x.1 >= 1
        },
{
    if w.len() != 3 || w[0] < 1 || w[1] < 1 || w[2] < 1 {
        return None;
    }
    let n = product(w[0], w[1])?;
    Some((product(n, w[2])?, n))
}

/// `external.mamba2/state-step`. Words: heads, size, states. The state after the token. With `t`
/// the softplus of a head's step and its bias, and `a` the exponential of the head's logarithm of
/// the rate, the head's matrix keeps `exp(-a t)` of itself and gains `t` times the row's number
/// times what the token writes to the state.
pub struct StateStep;

impl Meaning for StateStep {
    open spec fn name() -> Seq<char> {
        "external.mamba2/state-step"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.mamba2/state-step"
    }

    open spec fn begins() -> bool {
        true
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1] * w[2], w[0] * w[1], w[2], w[0], w[0], w[0]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1] * w[2]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        // The row's number that the place belongs to, its state, and its head.
        let (line, j) = (i / w[2] as int, i % w[2] as int);
        let h = line / w[1] as int;
        let (x, b, dt, bias, a_log) = (ins[1], ins[2], ins[3], ins[4], ins[5]);
        ins[0][i] * decay(dt[h], a_log[h], bias[h]) + softplus(dt[h] + bias[h]) * b[j] * x[line]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        let (state, n) = state_and_row(w)?;
        let takes = listed_sizes(&[state, n, w[2], w[0], w[0], w[0]]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, state))
    }
}

// ---------------------------------------------------------------- state-read
/// `external.mamba2/state-read`. Words: heads, size, states. Inputs: the state **after** the token,
/// the row, what the token reads of each state, and each head's direct part. A number of the result
/// is its line of the state times what is read, plus the row's own number times the head's direct
/// part.
pub struct StateRead;

impl Meaning for StateRead {
    open spec fn name() -> Seq<char> {
        "external.mamba2/state-read"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.mamba2/state-read"
    }

    open spec fn begins() -> bool {
        false
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1] * w[2], w[0] * w[1], w[2], w[0]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        xdot(row(ins[0], w[2], i as nat), ins[2]) + ins[3][i / w[1] as int] * ins[1][i]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        let (state, n) = state_and_row(w)?;
        let takes = listed_sizes(&[state, n, w[2], w[0]]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }
}

// ---------------------------------------------------------------- examples
/// **What is read of a state**, with one head of two numbers and one state each: 3 and 4 in the
/// state, read by 2, are 6 and 8; the direct part, 10 times the row's 1 and -1, makes them 16 and
/// -2.
proof fn example_state_read()
    ensures
        exact_of::<StateRead>(
            seq![1nat, 2nat, 1nat],
            seq![
                seq![seq![3real, 4real]],
                seq![seq![1real, -1real]],
                seq![seq![2real]],
                seq![seq![10real]],
            ],
        ) == Some(seq![16real, -2real]),
{
    let w = seq![1nat, 2nat, 1nat];
    // The products and quotients of these small numbers.
    vstd::arithmetic::mul::lemma_mul_basics(0);
    vstd::arithmetic::mul::lemma_mul_basics(1);
    vstd::arithmetic::mul::lemma_mul_basics(2);
    vstd::arithmetic::div_mod::lemma_basic_div(0, 2);
    vstd::arithmetic::div_mod::lemma_basic_div(1, 2);
    assert(w[0] == 1 && w[1] == 2 && w[2] == 1 && w[0] * w[1] == 2 && w[0] * w[1] * w[2] == 2);
    let ins = seq![
        seq![seq![3real, 4real]],
        seq![seq![1real, -1real]],
        seq![seq![2real]],
        seq![seq![10real]],
    ];
    assert(StateRead::takes(w) =~= seq![2nat, 2nat, 1nat, 1nat]);
    assert(input_fits::<StateRead>(w, ins, 0) && input_fits::<StateRead>(w, ins, 1) && input_fits::<
        StateRead,
    >(w, ins, 2) && input_fits::<StateRead>(w, ins, 3));
    assert(fits::<StateRead>(w, ins));
    let f = filled::<StateRead>(w, ins);
    assert(f[0] == ins[0][0] && f[1] == ins[1][0] && f[2] == ins[2][0] && f[3] == ins[3][0]);
    lemma_row(f[0], 2, 1, 0);
    lemma_row(f[0], 2, 1, 1);
    assert(row(f[0], 1, 0)[0] == 3real && row(f[0], 1, 1)[0] == 4real);
    lemma_dot_of_one(row(f[0], 1, 0), f[2]);
    lemma_dot_of_one(row(f[0], 1, 1), f[2]);
    assert(3real * 2real + 10real * 1real == 16real) by (compute);
    assert(4real * 2real + 10real * -1real == -2real) by (compute);
    assert(StateRead::at(w, f, 0) == 16real);
    assert(StateRead::at(w, f, 1) == -2real);
    assert(StateRead::gives(w) == 2);
    assert(exact_of::<StateRead>(w, ins)->Some_0 =~= seq![16real, -2real]);
}

/// The dot product of two lists of one number.
proof fn lemma_dot_of_one(a: Tensor, b: Tensor)
    requires
        a.len() == 1,
    ensures
        xdot(a, b) == a[0] * b[0],
{
    coral::proof::math::linalg::lemma_xdot(a, b);
    let f = |j: int| a[j] * b[j];
    coral::proof::math::sum::lemma_sum_range_last(f, 0, 1);
    coral::proof::math::sum::lemma_sum_range_empty(f, 0, 0);
}

} // verus!
