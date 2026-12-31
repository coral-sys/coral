//! What each operator computes, over the real numbers. The formulas are those of the RWKV-7 paper
//! (arXiv 2503.14456) and of the authors' published step (BlinkDL/RWKV-LM,
//! `RWKV-v7/rwkv_v7_numpy.py`). A row holds the heads one after another, `size` numbers each.
#[cfg(verus_keep_ghost)]
use crate::shaped::{exact_of, filled, fits, input_fits, zeros};
use crate::shaped::{listed_sizes, Meaning, Op};
#[cfg(verus_keep_ghost)]
use coral::proof::math::index::row;
#[cfg(verus_keep_ghost)]
use coral::proof::math::linalg::{xcol, xdot};
#[cfg(verus_keep_ghost)]
use coral::proof::math::real::root;
#[cfg(verus_keep_ghost)]
use coral::proof::math::sum::sum;
#[cfg(verus_keep_ghost)]
use coral::author::library::operator::attr_words;
#[cfg(verus_keep_ghost)]
use coral::proof::real_functions::exp;
#[cfg(verus_keep_ghost)]
use coral::spec::eval::Tensor;
use vstd::prelude::*;

/// [`GroupNorm`] as a library lists it.
pub type GroupNormOp = Op<GroupNorm>;
/// [`TokenMix`] as a library lists it.
pub type TokenMixOp = Op<TokenMix>;
/// [`LowRank`] as a library lists it.
pub type LowRankOp = Op<LowRank>;
/// [`StateStep`] as a library lists it.
pub type StateStepOp = Op<StateStep>;
/// [`StateRead`] as a library lists it.
pub type StateReadOp = Op<StateRead>;
/// [`TimeOut`] as a library lists it.
pub type TimeOutOp = Op<TimeOut>;
/// [`SquareRelu`] as a library lists it.
pub type SquareReluOp = Op<SquareRelu>;

verus! {

// ---------------------------------------------------------------- the functions that the formulas
// name
/// The sigmoid.
pub open spec fn sigmoid(x: real) -> real {
    1real / (1real + exp(-x))
}

/// The hyperbolic tangent.
pub open spec fn tanh(x: real) -> real {
    (exp(x) - exp(-x)) / (exp(x) + exp(-x))
}

/// How much of itself the state keeps: `exp(-exp(-1/2) sigmoid(x))`, a number between `exp(-0.61)`
/// and 1.
pub open spec fn kept(x: real) -> real {
    exp(-(exp(-1real / 2real) * sigmoid(x)))
}

/// The mean of the numbers of `x`.
pub open spec fn mean(x: Tensor) -> real {
    sum(x) / (x.len() as real)
}

/// Each number of `x` less the mean of `x`.
pub open spec fn centred(x: Tensor) -> Tensor {
    Seq::new(x.len(), |i: int| x[i] - mean(x))
}

/// The square root of the mean square of `x` plus `epsilon`. The root is there for every `x` if
/// `epsilon` is above 0.
pub open spec fn spread(x: Tensor, epsilon: real) -> real {
    root(2, xdot(x, x) / (x.len() as real) + epsilon)->Some_0
}

/// The length of `x`, or `10^-12` if that is more.
pub open spec fn length_of(x: Tensor) -> real {
    let (n, least) = (root(2, xdot(x, x))->Some_0, 1real / 1000000000000real);
    if n >= least {
        n
    } else {
        least
    }
}

/// `x` over its length.
pub open spec fn unit(x: Tensor) -> Tensor {
    Seq::new(x.len(), |i: int| x[i] / length_of(x))
}

/// The products of two rows, number by number.
pub open spec fn times(x: Tensor, y: Tensor) -> Tensor {
    Seq::new(x.len(), |i: int| x[i] * y[i])
}

/// The key that is written: `k (1 + (a - 1) s)`, with the token's rate `a` and the weight `s`.
pub open spec fn written(k: Tensor, a: Tensor, s: Tensor) -> Tensor {
    Seq::new(k.len(), |i: int| k[i] + k[i] * (a[i] - 1real) * s[i])
}

/// `a * b`, or `None` where it does not fit a word.
fn product(a: u64, b: u64) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> k == a * b,
{
    a.checked_mul(b)
}

// ---------------------------------------------------------------- group-norm
/// `external.rwkv7/group-norm`. Words: groups, each, epsilon as numerator and denominator. Each
/// group of the row goes to mean 0 and variance 1, and then each number has its own scale and
/// offset. With one group it is the layer norm.
pub struct GroupNorm;

impl Meaning for GroupNorm {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/group-norm"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/group-norm"
    }

    open spec fn begins() -> bool {
        false
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1], w[0] * w[1], w[0] * w[1]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        let each = w[1] as int;
        let group = centred(row(ins[0], w[1], (i / each) as nat));
        group[i % each] / spread(group, w[2] as real / w[3] as real) * ins[1][i] + ins[2][i]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 4 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 {
            return None;
        }
        let n = product(w[0], w[1])?;
        let takes = listed_sizes(&[n, n, n]);
        proof {
            lemma_some(w@[0] as nat, w@[1] as nat);
            assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        }
        Some((takes, n))
    }
}

/// A product of two sizes is a size.
proof fn lemma_some(a: nat, b: nat)
    requires
        a >= 1,
        b >= 1,
    ensures
        a * b >= 1,
{
    vstd::arithmetic::mul::lemma_mul_strictly_positive(a as int, b as int);
}

// ---------------------------------------------------------------- token-mix
/// `external.rwkv7/token-mix`. Words: width. Each number of the row moves toward the other row's by
/// its share. RWKV-7 mixes in the row of the token before, which a request's first token does not
/// have, and, in the later layers, the first layer's value of the same token.
pub struct TokenMix;

impl Meaning for TokenMix {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/token-mix"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/token-mix"
    }

    open spec fn begins() -> bool {
        true
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 1 && w[0] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0], w[0], w[0]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        ins[1][i] + ins[2][i] * (ins[0][i] - ins[1][i])
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 1 || w[0] < 1 {
            return None;
        }
        let takes = listed_sizes(&[w[0], w[0], w[0]]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[0]))
    }
}

// ---------------------------------------------------------------- low-rank
/// `external.rwkv7/low-rank`. Words: in, rank, out, inner, outer. The row goes through two small
/// matrices with the function `inner` between them (0: none, 1: the hyperbolic tangent, 2: the
/// sigmoid), then the offset is added and the function `outer` taken (0: neither, 1: the sigmoid,
/// 2: [`kept`]). Both matrices lie as the checkpoint has them, `in` rows of `rank` and `rank` rows
/// of `out`.
pub struct LowRank;

/// The function between the matrices.
pub open spec fn inner(f: nat, x: real) -> real {
    if f == 0 {
        x
    } else if f == 1 {
        tanh(x)
    } else {
        sigmoid(x)
    }
}

/// The function after them.
pub open spec fn outer(f: nat, x: real) -> real {
    if f == 0 {
        x
    } else if f == 1 {
        sigmoid(x)
    } else {
        kept(x)
    }
}

impl Meaning for LowRank {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/low-rank"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/low-rank"
    }

    open spec fn begins() -> bool {
        false
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] <= 2 && w[4] <= 2
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        let three = seq![w[0], w[0] * w[1], w[1] * w[2]];
        if w[4] == 0 {
            three
        } else {
            three.push(w[2])
        }
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[2]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        let between = Seq::new(
            w[1],
            |r: int| inner(w[3], xdot(ins[0], xcol(ins[1], w[0], w[1], r as nat))),
        );
        let sum = xdot(between, xcol(ins[2], w[1], w[2], i as nat));
        outer(
            w[4],
            if w[4] == 0 {
                sum
            } else {
                sum + ins[3][i]
            },
        )
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 5 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] > 2 || w[4] > 2 {
            return None;
        }
        let (down, up) = (product(w[0], w[1])?, product(w[1], w[2])?);
        let takes = if w[4] == 0 {
            listed_sizes(&[w[0], down, up])
        } else {
            listed_sizes(&[w[0], down, up, w[2]])
        };
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[2]))
    }
}

// ---------------------------------------------------------------- state-step
/// `external.rwkv7/state-step`. Words: heads, size. A head's state is a matrix of `size` rows, one
/// for each number of the value, each of `size` numbers, one for each number of the key. Inputs:
/// the state of the step before, or none; the decay; the key; the value; the rate; and two weights,
/// the key's scale before it is brought to length 1, and its scale as it is written. The state
/// after the token: each column decays by its own number, what the state answers to the key goes
/// out along the key as fast as the rate says, and the value comes in along the key.
pub struct StateStep;

/// The sizes of a state and of a row, for the operators whose words are heads and size.
fn state_and_row(w: &[u64]) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some(x) ==> {
            let v = attr_words(w@);
            &&& v.len() == 2 && v[0] >= 1 && v[1] >= 1
            &&& x.0 == v[0] * v[1] * v[1] && x.1 == v[0] * v[1] && x.0 >= 1 && x.1 >= 1
        },
{
    if w.len() != 2 || w[0] < 1 || w[1] < 1 {
        return None;
    }
    let n = product(w[0], w[1])?;
    let state = product(n, w[1])?;
    proof {
        lemma_some(w@[0] as nat, w@[1] as nat);
        lemma_some(n as nat, w@[1] as nat);
    }
    Some((state, n))
}

impl Meaning for StateStep {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/state-step"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/state-step"
    }

    open spec fn begins() -> bool {
        true
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        let n = w[0] * w[1];
        seq![w[0] * w[1] * w[1], n, n, n, n, n, n]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        let size = w[1] as int;
        // The row of the state and its place in it; the head; the number of the head's row that the
        // place stands for.
        let (line, j) = (i / size, i % size);
        let head = line / size;
        let c = head * size + j;
        let (decay, k, v, a) = (ins[1], ins[2], ins[3], ins[4]);
        let old = row(ins[0], w[1], line as nat);
        let along = unit(row(times(k, ins[5]), w[1], head as nat));
        old[j] * decay[c] - xdot(old, along) * along[j] * a[c] + v[line] * written(k, a, ins[6])[c]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        let (state, n) = state_and_row(w)?;
        let takes = listed_sizes(&[state, n, n, n, n, n, n]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, state))
    }
}

// ---------------------------------------------------------------- state-read
/// `external.rwkv7/state-read`. Words: heads, size. Inputs: the state **after** the token, and the
/// receptance. Each row of a head's matrix times the head's receptance.
pub struct StateRead;

impl Meaning for StateRead {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/state-read"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/state-read"
    }

    open spec fn begins() -> bool {
        false
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0] * w[1] * w[1], w[0] * w[1]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        xdot(row(ins[0], w[1], i as nat), row(ins[1], w[1], (i / w[1] as int) as nat))
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        let (state, n) = state_and_row(w)?;
        let takes = listed_sizes(&[state, n]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }
}

// ---------------------------------------------------------------- time-out
/// `external.rwkv7/time-out`. Words: heads, size. Inputs: what was read of the state, after its
/// norm; the receptance; the key; the rate; the value; the gate; and two weights, the key's scale
/// as it is written and the scale of the token's own part. Each head adds to what was read its
/// value times one number, the dot product of the receptance (times the second weight) with the
/// written key; then the gate multiplies every number.
pub struct TimeOut;

impl Meaning for TimeOut {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/time-out"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/time-out"
    }

    open spec fn begins() -> bool {
        false
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        Seq::new(8, |i: int| w[0] * w[1])
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0] * w[1]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        let head = (i / w[1] as int) as nat;
        let own = xdot(
            row(times(ins[1], ins[7]), w[1], head),
            row(written(ins[2], ins[3], ins[6]), w[1], head),
        );
        (ins[0][i] + own * ins[4][i]) * ins[5][i]
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        let (state, n) = state_and_row(w)?;
        let takes = listed_sizes(&[n, n, n, n, n, n, n, n]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, n))
    }
}

// ---------------------------------------------------------------- square-relu
/// `external.rwkv7/square-relu`. Words: length. The square of each number that is above 0, else 0.
pub struct SquareRelu;

impl Meaning for SquareRelu {
    open spec fn name() -> Seq<char> {
        "external.rwkv7/square-relu"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.rwkv7/square-relu"
    }

    open spec fn begins() -> bool {
        false
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 1 && w[0] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[0]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        if ins[0][i] > 0real {
            ins[0][i] * ins[0][i]
        } else {
            0real
        }
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 1 || w[0] < 1 {
            return None;
        }
        let takes = listed_sizes(&[w[0]]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, w[0]))
    }
}

// ---------------------------------------------------------------- examples
/// **The first token mixes in zeros, the second the row before.** With a share of a quarter, 8 and
/// -4 go to 6 and -3; beside a row of 0 and 4 to 6 and -2.
proof fn example_token_mix()
    ensures
        ({
            let (now, share) = (
                seq![seq![8real, -4real]],
                seq![seq![1real / 4real, 1real / 4real]],
            );
            &&& exact_of::<TokenMix>(seq![2nat], seq![Seq::empty(), now, share]) == Some(
                seq![6real, -3real],
            )
            &&& exact_of::<TokenMix>(seq![2nat], seq![seq![seq![0real, 4real]], now, share])
                == Some(seq![6real, -2real])
        }),
{
    let (w, now, share) = (
        seq![2nat],
        seq![seq![8real, -4real]],
        seq![seq![1real / 4real, 1real / 4real]],
    );
    let (first, second) = (
        seq![Seq::empty(), now, share],
        seq![seq![seq![0real, 4real]], now, share],
    );
    assert(input_fits::<TokenMix>(w, first, 0) && input_fits::<TokenMix>(w, first, 1)
        && input_fits::<TokenMix>(w, first, 2));
    assert(input_fits::<TokenMix>(w, second, 0) && input_fits::<TokenMix>(w, second, 1)
        && input_fits::<TokenMix>(w, second, 2));
    assert(fits::<TokenMix>(w, first) && fits::<TokenMix>(w, second));
    let (f, s) = (filled::<TokenMix>(w, first), filled::<TokenMix>(w, second));
    assert(f[0] == zeros(2) && f[1] == now[0] && f[2] == share[0]);
    assert(s[0] == seq![0real, 4real] && s[1] == now[0] && s[2] == share[0]);
    assert(8real + 1real / 4real * (0real - 8real) == 6real) by (compute);
    assert(-4real + 1real / 4real * (0real - -4real) == -3real) by (compute);
    assert(-4real + 1real / 4real * (4real - -4real) == -2real) by (compute);
    assert(TokenMix::at(w, f, 0) == 6real && TokenMix::at(w, f, 1) == -3real);
    assert(TokenMix::at(w, s, 0) == 6real && TokenMix::at(w, s, 1) == -2real);
    assert(exact_of::<TokenMix>(w, first)->Some_0 =~= seq![6real, -3real]);
    assert(exact_of::<TokenMix>(w, second)->Some_0 =~= seq![6real, -2real]);
}

} // verus!
