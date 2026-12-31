//! **A step that reads the values of one step before and of `d` steps before** ([`Advance`]). It
//! reads both in one state, the last `d` values, which it makes anew: the oldest leaves and its own
//! comes last.
//!
//! So a step is told nothing of older steps by number. That the state's first row is the value of
//! `d` steps before is a fact about the recurrence, and it is proved here ([`lemma_last_values`]).
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
// The fields of a ghost struct stay in a plain build.
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use rwkv7_ops::shaped::zeros;
use rwkv7_ops::shaped::{listed_sizes, Meaning, Op};
use vstd::prelude::*;

/// The operator, as a library lists it.
pub type AdvanceOp = Op<Advance>;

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

/// `external.state/advance`. Words: `n`, the numbers of a value, and `d`, how many values the state
/// has. Inputs: the state of the step before, `d` values, the oldest first, or none; the step's own
/// row; the weights `near` and `far`. The result is the state after the step: the old values but
/// the oldest, then `row + near * (the last) + far * (the oldest)`, number by number.
pub struct Advance;

impl Meaning for Advance {
    open spec fn name() -> Seq<char> {
        "external.state/advance"@
    }

    fn name_exec() -> (s: &'static str) {
        "external.state/advance"
    }

    open spec fn begins() -> bool {
        true
    }

    open spec fn sized(w: Seq<nat>) -> bool {
        w.len() == 2 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn takes(w: Seq<nat>) -> Seq<nat> {
        seq![w[1] * w[0], w[0], w[0], w[0]]
    }

    open spec fn gives(w: Seq<nat>) -> nat {
        w[1] * w[0]
    }

    open spec fn at(w: Seq<nat>, ins: Seq<Tensor>, i: int) -> real {
        // Where the last value begins.
        let (n, last, old) = (w[0] as int, (w[1] - 1) * w[0], ins[0]);
        if i < last {
            old[i + n]
        } else {
            let c = i - last;
            ins[1][c] + ins[2][c] * old[last + c] + ins[3][c] * old[c]
        }
    }

    fn sizes(w: &[u64]) -> (r: Option<(Vec<u64>, u64)>) {
        if w.len() != 2 || w[0] < 1 || w[1] < 1 {
            return None;
        }
        let (n, state) = (w[0], product(w[1], w[0])?);
        let takes = listed_sizes(&[state, n, n, n]);
        assert(attr_words(takes@) =~= Self::takes(attr_words(w@)));
        Some((takes, state))
    }
}

/// The rows of a text and the two weights.
pub ghost struct Text {
    /// The row of each token.
    pub rows: Seq<Tensor>,
    /// What a number takes of the value one step before.
    pub near: Tensor,
    /// And of the one `d` steps before.
    pub far: Tensor,
}

/// **The recurrence, with no state**: number `c` of the value of step `t`, from the values of steps
/// `t - 1` and `t - d`. Before the text there are zeros.
pub open spec fn value(x: Text, d: nat, t: int, c: int) -> real
    decreases t + d,
{
    if t < 0 || d == 0 {
        0real
    } else {
        x.rows[t][c] + x.near[c] * value(x, d, t - 1, c) + x.far[c] * value(x, d, t - d, c)
    }
}

/// The state after step `t`, by the operator: each step from what the one before left. Before the
/// first step it is the zeros that the operator takes for none.
pub open spec fn state_after(x: Text, n: nat, d: nat, t: int) -> Tensor
    decreases t + 1,
{
    if t < 0 {
        zeros(d * n)
    } else {
        let old = state_after(x, n, d, t - 1);
        Seq::new(d * n, |i: int| Advance::at(seq![n, d], seq![old, x.rows[t], x.near, x.far], i))
    }
}

/// Number `c` of value `r` of the state stands among its `d * n` numbers, and before the last value
/// unless `r` is that one.
proof fn lemma_place(n: nat, d: nat, r: int, c: int)
    requires
        0 <= r < d && 0 <= c < n,
    ensures
        0 <= r * n + c < d * n,
        r < d - 1 ==> r * n + c < (d - 1) * n && (r * n + c) + n == (r + 1) * n + c,
        r == d - 1 ==> r * n + c == (d - 1) * n + c,
{
    vstd::arithmetic::mul::lemma_mul_nonnegative(r, n as int);
    vstd::arithmetic::mul::lemma_mul_inequality(r + 1, d as int, n as int);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(n as int, r, 1);
    vstd::arithmetic::mul::lemma_mul_basics(n as int);
    if r < d - 1 {
        vstd::arithmetic::mul::lemma_mul_inequality(r + 1, d - 1, n as int);
    }
}

/// **The state holds the values of the last `d` steps, the oldest first**: after step `t` its value
/// `r` is that of step `t - (d - 1) + r`. So the two that step `t + 1` reads, its last and its
/// first, are the values of one step and of `d` steps before itself.
pub proof fn lemma_last_values(x: Text, n: nat, d: nat, t: int, r: int, c: int)
    requires
        0 <= r < d && 0 <= c < n,
        t >= -1,
    ensures
        state_after(x, n, d, t).len() == d * n,
        0 <= r * n + c < d * n,
        state_after(x, n, d, t)[r * n + c] == value(x, d, t - (d - 1) + r, c),
    decreases t + 1,
{
    lemma_place(n, d, r, c);
    if t >= 0 {
        let (old, i) = (state_after(x, n, d, t - 1), r * n + c);
        let (w, ins) = (seq![n, d], seq![old, x.rows[t], x.near, x.far]);
        assert(w[0] == n && w[1] == d && ins[0] == old && ins[1] == x.rows[t] && ins[2] == x.near
            && ins[3] == x.far);
        assert(state_after(x, n, d, t)[i] == Advance::at(w, ins, i));
        if r < d - 1 {
            lemma_last_values(x, n, d, t - 1, r + 1, c);
        } else {
            lemma_last_values(x, n, d, t - 1, d - 1, c);
            lemma_last_values(x, n, d, t - 1, 0, c);
            vstd::arithmetic::mul::lemma_mul_basics(n as int);
        }
    }
}

} // verus!
