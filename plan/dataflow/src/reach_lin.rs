//! Exact linear forms over a point's coordinates and the plan's parameters, for the reindex
//! piece. A `Form` keeps one coefficient per variable (dimension or parameter), so equal terms
//! cancel as they are added; a form with every coefficient zero is its constant. Adding `k` times a
//! term, or `k` times a term with its coordinates substituted, keeps the form's value in step
//! (`val`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::manual_is_multiple_of,
    reason = "Verus specifies %, which the proofs read"
)]
use coral_spec::execution::memory::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Total values
/// A variable's value at `pt` (0 where it has none).
// verus-lint: allow(no-new-open-spec): the total value of a variable or term, unfolded by the sums that use it
pub open spec fn var_value(args: Args, pt: Point, v: Var) -> int {
    match var_val(args, pt, v) {
        Some(x) => x,
        None => 0,
    }
}

/// `sum ts[i].0 * var_value(ts[i].1)` over the first `n` terms.
// verus-lint: allow(no-new-open-spec): a recursive sum its own lemmas unfold step by step
pub open spec fn term_sum(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        term_sum(args, pt, ts, (n - 1) as nat) + ts[n - 1].0 * var_value(args, pt, ts[n - 1].1)
    }
}

/// The linear term's value at `pt`, total (strides ignored).
// verus-lint: allow(no-new-open-spec): the total value of a variable or term, unfolded by the sums that use it
pub open spec fn lv(args: Args, pt: Point, l: Linear) -> int {
    l.constant + term_sum(args, pt, l.terms, l.terms.len())
}

/// Every variable of the terms has a value at `pt`.
#[verifier::opaque]
pub open spec fn terms_def(args: Args, pt: Point, ts: Seq<(int, Var)>) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> (#[trigger] var_val(args, pt, ts[i].1)) is Some
}

proof fn lemma_terms_total(args: Args, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        n <= ts.len(),
        terms_def(args, pt, ts),
    ensures
        sum_terms(args, pt, ts, n) == Some(term_sum(args, pt, ts, n)),
    decreases n,
{  /* reveals */
    reveal(terms_def);
    if n > 0 {
        lemma_terms_total(args, pt, ts, (n - 1) as nat);
        assert(var_val(args, pt, ts[n - 1].1) is Some);
    }
}

/// A stride-free term whose variables all have values evaluates to its total value.
pub proof fn lemma_linear_value_eval(args: Args, pt: Point, l: Linear)
    requires
        l.stride_terms.len() == 0,
        terms_def(args, pt, l.terms),
    ensures
        eval_linear(args, pt, l) == Some(lv(args, pt, l)),
{  /* reveals */
    reveal(terms_def);
    lemma_terms_total(args, pt, l.terms, l.terms.len());
    reveal_with_fuel(sum_strides, 1);
}

// ---------------------------------------------------------------- Forms
/// A variable key: kind 0 is dimension `i`, kind 1 is parameter `i`.
// verus-lint: allow(no-new-open-spec): the total value of a variable or term, unfolded by the sums that use it
pub open spec fn key_var(k: (u64, u64)) -> Var {
    if k.0 == 0 {
        Var::Dim(DimId(k.1 as nat))
    } else {
        Var::Param(ParamId(k.1 as nat))
    }
}

/// `sum t[i].1 * var_value(key t[i].0)` over the first `n` pairs.
// verus-lint: allow(no-new-open-spec): a recursive sum its own lemmas unfold step by step
pub open spec fn form_sum(args: Args, pt: Point, t: Seq<((u64, u64), i64)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        form_sum(args, pt, t, (n - 1) as nat) + t[n - 1].1 * var_value(
            args,
            pt,
            key_var(t[n - 1].0),
        )
    }
}

/// `c + sum coefficient * variable`, one entry per variable.
pub struct Form {
    /// The constant.
    pub c: i64,
    /// Pairs of a variable key and its coefficient.
    pub t: Vec<((u64, u64), i64)>,
}

impl Form {
    /// The form's value at `pt`.
    // verus-lint: allow(no-new-open-spec): the form's value, one line, which every form operation's ensures states
    pub open spec fn val(self, args: Args, pt: Point) -> int {
        self.c + form_sum(args, pt, self.t@, self.t@.len())
    }
}

proof fn lemma_fsum_update(args: Args, pt: Point, t: Seq<((u64, u64), i64)>, i: int, x: i64, n: nat)
    requires
        0 <= i < t.len(),
        n <= t.len(),
    ensures
        form_sum(args, pt, t.update(i, (t[i].0, x)), n) == form_sum(args, pt, t, n) + if i < n {
            (x - t[i].1) * var_value(args, pt, key_var(t[i].0))
        } else {
            0
        },
    decreases n,
{  /* reveals */
    if n > 0 {
        lemma_fsum_update(args, pt, t, i, x, (n - 1) as nat);
        if i == n - 1 {
            let y = var_value(args, pt, key_var(t[i].0));
            vstd::arithmetic::mul::lemma_mul_is_distributive_sub_other_way(
                y,
                x as int,
                t[i].1 as int,
            );
        }
    }
}

proof fn lemma_fsum_push(
    args: Args,
    pt: Point,
    t: Seq<((u64, u64), i64)>,
    e: ((u64, u64), i64),
    n: nat,
)
    requires
        n <= t.len(),
    ensures
        form_sum(args, pt, t.push(e), n) == form_sum(args, pt, t, n),
    decreases n,
{
    if n > 0 {
        lemma_fsum_push(args, pt, t, e, (n - 1) as nat);
    }
}

proof fn lemma_fsum_zero(args: Args, pt: Point, t: Seq<((u64, u64), i64)>, n: nat)
    requires
        n <= t.len(),
        forall|i: int| 0 <= i < t.len() ==> (#[trigger] t[i]).1 == 0,
    ensures
        form_sum(args, pt, t, n) == 0,
    decreases n,
{
    if n > 0 {
        lemma_fsum_zero(args, pt, t, (n - 1) as nat);
    }
}

/// The empty form, 0.
pub fn form_zero() -> (r: Form)
    ensures
        forall|args: Args, pt: Point| #[trigger] r.val(args, pt) == 0,
{
    Form { c: 0, t: Vec::new() }
}

/// `r += k`.
pub fn form_const(r: &mut Form, k: i64) -> (ok: bool)
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(r).val(args, pt) == old(r).val(args, pt) + k,
{
    match r.c.checked_add(k) {
        Some(c) => {
            r.c = c;
            true
        },
        None => false,
    }
}

/// `r += k * var key`.
pub fn form_var(r: &mut Form, key: (u64, u64), k: i64) -> (ok: bool)
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(r).val(args, pt) == old(r).val(args, pt) + k * var_value(args, pt, key_var(key)),
{  /* reveals */
    proof {}
    let ghost t0 = r.t@;
    let mut i: usize = 0;
    while i < r.t.len()
        invariant
            i <= r.t@.len(),
            r.t@ == t0,
            *r == *old(r),
        decreases r.t@.len() - i,
    {  /* reveals */
        proof {}
        if r.t[i].0.0 == key.0 && r.t[i].0.1 == key.1 {
            let x = match r.t[i].1.checked_add(k) {
                Some(x) => x,
                None => return false,
            };
            r.t.set(i, (key, x));
            proof {
                assert(t0[i as int].0 == key);
                assert forall|args: Args, pt: Point| #[trigger]
                    r.val(args, pt) == old(r).val(args, pt) + k * var_value(
                        args,
                        pt,
                        key_var(key),
                    ) by {
                    lemma_fsum_update(args, pt, t0, i as int, x, t0.len());
                    assert(t0.update(i as int, (t0[i as int].0, x)) == r.t@);
                }
            }
            return true;
        }
        i += 1;
    }
    r.t.push((key, k));
    proof {
        assert forall|args: Args, pt: Point| #[trigger]
            r.val(args, pt) == old(r).val(args, pt) + k * var_value(args, pt, key_var(key)) by {
            lemma_fsum_push(args, pt, t0, (key, k), t0.len());
        }
    }
    true
}

/// One term of `add_scaled_linear`.
proof fn lemma_lin_step(
    r: Form,
    r1: Form,
    r2: Form,
    ld: Linear,
    i: nat,
    ck: (int, int, int),
    key: (u64, u64),
)
    requires
        i < ld.terms.len(),
        ld.terms[i as int] == (ck.0, key_var(key)),
        ck.2 == ck.1 * ck.0,
        forall|args: Args, pt: Point| #[trigger]
            r2.val(args, pt) == r1.val(args, pt) + ck.1 * term_sum(args, pt, ld.terms, i),
        forall|args: Args, pt: Point| #[trigger]
            r.val(args, pt) == r2.val(args, pt) + ck.2 * var_value(args, pt, key_var(key)),
    ensures
        forall|args: Args, pt: Point| #[trigger]
            r.val(args, pt) == r1.val(args, pt) + ck.1 * term_sum(args, pt, ld.terms, i + 1),
{  /* reveals */
    let c = ck.0;
    let k = ck.1;
    let kk = ck.2;
    assert forall|args: Args, pt: Point| #[trigger]
        r.val(args, pt) == r1.val(args, pt) + k * term_sum(args, pt, ld.terms, i + 1) by {
        let y = var_value(args, pt, key_var(key));
        assert(r2.val(args, pt) == r1.val(args, pt) + k * term_sum(args, pt, ld.terms, i));
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(
            k,
            term_sum(args, pt, ld.terms, i),
            c * y,
        );
        vstd::arithmetic::mul::lemma_mul_is_associative(k, c, y);
    }
}

/// `r += k * l` (strides refused).
pub fn add_scaled_linear(r: &mut Form, l: &LinearData, k: i64) -> (ok: bool)
    ensures
        ok ==> l.stride_terms@.len() == 0,
        ok ==> forall|args: Args, pt: Point| #[trigger]
            final(r).val(args, pt) == old(r).val(args, pt) + k * lv(args, pt, l.den()),
{  /* reveals */
    proof {}
    if l.stride_terms.len() != 0 {
        return false;
    }
    let kc = match k.checked_mul(l.constant) {
        Some(x) => x,
        None => return false,
    };
    if !form_const(r, kc) {
        return false;
    }
    let ghost r1 = *r;
    let ts = &l.terms;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            *ts == l.terms,
            forall|args: Args, pt: Point| #[trigger]
                r.val(args, pt) == r1.val(args, pt) + k * term_sum(
                    args,
                    pt,
                    l.den().terms,
                    i as nat,
                ),
            forall|args: Args, pt: Point| #[trigger]
                r1.val(args, pt) == old(r).val(args, pt) + k * l.constant,
        decreases ts@.len() - i,
    {  /* reveals */
        proof {}
        let c = ts[i].0;
        let kk = match k.checked_mul(c) {
            Some(x) => x,
            None => return false,
        };
        let key = match &ts[i].1 {
            VarData::Dim(d) => (0u64, *d),
            VarData::Param(p) => (1u64, p.0),
            _ => return false,
        };
        let ghost r2 = *r;
        if !form_var(r, key, kk) {
            return false;
        }
        proof {
            assert(l.den().terms[i as int] == (c as int, ts@[i as int].1.den()));
            assert(key_var(key) == ts@[i as int].1.den());
            lemma_lin_step(*r, r1, r2, l.den(), i as nat, (c as int, k as int, kk as int), key);
        }
        i += 1;
    }
    proof {
        assert forall|args: Args, pt: Point| #[trigger]
            r.val(args, pt) == old(r).val(args, pt) + k * lv(args, pt, l.den()) by {
            let ld = l.den();
            vstd::arithmetic::mul::lemma_mul_is_distributive_add(
                k as int,
                l.constant as int,
                term_sum(args, pt, ld.terms, ld.terms.len()),
            );
        }
    }
    true
}

/// Every coefficient is zero: the form is its constant.
pub fn form_flat(r: &Form) -> (ok: bool)
    ensures
        ok ==> forall|args: Args, pt: Point| #[trigger] r.val(args, pt) == r.c,
{
    let mut i: usize = 0;
    while i < r.t.len()
        invariant
            i <= r.t@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] r.t@[j]).1 == 0,
        decreases r.t@.len() - i,
    {
        if r.t[i].1 != 0 {
            return false;
        }
        i += 1;
    }
    proof {
        assert forall|args: Args, pt: Point| #[trigger] r.val(args, pt) == r.c by {
            lemma_fsum_zero(args, pt, r.t@, r.t@.len());
        }
    }
    true
}

// ---------------------------------------------------------------- Substitution
/// The substitution's terms, denoted.
#[verifier::opaque]
pub open spec fn sig_den(sig: Seq<LinearData>) -> Seq<Linear> {
    sig.map_values(|l: LinearData| l.den())
}

/// Every term of the substitution evaluates to its total value at `pt`.
#[verifier::opaque]
pub open spec fn sig_total(args: Args, pt: Point, sig: Seq<Linear>) -> bool {
    forall|d: int|
        0 <= d < sig.len() ==> #[trigger] eval_linear(args, pt, sig[d]) == Some(
            lv(args, pt, sig[d]),
        )
}

/// The point `sig` carries `pt` to (0 where a term is undefined).
#[verifier::opaque]
pub open spec fn sub_at(args: Args, pt: Point, sig: Seq<Linear>) -> Point {
    Seq::new(
        sig.len(),
        |k: int|
            match eval_linear(args, pt, sig[k]) {
                Some(x) => x,
                None => 0,
            },
    )
}

/// One dimension term of `add_scaled_linear_substituted`: adding `k c` times `sig[d]` at `pt` is
/// adding `k c` times coordinate `d` at the substituted point.
proof fn lemma_sub_dim_step(
    r: Form,
    r1: Form,
    r2: Form,
    ld: Linear,
    sd: Seq<Linear>,
    pos: (nat, int),
    ck: (int, int, int),
)
    requires
        pos.0 < ld.terms.len(),
        ld.terms[pos.0 as int] == (ck.0, Var::Dim(DimId(pos.1 as nat))),
        0 <= pos.1 < sd.len(),
        ck.2 == ck.1 * ck.0,
        forall|args: Args, pt: Point|
            #![trigger r2.val(args, pt)]
            sig_total(args, pt, sd) ==> r2.val(args, pt) == r1.val(args, pt) + ck.1 * term_sum(
                args,
                sub_at(args, pt, sd),
                ld.terms,
                pos.0,
            ),
        forall|args: Args, pt: Point| #[trigger]
            r.val(args, pt) == r2.val(args, pt) + ck.2 * lv(args, pt, sd[pos.1]),
    ensures
        forall|args: Args, pt: Point|
            #![trigger r.val(args, pt)]
            sig_total(args, pt, sd) ==> r.val(args, pt) == r1.val(args, pt) + ck.1 * term_sum(
                args,
                sub_at(args, pt, sd),
                ld.terms,
                (pos.0 + 1) as nat,
            ),
{  /* reveals */
    reveal(sig_total);
    reveal(sub_at);
    let c = ck.0;
    let k = ck.1;
    let kk = ck.2;
    let i = pos.0;
    let dd = pos.1;
    assert forall|args: Args, pt: Point|
        #![trigger r.val(args, pt)]
        sig_total(args, pt, sd) implies r.val(args, pt) == r1.val(args, pt) + k * term_sum(
        args,
        sub_at(args, pt, sd),
        ld.terms,
        (i + 1) as nat,
    ) by {
        let q = sub_at(args, pt, sd);
        assert(eval_linear(args, pt, sd[dd]) == Some(lv(args, pt, sd[dd])));
        assert(q[dd] == lv(args, pt, sd[dd]));
        let y = lv(args, pt, sd[dd]);
        assert(var_value(args, q, Var::Dim(DimId(dd as nat))) == y);
        assert(r2.val(args, pt) == r1.val(args, pt) + k * term_sum(args, q, ld.terms, i));
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(
            k,
            term_sum(args, q, ld.terms, i),
            c * y,
        );
        vstd::arithmetic::mul::lemma_mul_is_associative(k, c, y);
    }
}

/// One parameter term of `add_scaled_linear_substituted`: a parameter has the same value at every
/// point.
proof fn lemma_sub_param_step(
    r: Form,
    r1: Form,
    r2: Form,
    ld: Linear,
    sd: Seq<Linear>,
    pos: (nat, u64),
    ck: (int, int, int),
)
    requires
        pos.0 < ld.terms.len(),
        ld.terms[pos.0 as int] == (ck.0, Var::Param(ParamId(pos.1 as nat))),
        ck.2 == ck.1 * ck.0,
        forall|args: Args, pt: Point|
            #![trigger r2.val(args, pt)]
            sig_total(args, pt, sd) ==> r2.val(args, pt) == r1.val(args, pt) + ck.1 * term_sum(
                args,
                sub_at(args, pt, sd),
                ld.terms,
                pos.0,
            ),
        forall|args: Args, pt: Point| #[trigger]
            r.val(args, pt) == r2.val(args, pt) + ck.2 * var_value(
                args,
                pt,
                key_var((1u64, pos.1)),
            ),
    ensures
        forall|args: Args, pt: Point|
            #![trigger r.val(args, pt)]
            sig_total(args, pt, sd) ==> r.val(args, pt) == r1.val(args, pt) + ck.1 * term_sum(
                args,
                sub_at(args, pt, sd),
                ld.terms,
                (pos.0 + 1) as nat,
            ),
{  /* reveals */
    reveal(sig_total);
    reveal(sub_at);
    let c = ck.0;
    let k = ck.1;
    let kk = ck.2;
    let i = pos.0;
    let p = pos.1;
    assert forall|args: Args, pt: Point|
        #![trigger r.val(args, pt)]
        sig_total(args, pt, sd) implies r.val(args, pt) == r1.val(args, pt) + k * term_sum(
        args,
        sub_at(args, pt, sd),
        ld.terms,
        (i + 1) as nat,
    ) by {
        let q = sub_at(args, pt, sd);
        let v = Var::Param(ParamId(p as nat));
        assert(key_var((1u64, p)) == v);
        assert(var_value(args, q, v) == var_value(args, pt, v));
        let y = var_value(args, pt, v);
        assert(r2.val(args, pt) == r1.val(args, pt) + k * term_sum(args, q, ld.terms, i));
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(
            k,
            term_sum(args, q, ld.terms, i),
            c * y,
        );
        vstd::arithmetic::mul::lemma_mul_is_associative(k, c, y);
    }
}

/// `r += k * l`, with `l`'s coordinates replaced by `sig`'s terms: where `sig` is total at `pt`,
/// the form grows by `k` times `l` at the substituted point.
pub fn add_scaled_linear_substituted(
    r: &mut Form,
    l: &LinearData,
    sig: &Vec<LinearData>,
    k: i64,
) -> (ok: bool)
    ensures
        ok ==> l.stride_terms@.len() == 0,
        ok ==> forall|args: Args, pt: Point|
            #![trigger final(r).val(args, pt)]
            sig_total(args, pt, sig_den(sig@)) ==> final(r).val(args, pt) == old(r).val(args, pt)
                + k * lv(args, sub_at(args, pt, sig_den(sig@)), l.den()),
{  /* reveals */
    proof {
        reveal(sig_den);
        reveal(sig_total);
        reveal(sub_at);
    }
    if l.stride_terms.len() != 0 {
        return false;
    }
    let kc = match k.checked_mul(l.constant) {
        Some(x) => x,
        None => return false,
    };
    if !form_const(r, kc) {
        return false;
    }
    let ghost r1 = *r;
    let ghost sd = sig_den(sig@);
    let ts = &l.terms;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            *ts == l.terms,
            sd == sig_den(sig@),
            forall|args: Args, pt: Point|
                #![trigger r.val(args, pt)]
                sig_total(args, pt, sd) ==> r.val(args, pt) == r1.val(args, pt) + k * term_sum(
                    args,
                    sub_at(args, pt, sd),
                    l.den().terms,
                    i as nat,
                ),
            forall|args: Args, pt: Point| #[trigger]
                r1.val(args, pt) == old(r).val(args, pt) + k * l.constant,
        decreases ts@.len() - i,
    {  /* reveals */
        proof {
            reveal(sig_den);
            reveal(sig_total);
            reveal(sub_at);
        }
        let c = ts[i].0;
        let kk = match k.checked_mul(c) {
            Some(x) => x,
            None => return false,
        };
        let ghost r2 = *r;
        match &ts[i].1 {
            VarData::Dim(d) => {
                if *d >= sig.len() as u64 {
                    return false;
                }
                if !add_scaled_linear(r, &sig[*d as usize], kk) {
                    return false;
                }
                proof {
                    lemma_sub_dim_step(
                        *r,
                        r1,
                        r2,
                        l.den(),
                        sd,
                        (i as nat, *d as int),
                        (c as int, k as int, kk as int),
                    );
                }
            },
            VarData::Param(p) => {
                if !form_var(r, (1u64, p.0), kk) {
                    return false;
                }
                proof {
                    lemma_sub_param_step(
                        *r,
                        r1,
                        r2,
                        l.den(),
                        sd,
                        (i as nat, p.0),
                        (c as int, k as int, kk as int),
                    );
                }
            },
            _ => {
                return false;
            },
        }
        i += 1;
    }
    proof {
        assert forall|args: Args, pt: Point|
            #![trigger r.val(args, pt)]
            sig_total(args, pt, sd) implies r.val(args, pt) == old(r).val(args, pt) + k * lv(
            args,
            sub_at(args, pt, sd),
            l.den(),
        ) by {
            let ld = l.den();
            let q = sub_at(args, pt, sd);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add(
                k as int,
                l.constant as int,
                term_sum(args, q, ld.terms, ld.terms.len()),
            );
        }
    }
    true
}

} // verus!
