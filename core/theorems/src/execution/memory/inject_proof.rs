//! Proofs of `crate::execution::memory::lemma_two_digits` and
//! `crate::execution::memory::lemma_view_injective`. Private to `memory`. The certificate's
//! definitions (`digits_cert` and its digit helpers) live in memory.rs; this module holds the
//! order-free radix lemmas, the digit-sum identity and the injectivity proof (order-free form).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// **`crate::execution::memory::lemma_two_digits`, proved**: below one stride, `a * s + b` splits
/// back into its two digits.
pub proof fn lemma_two_digits_proof(s: int, a: int, b: int, c: int, d: int)
    requires
        0 <= b < s,
        0 <= d < s,
        a * s + b == c * s + d,
    ensures
        a == c,
        b == d,
{
    if a < c {
        vstd::arithmetic::mul::lemma_mul_inequality(a + 1, c, s);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(s, a, 1);
    } else if c < a {
        vstd::arithmetic::mul::lemma_mul_inequality(c + 1, a, s);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(s, c, 1);
    }
}

// ------------------------------------------------------------------------------------------------
// radix along ord
/// Every coefficient along `ord` is at least `w`.
proof fn lemma_ocoef(args: Args, v: View, l: Linear, ord: Seq<int>, w: int, i: int)
    requires
        radix_rule_in_order(args, v, l, ord, w),
        0 <= i < ord.len(),
    ensures
        digit_coef(args, l, ord[i]) >= w,
    decreases i,
{
    if i > 0 {
        lemma_ocoef(args, v, l, ord, w, i - 1);
        let (c0, b0) = (digit_coef(args, l, ord[i - 1]), digit_bound(args, v, l, ord[i - 1]));
        assert(1 <= b0);
        vstd::arithmetic::mul::lemma_mul_inequality(1, b0, c0);
        vstd::arithmetic::mul::lemma_mul_is_commutative(b0, c0);
    }
}

/// `pt`'s digits along the first `n` of `ord` lie in their bounds.
pub open spec fn oin(args: Args, v: View, pt: Point, l: Linear, ord: Seq<int>, n: nat) -> bool {
    forall|i: int|
        0 <= i < n ==> 0 <= #[trigger] digit_at(pt, l, ord[i]) < digit_bound(args, v, l, ord[i])
}

/// The span of the first `n` digits along `ord`.
proof fn lemma_osum_span(args: Args, v: View, pt: Point, l: Linear, ord: Seq<int>, w: int, n: nat)
    requires
        radix_rule_in_order(args, v, l, ord, w),
        n <= ord.len(),
        oin(args, v, pt, l, ord, n),
    ensures
        0 <= digit_sum_in_order(args, pt, l, ord, n),
        n > 0 ==> digit_sum_in_order(args, pt, l, ord, n) + w <= digit_coef(args, l, ord[n - 1])
            * digit_bound(args, v, l, ord[n - 1]),
    decreases n,
{
    if n > 0 {
        let k = (n - 1) as nat;
        lemma_osum_span(args, v, pt, l, ord, w, k);
        let c = digit_coef(args, l, ord[k as int]);
        let x = digit_at(pt, l, ord[k as int]);
        let b = digit_bound(args, v, l, ord[k as int]);
        lemma_ocoef(args, v, l, ord, w, k as int);
        assert(0 <= x < b);
        vstd::arithmetic::mul::lemma_mul_nonnegative(c, x);
        vstd::arithmetic::mul::lemma_mul_inequality(x, b - 1, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(x, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(b - 1, c);
        vstd::arithmetic::mul::lemma_mul_is_distributive_sub(c, b, 1);
        if k > 0 {
            assert(c >= digit_coef(args, l, ord[k - 1]) * digit_bound(args, v, l, ord[k - 1]));
        }
    }
}

/// When the top digit (`ord[k]`) differs, the first `k + 1` sums are at least `w` apart.
proof fn lemma_osum_top(
    args: Args,
    v: View,
    p1: Point,
    p2: Point,
    l: Linear,
    ord: Seq<int>,
    w: int,
    k: nat,
)
    requires
        radix_rule_in_order(args, v, l, ord, w),
        k < ord.len(),
        oin(args, v, p1, l, ord, k + 1),
        oin(args, v, p2, l, ord, k + 1),
        digit_at(p1, l, ord[k as int]) != digit_at(p2, l, ord[k as int]),
    ensures
        digit_sum_in_order(args, p1, l, ord, k + 1) - digit_sum_in_order(args, p2, l, ord, k + 1)
            >= w || digit_sum_in_order(args, p2, l, ord, k + 1) - digit_sum_in_order(
            args,
            p1,
            l,
            ord,
            k + 1,
        ) >= w,
{
    let c = digit_coef(args, l, ord[k as int]);
    let (x, y) = (digit_at(p1, l, ord[k as int]), digit_at(p2, l, ord[k as int]));
    lemma_ocoef(args, v, l, ord, w, k as int);
    lemma_osum_span(args, v, p1, l, ord, w, k);
    lemma_osum_span(args, v, p2, l, ord, w, k);
    if k > 0 {
        assert(c >= digit_coef(args, l, ord[k - 1]) * digit_bound(args, v, l, ord[k - 1]));
    }
    vstd::arithmetic::mul::lemma_mul_is_distributive_sub(c, x, y);
    if x > y {
        vstd::arithmetic::mul::lemma_mul_inequality(1, x - y, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(x - y, c);
    } else {
        vstd::arithmetic::mul::lemma_mul_inequality(1, y - x, c);
        vstd::arithmetic::mul::lemma_mul_is_commutative(y - x, c);
        vstd::arithmetic::mul::lemma_mul_is_distributive_sub(c, y, x);
    }
}

/// Two points differing in some digit along the first `n` of `ord` have sums at least `w` apart.
proof fn lemma_osum_apart(
    args: Args,
    v: View,
    p1: Point,
    p2: Point,
    l: Linear,
    ord: Seq<int>,
    w: int,
    n: nat,
)
    requires
        radix_rule_in_order(args, v, l, ord, w),
        n <= ord.len(),
        oin(args, v, p1, l, ord, n),
        oin(args, v, p2, l, ord, n),
        exists|j: int| 0 <= j < n && #[trigger] digit_at(p1, l, ord[j]) != digit_at(p2, l, ord[j]),
    ensures
        digit_sum_in_order(args, p1, l, ord, n) - digit_sum_in_order(args, p2, l, ord, n) >= w
            || digit_sum_in_order(args, p2, l, ord, n) - digit_sum_in_order(args, p1, l, ord, n)
            >= w,
    decreases n,
{
    let k = (n - 1) as nat;
    if digit_at(p1, l, ord[k as int]) == digit_at(p2, l, ord[k as int]) {
        assert forall|j: int|
            0 <= j < n && #[trigger] digit_at(p1, l, ord[j]) != digit_at(p2, l, ord[j]) implies j
            < k by {}
        lemma_osum_apart(args, v, p1, p2, l, ord, w, k);
    } else {
        lemma_osum_top(args, v, p1, p2, l, ord, w, k);
    }
}

// ------------------------------------------------------------------------------------------------
// natural sum = sum along ord
/// The sum along the first `len` of `ord` of the digits below `n`.
pub open spec fn obelow(args: Args, pt: Point, l: Linear, ord: Seq<int>, len: nat, n: int) -> int
    decreases len,
{
    if len == 0 {
        0
    } else {
        obelow(args, pt, l, ord, (len - 1) as nat, n) + if ord[len - 1] < n {
            digit_term(args, pt, l, ord[len - 1])
        } else {
            0
        }
    }
}

/// Raising the cut from `n` to `n + 1` adds digit `n`'s term once if `n` is along `ord`, else
/// nothing.
proof fn lemma_obelow_step(args: Args, pt: Point, l: Linear, ord: Seq<int>, len: nat, n: int)
    requires
        len <= ord.len(),
        forall|i: int, i2: int|
            0 <= i < ord.len() && 0 <= i2 < ord.len() && i != i2 ==> #[trigger] ord[i]
                != #[trigger] ord[i2],
    ensures
        obelow(args, pt, l, ord, len, n + 1) == obelow(args, pt, l, ord, len, n) + if ord.subrange(
            0,
            len as int,
        ).contains(n) {
            digit_term(args, pt, l, n)
        } else {
            0
        },
    decreases len,
{
    if len > 0 {
        let k = (len - 1) as nat;
        lemma_obelow_step(args, pt, l, ord, k, n);
        let (pre, full) = (ord.subrange(0, k as int), ord.subrange(0, len as int));
        if ord[k as int] == n {
            assert(full[k as int] == n);
            assert(!pre.contains(n)) by {
                assert forall|i: int| 0 <= i < pre.len() implies pre[i] != n by {
                    assert(ord[i] != ord[k as int]);
                }
            }
        } else {
            assert(full.contains(n) == pre.contains(n)) by {
                if full.contains(n) {
                    assert forall|i: int| 0 <= i < full.len() && full[i] == n implies pre.contains(
                        n,
                    ) by {
                        assert(i < k);
                        assert(pre[i] == n);
                    }
                }
                if pre.contains(n) {
                    assert forall|i: int| 0 <= i < pre.len() && pre[i] == n implies full.contains(
                        n,
                    ) by {
                        assert(full[i] == n);
                    }
                }
            }
        }
    }
}

/// Where the cut `n` is above each of the first `len` entries of `ord`, `obelow` is the whole sum
/// along them.
proof fn lemma_obelow_all(args: Args, pt: Point, l: Linear, ord: Seq<int>, len: nat, n: int)
    requires
        len <= ord.len(),
        forall|i: int| 0 <= i < len ==> #[trigger] ord[i] < n,
    ensures
        obelow(args, pt, l, ord, len, n) == digit_sum_in_order(args, pt, l, ord, len),
    decreases len,
{
    if len > 0 {
        lemma_obelow_all(args, pt, l, ord, (len - 1) as nat, n);
    }
}

/// **The sum of the first `n` digits is the sum along `ord` of the digits below `n`** when every
/// digit left out of `ord` has value 0. With `n` the number of digits it is the whole sum along
/// `ord` (`lemma_obelow_all`).
proof fn lemma_psum_osum(args: Args, pt: Point, l: Linear, ord: Seq<int>, n: nat)
    requires
        n <= n_digits(l),
        forall|i: int| 0 <= i < ord.len() ==> 0 <= #[trigger] ord[i] < n_digits(l),
        forall|i: int, i2: int|
            0 <= i < ord.len() && 0 <= i2 < ord.len() && i != i2 ==> #[trigger] ord[i]
                != #[trigger] ord[i2],
        forall|j: int|
            0 <= j < n_digits(l) && !ord.contains(j) ==> #[trigger] digit_at(pt, l, j) == 0,
    ensures
        digit_sum(args, pt, l, n) == obelow(args, pt, l, ord, ord.len(), n as int),
    decreases n,
{
    if n == 0 {
        lemma_obelow_zero(args, pt, l, ord, ord.len());
    } else {
        let k = (n - 1) as nat;
        lemma_psum_osum(args, pt, l, ord, k);
        lemma_obelow_step(args, pt, l, ord, ord.len(), k as int);
        assert(ord.subrange(0, ord.len() as int) =~= ord);
        if !ord.contains(k as int) {
            assert(digit_at(pt, l, k as int) == 0);
            vstd::arithmetic::mul::lemma_mul_basics(digit_coef(args, l, k as int));
        }
    }
}

/// The cut at 0 keeps no digit (indices are nonnegative).
proof fn lemma_obelow_zero(args: Args, pt: Point, l: Linear, ord: Seq<int>, len: nat)
    requires
        len <= ord.len(),
        forall|i: int| 0 <= i < ord.len() ==> 0 <= #[trigger] ord[i],
    ensures
        obelow(args, pt, l, ord, len, 0) == 0,
    decreases len,
{
    if len > 0 {
        lemma_obelow_zero(args, pt, l, ord, (len - 1) as nat);
    }
}

// ------------------------------------------------------------------------------------------------
// evaluation
/// Every digit of `l` reads a coordinate of `pt` and every runtime stride's parameter is bound.
pub open spec fn digits_evaluate(args: Args, pt: Point, l: Linear) -> bool {
    &&& forall|i: int|
        0 <= i < l.terms.len() ==> (#[trigger] l.terms[i]).1 is Dim && 0 <= digit_dim(l, i)
            < pt.len()
    &&& forall|i: int|
        0 <= i < l.stride_terms.len() ==> (#[trigger] l.stride_terms[i]).0.0 < pt.len()
            && args.ints.contains_key(l.stride_terms[i].1)
}

proof fn lemma_terms_value(args: Args, pt: Point, l: Linear, n: nat)
    requires
        digits_evaluate(args, pt, l),
        n <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, n) == Some(digit_sum(args, pt, l, n)),
    decreases n,
{
    if n > 0 {
        lemma_terms_value(args, pt, l, (n - 1) as nat);
        assert(l.terms[n - 1].1 is Dim);
    }
}

proof fn lemma_strides_value(args: Args, pt: Point, l: Linear, k: nat)
    requires
        digits_evaluate(args, pt, l),
        k <= l.stride_terms.len(),
    ensures
        sum_strides(args, pt, l.stride_terms, k) matches Some(v) && digit_sum(
            args,
            pt,
            l,
            l.terms.len() + k,
        ) == digit_sum(args, pt, l, l.terms.len()) + v,
    decreases k,
{
    if k > 0 {
        lemma_strides_value(args, pt, l, (k - 1) as nat);
        let i = l.terms.len() + k - 1;
        assert(l.stride_terms[k - 1].0.0 < pt.len());
        assert(digit_dim(l, i) == l.stride_terms[k - 1].0.0 as int);
        vstd::arithmetic::mul::lemma_mul_is_commutative(
            pt[digit_dim(l, i)],
            args.ints[l.stride_terms[k - 1].1],
        );
    }
}

proof fn lemma_param_terms_same_at_all_points(args: Args, pt: Point, b: Linear, n: nat)
    requires
        param_only(b),
        n <= b.terms.len(),
    ensures
        sum_terms(args, pt, b.terms, n) == sum_terms(args, Seq::empty(), b.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_param_terms_same_at_all_points(args, pt, b, (n - 1) as nat);
        assert(b.terms[n - 1].1 is Param);
    }
}

/// At a box point of a certified view, every digit's value lies in its coordinate's bound.
proof fn lemma_digit_vals(args: Args, v: View, pt: Point, j: int)
    requires
        digits_cert(args, v),
        in_box(args, pt, v.rank, v.bounds),
        0 <= j < n_digits(write_unit_linear(v)),
    ensures
        0 <= digit_at(pt, write_unit_linear(v), j) < digit_bound(args, v, write_unit_linear(v), j),
{
    let l = write_unit_linear(v);
    let k = digit_dim(l, j);
    assert(0 <= k < v.rank);
    assert(param_only(v.bounds[k]));
    lemma_param_terms_same_at_all_points(args, pt, v.bounds[k], v.bounds[k].terms.len());
    assert(eval_linear(args, pt, v.bounds[k]) is Some);
}

/// At a box point of a certified view, the digits along `ord` lie in their bounds and the digits
/// left out are 0.
proof fn lemma_point_vals(args: Args, v: View, pt: Point, ord: Seq<int>)
    requires
        digits_cert(args, v),
        order_ok(args, v, write_unit_linear(v), ord),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        oin(args, v, pt, write_unit_linear(v), ord, ord.len()),
        forall|j: int|
            0 <= j < n_digits(write_unit_linear(v)) && !ord.contains(j) ==> #[trigger] digit_at(
                pt,
                write_unit_linear(v),
                j,
            ) == 0,
{
    let l = write_unit_linear(v);
    let n = n_digits(l);
    assert forall|i: int| 0 <= i < ord.len() implies 0 <= #[trigger] digit_at(pt, l, ord[i])
        < digit_bound(args, v, l, ord[i]) by {
        assert(0 <= ord[i] < n);
        lemma_digit_vals(args, v, pt, ord[i]);
    }
    assert forall|j: int| 0 <= j < n && !ord.contains(j) implies #[trigger] digit_at(pt, l, j)
        == 0 by {
        assert(digit_bound(args, v, l, j) == 1);
        lemma_digit_vals(args, v, pt, j);
    }
}

/// At a point of a certified view's rank, in its box or not, the unit's offset is the constant plus
/// the natural digit sum.
proof fn lemma_point_eval(args: Args, v: View, pt: Point)
    requires
        digits_cert(args, v),
        pt.len() == v.rank,
    ensures
        eval_linear(args, pt, write_unit_linear(v)) == Some(
            write_unit_linear(v).constant + digit_sum(
                args,
                pt,
                write_unit_linear(v),
                n_digits(write_unit_linear(v)),
            ),
        ),
{
    let l = write_unit_linear(v);
    assert forall|i: int| 0 <= i < l.stride_terms.len() implies (#[trigger] l.stride_terms[i]).0.0
        < pt.len() && args.ints.contains_key(l.stride_terms[i].1) by {
        assert(0 <= digit_dim(l, l.terms.len() + i) < v.rank);
    }
    assert forall|i: int| 0 <= i < l.terms.len() implies (#[trigger] l.terms[i]).1 is Dim && 0
        <= digit_dim(l, i) < pt.len() by {
        assert(0 <= digit_dim(l, i) < v.rank);
    }
    assert(digits_evaluate(args, pt, l));
    lemma_terms_value(args, pt, l, l.terms.len());
    lemma_strides_value(args, pt, l, l.stride_terms.len());
}

/// **At a point of a certified view, for one order**: the digits along `ord` lie in their bounds,
/// and the unit sits at the constant plus the sum along `ord`.
#[verifier::spinoff_prover]
proof fn lemma_point_unit_address(m: Mem, args: Args, v: View, pt: Point, ord: Seq<int>)
    requires
        digits_cert(args, v),
        order_ok(args, v, write_unit_linear(v), ord),
        point_ok(m, args, v, pt),
    ensures
        oin(args, v, pt, write_unit_linear(v), ord, ord.len()),
        cell_addr(m, args, pt, v.write_units[0]) == Some(
            addr_plus(
                args.base[v.write_units[0].buffer],
                write_unit_linear(v).constant + digit_sum_in_order(
                    args,
                    pt,
                    write_unit_linear(v),
                    ord,
                    ord.len(),
                ),
            ),
        ),
{
    let l = write_unit_linear(v);
    let n = n_digits(l);
    assert(in_box(args, pt, v.rank, v.bounds));
    lemma_point_vals(args, v, pt, ord);
    lemma_point_eval(args, v, pt);
    lemma_psum_osum(args, pt, l, ord, n);
    lemma_obelow_all(args, pt, l, ord, ord.len(), n as int);
}

/// Two box points that agree on every digit along `ord` are one point (a coordinate not read along
/// `ord` has bound 1).
proof fn lemma_same_digits(args: Args, v: View, p1: Point, p2: Point, ord: Seq<int>)
    requires
        digits_cert(args, v),
        order_ok(args, v, write_unit_linear(v), ord),
        in_box(args, p1, v.rank, v.bounds),
        in_box(args, p2, v.rank, v.bounds),
        forall|i: int|
            0 <= i < ord.len() ==> #[trigger] digit_at(p1, write_unit_linear(v), ord[i])
                == digit_at(p2, write_unit_linear(v), ord[i]),
    ensures
        p1 == p2,
{
    let l = write_unit_linear(v);
    assert forall|k: int| 0 <= k < v.rank implies p1[k] == p2[k] by {
        if covered_by(l, ord, k) {
            assert forall|i: int|
                0 <= i < ord.len() && #[trigger] digit_dim(l, ord[i]) == k implies p1[k]
                == p2[k] by {
                assert(digit_at(p1, l, ord[i]) == digit_at(p2, l, ord[i]));
            }
        } else {
            assert(bound_val(args, v.bounds[k]) == 1);
            assert(param_only(v.bounds[k]));
            lemma_param_terms_same_at_all_points(args, p1, v.bounds[k], v.bounds[k].terms.len());
            lemma_param_terms_same_at_all_points(args, p2, v.bounds[k], v.bounds[k].terms.len());
            assert(eval_linear(args, p1, v.bounds[k]) is Some);
            assert(eval_linear(args, p2, v.bounds[k]) is Some);
        }
    }
    assert(p1 =~= p2);
}

/// Injectivity for one order.
#[verifier::spinoff_prover]
proof fn lemma_view_injective_ord(m: Mem, args: Args, v: View, ord: Seq<int>)
    requires
        digits_cert(args, v),
        order_ok(args, v, write_unit_linear(v), ord),
    ensures
        writes_defined(m, args, v),
        view_injective(m, args, v),
{
    let l = write_unit_linear(v);
    let u = v.write_units[0];
    let w = u.dtype.width;
    let base = args.base[u.buffer];
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) implies writes_defined_at(
        m,
        args,
        v,
        pt,
    ) by {
        lemma_point_unit_address(m, args, v, pt, ord);
    }
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        lemma_point_unit_address(m, args, v, p1, ord);
        lemma_point_unit_address(m, args, v, p2, ord);
        assert(k1 == 0 && k2 == 0);
        if forall|i: int|
            0 <= i < ord.len() ==> #[trigger] digit_at(p1, l, ord[i]) == digit_at(p2, l, ord[i]) {
            lemma_same_digits(args, v, p1, p2, ord);
        }
        lemma_osum_apart(args, v, p1, p2, l, ord, w as int, ord.len());
        let (o1, o2) = (
            l.constant + digit_sum_in_order(args, p1, l, ord, ord.len()),
            l.constant + digit_sum_in_order(args, p2, l, ord, ord.len()),
        );
        assert(byte_range(addr_plus(base, o1), w).disjoint(byte_range(addr_plus(base, o2), w)));
    }
}

/// **`crate::execution::memory::lemma_view_injective`, proved** (order-free certificate). The order
/// is any one the certificate's existential names; no `choose`.
pub proof fn lemma_view_injective_proof(m: Mem, args: Args, v: View)
    requires
        digits_cert(args, v),
    ensures
        writes_defined(m, args, v),
        view_injective(m, args, v),
{
    assert forall|ord: Seq<int>| #[trigger]
        order_ok(args, v, write_unit_linear(v), ord) implies writes_defined(m, args, v)
        && view_injective(m, args, v) by {
        lemma_view_injective_ord(m, args, v, ord);
    }
}

} // verus!
