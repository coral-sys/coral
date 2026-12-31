//! Attention with a window needs only the last steps: a graph may read just those, and a store may
//! give the older ones back.
#[cfg(verus_keep_ghost)]
use crate::attention::*;
#[cfg(verus_keep_ghost)]
use crate::attention_scaled::{rescaled_inputs, AttendScaled};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{window_steps, DepWindow, EdgeId, StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod_converse, mul::*};
use vstd::prelude::*;

verus! {

/// The last `n` of `x`: all of them, if there are no more.
// verus-lint: allow(no-new-open-spec): what a window of steps keeps
pub open spec fn last_of<A>(x: Seq<A>, n: nat) -> Seq<A> {
    if x.len() <= n {
        x
    } else {
        x.subrange(x.len() - n, x.len() as int)
    }
}

/// The inputs of attention with only the last `n` members of the keys, the values and the marks.
/// The queries belong to the last step alone and stay as they are.
// verus-lint: allow(no-new-open-spec): the inputs of a node that reads the last `n` steps
pub open spec fn last_inputs(ins: Seq<Seq<Tensor>>, n: nat) -> Seq<Seq<Tensor>> {
    Seq::new(
        ins.len(),
        |i: int|
            if i == 0 {
                ins[0]
            } else {
                last_of(ins[i], n)
            },
    )
}

/// **A graph input that reads the last `n` steps reads the last `n` of what an input over all steps
/// reads**: a window of `0..Some(n)` against one of `0..None`.
pub proof fn lemma_last_steps(d: StepGraph, s: StepId, e: EdgeId, n: nat)
    ensures
        window_steps(d, s, DepWindow { edge: e, lo: 0, hi: Some(n), pick: Pick::Each }) == last_of(
            window_steps(d, s, DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each }),
            n,
        ),
{
    let (part, all) = (
        window_steps(d, s, DepWindow { edge: e, lo: 0, hi: Some(n), pick: Pick::Each }),
        window_steps(d, s, DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each }),
    );
    assert(part =~= last_of(all, n));
}

/// A number of steps equal to the window's number of places is always enough, however many places a
/// step has.
pub proof fn lemma_steps_for_window(places: nat, window: nat)
    requires
        places >= 1,
        window >= 1,
    ensures
        window <= (window - 1) * places + 1,
{
    lemma_mul_inequality(1, places as int, window - 1);
    lemma_mul_is_commutative(window - 1, places as int);
}

/// **Attention with a window gives the same over the last `n` steps as over all of them**, if these
/// steps reach as far back as the window of the step's first place does, over
/// `(n - 1) * places + 1` places. Either both have the same value or neither has one. A marked
/// place counts in the window like every other.
///
/// The inputs must have the lengths that the words give. Without that the claim is false
/// (`example_an_older_length`).
///
/// This is about one node, given its inputs. A graph that reads fewer steps may have a value where
/// one that reads an older step has none, so a rewrite of one graph into the other also needs the
/// graph's own values (`law_defined_ok` of the core).
pub proof fn lemma_window_enough(w: Seq<nat>, ins: Seq<Seq<Tensor>>, n: nat)
    requires
        Attend::wf(w),
        w[4] == 2,
        w[5] <= (n - 1) * w[0] + 1,
        attention_fits(w, ins),
    ensures
        Attend::exact(w, last_inputs(ins, n)) == Attend::exact(w, ins),
{
    reveal(attention_wf);
    reveal(attention_exact);
    let few = last_inputs(ins, n);
    let (z, r, m, k) = (heads_of(w), reach_of(w), ins[1].len(), few[1].len());
    let (all_marks, few_marks) = (marks_of(w, ins), marks_of(w, few));
    if n == 0 {
        lemma_mul_basics(w[0] as int);
        assert((n - 1) * w[0] == -w[0]) by {
            lemma_mul_unary_negation(1, w[0] as int);
        }
    }
    lemma_last_fits(w, ins, n);
    assert(few[1] == last_of(ins[1], n) && few[2] == last_of(ins[2], n));
    assert(r.skip == 1 ==> few_marks == last_of(all_marks, k));
    let whole = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, all_marks, m, p));
    let part = |p: nat|
        attended(z, row(few[0][0], z.heads * z.dim, p), few[1], few[2], seen(r, few_marks, k, p));
    assert forall|p: nat| p < z.places implies #[trigger] whole(p) == part(p) && seen(
        r,
        all_marks,
        m,
        p,
    ).len() == seen(r, few_marks, k, p).len() by {
        lemma_seen_last(r, all_marks, few_marks, m, k, p);
        lemma_attended_last(
            z,
            row(ins[0][0], z.heads * z.dim, p),
            ins[1],
            ins[2],
            n,
            seen(r, few_marks, k, p),
        );
    }
    assert(all_see(r, all_marks, m) == all_see(r, few_marks, k)) by {
        reveal(all_see);
        assert forall|p: nat| p < z.places implies (#[trigger] seen(r, all_marks, m, p)).len()
            == seen(r, few_marks, k, p).len() by {
            assert(whole(p) == part(p));
        }
        assert forall|p: nat| p < z.places implies (#[trigger] seen(r, few_marks, k, p)).len()
            == seen(r, all_marks, m, p).len() by {
            assert(whole(p) == part(p));
        }
    }
    lemma_by_row_ext(z.places, z.heads * z.dim, whole, part);
}

/// The same for attention with a divisor of its own.
pub proof fn lemma_scaled_window_enough(w: Seq<nat>, ins: Seq<Seq<Tensor>>, n: nat)
    requires
        AttendScaled::wf(w),
        w[4] == 2,
        w[5] <= (n - 1) * w[0] + 1,
        attention_fits(w.subrange(0, 8), ins),
    ensures
        AttendScaled::exact(w, last_inputs(ins, n)) == AttendScaled::exact(w, ins),
{
    let scaled = rescaled_inputs(w, ins);
    assert(attention_fits(w.subrange(0, 8), scaled)) by {
        reveal(attention_fits);
        reveal(members);
    }
    lemma_window_enough(w.subrange(0, 8), scaled, n);
    assert(ins.len() >= 1) by {
        reveal(attention_fits);
    }
    assert(rescaled_inputs(w, last_inputs(ins, n)) =~= last_inputs(scaled, n));
}

/// Why the inputs must have the right lengths: with an older member of another length, attention
/// over all steps has no value, and attention over the last step alone has one.
pub proof fn example_an_older_length()
    ensures
        ({
            let ins = seq![
                seq![seq![1real]],
                seq![seq![1real, 1real], seq![1real]],
                seq![seq![1real], seq![1real]],
            ];
            &&& Attend::exact(seq![1, 1, 1, 1, 2, 1, 0, 0], ins) is None
            &&& Attend::exact(seq![1, 1, 1, 1, 2, 1, 0, 0], last_inputs(ins, 1)) is Some
        }),
{
    let w = seq![1nat, 1nat, 1nat, 1nat, 2nat, 1nat, 0nat, 0nat];
    let ins = seq![
        seq![seq![1real]],
        seq![seq![1real, 1real], seq![1real]],
        seq![seq![1real], seq![1real]],
    ];
    assert(!members(ins[1], 2, 1)) by {
        reveal(members);
        assert(ins[1][0].len() == 2);
    }
    assert(Attend::exact(w, ins) is None) by {
        reveal(attention_exact);
        reveal(attention_fits);
    }
    let lens = seq![1u64, 1u64, 1u64];
    lemma_attention_has_value(w, lens);
    assert(level(1, 1real) =~= seq![1real]);
    assert forall|i: int| 0 <= i < 3 implies last_inputs(ins, 1)[i] =~= inputs(lens, 1real)[i] by {
        assert(i == 0 || i == 1 || i == 2);
    }
    assert(last_inputs(ins, 1) =~= inputs(lens, 1real));
}

/// If all members have the lengths that the words give, so have the last ones.
proof fn lemma_last_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>, n: nat)
    requires
        attention_fits(w, ins),
        n >= 1,
    ensures
        attention_fits(w, last_inputs(ins, n)),
        ins.len() == 3 + w[6],
        ins[1].len() >= 1,
        ins[2].len() == ins[1].len(),
        w[6] == 1 ==> ins[3].len() == ins[1].len(),
{
    reveal(attention_fits);
    reveal(members);
}

/// Place `t` of the last members is place `t + (m - k) * places` of all.
proof fn lemma_place_last(places: nat, m: nat, k: nat, t: nat)
    requires
        k <= m,
        t < k * places,
    ensures
        0 <= t as int / places as int,
        k > t as int / places as int,
        (t + (m - k) * places) / places as int == t as int / places as int + (m - k),
        (t + (m - k) * places) % places as int == t as int % places as int,
{
    if places == 0 {
        lemma_mul_basics(k as int);
    }
    let (a, b) = (t as int / places as int, t as int % places as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(t as int, places as int);
    vstd::arithmetic::div_mod::lemma_div_pos_is_pos(t as int, places as int);
    vstd::arithmetic::div_mod::lemma_mod_bound(t as int, places as int);
    lemma_mul_is_commutative(places as int, k as int);
    vstd::arithmetic::div_mod::lemma_multiply_divide_lt(t as int, places as int, k as int);
    lemma_mul_is_commutative(places as int, a);
    lemma_mul_is_distributive_add_other_way(places as int, a, m - k);
    lemma_fundamental_div_mod_converse(t + (m - k) * places, places as int, a + (m - k), b);
}

/// If `f` holds for no number below `o`, and for `t + o` exactly where `g` holds for `t`, then the
/// numbers below `o + l` for which `f` holds are those below `l` for which `g` holds, each plus
/// `o`.
proof fn lemma_filter_shifted(f: spec_fn(nat) -> bool, g: spec_fn(nat) -> bool, o: nat, l: nat)
    requires
        forall|t: nat| t < o ==> !#[trigger] f(t),
        forall|t: nat| t < l ==> #[trigger] g(t) == f(t + o),
    ensures
        Seq::new(o + l, |t: int| t as nat).filter(f) == Seq::new(l, |t: int| t as nat).filter(
            g,
        ).map_values(|t: nat| t + o),
    decreases o + l,
{
    reveal(Seq::filter);
    let (a, b) = (Seq::new(o + l, |t: int| t as nat), Seq::new(l, |t: int| t as nat));
    let up = |t: nat| t + o;
    if l > 0 {
        let l1 = (l - 1) as nat;
        lemma_filter_shifted(f, g, o, l1);
        assert(a.drop_last() =~= Seq::new(o + l1, |t: int| t as nat));
        assert(b.drop_last() =~= Seq::new(l1, |t: int| t as nat));
        assert(a.last() == l1 + o && b.last() == l1 && g(l1) == f(l1 + o));
        assert(a.filter(f) =~= b.filter(g).map_values(up));
    } else if o > 0 {
        let o1 = (o - 1) as nat;
        lemma_filter_shifted(f, g, o1, 0);
        assert(a.drop_last() =~= Seq::new(o1 + 0, |t: int| t as nat));
        assert(a.last() == o1 && !f(o1));
        assert(a.filter(f) =~= b.filter(g).map_values(up));
    } else {
        assert(a.filter(f) =~= b.filter(g).map_values(up));
    }
}

/// The places that a query sees among the last `k` members, whose marks are `kept`, are those that
/// it sees among all `m`, each counted from the first of the last `k`.
proof fn lemma_seen_last(r: KeySight, marks: Seq<Tensor>, kept: Seq<Tensor>, m: nat, k: nat, p: nat)
    requires
        r.mask == 2,
        k == m || r.window <= (k - 1) * r.places + 1,
        p < r.places,
        1 <= k <= m,
        r.skip == 1 ==> marks.len() == m && kept == last_of(marks, k),
    ensures
        seen(r, marks, m, p) == seen(r, kept, k, p).map_values(
            |t: nat| (t + (m - k) * r.places) as nat,
        ),
        forall|j: int|
            0 <= j < seen(r, kept, k, p).len() ==> #[trigger] seen(r, kept, k, p)[j] < k * r.places,
{
    reveal(seen);
    let (f, g) = (|t: nat| sees(r, marks, m, p, t), |t: nat| sees(r, kept, k, p, t));
    let (o, l) = (((m - k) * r.places) as nat, k * r.places);
    lemma_mul_nonnegative(m - k, r.places as int);
    lemma_mul_is_distributive_add_other_way(r.places as int, m - k, k as int);
    lemma_mul_is_distributive_add_other_way(r.places as int, m - k, k - 1);
    if k == m {
        lemma_mul_basics(r.places as int);
    }
    assert forall|t: nat| t < l implies #[trigger] g(t) == f(t + o) by {
        lemma_place_last(r.places, m, k, t);
    }
    lemma_filter_shifted(f, g, o, l);
    assert(Seq::new(m * r.places, |t: int| t as nat) =~= Seq::new(o + l, |t: int| t as nat));
    let few = seen(r, kept, k, p);
    assert(few.map_values(|t: nat| t + o) =~= few.map_values(
        |t: nat| (t + (m - k) * r.places) as nat,
    ));
    assert forall|j: int| 0 <= j < few.len() implies #[trigger] few[j] < l by {
        let s = Seq::new(l, |t: int| t as nat);
        assert(s.filter(g).contains(few[j]));
        s.lemma_filter_contains_rev(g, few[j]);
    }
}

/// One place of attention over the places `at` of the last members equals that over the same places
/// counted among all members.
proof fn lemma_attended_last(
    z: Heads,
    q: Tensor,
    keys: Seq<Tensor>,
    values: Seq<Tensor>,
    n: nat,
    at: Seq<nat>,
)
    requires
        keys.len() == values.len(),
        ({
            let k = last_of(keys, n).len();
            forall|j: int| 0 <= j < at.len() ==> #[trigger] at[j] < k * z.places
        }),
    ensures
        attended(z, q, last_of(keys, n), last_of(values, n), at) == attended(
            z,
            q,
            keys,
            values,
            at.map_values(|t: nat| (t + (keys.len() - last_of(keys, n).len()) * z.places) as nat),
        ),
{
    reveal(attended);
    let (m, k) = (keys.len(), last_of(keys, n).len());
    let far = at.map_values(|t: nat| (t + (m - k) * z.places) as nat);
    let width = z.kv_heads * z.dim;
    lemma_mul_nonnegative(m - k, z.places as int);
    assert forall|x: Seq<Tensor>, g: nat| x.len() == m implies #[trigger] head_rows(
        last_of(x, n),
        z.places,
        width,
        z.dim,
        g,
        at,
    ) == head_rows(x, z.places, width, z.dim, g, far) by {
        let (a, b) = (
            head_rows(last_of(x, n), z.places, width, z.dim, g, at),
            head_rows(x, z.places, width, z.dim, g, far),
        );
        assert forall|j: int| 0 <= j < at.len() implies a[j] == b[j] by {
            lemma_place_last(z.places, m, k, at[j]);
        }
        assert(a =~= b);
    }
    let g = |h: nat| (h as int / (z.heads as int / z.kv_heads as int)) as nat;
    let head = |keys: Seq<Tensor>, values: Seq<Tensor>, at: Seq<nat>|
        |h: nat|
            attend_head(
                row(q, z.dim, h),
                head_rows(keys, z.places, width, z.dim, g(h), at),
                head_rows(values, z.places, width, z.dim, g(h), at),
            );
    lemma_by_row_ext(
        z.heads,
        z.dim,
        head(last_of(keys, n), last_of(values, n), at),
        head(keys, values, far),
    );
}

} // verus!
