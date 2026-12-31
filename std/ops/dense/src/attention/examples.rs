//! Attention worked by hand. In most examples the queries are 0, so every score is 0 and a head's
//! value is the mean of the values that it sees: they check which key places and which key head it
//! reads. `example_attention_scale` checks the score. The planted controls (`mut-attention-*` in
//! `config/planted-faults/`) claim what a wrong reading would give.
#[cfg(verus_keep_ghost)]
use crate::attention::{window::last_inputs, *};
#[cfg(verus_keep_ghost)]
use crate::examples::{lemma_one_row, lemma_two_terms};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_row, row},
    linalg::{lemma_xdot, xdot},
    real::{lemma_root, lemma_square, root},
    sum::{lemma_sum_range_last, sum_range},
    vector::{lemma_quotient_multiple, softmax, softmax_den},
};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_real_axioms::{axiom_exp_pos, exp};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// Which of two key places a query sees.
proof fn lemma_seen_two(r: KeySight, marks: Seq<Tensor>, m: nat, p: nat)
    requires
        m * r.places == 2,
    ensures
        seen(r, marks, m, p) == (if sees(r, marks, m, p, 0) {
            seq![0nat]
        } else {
            Seq::empty()
        }) + (if sees(r, marks, m, p, 1) {
            seq![1nat]
        } else {
            Seq::empty()
        }),
{
    reveal(seen);
    reveal_with_fuel(Seq::filter, 3);
    let s = Seq::new(2, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, m, p, t);
    assert(s.drop_last() =~= Seq::new(1, |t: int| t as nat));
    assert(s.drop_last().drop_last() =~= Seq::<nat>::empty());
    assert(s.last() == 1 && s.drop_last().last() == 0);
    assert(s.filter(f) =~= (if f(0) {
        seq![0nat]
    } else {
        Seq::empty()
    }) + (if f(1) {
        seq![1nat]
    } else {
        Seq::empty()
    }));
}

/// Two equal weights are one half each, and a single one is 1.
proof fn lemma_half(e: real)
    requires
        e > 0real,
    ensures
        e / (e + e) == 1real / 2real,
        e / e == 1real,
{
    lemma_quotient_multiple(1real / 2real, e + e);
    lemma_quotient_multiple(1real, e);
    assert((1real / 2real) * (e + e) == e && 1real * e == e);
}

/// A query of 0 scores 0 against every key.
proof fn lemma_scores_zero(keys: Seq<Tensor>)
    ensures
        scores(seq![0real], keys) == Seq::new(keys.len(), |j: int| 0real),
{
    let q = seq![0real];
    lemma_square(1real);
    lemma_root(2, 1real, 1real);
    assert forall|j: int| 0 <= j < keys.len() implies #[trigger] scores(q, keys)[j] == 0real by {
        lemma_xdot(q, keys[j]);
        lemma_two_terms(|i: int| q[i] * keys[j][i]);
    }
    assert(scores(q, keys) =~= Seq::new(keys.len(), |j: int| 0real));
}

/// A query of 0 gives the value of a single key, and the mean of the values of two.
proof fn lemma_mean(keys: Seq<Tensor>, values: Seq<Tensor>)
    requires
        values.len() == keys.len(),
    ensures
        keys.len() == 1 ==> attend_head(seq![0real], keys, values) == seq![values[0][0]],
        keys.len() == 2 ==> attend_head(seq![0real], keys, values) == seq![
            (values[0][0] + values[1][0]) / 2real,
        ],
{
    let (q, z) = (seq![0real], scores(seq![0real], keys));
    lemma_scores_zero(keys);
    axiom_exp_pos(0real);
    lemma_half(exp(0real));
    let t = Seq::new(z.len(), |j: int| exp(z[j]));
    lemma_two_terms(|i: int| t[i]);
    let p = softmax(z);
    let e = 0int;
    let f = |j: int| p[j] * values[j][e];
    lemma_two_terms(f);
    reveal(attend_head);
    if keys.len() == 1 {
        assert(softmax_den(z) == exp(0real));
        assert(p[0] == 1real);
        assert(f(0) == 1real * values[0][0]);
        assert(attend_head(q, keys, values)[0] == sum_range(f, 0, 1));
        assert(attend_head(q, keys, values) =~= seq![values[0][0]]);
    }
    if keys.len() == 2 {
        assert(softmax_den(z) == exp(0real) + exp(0real));
        assert(p[0] == 1real / 2real && p[1] == 1real / 2real);
        assert(f(0) == (1real / 2real) * values[0][0] && f(1) == (1real / 2real) * values[1][0]);
        assert(attend_head(q, keys, values)[0] == sum_range(f, 0, 2));
        assert(attend_head(q, keys, values) =~= seq![(values[0][0] + values[1][0]) / 2real]);
    }
}

/// Row `t` of rows of one entry.
proof fn lemma_cell(x: Tensor, n: nat, t: nat)
    requires
        x.len() == n,
        t < n,
    ensures
        row(x, 1, t) == seq![x[t as int]],
{
    lemma_row(x, n, 1, t);
    assert(row(x, 1, t) =~= seq![x[t as int]]);
}

/// Two rows of one entry.
proof fn lemma_two_rows(f: spec_fn(nat) -> Tensor)
    ensures
        by_row(2, 1, f) == seq![f(0)[0], f(1)[0]],
{
    lemma_by_row_len(2, 1, f);
    lemma_by_row_at(2, 1, f, 0, 0);
    lemma_by_row_at(2, 1, f, 1, 0);
    assert(by_row(2, 1, f) =~= seq![f(0)[0], f(1)[0]]);
}

/// Four rows of one entry.
proof fn lemma_four_rows(f: spec_fn(nat) -> Tensor)
    ensures
        by_row(4, 1, f) == seq![f(0)[0], f(1)[0], f(2)[0], f(3)[0]],
{
    lemma_by_row_len(4, 1, f);
    lemma_by_row_at(4, 1, f, 0, 0);
    lemma_by_row_at(4, 1, f, 1, 0);
    lemma_by_row_at(4, 1, f, 2, 0);
    lemma_by_row_at(4, 1, f, 3, 0);
    assert(by_row(4, 1, f) =~= seq![f(0)[0], f(1)[0], f(2)[0], f(3)[0]]);
}

/// **One causal step of two places**: the first query sees only its own place, the second both.
/// Without the mask both would give 4.
pub proof fn example_attention_causal()
    ensures
        Attend::exact(
            seq![2, 1, 1, 1, 1, 0, 0, 0],
            seq![seq![seq![0real, 0real]], seq![seq![5real, 7real]], seq![seq![2real, 6real]]],
        ) == Some(seq![2real, 4real]),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let w = seq![2nat, 1nat, 1nat, 1nat, 1nat, 0nat, 0nat, 0nat];
    let (q, k, v) = (seq![0real, 0real], seq![5real, 7real], seq![2real, 6real]);
    let ins = seq![seq![q], seq![k], seq![v]];
    let (z, r, m, marks) = (heads_of(w), reach_of(w), ins[1].len(), marks_of(w, ins));
    lemma_square(1real);
    lemma_root(2, 1real, 1real);
    assert(m == 1 && r.places == 2 && 1nat * 2nat == 2);
    lemma_seen_two(r, marks, m, 0);
    lemma_seen_two(r, marks, m, 1);
    assert(seen(r, marks, m, 0) =~= seq![0nat] && seen(r, marks, m, 1) =~= seq![0nat, 1nat]);
    assert(all_see(r, marks, m)) by {
        reveal(all_see);
        assert forall|p: nat| p < 2 implies #[trigger] seen(r, marks, m, p).len() > 0 by {
            assert(p == 0 || p == 1);
        }
    }
    assert(attention_fits(w, ins)) by {
        reveal(members);
        assert(2nat * (1nat * 1nat) == 2);
    }
    let f = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, marks, m, p));
    assert(z.heads == 1 && z.dim == 1 && 1nat * 1nat == 1);
    lemma_cell(q, 2, 0);
    lemma_cell(q, 2, 1);
    lemma_causal_place(z, ins, seq![0nat]);
    lemma_causal_place(z, ins, seq![0nat, 1nat]);
    assert(f(0) == seq![2real] && f(1) == seq![4real]);
    lemma_two_rows(f);
    assert(by_row(2, 1, f) == seq![2real, 4real]);
}

/// One place of the step in `example_attention_causal`, by the key places that it sees.
pub proof fn lemma_causal_place(z: Heads, ins: Seq<Seq<Tensor>>, at: Seq<nat>)
    requires
        z == (Heads { places: 2, heads: 1, kv_heads: 1, dim: 1 }),
        ins.len() == 3 && ins[2] == seq![seq![2real, 6real]],
        at == seq![0nat] || at == seq![0nat, 1nat],
    ensures
        attended(z, seq![0real], ins[1], ins[2], at) == if at.len() == 1 {
            seq![2real]
        } else {
            seq![4real]
        },
{
    reveal(attended);
    let v = head_rows(ins[2], 2, 1, 1, 0, at);
    lemma_one_head(z, ins, at);
    lemma_heads_cell(ins[2][0], 0);
    lemma_heads_cell(ins[2][0], 1);
    assert(0int / 2int == 0 && 0int % 2int == 0 && 1int / 2int == 0 && 1int % 2int == 1);
    lemma_mean(head_rows(ins[1], 2, 1, 1, 0, at), v);
    assert(v[0] == seq![2real] && (at.len() == 2 ==> v[1] == seq![6real]));
}

/// The one entry of place `t` of a member of two places.
proof fn lemma_heads_cell(x: Tensor, t: nat)
    requires
        x.len() == 2,
        t < 2,
    ensures
        row(row(x, 1, t), 1, 0) == seq![x[t as int]],
{
    lemma_cell(x, 2, t);
    lemma_cell(seq![x[t as int]], 1, 0);
}

/// With one head of one entry and a query of 0, `attended` is that head's `attend_head`.
proof fn lemma_one_head(z: Heads, ins: Seq<Seq<Tensor>>, at: Seq<nat>)
    requires
        z.heads == 1 && z.kv_heads == 1 && z.dim == 1,
    ensures
        attended(z, seq![0real], ins[1], ins[2], at) == attend_head(
            seq![0real],
            head_rows(ins[1], z.places, 1, 1, 0, at),
            head_rows(ins[2], z.places, 1, 1, 0, at),
        ),
{
    reveal(attended);
    let g = |h: nat| (h as int / (z.heads as int / z.kv_heads as int)) as nat;
    let f = |h: nat|
        attend_head(
            row(seq![0real], z.dim, h),
            head_rows(ins[1], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
            head_rows(ins[2], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
        );
    lemma_cell(seq![0real], 1, 0);
    assert(1int / 1int == 1 && 0int / 1int == 0);
    assert(g(0) == 0);
    assert(f(0).len() == 1) by {
        reveal(attend_head);
    }
    lemma_one_row(1, f);
}

/// Two steps of one place, the first marked 0: only the second is seen. Without the marks the value
/// would be 4.
pub proof fn example_attention_marks()
    ensures
        Attend::exact(
            seq![1, 1, 1, 1, 0, 0, 1, 0],
            seq![
                seq![seq![0real]],
                seq![seq![5real], seq![7real]],
                seq![seq![2real], seq![6real]],
                seq![seq![0real], seq![1real]],
            ],
        ) == Some(seq![6real]),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let w = seq![1nat, 1nat, 1nat, 1nat, 0nat, 0nat, 1nat, 0nat];
    let marks = seq![seq![0real], seq![1real]];
    let ins = seq![
        seq![seq![0real]],
        seq![seq![5real], seq![7real]],
        seq![seq![2real], seq![6real]],
        marks,
    ];
    let r = reach_of(w);
    assert(0int / 1int == 0 && 1int / 1int == 1 && 0int % 1int == 0 && 1int % 1int == 0);
    assert(marks[0][0] == 0real && marks[1][0] == 1real);
    lemma_seen_two(r, marks, 2, 0);
    assert(marks_of(w, ins) == marks);
    assert(seen(r, marks, 2, 0) =~= seq![1nat]);
    lemma_last_step(w, ins);
}

/// Two steps of one place and a window of one: only the second is seen. Without the window the
/// value would be 4.
pub proof fn example_attention_window()
    ensures
        Attend::exact(
            seq![1, 1, 1, 1, 2, 1, 0, 0],
            seq![seq![seq![0real]], seq![seq![5real], seq![7real]], seq![seq![2real], seq![6real]]],
        ) == Some(seq![6real]),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let w = seq![1nat, 1nat, 1nat, 1nat, 2nat, 1nat, 0nat, 0nat];
    let ins = seq![
        seq![seq![0real]],
        seq![seq![5real], seq![7real]],
        seq![seq![2real], seq![6real]],
    ];
    let r = reach_of(w);
    lemma_seen_two(r, Seq::empty(), 2, 0);
    assert(seen(r, Seq::empty(), 2, 0) =~= seq![1nat]);
    lemma_last_step(w, ins);
}

/// Two steps of one place, of which the query sees the second.
proof fn lemma_last_step(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() == 8 && w[0] == 1 && w[1] == 1 && w[2] == 1 && w[3] == 1 && w[6] <= 1,
        ins.len() == 3 + w[6],
        ins[0] == seq![seq![0real]],
        ins[1].len() == 2 && ins[1][0].len() == 1 && ins[1][1].len() == 1,
        ins[2] == seq![seq![2real], seq![6real]],
        w[6] == 1 ==> ins[3].len() == 2 && ins[3][0].len() == 1 && ins[3][1].len() == 1,
        seen(reach_of(w), marks_of(w, ins), 2, 0) == seq![1nat],
    ensures
        attention_exact(w, ins) == Some(seq![6real]),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let (z, r, marks) = (heads_of(w), reach_of(w), marks_of(w, ins));
    reveal(members);
    lemma_square(1real);
    lemma_root(2, 1real, 1real);
    assert(all_see(r, marks, 2)) by {
        reveal(all_see);
        assert forall|p: nat| p < 1 implies #[trigger] seen(r, marks, 2, p).len() > 0 by {
            assert(p == 0);
        }
    }
    let f = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, marks, 2, p));
    lemma_cell(seq![0real], 1, 0);
    lemma_cell(seq![6real], 1, 0);
    lemma_one_head(z, ins, seq![1nat]);
    lemma_mean(
        head_rows(ins[1], 1, 1, 1, 0, seq![1nat]),
        head_rows(ins[2], 1, 1, 1, 0, seq![1nat]),
    );
    assert(f(0) == seq![6real]);
    lemma_one_row(1, f);
}

/// Two steps of one place and a window of two: the query sees both, and their mean is 4. **With one
/// step fewer than the window reaches the value is another**, that of the last step alone.
pub proof fn example_attention_too_few_steps()
    ensures
        ({
            let ins = seq![
                seq![seq![0real]],
                seq![seq![5real], seq![7real]],
                seq![seq![2real], seq![6real]],
            ];
            &&& Attend::exact(seq![1, 1, 1, 1, 2, 2, 0, 0], ins) == Some(seq![4real])
            &&& Attend::exact(seq![1, 1, 1, 1, 2, 2, 0, 0], last_inputs(ins, 1)) == Some(
                seq![6real],
            )
        }),
{
    let w = seq![1nat, 1nat, 1nat, 1nat, 2nat, 2nat, 0nat, 0nat];
    let ins = seq![
        seq![seq![0real]],
        seq![seq![5real], seq![7real]],
        seq![seq![2real], seq![6real]],
    ];
    let r = reach_of(w);
    lemma_seen_two(r, Seq::empty(), 2, 0);
    assert(seen(r, Seq::empty(), 2, 0) =~= seq![0nat, 1nat]);
    lemma_one_place(w, ins, seq![0nat, 1nat]);
    lemma_seen_one(r, Seq::empty());
    lemma_one_place(w, last_inputs(ins, 1), seq![0nat]);
}

/// One place whose query is 0 and sees one or two key places: the result is the value of the one,
/// or the mean of the two.
proof fn lemma_one_place(w: Seq<nat>, ins: Seq<Seq<Tensor>>, at: Seq<nat>)
    requires
        w.len() == 8 && w[0] == 1 && w[1] == 1 && w[2] == 1 && w[3] == 1 && w[6] == 0,
        ins.len() == 3 && ins[0] == seq![seq![0real]],
        ins[1].len() >= 1 && ins[2].len() == ins[1].len(),
        forall|j: int| 0 <= j < ins[1].len() ==> (#[trigger] ins[1][j]).len() == 1,
        forall|j: int| 0 <= j < ins[1].len() ==> (#[trigger] ins[2][j]).len() == 1,
        seen(reach_of(w), Seq::empty(), ins[1].len(), 0) == at,
        at.len() == 1 || at.len() == 2,
        forall|j: int| 0 <= j < at.len() ==> #[trigger] at[j] < ins[1].len(),
    ensures
        attention_exact(w, ins) == Some(
            seq![
                if at.len() == 1 {
                    ins[2][at[0] as int][0]
                } else {
                    (ins[2][at[0] as int][0] + ins[2][at[1] as int][0]) / 2real
                },
            ],
        ),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(members);
    let (z, r, m, marks) = (heads_of(w), reach_of(w), ins[1].len(), marks_of(w, ins));
    lemma_square(1real);
    lemma_root(2, 1real, 1real);
    assert(all_see(r, marks, m)) by {
        reveal(all_see);
        assert forall|p: nat| p < 1 implies #[trigger] seen(r, marks, m, p).len() > 0 by {
            assert(p == 0);
        }
    }
    let f = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, marks, m, p));
    let (keys, values) = (head_rows(ins[1], 1, 1, 1, 0, at), head_rows(ins[2], 1, 1, 1, 0, at));
    assert forall|j: int| 0 <= j < at.len() implies #[trigger] values[j] == seq![
        ins[2][at[j] as int][0],
    ] by {
        let v = ins[2][at[j] as int];
        assert(at[j] as int / 1int == at[j] && at[j] as int % 1int == 0);
        lemma_cell(v, 1, 0);
        lemma_cell(seq![v[0]], 1, 0);
    }
    lemma_cell(seq![0real], 1, 0);
    lemma_one_head(z, ins, at);
    lemma_mean(keys, values);
    assert(values[0] == seq![ins[2][at[0] as int][0]]);
    lemma_one_row(1, f);
}

/// Two heads with a key head each: each reads its own. If both read the first, the result would be
/// `[2, 2]`.
pub proof fn example_attention_key_heads()
    ensures
        Attend::exact(
            seq![1, 2, 2, 1, 0, 0, 0, 0],
            seq![seq![seq![0real, 0real]], seq![seq![5real, 7real]], seq![seq![2real, 6real]]],
        ) == Some(seq![2real, 6real]),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let w = seq![1nat, 2nat, 2nat, 1nat, 0nat, 0nat, 0nat, 0nat];
    let (q, k, v) = (seq![0real, 0real], seq![5real, 7real], seq![2real, 6real]);
    let ins = seq![seq![q], seq![k], seq![v]];
    let (z, r, marks) = (heads_of(w), reach_of(w), marks_of(w, ins));
    reveal(members);
    lemma_square(1real);
    lemma_root(2, 1real, 1real);
    lemma_seen_one(r, marks);
    assert(all_see(r, marks, 1)) by {
        reveal(all_see);
        assert forall|p: nat| p < 1 implies #[trigger] seen(r, marks, 1, p).len() > 0 by {
            assert(p == 0);
        }
    }
    let at = seq![0nat];
    let f = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, marks, 1, p));
    let g = |h: nat| (h as int / (z.heads as int / z.kv_heads as int)) as nat;
    let head = |h: nat|
        attend_head(
            row(q, z.dim, h),
            head_rows(ins[1], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
            head_rows(ins[2], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
        );
    crate::examples::lemma_only_row(q, 2);
    crate::examples::lemma_only_row(v, 2);
    assert(row(q, 2, 0) =~= q && row(v, 2, 0) =~= v);
    assert forall|h: nat| h < 2 implies #[trigger] head(h) == seq![v[h as int]] by {
        assert(2int / 2int == 1 && h as int / 1int == h);
        assert(g(h) == h);
        lemma_cell(q, 2, h);
        lemma_cell(v, 2, h);
        assert(z.kv_heads == 2 && z.dim == 1 && 2nat * 1nat == 2 && 0int / 1int == 0 && 0int % 1int
            == 0);
        lemma_mean(head_rows(ins[1], 1, 2, 1, h, at), head_rows(ins[2], 1, 2, 1, h, at));
        assert(head_rows(ins[2], 1, 2, 1, h, at)[0] == row(row(v, 2, 0), 1, h));
    }
    lemma_two_rows(head);
    assert(by_row(2, 1, head) =~= seq![2real, 6real]);
    assert(f(0) == by_row(2, 1, head));
    lemma_one_row(2, f);
}

/// Four heads share two key heads: neighbouring heads share one, as the 32 heads of Llama 3.1 8B
/// share 8. Taking the key heads in turn would give `[2, 6, 2, 6]`.
pub proof fn example_attention_shared_key_heads()
    ensures
        Attend::exact(
            seq![1, 4, 2, 1, 0, 0, 0, 0],
            seq![
                seq![seq![0real, 0real, 0real, 0real]],
                seq![seq![5real, 7real]],
                seq![seq![2real, 6real]],
            ],
        ) == Some(seq![2real, 2real, 6real, 6real]),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let w = seq![1nat, 4nat, 2nat, 1nat, 0nat, 0nat, 0nat, 0nat];
    let (q, k, v) = (seq![0real, 0real, 0real, 0real], seq![5real, 7real], seq![2real, 6real]);
    let ins = seq![seq![q], seq![k], seq![v]];
    let (z, r, marks) = (heads_of(w), reach_of(w), marks_of(w, ins));
    reveal(members);
    lemma_square(1real);
    lemma_root(2, 1real, 1real);
    lemma_seen_one(r, marks);
    assert(all_see(r, marks, 1)) by {
        reveal(all_see);
        assert forall|p: nat| p < 1 implies #[trigger] seen(r, marks, 1, p).len() > 0 by {
            assert(p == 0);
        }
    }
    let at = seq![0nat];
    let f = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, marks, 1, p));
    let g = |h: nat| (h as int / (z.heads as int / z.kv_heads as int)) as nat;
    let head = |h: nat|
        attend_head(
            row(q, z.dim, h),
            head_rows(ins[1], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
            head_rows(ins[2], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
        );
    crate::examples::lemma_only_row(q, 4);
    crate::examples::lemma_only_row(v, 2);
    assert(row(q, 4, 0) =~= q && row(v, 2, 0) =~= v);
    assert(0int / 2int == 0 && 1int / 2int == 0 && 2int / 2int == 1 && 3int / 2int == 1 && 4int
        / 2int == 2);
    assert forall|h: nat| h < 4 implies #[trigger] head(h) == seq![v[h as int / 2]] by {
        assert(g(h) == h / 2);
        lemma_cell(q, 4, h);
        lemma_cell(v, 2, g(h));
        assert(z.kv_heads == 2 && z.dim == 1 && 2nat * 1nat == 2 && 0int / 1int == 0 && 0int % 1int
            == 0);
        lemma_mean(head_rows(ins[1], 1, 2, 1, g(h), at), head_rows(ins[2], 1, 2, 1, g(h), at));
        assert(head_rows(ins[2], 1, 2, 1, g(h), at)[0] == row(row(v, 2, 0), 1, g(h)));
    }
    lemma_four_rows(head);
    assert(head(0) == seq![2real] && head(1) == seq![2real] && head(2) == seq![6real] && head(3)
        == seq![6real]);
    assert(f(0) == by_row(4, 1, head));
    lemma_one_row(4, f);
}

/// A sum of four terms.
proof fn lemma_four_terms(f: spec_fn(int) -> real)
    ensures
        sum_range(f, 0, 4) == f(0) + f(1) + f(2) + f(3),
{
    lemma_two_terms(f);
    lemma_sum_range_last(f, 0, 3);
    lemma_sum_range_last(f, 0, 4);
}

/// The softmax weight of a score of 1 beside a score of 0.
// verus-lint: allow(no-new-open-spec): the result of an example, computed by its proof
pub open spec fn share_of_one() -> real {
    exp(1real) / (exp(1real) + exp(0real))
}

/// A head of four entries against two keys. The query's dot product is 2 with the first key and 0
/// with the second, so the first score, divided by the root of 4, is 1.
proof fn lemma_scaled_head()
    ensures
        attend_head(
            seq![1real, 0real, 0real, 0real],
            seq![seq![2real, 0real, 0real, 0real], seq![0real, 0real, 0real, 0real]],
            seq![seq![1real, 1real, 1real, 1real], seq![0real, 0real, 0real, 0real]],
        ) == Seq::new(4, |e: int| share_of_one()),
{
    let (q, a, o) = (
        seq![1real, 0real, 0real, 0real],
        seq![2real, 0real, 0real, 0real],
        seq![0real, 0real, 0real, 0real],
    );
    let one = seq![1real, 1real, 1real, 1real];
    let (keys, values) = (seq![a, o], seq![one, o]);
    lemma_square(2real);
    assert(2real * 2real == 4real) by (compute);
    lemma_root(2, 4real, 2real);
    lemma_xdot(q, a);
    lemma_xdot(q, o);
    lemma_four_terms(|i: int| q[i] * a[i]);
    lemma_four_terms(|i: int| q[i] * o[i]);
    let z = scores(q, keys);
    assert(2real / 2real == 1real && 0real / 2real == 0real) by (compute);
    assert(z =~= seq![1real, 0real]);
    let t = Seq::new(z.len(), |j: int| exp(z[j]));
    lemma_two_terms(|i: int| t[i]);
    let p = softmax(z);
    assert(softmax_den(z) == exp(1real) + exp(0real));
    assert(p[0] == share_of_one());
    reveal(attend_head);
    let y = attend_head(q, keys, values);
    assert forall|e: int| 0 <= e < 4 implies y[e] == share_of_one() by {
        let f = |j: int| p[j] * values[j][e];
        lemma_two_terms(f);
        assert(f(0) == p[0] * 1real && f(1) == p[1] * 0real);
    }
    assert(y =~= Seq::new(4, |e: int| share_of_one()));
}

/// Two steps of one place with one head of four entries. The score is the dot product divided by
/// the root of the head's size, and the weight is the softmax over the keys. Without the root it
/// would be the weight of a score of 2.
pub proof fn example_attention_scale()
    ensures
        Attend::exact(
            seq![1, 1, 1, 4, 0, 0, 0, 0],
            seq![
                seq![seq![1real, 0real, 0real, 0real]],
                seq![seq![2real, 0real, 0real, 0real], seq![0real, 0real, 0real, 0real]],
                seq![seq![1real, 1real, 1real, 1real], seq![0real, 0real, 0real, 0real]],
            ],
        ) == Some(Seq::new(4, |e: int| share_of_one())),
{
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(attended);
    let w = seq![1nat, 1nat, 1nat, 4nat, 0nat, 0nat, 0nat, 0nat];
    let (q, a, o) = (
        seq![1real, 0real, 0real, 0real],
        seq![2real, 0real, 0real, 0real],
        seq![0real, 0real, 0real, 0real],
    );
    let (keys, values) = (seq![a, o], seq![seq![1real, 1real, 1real, 1real], o]);
    let ins = seq![seq![q], keys, values];
    let (z, r, m, marks) = (heads_of(w), reach_of(w), ins[1].len(), marks_of(w, ins));
    assert(m == 2 && r.places == 1 && 2nat * 1nat == 2);
    lemma_seen_two(r, marks, m, 0);
    let at = seq![0nat, 1nat];
    assert(seen(r, marks, m, 0) =~= at);
    lemma_square(2real);
    assert(2real * 2real == 4real) by (compute);
    lemma_root(2, 4real, 2real);
    assert(attention_fits(w, ins)) by {
        reveal(members);
    }
    assert(all_see(r, marks, m)) by {
        reveal(all_see);
        assert forall|p: nat| p < 1 implies #[trigger] seen(r, marks, m, p).len() > 0 by {
            assert(p == 0);
        }
    }
    let f = |p: nat|
        attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], seen(r, marks, m, p));
    let g = |h: nat| (h as int / (z.heads as int / z.kv_heads as int)) as nat;
    let head = |h: nat|
        attend_head(
            row(q, z.dim, h),
            head_rows(ins[1], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
            head_rows(ins[2], z.places, z.kv_heads * z.dim, z.dim, g(h), at),
        );
    assert(z.heads == 1 && z.kv_heads == 1 && z.dim == 4 && 1nat * 4nat == 4 && 1int / 1int == 1
        && 0int / 1int == 0 && 0int % 1int == 0 && 1int % 1int == 0);
    assert forall|x: Tensor| x.len() == 4 implies #[trigger] row(x, 4, 0) == x by {
        crate::examples::lemma_only_row(x, 4);
        assert(row(x, 4, 0) =~= x);
    }
    assert(head_rows(ins[1], 1, 4, 4, 0, at) =~= keys);
    assert(head_rows(ins[2], 1, 4, 4, 0, at) =~= values);
    lemma_scaled_head();
    assert(head(0) == attend_head(q, keys, values));
    lemma_one_row(4, head);
    assert(f(0) == by_row(1, 4, head));
    lemma_one_row(4, f);
}

/// With a single key place, the query sees it, whatever the mask: it is the query's own.
proof fn lemma_seen_one(r: KeySight, marks: Seq<Tensor>)
    requires
        r.places == 1 && r.skip == 0,
        r.mask == 2 ==> r.window >= 1,
    ensures
        seen(r, marks, 1, 0) == seq![0nat],
{
    reveal(seen);
    reveal_with_fuel(Seq::filter, 2);
    let s = Seq::new(1, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, 1, 0, t);
    assert(s.drop_last() =~= Seq::<nat>::empty());
    assert(s.last() == 0 && f(0));
    assert(s.filter(f) =~= seq![0nat]);
}

} // verus!
