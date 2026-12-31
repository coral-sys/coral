//! `coral/attention-rows`: attention without a mask for some of the query rows. It is what one GPU
//! computes when the rows of a picture are split over several GPUs, each of which has the keys and
//! the values of all rows.
#[cfg(verus_keep_ghost)]
use crate::attention::{
    examples::{example_attention_key_heads, lemma_causal_place},
    *,
};
#[cfg(verus_keep_ghost)]
use crate::examples::lemma_one_row;
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{
    index::{lemma_row, row},
    real::{lemma_root_exists, root},
};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/attention-rows`. Words: rows, places, heads, kv_heads, dim, format. Inputs: queries,
/// `rows` rows of `heads` heads of `dim`; keys and values, one or more members, each `places` rows
/// of `kv_heads` heads of `dim`. Every row reads the key places of all members, as in
/// `coral/attention` with the words mask, window and skip 0. That operator has as many queries as a
/// member has key places; this one has any number of them.
pub struct AttendRows;

/// The first `n` key places, in order.
// verus-lint: allow(no-new-open-spec): the key places that a row of `attention-rows` reads
pub open spec fn first_places(n: nat) -> Seq<nat> {
    Seq::new(n, |t: int| t as nat)
}

/// The sizes that the words give.
// verus-lint: allow(no-new-open-spec): the words by name
pub open spec fn row_heads_of(w: Seq<nat>) -> Heads {
    Heads { places: w[1], heads: w[2], kv_heads: w[3], dim: w[4] }
}

/// The inputs have the lengths that the words give, and there is at least one key place.
#[verifier::opaque]
pub open spec fn attention_rows_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    let (z, m) = (row_heads_of(w), ins[1].len());
    &&& ins.len() == 3 && m >= 1 && z.places >= 1
    &&& members(ins[0], 1, w[0] * (z.heads * z.dim))
    &&& members(ins[1], m, z.places * (z.kv_heads * z.dim))
    &&& members(ins[2], m, z.places * (z.kv_heads * z.dim))
}

/// The value of `attention-rows`: each row is what `coral/attention` gives for a query that sees
/// every key place.
#[verifier::opaque]
pub open spec fn attention_rows_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (z, m) = (row_heads_of(w), ins[1].len());
    if attention_rows_fits(w, ins) && root(2, z.dim as real) is Some {
        Some(
            by_row(
                w[0],
                z.heads * z.dim,
                |r: nat|
                    attended(
                        z,
                        row(ins[0][0], z.heads * z.dim, r),
                        ins[1],
                        ins[2],
                        first_places(m * z.places),
                    ),
            ),
        )
    } else {
        None
    }
}

impl Named for AttendRows {
    open spec fn id() -> Seq<char> {
        "coral/attention-rows"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/attention-rows"
    }
}

impl OpSpec for AttendRows {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(3), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(3), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Rounded
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Rounded)
    }

    fn may_hand_on(_w: &[u64]) -> (r: bool) {
        false
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xbe,
            0x8b,
            0x23,
            0x43,
            0x67,
            0xe1,
            0x6b,
            0x5f,
            0xde,
            0x83,
            0x89,
            0xf2,
            0x42,
            0xea,
            0xed,
            0x40,
            0x09,
            0xcc,
            0xcb,
            0x36,
            0x79,
            0xd0,
            0x38,
            0xe0,
            0xdf,
            0xe6,
            0x87,
            0xcc,
            0x9d,
            0xd8,
            0xcd,
            0x91,
        ]
    }

    /// The words are sizes, and the key heads divide the heads.
    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 6
        &&& w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && w[4] >= 1
        &&& w[2] == (w[2] as int / w[3] as int) * w[3]
        &&& w[5] <= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        attention_rows_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 6 || w[1] < 1 {
            return None;
        }
        let (len, keys) = (
            product(w[0], product(w[2], w[4])?),
            product(w[1], product(w[3], w[4])?),
        );
        let want = [len, keys, keys];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                lemma_root_exists(w[4] as real);
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]) && want@[2] == Some(
                    lens@[2],
                ));
                reveal(attention_rows_exact);
                reveal(attention_rows_fits);
                reveal(members);
                assert(attention_rows_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            len
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 6 || w[0] < 1 || w[1] < 1 || w[2] < 1 || w[3] < 1 || w[4] < 1 {
            return None;
        }
        let groups = match product(w[2] / w[3], w[3]) {
            Some(n) => n == w[2],
            None => false,
        };
        if groups && check_number_format(w[5]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// A filter that admits every element changes nothing.
proof fn lemma_filter_all(s: Seq<nat>, f: spec_fn(nat) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> f(#[trigger] s[i]),
    ensures
        s.filter(f) == s,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let less = s.drop_last();
        assert forall|i: int| 0 <= i < less.len() implies f(#[trigger] less[i]) by {
            assert(less[i] == s[i]);
        }
        lemma_filter_all(less, f);
        assert(f(s[s.len() - 1]));
        assert(less.push(s.last()) =~= s);
    } else {
        assert(s.filter(f) =~= s);
    }
}

/// The words of `attention-rows` for a `coral/attention` with no mask, window or marks, whose words
/// are `w`: it has as many rows as a member has key places.
// verus-lint: allow(no-new-open-spec): which `attention` is one of all rows; the split's lemma unfolds it
pub open spec fn as_rows(w: Seq<nat>) -> Seq<nat> {
    seq![w[0], w[0], w[1], w[2], w[3], w[7]]
}

/// **`coral/attention` with no mask and no marks is `coral/attention-rows` of all its rows**, on
/// every input, also when the keys have several members.
pub proof fn lemma_attention_is_of_all_rows(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        w.len() == 8,
        w[0] >= 1,
        w[4] == 0 && w[6] == 0,
    ensures
        attention_exact(w, ins) == attention_rows_exact(as_rows(w), ins),
{
    reveal(attention_exact);
    reveal(attention_rows_exact);
    reveal(attention_fits);
    reveal(attention_rows_fits);
    let (z, r, m, marks) = (heads_of(w), reach_of(w), ins[1].len(), marks_of(w, ins));
    assert(z == row_heads_of(as_rows(w)));
    if attention_fits(w, ins) {
        let all = first_places(m * z.places);
        assert forall|p: nat| #[trigger] seen(r, marks, m, p) == all by {
            reveal(seen);
            lemma_filter_all(all, |t: nat| sees(r, marks, m, p, t));
        }
        assert(all.len() > 0) by {
            vstd::arithmetic::mul::lemma_mul_strictly_positive(m as int, z.places as int);
        }
        assert(all_see(r, marks, m)) by {
            reveal(all_see);
        }
        lemma_by_row_ext(
            z.places,
            z.heads * z.dim,
            |p: nat|
                attended(
                    z,
                    row(ins[0][0], z.heads * z.dim, p),
                    ins[1],
                    ins[2],
                    seen(r, marks, m, p),
                ),
            |p: nat| attended(z, row(ins[0][0], z.heads * z.dim, p), ins[1], ins[2], all),
        );
    }
}

/// **One row over two key places** gives the mean of both values. If it saw only as many key places
/// as there are rows, it would give 2.
pub proof fn example_attention_rows()
    ensures
        AttendRows::exact(
            seq![1, 2, 1, 1, 1, 0],
            seq![seq![seq![0real]], seq![seq![5real, 7real]], seq![seq![2real, 6real]]],
        ) == Some(seq![4real]),
{
    reveal(attention_rows_exact);
    let w = seq![1nat, 2nat, 1nat, 1nat, 1nat, 0nat];
    let (q, k, v) = (seq![0real], seq![5real, 7real], seq![2real, 6real]);
    let ins = seq![seq![q], seq![k], seq![v]];
    let z = row_heads_of(w);
    lemma_root_exists(1real);
    assert(1nat * 1nat == 1 && 2nat * 1nat == 2 && 1nat * 2nat == 2) by (compute);
    assert(attention_rows_fits(w, ins)) by {
        reveal(attention_rows_fits);
        reveal(members);
    }
    crate::examples::lemma_only_row(q, 1);
    assert(row(q, 1, 0) =~= q);
    assert(first_places(2) =~= seq![0nat, 1nat]);
    lemma_causal_place(z, ins, seq![0nat, 1nat]);
    let f = |r: nat|
        attended(
            z,
            row(ins[0][0], z.heads * z.dim, r),
            ins[1],
            ins[2],
            first_places(ins[1].len() * z.places),
        );
    assert(f(0) == seq![4real]);
    lemma_one_row(1, f);
}

/// **Each of two heads reads its own key head.** If both read the first, the second would give 2 as
/// well.
pub proof fn example_attention_rows_key_heads()
    ensures
        AttendRows::exact(
            seq![1, 1, 2, 2, 1, 0],
            seq![seq![seq![0real, 0real]], seq![seq![5real, 7real]], seq![seq![2real, 6real]]],
        ) == Some(seq![2real, 6real]),
{
    let w = seq![1nat, 2nat, 2nat, 1nat, 0nat, 0nat, 0nat, 0nat];
    let ins = seq![seq![seq![0real, 0real]], seq![seq![5real, 7real]], seq![seq![2real, 6real]]];
    example_attention_key_heads();
    lemma_attention_is_of_all_rows(w, ins);
    assert(as_rows(w) =~= seq![1nat, 1nat, 2nat, 2nat, 1nat, 0nat]);
}

} // verus!
