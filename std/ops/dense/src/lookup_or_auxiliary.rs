//! A row of the model's embedding table, scaled, or a row of an auxiliary input of the request: the
//! first operator of a model whose prompt has tokens that stand for such rows.
use crate::places::{check_number_format, product};
#[cfg(verus_keep_ghost)]
use crate::copy::is_whole;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/lookup-or-auxiliary`. Words: rows, width, numerator, denominator, auxiliary, format.
/// Inputs: a token; the table, `rows` rows of `width`; `auxiliary` rows of `width` from an
/// auxiliary input of the request, one tensor or none. A token below `rows` gives its row of the
/// table times `numerator / denominator`, as `coral/lookup` and `coral/scale` make it. The next
/// `auxiliary` token IDs, from `rows` on, stand for the rows of the third input: ID `rows + j`
/// gives row `j` unchanged. Any other token has no value, and neither has one of these IDs where
/// the step has no such input.
pub struct LookupOrAuxiliary;

/// The three inputs have the lengths that the words `w` say, and the first is a whole number.
// verus-lint: allow(no-new-open-spec): the meaning of `lookup-or-auxiliary`
// verus-lint: allow(closed-by-default-owed): heavy, and each proof that uses it reads its body
pub open spec fn auxiliary_shaped(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 3 && ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() <= 1
    &&& ins[0][0].len() == 1 && is_whole(ins[0][0][0], ins[0][0][0].floor())
    &&& ins[1][0].len() == w[0] * w[1]
    &&& ins[2].len() == 1 ==> ins[2][0].len() == w[4] * w[1]
}

/// The value of `lookup-or-auxiliary`.
#[verifier::opaque]
pub open spec fn lookup_or_auxiliary_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (rows, width) = (w[0], w[1]);
    if !auxiliary_shaped(w, ins) {
        None
    } else {
        let n = ins[0][0][0].floor();
        if 0 <= n < rows {
            Some(
                Seq::new(
                    width,
                    |i: int| row(ins[1][0], width, n as nat)[i] * (w[2] as real / w[3] as real),
                ),
            )
        } else if rows <= n < rows + w[4] && ins[2].len() == 1 {
            Some(row(ins[2][0], width, (n - rows) as nat))
        } else {
            None
        }
    }
}

/// Every value has the width.
proof fn lemma_width(w: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        lookup_or_auxiliary_exact(w, ins) is Some,
    ensures
        lookup_or_auxiliary_exact(w, ins)->0.len() == w[1],
{
    reveal(lookup_or_auxiliary_exact);
    let n = ins[0][0][0].floor();
    if n >= w[0] {
        lemma_row(ins[2][0], w[4], w[1], (n - w[0]) as nat);
    }
}

impl Named for LookupOrAuxiliary {
    open spec fn id() -> Seq<char> {
        "coral/lookup-or-auxiliary"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/lookup-or-auxiliary"
    }
}

impl OpSpec for LookupOrAuxiliary {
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

    fn meaning_exec() -> [u8; 32] {
        [
            0xcf,
            0xe5,
            0xc1,
            0x09,
            0xde,
            0x37,
            0x8b,
            0x97,
            0x73,
            0x77,
            0x0e,
            0x10,
            0x55,
            0xe5,
            0x1a,
            0xb7,
            0xd5,
            0x74,
            0x19,
            0x2b,
            0x1d,
            0x13,
            0x5b,
            0x1b,
            0xdb,
            0x47,
            0x53,
            0xbb,
            0xb2,
            0x25,
            0xbf,
            0xf8,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 6 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && w[4] >= 1 && (w[5] == 0
            || w[5] == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        lookup_or_auxiliary_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    /// The auxiliary rows may be absent: the length is the same.
    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 6 || w[0] == 0 || lens.len() != 3 || lens[0] != 1 {
            return None;
        }
        let (Some(table), Some(auxiliary)) = (product(w[0], w[1]), product(w[4], w[1])) else {
            return None
        };
        if lens[1] != table || lens[2] != auxiliary {
            return None;
        }
        proof {
            assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
                Self::exact(attr_words(w@), ins) is Some implies Self::exact(
                attr_words(w@),
                ins,
            )->0.len() == w[1] by {
                lemma_width(attr_words(w@), ins);
            }
            reveal(lookup_or_auxiliary_exact);
            reveal(one_each);
            lemma_inputs(lens@, 0real);
            let ins = inputs(lens@, 0real);
            assert(0real.floor() == 0);
            assert(ins[0][0][0] == 0real);
            assert(auxiliary_shaped(attr_words(w@), ins));
            assert(lookup_or_auxiliary_exact(attr_words(w@), ins)->0.len() == w[1]);
        }
        Some(w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 6 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 && w[4] >= 1
            && check_number_format(w[5]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **A table of two rows of one number, times 3, and two auxiliary rows**: token 1 is the second
/// row of the table, tripled. Token 2 is the first auxiliary row and token 3 the second, unchanged.
/// Token 2 has no value where the step has no auxiliary rows, and token 4 never has one.
pub proof fn example_lookup_or_auxiliary()
    ensures
        ({
            let (w, table, auxiliary) = (
                seq![2nat, 1, 3, 1, 2, 0],
                seq![seq![5real, 7real]],
                seq![seq![11real, 13real]],
            );
            &&& LookupOrAuxiliary::exact(w, seq![seq![seq![1real]], table, auxiliary]) == Some(
                seq![21real],
            )
            &&& LookupOrAuxiliary::exact(w, seq![seq![seq![1real]], table, seq![]]) == Some(
                seq![21real],
            )
            &&& LookupOrAuxiliary::exact(w, seq![seq![seq![2real]], table, auxiliary]) == Some(
                seq![11real],
            )
            &&& LookupOrAuxiliary::exact(w, seq![seq![seq![3real]], table, auxiliary]) == Some(
                seq![13real],
            )
            &&& LookupOrAuxiliary::exact(w, seq![seq![seq![2real]], table, seq![]]) is None
            &&& LookupOrAuxiliary::exact(w, seq![seq![seq![4real]], table, auxiliary]) is None
        }),
{
    reveal(lookup_or_auxiliary_exact);
    reveal(row);
    let (w, table, auxiliary) = (
        seq![2nat, 1, 3, 1, 2, 0],
        seq![seq![5real, 7real]],
        seq![seq![11real, 13real]],
    );
    assert(1real.floor() == 1 && 2real.floor() == 2 && 3real.floor() == 3 && 4real.floor() == 4);
    let c = 3nat as real / 1nat as real;
    assert(2nat * 1nat == 2 && 1nat * 1nat == 1 && 0nat * 1nat == 0) by (compute);
    assert(7real * (3real / 1real) == 21real) by (compute);
    assert(Seq::new(1, |i: int| row(table[0], 1, 1)[i] * c) =~= seq![21real]);
    assert(row(auxiliary[0], 1, 0) =~= seq![11real]);
    assert(row(auxiliary[0], 1, 1) =~= seq![13real]);
}

} // verus!
