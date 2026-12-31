//! Two neighbouring axes of a tensor exchanged: it cuts an image into patches, gathers patches into
//! blocks, and transposes a weight.
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use crate::examples::lemma_known_product;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/swap-axes`. Words: `a`, `b`, `c`, `d`. Input: `a` x `b` x `c` runs of `d` elements, in
/// row-major order. The result has the runs in the order `a` x `c` x `b`: run `(p, k, j)` of it is
/// run `(p, j, k)` of the input. With `a` and `d` 1 it is the transpose of a matrix of `b` rows. A
/// kernel's result must be the exact one.
pub struct SwapAxes;

/// The run of the input that becomes run `r` of the result: for `r = (p c + k) b + j` it is run
/// `(p b + j) c + k`.
// verus-lint: allow(no-new-open-spec): the meaning of `swap-axes` at one run
pub open spec fn swapped_from(b: nat, c: nat, r: nat) -> nat {
    let (j, k, p) = (
        r as int % b as int,
        (r as int / b as int) % c as int,
        (r as int / b as int) / c as int,
    );
    ((p * b + j) * c + k) as nat
}

/// The value of `swap-axes`.
// verus-lint: allow(no-new-open-spec): the meaning of `swap-axes`
pub open spec fn swap_axes_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (a, b, c, d) = (w[0], w[1], w[2], w[3]);
    if single(ins, 1) && ins[0][0].len() == a * (b * (c * d)) {
        Some(by_row(a * (c * b), d, |r: nat| row(ins[0][0], d, swapped_from(b, c, r))))
    } else {
        None
    }
}

impl Named for SwapAxes {
    open spec fn id() -> Seq<char> {
        "coral/swap-axes"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/swap-axes"
    }
}

impl OpSpec for SwapAxes {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x34,
            0x65,
            0x5d,
            0xf7,
            0xac,
            0x8a,
            0x4a,
            0x09,
            0x4f,
            0x35,
            0x45,
            0xdf,
            0x8d,
            0xf3,
            0x11,
            0x8e,
            0x1a,
            0xb8,
            0xcc,
            0x27,
            0xd3,
            0xbe,
            0x2c,
            0xad,
            0x78,
            0x81,
            0x63,
            0x22,
            0x70,
            0xa3,
            0x1a,
            0x4f,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        swap_axes_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        if w.len() != 4 {
            return None;
        }
        let want = [product(w[0], product(w[1], product(w[2], w[3])?)?)];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]));
                assert(swap_axes_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            product(product(w[0], product(w[2], w[1])?)?, w[3])
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 1 && w[3] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// Row `q` of a tensor cut into rows of one element is its element `q`.
proof fn lemma_run_of_one(x: Tensor, q: nat)
    requires
        q < x.len(),
    ensures
        row(x, 1, q) == seq![x[q as int]],
{
    lemma_row(x, x.len(), 1, q);
    assert(row(x, 1, q)[0] == x[(q * 1 + 0) as int]);
    assert(row(x, 1, q) =~= seq![x[q as int]]);
}

/// **Two rows of three runs of one element become three rows of two**: the transpose. Runs left in
/// place would give the input again.
pub proof fn example_swap_axes()
    ensures
        SwapAxes::exact(
            seq![1, 2, 3, 1],
            seq![seq![seq![1real, 2real, 3real, 4real, 5real, 6real]]],
        ) == Some(seq![1real, 4real, 2real, 5real, 3real, 6real]),
{
    reveal(single);
    reveal(by_row);
    let x = seq![1real, 2real, 3real, 4real, 5real, 6real];
    let (w, ins) = (seq![1nat, 2nat, 3nat, 1nat], seq![seq![x]]);
    let (a, b, c, d) = (w[0], w[1], w[2], w[3]);
    let f = |r: nat| row(ins[0][0], d, swapped_from(b, c, r));
    assert(3nat * 1nat == 3) by (compute);
    assert(2nat * 3nat == 6) by (compute);
    assert(1nat * 6nat == 6) by (compute);
    assert(3nat * 2nat == 6) by (compute);
    assert(6nat * 1nat == 6) by (compute);
    lemma_known_product(c, d, 3, 1, 3);
    lemma_known_product(b, c * d, 2, 3, 6);
    lemma_known_product(a, b * (c * d), 1, 6, 6);
    lemma_known_product(c, b, 3, 2, 6);
    lemma_known_product(a, c * b, 1, 6, 6);
    lemma_known_product(a * (c * b), d, 6, 1, 6);
    assert(b == 2 && c == 3 && d == 1 && ins[0][0] == x);
    lemma_run_of_one(x, 0);
    assert(swapped_from(2, 3, 0) == 0);
    assert(f(0) == seq![1real]);
    lemma_run_of_one(x, 3);
    assert(swapped_from(2, 3, 1) == 3);
    assert(f(1) == seq![4real]);
    lemma_run_of_one(x, 1);
    assert(swapped_from(2, 3, 2) == 1);
    assert(f(2) == seq![2real]);
    lemma_run_of_one(x, 4);
    assert(swapped_from(2, 3, 3) == 4);
    assert(f(3) == seq![5real]);
    lemma_run_of_one(x, 2);
    assert(swapped_from(2, 3, 4) == 2);
    assert(f(4) == seq![3real]);
    lemma_run_of_one(x, 5);
    assert(swapped_from(2, 3, 5) == 5);
    assert(f(5) == seq![6real]);
    assert(by_row(6, 1, f) =~= seq![1real, 4real, 2real, 5real, 3real, 6real]);
    assert(swap_axes_exact(w, ins) == Some(by_row(a * (c * b), d, f)));
}

} // verus!
