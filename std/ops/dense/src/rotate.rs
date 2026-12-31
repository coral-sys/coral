//! The rotation of rotary position embedding, in its two forms: one pairs the elements of a head's
//! two halves, the other pairs neighbouring elements. The cosines and sines of the angles are
//! inputs: every layer reads the same ones.
use crate::places::{check_number_format, lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_math::vector::turned;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/rotate`. Words: places, heads, dim, format. Inputs: `places` rows of `heads` heads of
/// `dim`; `places` rows of `dim` cosines; as many sines. Element `i` of a head's first half is
/// paired with element `i + dim / 2`, as in the reference implementations of the half-split form.
pub struct Rotate;

/// One place: every head rotated by the same angles.
// verus-lint: allow(no-new-open-spec): the meaning of `rotate` at one place
pub open spec fn turned_heads(x: Tensor, c: Tensor, s: Tensor, heads: nat, dim: nat) -> Tensor {
    by_row(heads, dim, |h: nat| turned(row(x, dim, h), c, s))
}

/// The inputs have the lengths the words give.
// verus-lint: allow(no-new-open-spec): the shape test of `rotate`
pub open spec fn rotate_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& single(ins, 3)
    &&& ins[0][0].len() == w[0] * (w[1] * w[2])
    &&& ins[1][0].len() == w[0] * w[2] && ins[2][0].len() == w[0] * w[2]
}

/// The value of `rotate`.
// verus-lint: allow(no-new-open-spec): the meaning of `rotate`
pub open spec fn rotate_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (heads, dim) = (w[1], w[2]);
    let at = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
    if rotate_fits(w, ins) {
        Some(
            by_row(
                w[0],
                heads * dim,
                |p: nat|
                    turned_heads(at(0, heads * dim, p), at(1, dim, p), at(2, dim, p), heads, dim),
            ),
        )
    } else {
        None
    }
}

impl Named for Rotate {
    open spec fn id() -> Seq<char> {
        "coral/rotate"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rotate"
    }
}

impl OpSpec for Rotate {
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
            0x18,
            0xdb,
            0x82,
            0xa4,
            0x2b,
            0x4a,
            0x41,
            0x12,
            0xd4,
            0xea,
            0x1a,
            0x0c,
            0x3c,
            0xa6,
            0x01,
            0xb2,
            0x2a,
            0xbc,
            0x68,
            0x0b,
            0xab,
            0x9e,
            0x9e,
            0x59,
            0x48,
            0xd3,
            0x82,
            0x21,
            0xc9,
            0x63,
            0x3f,
            0xea,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[2] % 2 == 0 && (w[3] == 0 || w[3]
            == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        rotate_exact(w, ins)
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
        let row = product(w[1], w[2])?;
        let (len, angles) = (product(w[0], row), product(w[0], w[2]));
        let want = [len, angles, angles];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]) && want@[2] == Some(
                    lens@[2],
                ));
                assert(rotate_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            len
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[2] - w[2] / 2 == w[2] / 2
            && check_number_format(w[3]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// `coral/rotate-pairs`. Words: places, heads, dim, format. Inputs: `places` rows of `heads` heads
/// of `dim`; `places` rows of `dim / 2` cosines; as many sines. Elements `2 i` and `2 i + 1` of a
/// head are a pair, rotated by angle `i`, and keep their places.
pub struct RotatePairs;

/// One head, rotated pair by pair.
// verus-lint: allow(no-new-open-spec): the meaning of `rotate-pairs` in one head
pub open spec fn turned_pairs(x: Tensor, c: Tensor, s: Tensor) -> Tensor {
    Seq::new(
        x.len(),
        |e: int|
            x[e] * c[e / 2] + (if e % 2 == 0 {
                -x[e + 1]
            } else {
                x[e - 1]
            }) * s[e / 2],
    )
}

/// One place: every head rotated by the same angles.
// verus-lint: allow(no-new-open-spec): the meaning of `rotate-pairs` at one place
pub open spec fn turned_pair_heads(
    x: Tensor,
    c: Tensor,
    s: Tensor,
    heads: nat,
    dim: nat,
) -> Tensor {
    by_row(heads, dim, |h: nat| turned_pairs(row(x, dim, h), c, s))
}

/// The inputs have the lengths the words give.
// verus-lint: allow(no-new-open-spec): the shape test of `rotate-pairs`
pub open spec fn rotate_pairs_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& single(ins, 3)
    &&& ins[0][0].len() == w[0] * (w[1] * w[2])
    &&& ins[1][0].len() == w[0] * (w[2] / 2) && ins[2][0].len() == w[0] * (w[2] / 2)
}

/// The value of `rotate-pairs`.
// verus-lint: allow(no-new-open-spec): the meaning of `rotate-pairs`
pub open spec fn rotate_pairs_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let (heads, dim, half) = (w[1], w[2], w[2] / 2);
    let at = |k: int, width: nat, p: nat| row(ins[k][0], width, p);
    if rotate_pairs_fits(w, ins) {
        Some(
            by_row(
                w[0],
                heads * dim,
                |p: nat|
                    turned_pair_heads(
                        at(0, heads * dim, p),
                        at(1, half, p),
                        at(2, half, p),
                        heads,
                        dim,
                    ),
            ),
        )
    } else {
        None
    }
}

impl Named for RotatePairs {
    open spec fn id() -> Seq<char> {
        "coral/rotate-pairs"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/rotate-pairs"
    }
}

impl OpSpec for RotatePairs {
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
            0xac,
            0x8e,
            0x5d,
            0x42,
            0xa5,
            0xd4,
            0x80,
            0x1c,
            0x16,
            0xe9,
            0x66,
            0x48,
            0x8a,
            0x14,
            0x4a,
            0x78,
            0x3d,
            0x6a,
            0x94,
            0x48,
            0xe7,
            0x40,
            0x56,
            0x2a,
            0xeb,
            0xd9,
            0xf6,
            0x0f,
            0xb5,
            0x12,
            0x98,
            0xeb,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[2] % 2 == 0 && (w[3] == 0 || w[3]
            == 1)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        rotate_pairs_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        proof {
            lemma_by_row_lens();
        }
        Self::check(w)?;
        let row = product(w[1], w[2])?;
        let (len, angles) = (product(w[0], row), product(w[0], w[2] / 2));
        let want = [len, angles, angles];
        if lens_are(lens, &want) {
            proof {
                lemma_inputs(lens@, 0real);
                assert(want@[0] == Some(lens@[0]) && want@[1] == Some(lens@[1]) && want@[2] == Some(
                    lens@[2],
                ));
                assert(rotate_pairs_exact(attr_words(w@), inputs(lens@, 0real)) is Some);
            }
            len
        } else {
            None
        }
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[2] - w[2] / 2 == w[2] / 2
            && check_number_format(w[3]) {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

} // verus!
