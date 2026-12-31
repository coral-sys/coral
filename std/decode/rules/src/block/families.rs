//! The four ops as op families of a root's op list: their ids, their attribute words, and the check
//! of those words.
//!
//! `meaning_exec` returns the digest that `cargo coral meanings` computes from the text of the op's
//! specification.
#[cfg(verus_keep_ghost)]
use crate::block::ops::*;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words, one_each};
use coral_graph_ir::plugin::op::{unlimited_exec, OpClass, OpSpec, PortBound};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::unlimited;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{zero_tensor, Tensor};
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `unmask`. Words: places of the ids, block, vocabulary, mask id, then the schedule, one word per
/// round.
pub struct Unmask;

/// `block_ids`. Words: context, block, mask id, padding id. Its second input holds the block that
/// the round before left, and the result ends in that block. In a request's first round the input
/// holds no block, and the result ends in masks.
pub struct BlockIds;

/// `block_places`. Words: context, block, padding id.
pub struct BlockPlaces;

/// `block_marks`. Words: context, block, padding id.
pub struct BlockMarks;

/// The attributes that the words of `block_ids` encode.
// verus-lint: allow(no-new-open-spec): the words of the op row, field by field
pub open spec fn ids_words(w: Seq<nat>) -> IdsAttrs {
    IdsAttrs { context: w[0], block: w[1], mask: w[2], pad: w[3] }
}

/// The two words' sum, if a machine word holds it.
fn sum(a: u64, b: u64) -> (n: Option<u64>)
    ensures
        n matches Some(k) ==> k == a + b,
{
    a.checked_add(b)
}

/// One member an input, all zeros, of the lengths `lens`: inputs on which each op here has a value.
// verus-lint: allow(no-new-open-spec): the witness of every op's length rule
pub open spec fn zeros(lens: Seq<u64>) -> Seq<Seq<Tensor>> {
    Seq::new(lens.len(), |i: int| seq![zero_tensor(lens[i] as nat)])
}

proof fn lemma_zeros(lens: Seq<u64>)
    ensures
        one_each(zeros(lens), lens),
{
    reveal(one_each);
}

impl Named for Unmask {
    open spec fn id() -> Seq<char> {
        "coral/unmask"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/unmask"
    }
}

impl OpSpec for Unmask {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x89,
            0x10,
            0x5f,
            0xc8,
            0xd1,
            0xdb,
            0xea,
            0x4e,
            0xdd,
            0x24,
            0x9e,
            0xf6,
            0x60,
            0x41,
            0xef,
            0xb9,
            0x29,
            0x39,
            0x20,
            0x40,
            0x6d,
            0x2a,
            0x52,
            0xd8,
            0xa9,
            0x85,
            0xfb,
            0x23,
            0x7a,
            0xfb,
            0x2f,
            0xc9,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() >= 5 && unmask_wf(unmask_attrs(w))
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1 {
            unmask_exact(unmask_attrs(w), ins[0][0], ins[1][0])
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() < 5 || w[0] < w[1] || w[2] < 1 || lens.len() != 2 || Some(lens[0])
            != w[1].checked_mul(w[2]) || lens[1] != w[0] {
            return None;
        }
        let ghost a = unmask_attrs(attr_words(w@));
        assert forall|ins: Seq<Seq<Tensor>>| #[trigger]
            Self::exact(attr_words(w@), ins) is Some implies Self::exact(
            attr_words(w@),
            ins,
        )->0.len() == a.block by {
            reveal(unmask_ins_ok);
            let cur = block_of(a, ins[1][0]);
            lemma_fill_len(a, ins[0][0], cur, goal(a.schedule, filled(a.mask, cur)), a.block);
        }
        proof {
            lemma_zeros(lens@);
            let ins = zeros(lens@);
            assert(unmask_ins_ok(a, ins[0][0], ins[1][0])) by {
                reveal(unmask_ins_ok);
                reveal(all_ids);
                reveal(is_id);
                assert forall|j: int| 0 <= j < a.block implies is_id(
                    #[trigger] block_of(a, ins[1][0])[j],
                    a.vocab,
                ) by {
                    assert(block_of(a, ins[1][0])[j] == id_real(0));
                }
            }
            assert(Self::exact(attr_words(w@), ins) is Some);
        }
        Some(w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() < 5 || w[1] < 1 || w[0] < w[1] || w[2] < 2 || w[3] >= w[2] || w[w.len() - 1]
            != w[1] {
            return None;
        }
        let mut i: usize = 5;
        while i < w.len()
            invariant
                5 <= i <= w@.len(),
                forall|x: int, y: int| 4 <= x <= y < i ==> #[trigger] w@[x] <= #[trigger] w@[y],
            decreases w@.len() - i,
        {
            if w[i - 1] > w[i] {
                return None;
            }
            i += 1;
        }
        proof {
            reveal(unmask_wf);
            let a = unmask_attrs(attr_words(w@));
            assert forall|x: int, y: int|
                0 <= x <= y < a.schedule.len() implies #[trigger] a.schedule[x]
                <= #[trigger] a.schedule[y] by {
                assert(w@[x + 4] <= w@[y + 4]);
            }
        }
        Some(OpKind::Discrete)
    }
}

impl Named for BlockIds {
    open spec fn id() -> Seq<char> {
        "coral/block-ids"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-ids"
    }
}

impl OpSpec for BlockIds {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(2), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(2), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xaf,
            0x62,
            0x06,
            0x05,
            0xee,
            0x22,
            0x91,
            0x67,
            0xc2,
            0xaf,
            0xdd,
            0x46,
            0x6d,
            0x12,
            0x20,
            0xb4,
            0xd5,
            0x84,
            0xdf,
            0xd7,
            0x21,
            0x71,
            0x05,
            0x71,
            0xa8,
            0x3a,
            0xac,
            0x06,
            0x7f,
            0x30,
            0x58,
            0xa2,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] < w[3]
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 2 {
            ids_exact(ids_words(w), ins[0], ins[1])
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 4 || w[0] < 1 || lens.len() != 2 || lens[0] != 1 || lens[1] != w[1] {
            return None;
        }
        proof {
            reveal(prompt_tokens_fit);
            lemma_zeros(lens@);
            assert(Self::exact(attr_words(w@), zeros(lens@)) is Some);
        }
        sum(w[0], w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] < w[3] {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

impl Named for BlockPlaces {
    open spec fn id() -> Seq<char> {
        "coral/block-places"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-places"
    }
}

impl OpSpec for BlockPlaces {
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
            0x7d,
            0xb8,
            0xb8,
            0x83,
            0x8d,
            0x1c,
            0xa5,
            0xe0,
            0x0f,
            0x98,
            0x84,
            0xa3,
            0x1e,
            0x68,
            0x1c,
            0x3d,
            0x46,
            0x5b,
            0x39,
            0x11,
            0xc6,
            0x5f,
            0xe5,
            0x2b,
            0xd7,
            0xea,
            0x7d,
            0x4d,
            0x3a,
            0x2d,
            0x00,
            0x6b,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 1 && ins[0].len() == 1 {
            places_exact(w[0] + w[1], w[2], ins[0][0])
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 3 || lens.len() != 1 || Some(lens[0]) != w[0].checked_add(w[1]) {
            return None;
        }
        proof {
            reveal(places_exact);
            lemma_zeros(lens@);
            assert(Self::exact(attr_words(w@), zeros(lens@)) is Some);
        }
        sum(w[0], w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

impl Named for BlockMarks {
    open spec fn id() -> Seq<char> {
        "coral/block-marks"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-marks"
    }
}

impl OpSpec for BlockMarks {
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
            0xf6,
            0xaf,
            0x33,
            0x5a,
            0xd4,
            0x19,
            0x6c,
            0xc7,
            0xcd,
            0x0a,
            0xd1,
            0x64,
            0x43,
            0x5a,
            0xa5,
            0x12,
            0xaa,
            0xd2,
            0xd2,
            0xe0,
            0x10,
            0xf8,
            0xcf,
            0xca,
            0x1e,
            0xa8,
            0x4b,
            0xe1,
            0xf9,
            0x27,
            0x00,
            0x45,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 3 && w[0] >= 1 && w[1] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        if ins.len() == 1 && ins[0].len() == 1 {
            marks_exact(w[0] + w[1], w[2], ins[0][0])
        } else {
            None
        }
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        if w.len() != 3 || lens.len() != 1 || Some(lens[0]) != w[0].checked_add(w[1]) {
            return None;
        }
        proof {
            reveal(marks_exact);
            lemma_zeros(lens@);
            assert(Self::exact(attr_words(w@), zeros(lens@)) is Some);
        }
        sum(w[0], w[1])
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 3 && w[0] >= 1 && w[1] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// **The four ops accept their exact value alone.** Each op names its class by hand, and no other
/// proof depends on the classes of `block-places` and `block-marks`: if one of them were `Rounded`,
/// any numbers of the right length would be an accepted result, and only this lemma would fail.
pub proof fn lemma_block_ops_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor)
    ensures
        acceptable::<Unmask>(w, ins, out) <==> Unmask::exact(w, ins) == Some(out),
        acceptable::<BlockIds>(w, ins, out) <==> BlockIds::exact(w, ins) == Some(out),
        acceptable::<BlockPlaces>(w, ins, out) <==> BlockPlaces::exact(w, ins) == Some(out),
        acceptable::<BlockMarks>(w, ins, out) <==> BlockMarks::exact(w, ins) == Some(out),
{
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unmask_words_need_a_mask_in_the_vocabulary_and_a_rising_schedule_that_fills_the_block() {
        assert!(Unmask::check(&[5, 3, 3, 2, 1, 2, 3]).is_some());
        assert!(Unmask::check(&[5, 3, 3, 3, 1, 2, 3]).is_none());
        assert!(Unmask::check(&[5, 3, 3, 2, 2, 1, 3]).is_none());
        assert!(Unmask::check(&[5, 3, 3, 2, 1, 2]).is_none());
        assert!(Unmask::check(&[5, 3, 3, 2]).is_none());
    }

    #[test]
    fn an_empty_block_or_a_vocabulary_of_the_mask_alone_is_refused() {
        assert!(Unmask::check(&[5, 1, 2, 1, 1]).is_some());
        assert!(Unmask::check(&[5, 0, 2, 1, 0]).is_none());
        assert!(Unmask::check(&[5, 1, 1, 0, 1]).is_none());
    }

    #[test]
    fn a_block_larger_than_the_ids_is_refused() {
        assert!(Unmask::check(&[2, 3, 3, 2, 1, 2, 3]).is_none());
    }

    #[test]
    fn the_length_of_a_result_follows_from_the_words() {
        assert_eq!(Unmask::out_len(&[5, 3, 3, 2, 1, 2, 3], &[9, 5]), Some(3));
        assert_eq!(BlockIds::out_len(&[2, 3, 2, 3], &[1, 3]), Some(5));
        assert_eq!(BlockPlaces::out_len(&[2, 3, 3], &[5]), Some(5));
        assert_eq!(BlockMarks::out_len(&[2, 3, 3], &[5]), Some(5));
        assert_eq!(BlockIds::out_len(&[u64::MAX, 3, 2, 3], &[1, 3]), None);
    }

    #[test]
    fn inputs_of_other_lengths_have_no_result() {
        assert_eq!(Unmask::out_len(&[5, 3, 3, 2, 1, 2, 3], &[8, 5]), None);
        assert_eq!(Unmask::out_len(&[5, 3, 3, 2, 1, 2, 3], &[9]), None);
        assert_eq!(BlockIds::out_len(&[2, 3, 2, 3], &[2, 3]), None);
        assert_eq!(BlockPlaces::out_len(&[2, 3, 3], &[4]), None);
        assert_eq!(BlockMarks::out_len(&[2, 3, 3], &[5, 5]), None);
    }

    #[test]
    fn a_padding_id_is_above_the_mask() {
        assert!(BlockIds::check(&[2, 3, 2, 3]).is_some());
        assert!(BlockIds::check(&[2, 3, 2, 2]).is_none());
    }
}
