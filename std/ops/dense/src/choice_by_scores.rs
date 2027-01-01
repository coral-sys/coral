//! **The best entries of a long text, by scores that are found in parts**: `coral/block-scores`
//! gives the score of every entry of one part of the text, `coral/entries-of-part` says how many
//! entries the part has, and `coral/choice-by-scores` takes the best of all parts. The first
//! computes and the last alone chooses, so a contract that has all three shows one choice. The
//! count is an operator of its own, since a score is rounded and a count is not.
//!
//! A part is a share of the entries: the text's entries are cut into runs, and the runs are dealt
//! to the parts in turn. A part's entries, by rising number, fill its places from the first on.
#[cfg(verus_keep_ghost)]
use crate::choice::*;
#[cfg(verus_keep_ghost)]
use crate::choice_in_parts::is_taken;
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xdot, sum::sum_range};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_basic_div, lemma_small_mod},
    mul::{
        lemma_mul_increases, lemma_mul_is_commutative, lemma_mul_nonnegative,
        lemma_mul_strictly_positive,
    },
    power2::pow2,
};
use vstd::prelude::*;

pub mod how_many;
pub mod law;

verus! {

/// The entry at place `j` of part `part`, where the text's entries are cut into runs of `run` and
/// the runs dealt to `parts` parts in turn.
// verus-lint: allow(no-new-open-spec): how a text is cut
pub open spec fn entry_at(run: nat, parts: nat, part: int, j: int) -> int {
    (j / run as int * parts as int + part) * run as int + j % run as int
}

/// How many of the first `n` entries of a text belong to part `part`: a run in each whole round of
/// all parts, and what the last round has for it.
// verus-lint: allow(no-new-open-spec): how a text is cut
pub open spec fn entries_of(run: nat, parts: nat, part: int, n: nat) -> int {
    let round = (run * parts) as int;
    let left = n as int % round - part * run as int;
    n as int / round * run as int + (if left <= 0 {
        0
    } else if left >= run {
        run as int
    } else {
        left
    })
}

/// What head `h` adds to an entry's score: the dot product of its query with the entry, or 0 where
/// that is negative, times the head's weight.
// verus-lint: allow(no-new-open-spec): one term of a score
pub open spec fn head_worth(width: nat, ins: Seq<Seq<Tensor>>, entry: Tensor, h: int) -> real {
    let found = xdot(row(ins[0][0], width, h as nat), entry);
    (if found >= 0real {
        found
    } else {
        0real
    }) * ins[1][0][h]
}

/// The score of entry `e`: the sum over the heads. It is that of `coral/block-choice` but for the
/// root that is the same for all entries.
// verus-lint: allow(no-new-open-spec): what the choice ranks by
pub open spec fn worth(w: Seq<nat>, ins: Seq<Seq<Tensor>>, e: int) -> real {
    sum_range(
        |h: int| head_worth(w[1], ins, entry_row(ins[2][e], ins[3][e], w[3]), h),
        0,
        w[0] as int,
    )
}

/// `coral/block-scores`. Words: heads, width, block, group, run, parts, part, places. Inputs: those
/// of `coral/block-choice`, the queries, one weight for each head, and the codes and the scales of
/// the entries, one entry for each closed block of `block` steps, oldest first. The result has
/// `places` numbers: the score of the part's entry at each place, 0 where it has no more entries.
/// How many it has says `coral/entries-of-part`. The operator has no value where they are more than
/// the places.
pub struct BlockScores;

/// The words of the `coral/block-choice` that takes the same inputs. It chooses one entry, which
/// says nothing of them.
// verus-lint: allow(no-new-open-spec): the words by which the inputs are measured
pub open spec fn as_choice(w: Seq<nat>) -> Seq<nat> {
    seq![w[0], w[1], w[2], 1, w[3]]
}

/// The value of `block-scores`.
#[verifier::opaque]
pub open spec fn block_scores_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let n = entries_of(w[4], w[5], w[6] as int, ins[2].len());
    if block_choice_fits(as_choice(w), ins) && n <= w[7] {
        Some(
            Seq::new(
                w[7],
                |j: int|
                    if j < n {
                        worth(w, ins, entry_at(w[4], w[5], w[6] as int, j))
                    } else {
                        0real
                    },
            ),
        )
    } else {
        None
    }
}

impl Named for BlockScores {
    open spec fn id() -> Seq<char> {
        "coral/block-scores"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-scores"
    }
}

impl OpSpec for BlockScores {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(4), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(4), None)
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
            0x7a,
            0x0a,
            0x85,
            0xd9,
            0xca,
            0xc6,
            0x5c,
            0xe8,
            0xca,
            0x19,
            0x46,
            0xa3,
            0x67,
            0xe3,
            0x96,
            0xd5,
            0x23,
            0x9e,
            0xd5,
            0x82,
            0x17,
            0xa0,
            0xd4,
            0x2d,
            0xb0,
            0x9b,
            0x25,
            0x6c,
            0xd7,
            0xe6,
            0xe7,
            0xa5,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 8 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 1 && w[1] as int
            % w[3] as int == 0
        &&& w[4] >= 1 && w[6] < w[5] && w[7] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        block_scores_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let queries = product(w[0], w[1]);
        if !lens_are(lens, &[queries, Some(w[0]), Some(w[1]), Some(w[1] / w[3])]) {
            return None;
        }
        proof {
            let v = attr_words(w@);
            let ins = inputs(lens@, 0real);
            lemma_inputs(lens@, 0real);
            assert(ins[2].len() == 1 && block_choice_fits(as_choice(v), ins)) by {
                reveal(block_choice_fits);
                reveal(single);
                assert(ins[0][0].len() == lens@[0] && ins[1][0].len() == lens@[1] && ins[2][0].len()
                    == lens@[2] && ins[3][0].len() == lens@[3]);
            }
            // There is one entry: the first part has it, and any other part has none.
            lemma_one_entry(v[4], v[5], v[6] as int);
            reveal(block_scores_exact);
            assert(one_each(ins, lens@) && Self::exact(v, ins) is Some);
        }
        Some(w[7])
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 8 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 1 && w[1] % w[3] == 0
            && w[4] >= 1 && w[6] < w[5] && w[7] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// Of a text with one entry a part has at most one.
proof fn lemma_one_entry(run: nat, parts: nat, part: int)
    requires
        run >= 1,
        0 <= part < parts,
    ensures
        entries_of(run, parts, part, 1) <= 1,
{
    let round = (run * parts) as int;
    lemma_mul_strictly_positive(run as int, parts as int);
    lemma_mul_nonnegative(part, run as int);
    if round == 1 {
        lemma_mul_is_commutative(run as int, parts as int);
        lemma_mul_increases(parts as int, run as int);
        assert(1int / 1 == 1 && 1int % 1 == 0);
        assert(1 * run as int == 1);
    } else {
        lemma_basic_div(1, round);
        lemma_small_mod(1, round as nat);
        assert(0 * run as int == 0);
    }
}

/// `coral/entries-of-part`. Words: run, parts, part, places. Input: one of the inputs that hold the
/// entries of the whole text, one entry for each closed block, oldest first. What an entry says is
/// not read. The result is one number: **how many of the entries belong to the part**. The operator
/// has no value where they are more than the places. Its class is `Exact`: a count that is one off
/// is another number, and is not accepted.
pub struct EntriesOfPart;

/// The value of `entries-of-part`.
#[verifier::opaque]
pub open spec fn entries_of_part_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    let n = entries_of(w[0], w[1], w[2] as int, ins[0].len());
    if ins.len() == 1 && n <= w[3] {
        Some(seq![n as real])
    } else {
        None
    }
}

impl Named for EntriesOfPart {
    open spec fn id() -> Seq<char> {
        "coral/entries-of-part"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/entries-of-part"
    }
}

impl OpSpec for EntriesOfPart {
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
            0x31,
            0x32,
            0x05,
            0x64,
            0x14,
            0xf4,
            0x98,
            0x14,
            0x6b,
            0x65,
            0x75,
            0x3b,
            0xed,
            0x67,
            0x02,
            0x9e,
            0x54,
            0x6f,
            0x4a,
            0x39,
            0xd4,
            0xba,
            0x2f,
            0xd8,
            0xff,
            0x11,
            0x9a,
            0x20,
            0x04,
            0x89,
            0xdb,
            0x58,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 4 && w[0] >= 1 && w[2] < w[1] && w[3] >= 1
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Continuous
    }

    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        entries_of_part_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        if lens.len() != 1 {
            return None;
        }
        proof {
            let (v, ins) = (attr_words(w@), inputs(lens@, 0real));
            lemma_inputs(lens@, 0real);
            // There is one entry: the first part has it, and any other part has none.
            lemma_one_entry(v[0], v[1], v[2] as int);
            reveal(entries_of_part_exact);
            assert(ins[0].len() == 1);
            assert(one_each(ins, lens@) && Self::exact(v, ins) is Some);
        }
        Some(1)
    }

    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[2] < w[1] && w[3] >= 1 {
            Some(OpKind::Continuous)
        } else {
            None
        }
    }
}

/// `coral/choice-by-scores`. Words: parts, chosen, run, places. Inputs: a list for each part, in
/// order: the `places` numbers of its `coral/block-scores`, and last its `coral/entries-of-part`.
/// The result has a whole number for each run of 32 entries of the text, in the text's order: **bit
/// `i` of number `p` is set if entry `32 p + i` is taken.** Taken are the `chosen` entries with the
/// best scores, or all where there are fewer; of equal scores the lower part wins, and in one part
/// the lower place. It chooses, so its kind is discrete, and it has one answer, so its class is
/// `Exact`: nothing else is accepted.
pub struct ChoiceByScores;

/// The inputs are one list for each part, each of a place's length more than the places.
#[verifier::opaque]
pub open spec fn lists_fit(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    single(ins, w[0]) && forall|q: int|
        0 <= q < ins.len() ==> (#[trigger] ins[q])[0].len() == w[3] + 1
}

/// The scores of all places, one part after another. A cell is a place among them.
// verus-lint: allow(no-new-open-spec): the layout of the parts' lists
pub open spec fn scores_of(ins: Seq<Seq<Tensor>>, places: nat) -> Tensor {
    Seq::new(ins.len() * places, |c: int| ins[c / places as int][0][c % places as int])
}

/// Which cells hold an entry: those below the number that ends their part's list.
// verus-lint: allow(no-new-open-spec): the layout of the parts' lists
pub open spec fn has_entry(ins: Seq<Seq<Tensor>>, places: nat) -> spec_fn(int) -> bool {
    |c: int| ((c % places as int) as real) < ins[c / places as int][0][places as int]
}

/// The cell of entry `e` of the text: its part, and its place there.
// verus-lint: allow(no-new-open-spec): how a text is cut
pub open spec fn cell_of(run: nat, parts: nat, places: nat, e: int) -> int {
    e / run as int % parts as int * places as int + (e / run as int / parts as int * run as int + e
        % run as int)
}

/// Entry `e` of the text is taken.
// verus-lint: allow(no-new-open-spec): what a truth of the result says
pub open spec fn takes_entry(w: Seq<nat>, ins: Seq<Seq<Tensor>>, e: int) -> bool {
    is_taken(scores_of(ins, w[3]), has_entry(ins, w[3]), w[1], cell_of(w[2], w[0], w[3], e))
}

/// The truths `on(0)` to `on(31)` as one whole number, the first in the lowest bit.
// verus-lint: allow(no-new-open-spec): the layout of the result
pub open spec fn word_of(on: spec_fn(int) -> bool) -> real {
    sum_range(
        |i: int|
            if on(i) {
                pow2(i as nat) as real
            } else {
                0real
            },
        0,
        32,
    )
}

/// The value of `choice-by-scores`.
#[verifier::opaque]
pub open spec fn choice_by_scores_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if lists_fit(w, ins) {
        Some(Seq::new(w[0] * w[3] / 32, |p: int| word_of(|i: int| takes_entry(w, ins, 32 * p + i))))
    } else {
        None
    }
}

impl Named for ChoiceByScores {
    open spec fn id() -> Seq<char> {
        "coral/choice-by-scores"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/choice-by-scores"
    }
}

impl OpSpec for ChoiceByScores {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(0), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(0), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Exact
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Exact)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xda,
            0x87,
            0xf2,
            0x16,
            0x35,
            0x79,
            0x9e,
            0xdb,
            0xa5,
            0x25,
            0x38,
            0x2e,
            0x22,
            0x86,
            0xe0,
            0x6c,
            0xf0,
            0x84,
            0x32,
            0x92,
            0x43,
            0xfe,
            0xd2,
            0xf2,
            0xa9,
            0xe5,
            0x82,
            0x54,
            0x7d,
            0x5a,
            0x76,
            0xfb,
        ]
    }

    /// The places of a part are whole runs, and so are the numbers of the result.
    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] == 32 && w[3] >= 1
        &&& w[3] % 32 == 0 && w[0] * w[3] <= u64::MAX
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    /// There is one choice, also among equal scores, so every GPU that makes it from the same lists
    /// gets the same numbers.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        choice_by_scores_exact(w, ins)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let all = product(w[0], w[3])?;
        let own = w[3].checked_add(1)?;
        if lens.len() as u64 != w[0] {
            return None;
        }
        let mut i = 0;
        while i < lens.len()
            invariant
                i <= lens@.len(),
                own == w@[3] + 1,
                forall|j: int| 0 <= j < i ==> #[trigger] lens@[j] == own,
            decreases lens@.len() - i,
        {
            if lens[i] != own {
                return None;
            }
            i += 1;
        }
        proof {
            let (v, ins) = (attr_words(w@), inputs(lens@, 0real));
            lemma_inputs(lens@, 0real);
            assert(lists_fit(v, ins)) by {
                reveal(lists_fit);
            }
            reveal(choice_by_scores_exact);
            assert(one_each(ins, lens@) && Self::exact(v, ins) is Some);
        }
        Some(all / 32)
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 4 && w[0] >= 1 && w[1] >= 1 && w[2] == 32 && w[3] >= 1 && w[3] % 32 == 0
            && product(w[0], w[3]).is_some() {
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

} // verus!
