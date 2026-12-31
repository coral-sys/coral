//! **Choices of the best few by score**: which entries of a long text an attention reads
//! (`coral/block-choice`), and which experts a row of DeepSeek-V4 takes ([`crate::routed`]). One
//! relation, `chooses`, says what a choice may be. Each operator says what it ranks by, how many it
//! takes, and how far a score may move. `coral/expert-choice` ([`crate::experts::choice`]) has a
//! relation of its own, which also ranks groups of experts.
#[cfg(verus_keep_ghost)]
use crate::experts::choice::distinct_below;
use crate::places::{lens_are, product};
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::{index::row, linalg::xdot, real::root, sum::sum_range};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, one_each, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `t` are the scores `s`, each moved by at most `slack`.
#[verifier::opaque]
pub open spec fn moved_scores(s: Tensor, t: Tensor, slack: real) -> bool {
    t.len() == s.len() && forall|i: int|
        0 <= i < s.len() ==> s[i] - slack <= #[trigger] t[i] <= s[i] + slack
}

/// How many of `n` are taken: `k`, or all where there are fewer.
// verus-lint: allow(no-new-open-spec): how many a choice takes
pub open spec fn taken(n: nat, k: nat) -> nat {
    if k <= n {
        k
    } else {
        n
    }
}

/// By the scores `t`, `ids` are the `k` best, or all where there are fewer: none that is left out
/// scores more than any of them.
#[verifier::opaque]
pub open spec fn best_few(t: Tensor, k: nat, ids: Seq<int>) -> bool {
    &&& distinct_below(ids, taken(t.len(), k), t.len())
    &&& forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < t.len() && !#[trigger] ids.contains(e)
            ==> #[trigger] t[ids[j]] >= t[e]
}

/// The numbers `ids` as a tensor of `k` elements holds them, with -1 in each place that is left
/// over.
// verus-lint: allow(no-new-open-spec): whole numbers held as reals
pub open spec fn names_in(ids: Seq<int>, k: nat) -> Tensor {
    Seq::new(
        k,
        |j: int|
            if j < ids.len() {
                ids[j] as real
            } else {
                -1real
            },
    )
}

/// **What a choice may be**: `out` names, in any order, the `k` best by some scores that each lie
/// within `slack` of the exact scores `s`.
#[verifier::opaque]
pub open spec fn chooses(s: Tensor, k: nat, slack: real, out: Tensor) -> bool {
    exists|t: Tensor, ids: Seq<int>| #[trigger]
        best_few(t, k, ids) && moved_scores(s, t, slack) && out == names_in(ids, k)
}

/// `ids` are different numbers, as many as a choice takes, and by the exact scores `s` none that is
/// left out scores more than any of them by over twice the slack. It names no moved scores, so a
/// test can compute it.
#[verifier::opaque]
pub open spec fn within_slack(s: Tensor, k: nat, slack: real, ids: Seq<int>) -> bool {
    &&& distinct_below(ids, taken(s.len(), k), s.len())
    &&& forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(e)
            ==> #[trigger] s[ids[j]] + 2real * slack >= s[e]
}

/// **`within_slack` is the same relation as `chooses`**, for as many `ids` as a choice takes. The
/// scores that make such a choice are the exact ones, raised by the slack for those that are taken
/// and lowered by it for the others.
pub proof fn lemma_chooses_within_slack(s: Tensor, k: nat, slack: real, ids: Seq<int>)
    requires
        slack >= 0real,
        ids.len() == taken(s.len(), k),
    ensures
        chooses(s, k, slack, names_in(ids, k)) <==> within_slack(s, k, slack, ids),
{
    reveal(chooses);
    reveal(best_few);
    reveal(within_slack);
    reveal(distinct_below);
    reveal(moved_scores);
    if chooses(s, k, slack, names_in(ids, k)) {
        let (t, own) = choose|t: Tensor, own: Seq<int>| #[trigger]
            best_few(t, k, own) && moved_scores(s, t, slack) && names_in(ids, k) == names_in(
                own,
                k,
            );
        assert forall|j: int| 0 <= j < ids.len() implies ids[j] == own[j] by {
            assert(names_in(ids, k)[j] == names_in(own, k)[j]);
        }
        assert(ids =~= own);
        assert forall|j: int, e: int|
            0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(
                e,
            ) implies #[trigger] s[ids[j]] + 2real * slack >= s[e] by {
            assert(t[ids[j]] >= t[e]);
        }
    }
    if within_slack(s, k, slack, ids) {
        let t = Seq::new(
            s.len(),
            |i: int|
                if ids.contains(i) {
                    s[i] + slack
                } else {
                    s[i] - slack
                },
        );
        assert forall|j: int, e: int|
            0 <= j < ids.len() && 0 <= e < t.len() && !#[trigger] ids.contains(
                e,
            ) implies #[trigger] t[ids[j]] >= t[e] by {
            assert(ids.contains(ids[j]));
            assert(s[ids[j]] + 2real * slack >= s[e]);
        }
        assert(best_few(t, k, ids) && moved_scores(s, t, slack));
    }
}

/// The best two of three are a choice, in either order. The third is not in one, unless it lies
/// within twice the slack of the second. No number may be taken twice.
pub proof fn example_best_two()
    ensures
        chooses(seq![2real, 1real, 0real], 2, 0.25real, names_in(seq![0int, 1int], 2)),
        chooses(seq![2real, 1real, 0real], 2, 0.25real, names_in(seq![1int, 0int], 2)),
        !chooses(seq![2real, 1real, 0real], 2, 0.25real, names_in(seq![0int, 2int], 2)),
        chooses(seq![2real, 1real, 0real], 2, 0.5real, names_in(seq![0int, 2int], 2)),
        !chooses(seq![2real, 1real, 0real], 2, 0.5real, names_in(seq![0int, 0int], 2)),
{
    let s = seq![2real, 1real, 0real];
    reveal(within_slack);
    reveal(distinct_below);
    let (a, b, c, d) = (seq![0int, 1int], seq![1int, 0int], seq![0int, 2int], seq![0int, 0int]);
    lemma_chooses_within_slack(s, 2, 0.25real, a);
    lemma_chooses_within_slack(s, 2, 0.25real, b);
    lemma_chooses_within_slack(s, 2, 0.25real, c);
    lemma_chooses_within_slack(s, 2, 0.5real, c);
    lemma_chooses_within_slack(s, 2, 0.5real, d);
    assert(a.contains(0) && a.contains(1)) by {
        assert(a[0] == 0 && a[1] == 1);
    }
    assert(b.contains(0) && b.contains(1)) by {
        assert(b[1] == 0 && b[0] == 1);
    }
    assert(c.contains(0) && c.contains(2) && !c.contains(1)) by {
        assert(c[0] == 0 && c[1] == 2);
    }
    assert(s[c[1]] + 0.5real < s[1]);
    assert(d[0] == d[1]);
}

/// The numbers below `n`, in order.
pub(crate) open spec fn counted(n: nat) -> Seq<int> {
    Seq::new(n, |j: int| j)
}

/// The numbers of `counted(n)` are different, and each number below `n` is one of them.
pub(crate) proof fn lemma_counted(n: nat, limit: nat)
    requires
        n <= limit,
    ensures
        distinct_below(counted(n), n, limit),
        forall|j: int| 0 <= j < n ==> #[trigger] counted(n).contains(j),
{
    reveal(distinct_below);
    assert forall|j: int| 0 <= j < n implies #[trigger] counted(n).contains(j) by {
        assert(counted(n)[j] == j);
    }
}

/// **Where all scores are equal, the first ones are a choice.**
pub(crate) proof fn lemma_level_scores(s: Tensor, k: nat, slack: real)
    requires
        slack >= 0real,
        k <= s.len(),
        forall|i: int, e: int| 0 <= i < s.len() && 0 <= e < s.len() ==> s[i] == s[e],
    ensures
        chooses(s, k, slack, names_in(counted(k), k)),
{
    lemma_counted(k, s.len());
    reveal(chooses);
    reveal(best_few);
    reveal(moved_scores);
    reveal(distinct_below);
    assert(best_few(s, k, counted(k)) && moved_scores(s, s, slack));
}

/// `coral/block-choice`. Words: heads, width, block, chosen, group. Inputs: the queries, `heads`
/// rows of `width`; one weight for each head; the codes of the entries, `width` numbers each; and
/// their scales, one for every `group` codes. **There is one entry for each closed block of `block`
/// steps, oldest first, and an entry's number is its place among them.** Which steps those are is
/// said by the window of the input (`Pick::Ends(block)`), not by the formula here. The result has
/// `chosen` numbers, best by `chooses` within `index_slack`, and -1 in the places left over where
/// there are fewer entries.
pub struct BlockChoice;

/// How far the score of an entry may move: by `2^-10` of the largest size of a score
/// (`score_sizes`), so a chosen entry may score less than one that is left out by up to twice that.
/// **It is relative to the size of what is added**, since the rounding error of a kernel's products
/// is too.
///
/// **How much this leaves open grows with the text**: the more entries there are, the more of those
/// left out score so little below the last one taken that they could stand in its place. For a text
/// many times longer than those on which such entries were counted, the rule says little about
/// which entries are taken. A claim about such texts needs a sharper rule: a choice that is right
/// by the exact scores, or by one named way of adding.
///
/// This is a chosen number that each kernel is tested against. What a GPU's sums need of it, and
/// what was counted, is written at the declaration of its kernel. The proofs read it as
/// `index_slack`.
pub const BLOCK_CHOICE_SLACK_BITS: u32 = 10;

/// The slack of `block-choice`: `2^-10` of the largest size of a score
/// ([`BLOCK_CHOICE_SLACK_BITS`]).
// verus-lint: allow(no-new-open-spec): part of the rule of a choice
pub open spec fn index_slack(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> real {
    most_of(score_sizes(w, ins)) / 1024real
}

/// The largest of some numbers, or 0 where none is above 0.
#[verifier::opaque]
pub open spec fn most_of(s: Tensor) -> real
    decreases s.len(),
{
    if s.len() == 0 {
        0real
    } else if s.last() >= most_of(s.drop_last()) {
        s.last()
    } else {
        most_of(s.drop_last())
    }
}

pub(crate) proof fn lemma_most_of(s: Tensor)
    ensures
        most_of(s) >= 0real,
        forall|i: int| 0 <= i < s.len() ==> #[trigger] s[i] <= most_of(s),
    decreases s.len(),
{
    reveal(most_of);
    if s.len() > 0 {
        let t = s.drop_last();
        lemma_most_of(t);
        assert forall|i: int| 0 <= i < s.len() implies #[trigger] s[i] <= most_of(s) by {
            if i < t.len() {
                assert(t[i] == s[i]);
            }
        }
    }
}

/// The absolute value of each number.
// verus-lint: allow(no-new-open-spec): what the size of a score is made of
pub open spec fn unsigned(t: Tensor) -> Tensor {
    t.map_values(
        |x: real|
            if x >= 0real {
                x
            } else {
                -x
            },
    )
}

/// An entry's numbers: each code times its group's scale.
// verus-lint: allow(no-new-open-spec): what an entry is, from its two parts
pub open spec fn entry_row(codes: Tensor, scales: Tensor, group: nat) -> Tensor {
    Seq::new(codes.len(), |e: int| codes[e] * scales[e / group as int])
}

/// What head `h` adds to an entry's score: the dot product of its query with the entry, or 0 where
/// that is negative, times the head's weight, over the root of `heads * width`.
// verus-lint: allow(no-new-open-spec): one term of a score
pub open spec fn head_score(w: Seq<nat>, ins: Seq<Seq<Tensor>>, entry: Tensor, h: int) -> real {
    let found = xdot(row(ins[0][0], w[1], h as nat), entry);
    (if found >= 0real {
        found
    } else {
        0real
    }) * ins[1][0][h] / root(2, (w[0] * w[1]) as real)->Some_0
}

/// The score of each entry: the sum over the heads.
// verus-lint: allow(no-new-open-spec): what `block-choice` ranks by
pub open spec fn block_scores(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Tensor {
    Seq::new(
        ins[2].len(),
        |j: int|
            sum_range(
                |h: int| head_score(w, ins, entry_row(ins[2][j], ins[3][j], w[4]), h),
                0,
                w[0] as int,
            ),
    )
}

/// The size of each entry's score: the score that the absolute values of the same numbers would
/// have, so that everything that is added counts and nothing cancels.
// verus-lint: allow(no-new-open-spec): the measure of the slack
pub open spec fn score_sizes(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Tensor {
    block_scores(w, ins.map_values(|of: Seq<Tensor>| of.map_values(|t: Tensor| unsigned(t))))
}

/// The largest of three numbers, and 0 where all are below 0. A slack that grows with the largest
/// size accepts a choice at large sizes that it refuses at small ones.
pub proof fn example_most_of()
    ensures
        most_of(seq![1real, 3real, 2real]) == 3real,
        most_of(seq![-1real]) == 0real,
        chooses(
            seq![2real, 1real, 0real],
            1,
            most_of(seq![512real, 256real, 0real]) / 1024real,
            names_in(seq![1int], 1),
        ),
        !chooses(
            seq![2real, 1real, 0real],
            1,
            most_of(seq![256real, 256real, 0real]) / 1024real,
            names_in(seq![1int], 1),
        ),
{
    reveal_with_fuel(most_of, 4);
    let (a, b, c) = (
        seq![1real, 3real, 2real],
        seq![512real, 256real, 0real],
        seq![256real, 256real, 0real],
    );
    assert(a.drop_last() =~= seq![1real, 3real] && a.drop_last().drop_last() =~= seq![1real]
        && seq![1real].drop_last().len() == 0);
    assert(b.drop_last() =~= seq![512real, 256real] && b.drop_last().drop_last() =~= seq![512real]
        && seq![512real].drop_last().len() == 0);
    assert(c.drop_last() =~= seq![256real, 256real] && c.drop_last().drop_last() =~= seq![256real]
        && seq![256real].drop_last().len() == 0);
    assert(seq![-1real].drop_last().len() == 0);
    assert(most_of(b) == 512real && most_of(c) == 256real);
    let (s, one) = (seq![2real, 1real, 0real], seq![1int]);
    reveal(within_slack);
    reveal(distinct_below);
    lemma_chooses_within_slack(s, 1, 0.5real, one);
    lemma_chooses_within_slack(s, 1, 0.25real, one);
    assert(!one.contains(0) && s[one[0]] == 1real && s[0] == 2real);
}

/// The inputs have the lengths that the words give: one tensor of queries, one of weights, and for
/// each entry its codes and its scales.
#[verifier::opaque]
pub open spec fn block_choice_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 4 && ins[0].len() == 1 && ins[1].len() == 1 && ins[2].len() == ins[3].len()
    &&& ins[0][0].len() == w[0] * w[1] && ins[1][0].len() == w[0]
    &&& forall|m: int| 0 <= m < ins[2].len() ==> (#[trigger] ins[2][m]).len() == w[1]
    &&& forall|m: int|
        0 <= m < ins[3].len() ==> (#[trigger] ins[3][m]).len() == w[1] as int / w[4] as int
}

impl Named for BlockChoice {
    open spec fn id() -> Seq<char> {
        "coral/block-choice"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/block-choice"
    }
}

impl OpSpec for BlockChoice {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(4), None)
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(4), None)
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Decision
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Decision)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0x2a,
            0xa3,
            0xbd,
            0xc2,
            0x03,
            0x84,
            0xcf,
            0xc9,
            0x58,
            0x96,
            0x90,
            0xb1,
            0x81,
            0x85,
            0xc4,
            0x14,
            0xfb,
            0x2d,
            0x42,
            0xf9,
            0x10,
            0xf4,
            0x4d,
            0xc3,
            0x79,
            0x8d,
            0xd8,
            0x91,
            0x8c,
            0x33,
            0x5c,
            0x79,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 1 && w[4] >= 1 && w[1] as int
            % w[4] as int == 0
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    /// There is no exact value: close scores leave several choices open, and `decides` says which.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        block_choice_fits(w, ins) && chooses(block_scores(w, ins), w[3], index_slack(w, ins), out)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let queries = product(w[0], w[1]);
        if !lens_are(lens, &[queries, Some(w[0]), Some(w[1]), Some(w[1] / w[4])]) {
            return None;
        }
        proof {
            let v = attr_words(w@);
            let ins = inputs(lens@, 0real);
            lemma_inputs(lens@, 0real);
            assert(ins[2].len() == 1 && block_choice_fits(v, ins)) by {
                reveal(block_choice_fits);
                reveal(single);
                assert(ins[0][0].len() == lens@[0] && ins[1][0].len() == lens@[1] && ins[2][0].len()
                    == lens@[2] && ins[3][0].len() == lens@[3]);
            }
            // There is one entry, which is chosen whatever its score.
            let (s, ids) = (block_scores(v, ins), counted(1));
            assert(s.len() == 1);
            lemma_counted(1, 1);
            assert(best_few(s, v[3], ids)) by {
                reveal(best_few);
                reveal(distinct_below);
                assert(ids.contains(0));
            }
            lemma_most_of(score_sizes(v, ins));
            assert(moved_scores(s, s, index_slack(v, ins))) by {
                reveal(moved_scores);
            }
            reveal(chooses);
            assert(chooses(s, v[3], index_slack(v, ins), names_in(ids, v[3])));
            assert(one_each(ins, lens@) && Self::exact(v, ins) is None);
            assert(Self::decides(v, ins, names_in(ids, v[3])) && names_in(ids, v[3]).len()
                == w@[3]);
        }
        Some(w[3])
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() == 5 && w[0] >= 1 && w[1] >= 1 && w[2] >= 2 && w[3] >= 1 && w[4] >= 1 && w[1]
            % w[4] == 0 {
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

} // verus!
