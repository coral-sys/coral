//! `coral/expert-choice`: which experts a row takes.
use crate::places::lens_are;
#[cfg(verus_keep_ghost)]
use crate::experts::expert_scores;
#[cfg(verus_keep_ghost)]
use crate::places::*;
#[cfg(verus_keep_ghost)]
use crate::witness::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_index_digits, lemma_split_digits};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{OpClass, OpSpec, PortBound, unlimited_exec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{acceptable, attr_words, one_each, unlimited};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::OpKind;
use vstd::prelude::*;

verus! {

/// `coral/expert-choice`. Words: experts, chosen, score, groups, kept. Inputs: a row of `experts`
/// logits; with `score` 1 also a bias for each expert. The result is the numbers of `chosen`
/// different experts, in any order.
///
/// They are the best experts by some scores that each lie within the slack
/// ([`EXPERT_CHOICE_SLACK_BITS`]) of the exact ones: by those scores, no expert that is left out
/// scores more than a taken one. So of two experts whose exact scores differ by at most twice the
/// slack, either may be taken; and where all scores after the best few lie below twice the slack,
/// any of those experts may be taken, with a weight as small as its score.
///
/// The experts are cut into `groups` equal runs. With more than one group, a group's score is the
/// sum of its two best experts' scores, the `kept` best groups stay, and only their experts can be
/// taken.
pub struct ExpertChoice;

/// How far a score may move: by `2^-16`. It covers a router that ranks by a softmax rounded to 32
/// bits. This is a chosen number that each kernel is tested against: `tools/coral-oracle`, which
/// judges the tests, reads it. The proofs use the same number written out, as `choice_slack`.
pub const EXPERT_CHOICE_SLACK_BITS: u32 = 16;

/// The slack, `2^-16`, as a real number ([`EXPERT_CHOICE_SLACK_BITS`]).
// verus-lint: allow(no-new-open-spec): one number, read by proofs alone
pub open spec fn choice_slack() -> real {
    1real / 65536real
}

/// The scores that the experts are ranked by: with `score` 1 the bias is added.
// verus-lint: allow(no-new-open-spec): what `expert-choice` ranks by
pub open spec fn ranking(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Tensor {
    let s = expert_scores(w[2], ins[0][0]);
    if w[2] == 0 {
        s
    } else {
        Seq::new(w[0], |i: int| s[i] + ins[1][0][i])
    }
}

/// `t` are the scores `s`, each moved by at most the slack.
#[verifier::opaque]
pub open spec fn close_scores(s: Tensor, t: Tensor) -> bool {
    t.len() == s.len() && forall|i: int|
        0 <= i < s.len() ==> s[i] - choice_slack() <= #[trigger] t[i] <= s[i] + choice_slack()
}

/// `n` different numbers, all below `limit`.
#[verifier::opaque]
pub open spec fn distinct_below(ids: Seq<int>, n: nat, limit: nat) -> bool {
    &&& ids.len() == n && ids.no_duplicates()
    &&& forall|j: int| 0 <= j < ids.len() ==> 0 <= #[trigger] ids[j] < limit
}

/// How many experts a group holds.
// verus-lint: allow(no-new-open-spec): the group words
pub open spec fn group_size(w: Seq<nat>) -> nat {
    (w[0] as int / w[3] as int) as nat
}

/// `a` and `b` are two different experts of group `g`.
// verus-lint: allow(no-new-open-spec): what a group's score is made of
pub open spec fn pair_in(size: nat, g: int, a: int, b: int) -> bool {
    a != b && a >= 0 && b >= 0 && a / size as int == g && b / size as int == g
}

/// Group `g` scores at least as much as group `h`: some two of its experts have a sum that no two
/// of `h` exceed.
#[verifier::opaque]
pub open spec fn group_leads(t: Tensor, size: nat, g: int, h: int) -> bool {
    exists|a: int, b: int| #[trigger]
        pair_in(size, g, a, b) && forall|c: int, d: int| #[trigger]
            pair_in(size, h, c, d) ==> t[a] + t[b] >= t[c] + t[d]
}

/// By the scores `t`, `kept` are the best groups, and `ids` are the best experts of those groups.
#[verifier::opaque]
pub open spec fn best_experts(w: Seq<nat>, t: Tensor, kept: Seq<int>, ids: Seq<int>) -> bool {
    let size = group_size(w);
    &&& distinct_below(kept, w[4], w[3])
    &&& forall|g: int, h: int|
        kept.contains(g) && 0 <= h < w[3] && !kept.contains(h) ==> #[trigger] group_leads(
            t,
            size,
            g,
            h,
        )
    &&& distinct_below(ids, w[1], w[0])
    &&& forall|j: int| 0 <= j < ids.len() ==> kept.contains(#[trigger] ids[j] / size as int)
    &&& forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < w[0] && kept.contains(e / size as int)
            && !#[trigger] ids.contains(e) ==> #[trigger] t[ids[j]] >= t[e]
}

/// The numbers `ids` as a tensor holds them.
// verus-lint: allow(no-new-open-spec): whole numbers held as reals
pub open spec fn held(ids: Seq<int>) -> Tensor {
    Seq::new(ids.len(), |j: int| ids[j] as real)
}

/// The inputs have the lengths the words give.
#[verifier::opaque]
pub open spec fn choice_fits(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> bool {
    &&& single(ins, 1 + w[2])
    &&& forall|k: int| 0 <= k < 1 + w[2] ==> (#[trigger] ins[k])[0].len() == w[0]
}

/// `out` is a choice that some scores within the slack make.
#[verifier::opaque]
pub open spec fn choice_accepts(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    choice_fits(w, ins) && exists|t: Tensor, kept: Seq<int>, ids: Seq<int>| #[trigger]
        best_experts(w, t, kept, ids) && close_scores(ranking(w, ins), t) && out == held(ids)
}

impl Named for ExpertChoice {
    open spec fn id() -> Seq<char> {
        "coral/expert-choice"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/expert-choice"
    }
}

impl OpSpec for ExpertChoice {
    open spec fn ports() -> (Seq<PortBound>, Option<PortBound>) {
        (unlimited(1), Some(PortBound::Unlimited))
    }

    fn ports_exec() -> (r: (Vec<PortBound>, Option<PortBound>)) {
        (unlimited_exec(1), Some(PortBound::Unlimited))
    }

    open spec fn class(w: Seq<nat>) -> OpClass {
        OpClass::Decision
    }

    fn class_exec(_w: &[u64]) -> (r: Option<OpClass>) {
        Some(OpClass::Decision)
    }

    fn meaning_exec() -> [u8; 32] {
        [
            0xdd,
            0xa2,
            0x5b,
            0x9b,
            0x0b,
            0xbd,
            0xb1,
            0xd7,
            0x31,
            0x36,
            0x7b,
            0x97,
            0xd4,
            0x5e,
            0x4e,
            0xba,
            0x0c,
            0x86,
            0xa1,
            0x30,
            0xac,
            0x38,
            0xc0,
            0xb8,
            0xcb,
            0x1f,
            0x04,
            0x15,
            0x20,
            0xb6,
            0xdf,
            0xf0,
        ]
    }

    open spec fn wf(w: Seq<nat>) -> bool {
        &&& w.len() == 5
        &&& w[0] >= 1 && w[1] >= 1 && (w[2] == 0 || w[2] == 1)
        &&& 1 <= w[4] <= w[3] && w[0] as int % w[3] as int == 0
        &&& w[3] == 1 || group_size(w) >= 2
        &&& w[1] <= w[4] * group_size(w)
    }

    open spec fn kind(w: Seq<nat>) -> OpKind {
        OpKind::Discrete
    }

    /// There is no exact value: close scores leave several choices open, and `decides` says which.
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
        None
    }

    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        choice_accepts(w, ins, out)
    }

    proof fn lemma_class(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) {
    }

    fn out_len(w: &[u64], lens: &[u64]) -> (n: Option<u64>) {
        Self::check(w)?;
        let row = Some(w[0]);
        if if w[2] == 0 {
            lens_are(lens, &[row])
        } else {
            lens_are(lens, &[row, row])
        } {
            proof {
                let v = attr_words(w@);
                lemma_level_choice(v, lens@);
                let (ins, t) = (inputs(lens@, 0real), held(first(v[1])));
                assert(one_each(ins, lens@) && Self::exact(v, ins) is None);
                assert(Self::decides(v, ins, t) && t.len() == w@[1]);
            }
            Some(w[1])
        } else {
            None
        }
    }

    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    fn check(w: &[u64]) -> (r: Option<OpKind>) {
        if w.len() != 5 || w[0] == 0 || w[1] == 0 || w[2] > 1 || w[4] == 0 || w[4] > w[3] || w[0]
            % w[3] != 0 {
            return None;
        }
        let size = w[0] / w[3];
        if w[3] != 1 && size < 2 {
            return None;
        }
        if w[1] <= w[4].checked_mul(size)? {
            Some(OpKind::Discrete)
        } else {
            None
        }
    }
}

/// The numbers below `n`, in order.
spec fn first(n: nat) -> Seq<int> {
    Seq::new(n, |j: int| j)
}

proof fn lemma_first(n: nat, limit: nat)
    requires
        n <= limit,
    ensures
        distinct_below(first(n), n, limit),
        forall|j: int| 0 <= j < n ==> #[trigger] first(n).contains(j),
        forall|j: int| #[trigger] first(n).contains(j) ==> 0 <= j < n,
{
    reveal(distinct_below);
    assert forall|j: int| 0 <= j < n implies #[trigger] first(n).contains(j) by {
        assert(first(n)[j] == j);
    }
}

/// **Where all scores are equal, the first experts are a choice**, so some inputs of the lengths
/// that the words give have a result.
proof fn lemma_level_choice(w: Seq<nat>, lens: Seq<u64>)
    requires
        ExpertChoice::wf(w),
        lens.len() == 1 + w[2],
        forall|k: int| 0 <= k < lens.len() ==> #[trigger] lens[k] == w[0],
    ensures
        one_each(inputs(lens, 0real), lens),
        choice_accepts(w, inputs(lens, 0real), held(first(w[1]))),
        held(first(w[1])).len() == w[1],
{
    let ins = inputs(lens, 0real);
    lemma_inputs(lens, 0real);
    assert(ins[0][0] == level(lens[0] as nat, 0real));
    let (s, size) = (ranking(w, ins), group_size(w));
    assert(choice_fits(w, ins)) by {
        reveal(choice_fits);
    }
    assert(close_scores(s, s)) by {
        reveal(close_scores);
    }
    assert forall|i: int, k: int| 0 <= i < w[0] && 0 <= k < w[0] implies s[i] == s[k] by {
        if w[2] == 1 {
            assert(ins[1][0] == level(lens[1] as nat, 0real));
        }
    }
    let (kept, ids) = (first(w[4]), first(w[1]));
    lemma_first(w[4], w[3]);
    assert(w[1] <= w[0] && w[0] == w[3] * size) by {
        lemma_groups_fill(w);
    }
    lemma_first(w[1], w[0]);
    assert forall|g: int, h: int|
        kept.contains(g) && 0 <= h < w[3] && !kept.contains(h) implies #[trigger] group_leads(
        s,
        size,
        g,
        h,
    ) by {
        lemma_split_digits(g as nat, 0, size);
        lemma_split_digits(g as nat, 1, size);
        let (a, b) = (g * size, g * size + 1);
        reveal(group_leads);
        assert(pair_in(size, g, a, b));
        lemma_in_groups(w, g, a);
        lemma_in_groups(w, g, b);
        assert forall|c: int, d: int| #[trigger] pair_in(size, h, c, d) implies s[a] + s[b] >= s[c]
            + s[d] by {
            lemma_in_groups(w, h, c);
            lemma_in_groups(w, h, d);
        }
    }
    assert forall|j: int| 0 <= j < ids.len() implies kept.contains(
        #[trigger] ids[j] / size as int,
    ) by {
        lemma_index_digits(j as nat, w[4], size);
        assert(ids[j] == j);
    }
    reveal(best_experts);
    reveal(distinct_below);
    assert(best_experts(w, s, kept, ids));
    reveal(choice_accepts);
}

/// The groups together hold all experts, the kept ones hold no more than that, and a group is not
/// empty.
proof fn lemma_groups_fill(w: Seq<nat>)
    requires
        ExpertChoice::wf(w),
    ensures
        w[0] == w[3] * group_size(w),
        w[4] * group_size(w) <= w[0],
        group_size(w) >= 1,
{
    let (n, g, k) = (w[0] as int, w[3] as int, w[4] as int);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(n, g);
    vstd::arithmetic::mul::lemma_mul_inequality(k, g, n / g);
    if n / g < 1 {
        vstd::arithmetic::mul::lemma_mul_inequality(n / g, 0, g);
    }
}

/// An expert of a group is one of the experts.
proof fn lemma_in_groups(w: Seq<nat>, g: int, a: int)
    requires
        ExpertChoice::wf(w),
        0 <= g < w[3],
        a >= 0,
        a / group_size(w) as int == g,
    ensures
        0 <= a < w[0],
{
    lemma_groups_fill(w);
    let size = group_size(w) as int;
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(a, size);
    vstd::arithmetic::mul::lemma_mul_inequality(g + 1, w[3] as int, size);
    vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(size, g, 1);
}

/// **Whatever the operator accepts holds the numbers of different experts**, as many as the words
/// say, each below their count. So a kernel's contract that says this of a choice asks nothing of
/// the numbers that the operator does not give, whatever the scores are:
/// `tests/plans/tests/facts_can_be_met.rs` counts on it.
pub proof fn lemma_choice_names_different_experts(
    w: Seq<nat>,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
) -> (ids: Seq<int>)
    requires
        acceptable::<ExpertChoice>(w, ins, out),
    ensures
        out == held(ids),
        ids.len() == w[1] && ids.no_duplicates(),
        forall|j: int| 0 <= j < ids.len() ==> 0 <= #[trigger] ids[j] < w[0],
{
    reveal(choice_accepts);
    reveal(best_experts);
    reveal(distinct_below);
    let (t, kept, ids) = choose|t: Tensor, kept: Seq<int>, ids: Seq<int>| #[trigger]
        best_experts(w, t, kept, ids) && close_scores(ranking(w, ins), t) && out == held(ids);
    ids
}

/// The choice with a SINGLE group: `ids` are `n` different experts, and by the exact scores `s` no
/// expert that is left out scores more than a taken one by over twice the slack. This is the form
/// that a test can compute.
#[verifier::opaque]
pub open spec fn within_slack(s: Tensor, ids: Seq<int>, n: nat) -> bool {
    &&& distinct_below(ids, n, s.len())
    &&& forall|j: int, e: int|
        0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(e)
            ==> #[trigger] s[ids[j]] + 2real * choice_slack() >= s[e]
}

/// **With one group, and only then, `within_slack` is what the operator accepts.** With several
/// groups, one set of scores has to order the groups and the experts at once, and two separate
/// margins would accept too much (`examples::example_group_choice`), so the tests do not judge a
/// choice with several groups. The scores that make a choice within the slack are the exact ones,
/// raised by the slack for the taken experts and lowered by it for the others.
pub proof fn lemma_one_group_choice_within_slack(w: Seq<nat>, ins: Seq<Seq<Tensor>>, ids: Seq<int>)
    requires
        ExpertChoice::wf(w) && w[3] == 1,
        choice_fits(w, ins),
    ensures
        acceptable::<ExpertChoice>(w, ins, held(ids)) <==> within_slack(ranking(w, ins), ids, w[1]),
{
    reveal(choice_accepts);
    reveal(choice_fits);
    reveal(best_experts);
    reveal(within_slack);
    reveal(distinct_below);
    let (s, h) = (ranking(w, ins), choice_slack());
    assert(s.len() == w[0]);
    assert(group_size(w) == w[0]);
    assert forall|e: int| 0 <= e < w[0] implies #[trigger] (e / w[0] as int) == 0 by {
        vstd::arithmetic::div_mod::lemma_basic_div(e, w[0] as int);
    }
    if acceptable::<ExpertChoice>(w, ins, held(ids)) {
        let (t, kept, own) = choose|t: Tensor, kept: Seq<int>, own: Seq<int>| #[trigger]
            best_experts(w, t, kept, own) && close_scores(s, t) && held(ids) == held(own);
        reveal(close_scores);
        assert(ids.len() == held(ids).len() && own.len() == held(own).len());
        assert forall|j: int| 0 <= j < ids.len() implies ids[j] == own[j] by {
            assert(held(ids)[j] == held(own)[j]);
        }
        assert(ids =~= own);
        assert(kept[0] == 0 && kept.contains(0));
        assert forall|j: int, e: int|
            0 <= j < ids.len() && 0 <= e < s.len() && !#[trigger] ids.contains(
                e,
            ) implies #[trigger] s[ids[j]] + 2real * h >= s[e] by {
            assert(kept.contains(e / w[0] as int));
            assert(t[ids[j]] >= t[e]);
        }
    }
    if within_slack(s, ids, w[1]) {
        let t = Seq::new(
            w[0],
            |i: int|
                if ids.contains(i) {
                    s[i] + h
                } else {
                    s[i] - h
                },
        );
        let kept = seq![0int];
        assert(kept.len() == 1 && kept[0] == 0);
        assert(kept.contains(kept[0]));
        assert(close_scores(s, t)) by {
            reveal(close_scores);
        }
        assert forall|j: int, e: int|
            0 <= j < ids.len() && 0 <= e < w[0] && kept.contains(e / group_size(w) as int)
                && !#[trigger] ids.contains(e) implies #[trigger] t[ids[j]] >= t[e] by {
            assert(ids.contains(ids[j]));
            assert(s[ids[j]] + 2real * h >= s[e]);
        }
        assert(best_experts(w, t, kept, ids));
    }
}

} // verus!
