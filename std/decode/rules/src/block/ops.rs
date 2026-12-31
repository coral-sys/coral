//! The four ops of block diffusion. `block_ids` joins the prompt tokens and the block that a round
//! starts from. `block_places` gives the position of each of those places, and `block_marks` says
//! which of them are padding. `unmask` fills places of the block. All are exact on discrete values:
//! an id is a whole number, held as a real because every graph value is a sequence of reals.
//! Nothing here is about rounding.
//!
//! `unmask` is greedy, so it has one result. A place gets the token with its largest logit, the
//! first one on a tie. The place whose largest logit is the largest is filled first, again the
//! first one on a tie. Logits are compared exactly, and the op's relation is this exact function.
//! So the most confident places are filled first, wherever they stand in the block. How many places
//! a round must fill is a function of how many are filled already (`goal`), so the op needs no
//! round number.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// A token id as a graph value.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn id_real(x: nat) -> real {
    (x as int) as real
}

/// Every element of `b` is one of the ids `0..vocab`.
#[verifier::opaque]
pub open spec fn all_ids(b: Tensor, vocab: nat) -> bool {
    forall|j: int| 0 <= j < b.len() ==> is_id(#[trigger] b[j], vocab)
}

/// `v` is one of the ids `0..vocab`.
#[verifier::opaque]
pub open spec fn is_id(v: real, vocab: nat) -> bool {
    exists|x: nat| x < vocab && v == #[trigger] id_real(x)
}

// ---------------------------------------------------------------- block_ids
/// A block with no place filled.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn all_masks(block: nat, mask: nat) -> Tensor {
    Seq::new(block, |j: int| id_real(mask))
}

/// The attributes of one `block_ids` op. `pad`: the id of a prompt place the request does not use;
/// it is no token.
pub ghost struct IdsAttrs {
    /// Prompt places of the graph.
    pub context: nat,
    /// Places of the block.
    pub block: nat,
    /// The id of a place not yet filled.
    pub mask: nat,
    /// The id of an unused prompt place.
    pub pad: nat,
}

/// The ids of a prompt, given one token per member: the tokens stand at the right end of `context`
/// places, and the places before them hold the padding id.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn padded(a: IdsAttrs, tokens: Seq<Tensor>) -> Tensor {
    Seq::new((a.context - tokens.len()) as nat, |j: int| id_real(a.pad)) + Seq::new(
        tokens.len(),
        |j: int| tokens[j][0],
    )
}

/// Each member holds one prompt token, and there are 1 to `context` of them.
#[verifier::opaque]
pub open spec fn prompt_tokens_fit(a: IdsAttrs, tokens: Seq<Tensor>) -> bool {
    1 <= tokens.len() <= a.context && forall|j: int|
        0 <= j < tokens.len() ==> (#[trigger] tokens[j]).len() == 1
}

/// The block a round starts from: the one the round before left, or masks where there is no round
/// before.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn started_from(a: IdsAttrs, before: Seq<Tensor>) -> Tensor {
    if before.len() == 0 {
        all_masks(a.block, a.mask)
    } else {
        before[0]
    }
}

/// `block_ids`: the whole prompt, one token per member and in order, then the block the round
/// starts from. Undefined when the prompt is empty or does not fit the context, and when there is
/// more than one block before.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn ids_exact(a: IdsAttrs, tokens: Seq<Tensor>, before: Seq<Tensor>) -> Option<
    Tensor,
> {
    if prompt_tokens_fit(a, tokens) && before.len() <= 1 && started_from(a, before).len()
        == a.block {
        Some(padded(a, tokens) + started_from(a, before))
    } else {
        None
    }
}

// ---------------------------------------------------------------- block_places and block_marks
/// `block_places`: the position of each of `n` places, counted without the padding; 0 for a padded
/// place.
#[verifier::opaque]
pub open spec fn places_exact(n: nat, pad: nat, ids: Tensor) -> Option<Tensor> {
    if ids.len() == n {
        Some(
            Seq::new(
                n,
                |j: int|
                    if ids[j] == id_real(pad) {
                        0real
                    } else {
                        id_real(filled_upto(pad, ids, j as nat))
                    },
            ),
        )
    } else {
        None
    }
}

/// `block_marks`: 1 for each of `n` places that is not padding, else 0.
#[verifier::opaque]
pub open spec fn marks_exact(n: nat, pad: nat, ids: Tensor) -> Option<Tensor> {
    if ids.len() == n {
        Some(
            Seq::new(
                n,
                |j: int|
                    if ids[j] == id_real(pad) {
                        0real
                    } else {
                        1real
                    },
            ),
        )
    } else {
        None
    }
}

// ---------------------------------------------------------------- unmask
/// The attributes of one `unmask` op. `schedule[i]`: how many places are filled when round `i`
/// ends, at least.
pub ghost struct UnmaskAttrs {
    /// Places of the ids it reads: the prompt's, then the block's.
    pub places: nat,
    /// Places of the block.
    pub block: nat,
    /// Token ids, the mask id included.
    pub vocab: nat,
    /// The id of a place not yet filled.
    pub mask: nat,
    /// The least number of filled places after each round.
    pub schedule: Seq<nat>,
}

/// The attribute words of the op row: places, block, vocab, mask, then the schedule.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn unmask_attrs(w: Seq<nat>) -> UnmaskAttrs {
    UnmaskAttrs {
        places: w[0],
        block: w[1],
        vocab: w[2],
        mask: w[3],
        schedule: w.subrange(4, w.len() as int),
    }
}

/// The block fits the ids; the mask is an id beside at least one other; the schedule never falls,
/// and the last round fills the block.
#[verifier::opaque]
pub open spec fn unmask_wf(a: UnmaskAttrs) -> bool {
    &&& 1 <= a.block <= a.places
    &&& a.vocab >= 2
    &&& a.mask < a.vocab
    &&& a.schedule.len() >= 1
    &&& a.schedule.last() == a.block
    &&& forall|i: int, j: int|
        0 <= i <= j < a.schedule.len() ==> #[trigger] a.schedule[i] <= #[trigger] a.schedule[j]
}

/// How many of the first `k` places of `b` do not hold the id `mask`: with the mask id, how many
/// are filled.
#[verifier::opaque]
pub open spec fn filled_upto(mask: nat, b: Tensor, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0
    } else {
        filled_upto(mask, b, (k - 1) as nat) + if b[k - 1] != id_real(mask) {
            1nat
        } else {
            0nat
        }
    }
}

/// How many places of `b` are filled.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn filled(mask: nat, b: Tensor) -> nat {
    filled_upto(mask, b, b.len())
}

/// How many places must be filled by the first `k` entries of the schedule when `f` are filled
/// already: the next entry above what `f` has reached.
#[verifier::opaque]
pub open spec fn goal_upto(schedule: Seq<nat>, f: nat, k: nat) -> nat
    decreases k,
{
    if k == 0 {
        0
    } else {
        let g = goal_upto(schedule, f, (k - 1) as nat);
        if (k == 1 || schedule[k - 2] <= f) && schedule[k - 1] > g {
            schedule[k - 1]
        } else {
            g
        }
    }
}

/// How many places a round must leave filled when `f` are filled as it starts.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn goal(schedule: Seq<nat>, f: nat) -> nat {
    goal_upto(schedule, f, schedule.len())
}

/// The logit of token `x` at place `j`.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn logit(a: UnmaskAttrs, l: Tensor, j: int, x: int) -> real {
    l[j * a.vocab + x]
}

/// Token `x` is not the mask, and no other token but the mask has a larger logit at place `j`.
#[verifier::opaque]
pub open spec fn is_top(a: UnmaskAttrs, l: Tensor, j: int, x: nat) -> bool {
    &&& x < a.vocab
    &&& x != a.mask
    &&& forall|y: int|
        0 <= y < a.vocab && y != a.mask ==> #[trigger] logit(a, l, j, y) <= logit(a, l, j, x as int)
}

/// The block an `unmask` input holds: the last `block` ids.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn block_of(a: UnmaskAttrs, ids: Tensor) -> Tensor {
    ids.subrange(ids.len() - a.block, ids.len() as int)
}

/// The logits are one row per place of the block, and the ids end in a block.
#[verifier::opaque]
pub open spec fn unmask_ins_ok(a: UnmaskAttrs, logits: Tensor, ids: Tensor) -> bool {
    &&& logits.len() == a.block * a.vocab
    &&& a.block <= a.places == ids.len()
    &&& all_ids(block_of(a, ids), a.vocab)
}

/// Block `out` is block `cur` with places filled: a filled place keeps its token, and a newly
/// filled one holds a token no other token beats at that place.
#[verifier::opaque]
pub open spec fn fills(a: UnmaskAttrs, l: Tensor, cur: Tensor, out: Tensor) -> bool {
    &&& out.len() == a.block
    &&& forall|j: int| 0 <= j < a.block ==> #[trigger] place_ok(a, l, cur, out, j)
}

/// What `unmask` may do to place `j`.
#[verifier::opaque]
pub open spec fn place_ok(a: UnmaskAttrs, l: Tensor, cur: Tensor, out: Tensor, j: int) -> bool {
    if cur[j] != id_real(a.mask) {
        out[j] == cur[j]
    } else {
        out[j] == id_real(a.mask) || exists|x: nat| #[trigger]
            is_top(a, l, j, x) && out[j] == id_real(x)
    }
}

/// What follows from the exact value, and all a later round needs of it: a filled place keeps its
/// token, a new token is a top token of its place, and at least the scheduled number of places is
/// filled.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn unmask_facts(a: UnmaskAttrs, logits: Tensor, ids: Tensor, out: Tensor) -> bool {
    &&& unmask_ins_ok(a, logits, ids)
    &&& fills(a, logits, block_of(a, ids), out)
    &&& goal(a.schedule, filled(a.mask, block_of(a, ids))) <= filled(a.mask, out)
}

/// The first of the best tokens among `0..k` at place `j`, or -1 if `0..k` holds no token but the
/// mask.
#[verifier::opaque]
pub open spec fn top_upto(a: UnmaskAttrs, l: Tensor, j: int, k: nat) -> int
    decreases k,
{
    if k == 0 {
        -1
    } else {
        let t = top_upto(a, l, j, (k - 1) as nat);
        if k - 1 != a.mask && (t < 0 || logit(a, l, j, k - 1) > logit(a, l, j, t)) {
            k - 1
        } else {
            t
        }
    }
}

/// The top token of place `j`.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn top(a: UnmaskAttrs, l: Tensor, j: int) -> int {
    top_upto(a, l, j, a.vocab)
}

/// The first of the most confident masked places among `0..k` of `b`, or -1 if none is masked. A
/// place's confidence is the logit of its top token.
#[verifier::opaque]
pub open spec fn next_upto(a: UnmaskAttrs, l: Tensor, b: Tensor, k: nat) -> int
    decreases k,
{
    if k == 0 {
        -1
    } else {
        let n = next_upto(a, l, b, (k - 1) as nat);
        if b[k - 1] == id_real(a.mask) && (n < 0 || logit(a, l, k - 1, top(a, l, k - 1)) > logit(
            a,
            l,
            n,
            top(a, l, n),
        )) {
            k - 1
        } else {
            n
        }
    }
}

/// Fill the most confident masked place, up to `n` times, until `g` places are filled.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn fill(a: UnmaskAttrs, l: Tensor, b: Tensor, g: nat, n: nat) -> Tensor
    decreases n,
{
    if n == 0 || filled(a.mask, b) >= g {
        b
    } else {
        let j = next_upto(a, l, b, a.block);
        fill(a, l, b.update(j, id_real(top(a, l, j) as nat)), g, (n - 1) as nat)
    }
}

/// `unmask`, exactly.
// verus-lint: allow(no-new-open-spec): a named piece of an op's exact meaning, read as stated by the relation and by every caller
pub open spec fn unmask_exact(a: UnmaskAttrs, logits: Tensor, ids: Tensor) -> Option<Tensor> {
    if unmask_ins_ok(a, logits, ids) {
        let cur = block_of(a, ids);
        Some(fill(a, logits, cur, goal(a.schedule, filled(a.mask, cur)), a.block))
    } else {
        None
    }
}

// ---------------------------------------------------------------- Lemmas
/// Two ids with the same value are the same id.
pub proof fn lemma_id_real_injective(x: nat, y: nat)
    ensures
        id_real(x) == id_real(y) ==> x == y,
{
}

/// Filling a block does not change its size.
pub proof fn lemma_fill_len(a: UnmaskAttrs, l: Tensor, b: Tensor, g: nat, n: nat)
    ensures
        fill(a, l, b, g, n).len() == b.len(),
    decreases n,
{
    if n > 0 && filled(a.mask, b) < g {
        let j = next_upto(a, l, b, a.block);
        lemma_fill_len(a, l, b.update(j, id_real(top(a, l, j) as nat)), g, (n - 1) as nat);
    }
}

/// All of the first `k` places are filled exactly when the count is `k`.
pub proof fn lemma_filled_bound(mask: nat, b: Tensor, k: nat)
    ensures
        filled_upto(mask, b, k) <= k,
        filled_upto(mask, b, k) == k ==> forall|j: int|
            0 <= j < k ==> #[trigger] b[j] != id_real(mask),
        filled_upto(mask, b, k) < k ==> exists|j: int|
            0 <= j < k && #[trigger] b[j] == id_real(mask),
    decreases k,
{
    reveal_with_fuel(filled_upto, 2);
    if k > 0 {
        lemma_filled_bound(mask, b, (k - 1) as nat);
        if filled_upto(mask, b, k) < k && b[k - 1] != id_real(mask) {
            let j = choose|j: int| 0 <= j < k - 1 && #[trigger] b[j] == id_real(mask);
            assert(0 <= j < k && b[j] == id_real(mask));
        }
    }
}

/// Filling one masked place adds one.
proof fn lemma_filled_update(mask: nat, b: Tensor, j: int, v: real, k: nat)
    requires
        0 <= j < b.len(),
        k <= b.len(),
        b[j] == id_real(mask),
        v != id_real(mask),
    ensures
        filled_upto(mask, b.update(j, v), k) == filled_upto(mask, b, k) + if j < k {
            1nat
        } else {
            0nat
        },
    decreases k,
{
    reveal_with_fuel(filled_upto, 2);
    if k > 0 {
        lemma_filled_update(mask, b, j, v, (k - 1) as nat);
    }
}

proof fn lemma_goal_bound(schedule: Seq<nat>, f: nat, k: nat, cap: nat)
    requires
        k <= schedule.len(),
        forall|i: int| 0 <= i < schedule.len() ==> #[trigger] schedule[i] <= cap,
    ensures
        goal_upto(schedule, f, k) <= cap,
    decreases k,
{
    reveal_with_fuel(goal_upto, 2);
    if k > 0 {
        lemma_goal_bound(schedule, f, (k - 1) as nat, cap);
    }
}

/// With entry `i - 1` of the schedule reached, the goal is at least entry `i`.
pub proof fn lemma_goal_reaches(schedule: Seq<nat>, f: nat, i: nat, k: nat)
    requires
        i < k <= schedule.len(),
        i == 0 || schedule[i - 1] <= f,
    ensures
        goal_upto(schedule, f, k) >= schedule[i as int],
    decreases k,
{
    reveal_with_fuel(goal_upto, 2);
    if k - 1 > i {
        lemma_goal_reaches(schedule, f, i, (k - 1) as nat);
    }
}

proof fn lemma_top_upto(a: UnmaskAttrs, l: Tensor, j: int, k: nat)
    ensures
        ({
            let t = top_upto(a, l, j, k);
            &&& -1 <= t < k
            &&& t < 0 ==> k == 0 || (k == 1 && a.mask == 0)
            &&& t >= 0 ==> t != a.mask && forall|y: int|
                0 <= y < k && y != a.mask ==> #[trigger] logit(a, l, j, y) <= logit(a, l, j, t)
        }),
    decreases k,
{
    reveal_with_fuel(top_upto, 2);
    if k > 0 {
        lemma_top_upto(a, l, j, (k - 1) as nat);
    }
}

/// `top` gives a top token of the place (`is_top`).
pub proof fn lemma_top(a: UnmaskAttrs, l: Tensor, j: int)
    requires
        unmask_wf(a),
    ensures
        top(a, l, j) >= 0,
        is_top(a, l, j, top(a, l, j) as nat),
{
    reveal(unmask_wf);
    reveal(is_top);
    lemma_top_upto(a, l, j, a.vocab);
}

proof fn lemma_next(a: UnmaskAttrs, l: Tensor, b: Tensor, k: nat)
    ensures
        ({
            let n = next_upto(a, l, b, k);
            &&& -1 <= n < k
            &&& n >= 0 ==> b[n] == id_real(a.mask)
            &&& n < 0 ==> forall|j: int| 0 <= j < k ==> #[trigger] b[j] != id_real(a.mask)
        }),
    decreases k,
{
    reveal_with_fuel(next_upto, 2);
    if k > 0 {
        lemma_next(a, l, b, (k - 1) as nat);
    }
}

/// Filling from `b`, itself a filling of `cur`, gives a filling of `cur` that reaches the goal.
proof fn lemma_fill(a: UnmaskAttrs, l: Tensor, cur: Tensor, b: Tensor, g: nat, n: nat)
    requires
        unmask_wf(a),
        cur.len() == a.block,
        fills(a, l, cur, b),
        g <= a.block,
        filled(a.mask, b) + n >= g,
    ensures
        fills(a, l, cur, fill(a, l, b, g, n)),
        filled(a.mask, fill(a, l, b, g, n)) >= g,
    decreases n,
{
    reveal(fills);
    reveal(place_ok);
    reveal(is_top);
    if n > 0 && filled(a.mask, b) < g {
        let j = next_upto(a, l, b, a.block);
        lemma_filled_bound(a.mask, b, a.block);
        lemma_next(a, l, b, a.block);
        lemma_top(a, l, j);
        let x = top(a, l, j) as nat;
        let b2 = b.update(j, id_real(x));
        lemma_id_real_injective(x, a.mask);
        lemma_filled_update(a.mask, b, j, id_real(x), a.block);
        assert forall|i: int| 0 <= i < a.block implies #[trigger] place_ok(a, l, cur, b2, i) by {
            assert(place_ok(a, l, cur, b, i));
            if i == j {
                assert(is_top(a, l, j, x) && b2[j] == id_real(x));
            }
        }
        lemma_fill(a, l, cur, b2, g, (n - 1) as nat);
    }
}

/// The facts of `unmask_facts` hold for the exact value.
pub proof fn lemma_unmask_facts(a: UnmaskAttrs, logits: Tensor, ids: Tensor, t: Tensor)
    requires
        unmask_wf(a),
        unmask_exact(a, logits, ids) == Some(t),
    ensures
        unmask_facts(a, logits, ids, t),
{
    reveal(unmask_wf);
    reveal(unmask_ins_ok);
    let cur = block_of(a, ids);
    let g = goal(a.schedule, filled(a.mask, cur));
    assert forall|i: int| 0 <= i < a.schedule.len() implies #[trigger] a.schedule[i] <= a.block by {
        assert(a.schedule[i] <= a.schedule[a.schedule.len() - 1]);
    }
    lemma_goal_bound(a.schedule, filled(a.mask, cur), a.schedule.len(), a.block);
    assert(fills(a, logits, cur, cur)) by {
        reveal(fills);
        reveal(place_ok);
    }
    lemma_fill(a, logits, cur, cur, g, a.block);
}

} // verus!
