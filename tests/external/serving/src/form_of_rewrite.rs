//! Why a session's rewrite has to be of a known form: with exact laws alone, and a tolerance for
//! each operator, a wrong token passes.
//!
//! The model gives token 0 the number 10 and token 1 the number 0; the larger one is the next
//! token, so the answer is `0, 0` and never `1, 1`. Each operator may miss its exact result by 1.
//! Each way below computes the 0 of token 1 with other operators, and each is exact:
//!
//! | Way | What it adds | Token 1 may get |
//! | --- | --- | --- |
//! | `Alone` | nothing | 1 at the most |
//! | `Chain { pairs }` | `pairs` times "times 2, times one half" | 1.5 more with each pair |
//! | `DownUp { by }` | two operators: "divided by `by`, times `by`" | `by + 1` more |
//! | `TwoParts` | the operator in two parts, `3` and `-3`, and their sum | 3 at the most |
//! | `OtherName` | the operator in one part, computed by another one with the same exact result, for which the reader accepts every result | anything |
//! | `Added { more }` | the two parts, and then so many further additions of a part that is 0 | 2 more with each |
//!
//! So over all exact ways the wrong token passes. A bound on how many operators are added does not
//! help, since `DownUp` adds two, as many as an honest split. What helps is their form: parts of
//! the same operator, and one that adds or joins them.
//!
//! The forms here are the example's own (`known_forms`). What ties them to Coral's `plain_splits`
//! stands at the end, said of its own rewrites: a law of its own is outside
//! (`control_free_law_is_not_plain`), and so is a part that another operator computes
//! (`control_part_of_another_name_is_not_plain`); that an operator which computes joins no parts is
//! `lemma_computing_join_is_not_plain` (coral-theorems).
#[cfg(verus_keep_ghost)]
use crate::one_rewrite::{read, two};
use crate::tiny_model::{ClientChunk, ModelOutput, Request};
#[cfg(verus_keep_ghost)]
use crate::tiny_model::{req_p, settled_chunk, tiny_cut, tiny_semantics};
use coral_spec::serving::response_semantics::{AnswerRead, Response, ServingSemantics};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    all_allowed, all_explained, allowed_by, answer_allowed, answered, ordered_tokens, prefix,
    response_token_in_bounds, session_allowed, tokens_mapped,
};
use coral_spec::model::graph::{GraphNodeId, PartitionOps};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::Event;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::{may_compute, parts_its_own, plain_at, plain_splits};
use coral_spec::serving::by_model::{OperatorLibrary, ReferenceModel, Rewriting, SplitForm};
use vstd::prelude::*;

verus! {

/// How a server computes the number of token 1.
pub ghost enum Form {
    /// By the model's own operator.
    Alone,
    /// And then so many times "times 2, times one half".
    Chain {
        /// How many times.
        pairs: nat,
    },
    /// And then "divided by `by`, times `by`".
    DownUp {
        /// The factor.
        by: nat,
    },
    /// By the operator in two parts, whose results are added.
    TwoParts,
    /// In one part, by an operator of another name with the same exact result. The reader has a
    /// measure for the model's operators and accepts every result of this one.
    OtherName,
    /// And then so many times a further part is added, whose exact number is 0.
    Added {
        /// How many times.
        more: nat,
    },
}

/// An operator's result may miss the exact one by 1.
pub open spec fn near(out: real, exact: real) -> bool {
    exact - 1real <= out && out <= exact + 1real
}

/// What `pairs` times "times 2, times one half" may make of `x`.
pub open spec fn chained(pairs: nat, x: real, out: real) -> bool
    decreases pairs,
{
    if pairs == 0 {
        out == x
    } else {
        exists|up: real, back: real| #[trigger]
            near(up, 2real * x) && #[trigger] near(back, up / 2real) && chained(
                (pairs - 1) as nat,
                back,
                out,
            )
    }
}

/// What `more` further additions may make of `x`.
pub open spec fn added_on(more: nat, x: real, out: real) -> bool
    decreases more,
{
    if more == 0 {
        out == x
    } else {
        exists|part: real, sum: real| #[trigger]
            near(part, 0real) && #[trigger] near(sum, x + part) && added_on(
                (more - 1) as nat,
                sum,
                out,
            )
    }
}

/// The 0 may be `x`, that divided by `by` may be `down`, and that times `by` may be `out`.
pub open spec fn down_and_up(by: nat, x: real, down: real, out: real) -> bool {
    near(x, 0real) && near(down, x / (by as real)) && near(out, down * (by as real))
}

/// A sum of the two parts.
pub open spec fn two_parts(out: real) -> bool {
    exists|a: real, b: real| #[trigger]
        near(a, 3real) && #[trigger] near(b, -3real) && near(out, a + b)
}

/// `out` is a number that token 1 may get in the way `f`. Its exact number is 0 in each of them.
pub open spec fn may_get(f: Form, out: real) -> bool {
    match f {
        Form::Alone => near(out, 0real),
        Form::Chain { pairs } => exists|x: real| #[trigger]
            near(x, 0real) && chained(pairs, x, out),
        Form::DownUp { by } => by >= 1 && exists|x: real, down: real| #[trigger]
            down_and_up(by, x, down, out),
        Form::TwoParts => two_parts(out),
        Form::OtherName => true,
        Form::Added { more } => exists|x: real| #[trigger] two_parts(x) && added_on(more, x, out),
    }
}

/// The token may come next: the 10 of token 0 stands, and token 1 is ahead of it or not.
pub open spec fn comes_next(f: Form, token: int) -> bool {
    exists|out: real| #[trigger]
        may_get(f, out) && (token == 1 && out > 10real || token == 0 && out <= 10real)
}

/// What an answer is in the way `f`.
pub open spec fn by_form(f: Form, _rule: int) -> ServingSemantics<
    Request,
    ModelOutput,
    ClientChunk,
> {
    ServingSemantics {
        explains: |_q: Request, _seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && comes_next(f, y[i as int].token),
        ..tiny_semantics()
    }
}

/// One client that read the tokens `a` and `b`.
pub open spec fn one_client(a: int, b: int) -> IMap<int, AnswerRead<Request, ClientChunk>> {
    IMap::<int, AnswerRead<Request, ClientChunk>>::empty().insert(0, read(req_p(), a, b))
}

/// The ways of a known form: the operator alone, or in parts that are added.
pub open spec fn known_forms() -> ISet<Form> {
    ISet::new(|f: Form| f is Alone || f is TwoParts)
}

/// The ways that add two operators at the most, whatever they are.
pub open spec fn two_at_most() -> ISet<Form> {
    ISet::new(
        |f: Form|
            f is Alone || f is TwoParts || f is DownUp || (f matches Form::Chain { pairs } && pairs
                <= 1),
    )
}

// ---------------------------------------------------------------- One answer
/// Two tokens that may each come next in the way `f` make a session of it.
proof fn lemma_passes(f: Form, forms: ISet<Form>, a: int, b: int)
    requires
        forms.contains(f) && 0 <= a < 3 && 0 <= b < 3 && comes_next(f, a) && comes_next(f, b),
    ensures
        session_allowed(forms, |f: Form, k: int| by_form(f, k), one_client(a, b)),
{
    let s = by_form(f, 0);
    let (y, q) = (seq![ModelOutput { token: a }, ModelOutput { token: b }], req_p());
    let r = Response { chunks: seq![settled_chunk(a, 0), settled_chunk(b, 1)], done: true };
    let events = two(a, b);
    assert(prefix(events, r)) by {
        reveal(prefix);
    }
    let same = |p: (int, int)| p;
    assert(ordered_tokens(s, r, y)) by {
        reveal(tokens_mapped);
        reveal(ordered_tokens);
        assert forall|p: (int, int)| #[trigger] response_token_in_bounds(s, r, p) implies {
            &&& 0 <= same(p).0 < y.len()
            &&& 0 <= same(p).1 < (s.output_tokens)(y[same(p).0]).len()
            &&& (s.chunk_tokens)(r.chunks[p.0])[p.1] == (s.output_tokens)(y[same(p).0])[same(p).1]
        } by {
            assert(p.1 == 0 && (p.0 == 0 || p.0 == 1));
        }
        assert(tokens_mapped(s, r, y, same));
    }
    assert(tiny_cut(q, r, y) && (s.cut)(q, r, y));
    assert(all_explained(s, q, 0u64, y)) by {
        reveal(all_explained);
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(q, 0u64, y, i) by {
            assert(i == 0 || i == 1);
        }
    }
    assert(allowed_by(s, q, events, y)) by {
        reveal(allowed_by);
    }
    let by = |f: Form, k: int| by_form(f, k);
    assert(answer_allowed(by(f, 0), q, events)) by {
        reveal(answer_allowed);
    }
    assert(all_allowed(by, f, one_client(a, b))) by {
        reveal(all_allowed);
    }
    reveal(session_allowed);
}

/// The first token of a session that is allowed may come next in one of its ways.
proof fn lemma_first_token(forms: ISet<Form>, a: int, b: int) -> (f: Form)
    requires
        session_allowed(forms, |f: Form, k: int| by_form(f, k), one_client(a, b)),
    ensures
        forms.contains(f) && comes_next(f, a),
{
    let by = |f: Form, k: int| by_form(f, k);
    reveal(session_allowed);
    reveal(all_allowed);
    let f = choose|f: Form| #[trigger] forms.contains(f) && all_allowed(by, f, one_client(a, b));
    let (s, q, events) = (by_form(f, 0), req_p(), two(a, b));
    assert(one_client(a, b).contains_key(0));
    assert(answer_allowed(by(f, 0), q, events));
    reveal(answer_allowed);
    assert(answered(events)) by {
        reveal(answered);
        assert(events[0] is Chunk);
    }
    let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, q, events, y);
    reveal(allowed_by);
    let r = choose|r: Response<ClientChunk>| #[trigger]
        prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y);
    reveal(prefix);
    assert(events[0] == Event::Chunk(settled_chunk(a, 0)));
    assert(r.chunks[0] == settled_chunk(a, 0) && tiny_cut(q, r, y));
    let seed = choose|seed: u64| #[trigger]
        all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z);
    reveal(all_explained);
    assert((s.explains)(q, seed, y, 0nat));
    f
}

// ---------------------------------------------------------------- What each form may give
/// Each pair may add one and a half.
proof fn lemma_chain_climbs(pairs: nat, x: real)
    ensures
        chained(pairs, x, x + 1.5real * (pairs as real)),
    decreases pairs,
{
    if pairs > 0 {
        let (up, back) = (2real * x + 1real, x + 1.5real);
        lemma_chain_climbs((pairs - 1) as nat, back);
        assert((pairs - 1) as nat as real == pairs as real - 1real);
        assert(back + 1.5real * (pairs as real - 1real) == x + 1.5real * (pairs as real))
            by (nonlinear_arith)
            requires
                back == x + 1.5real,
        ;
        assert(near(up, 2real * x) && near(back, up / 2real));
    }
}

/// A chain of seven pairs may put token 1 ahead.
proof fn lemma_chain_wins()
    ensures
        comes_next(Form::Chain { pairs: 7 }, 1),
{
    lemma_chain_climbs(7, 0real);
    let out = 0real + 1.5real * (7nat as real);
    assert(near(0real, 0real));
    assert(may_get(Form::Chain { pairs: 7 }, out));
    assert(out > 10real);
}

/// The two steps give a number that the way may give. Over variables: numbers written out are
/// folded, and the solver then finds no step to name.
proof fn lemma_down_and_up(by: nat, x: real, down: real, out: real)
    requires
        by >= 1 && down_and_up(by, x, down, out),
    ensures
        may_get(Form::DownUp { by }, out),
{
    let f = Form::DownUp { by };
    assert(f matches Form::DownUp { by: b } && down_and_up(b, x, down, out));
}

/// So may two operators alone.
proof fn lemma_down_up_wins()
    ensures
        comes_next(Form::DownUp { by: 100 }, 1),
{
    let by = 100nat;
    assert(by as real == 100real);
    assert(0real / (by as real) == 0real && 1real * (by as real) == 100real) by (nonlinear_arith)
        requires
            by as real == 100real,
    ;
    assert(down_and_up(by, 0real, 1real, 100real));
    lemma_down_and_up(by, 0real, 1real, 100real);
    assert(may_get(Form::DownUp { by: 100 }, 100real));
}

/// Each further addition may add two.
proof fn lemma_added_climbs(more: nat, x: real)
    ensures
        added_on(more, x, x + 2real * (more as real)),
    decreases more,
{
    if more > 0 {
        let sum = x + 2real;
        lemma_added_climbs((more - 1) as nat, sum);
        assert((more - 1) as nat as real == more as real - 1real);
        assert(sum + 2real * (more as real - 1real) == x + 2real * (more as real))
            by (nonlinear_arith)
            requires
                sum == x + 2real,
        ;
        assert(near(1real, 0real) && near(sum, x + 1real));
    }
}

/// So may six further additions behind an honest sum of two parts.
proof fn lemma_added_wins()
    ensures
        comes_next(Form::Added { more: 6 }, 1),
{
    assert(near(3real, 3real) && near(-3real, -3real) && near(0real, 3real + -3real));
    assert(two_parts(0real));
    lemma_added_climbs(6, 0real);
    let out = 0real + 2real * (6nat as real);
    assert(may_get(Form::Added { more: 6 }, out));
}

/// In a known form it never is.
proof fn lemma_known_form_holds(f: Form)
    requires
        known_forms().contains(f),
    ensures
        !comes_next(f, 1),
{
}

// ---------------------------------------------------------------- Many roundings, or two
/// **A wrong token by many roundings, or by two.** The answer `1, 1` is wrong for this model. Over
/// all exact ways it passes, by the chain; over the ways that add two operators at the most it
/// passes too; over those of a known form it is refused.
pub proof fn control_wrong_token_by_added_roundings()
    ensures
        session_allowed(ISet::<Form>::full(), |f: Form, k: int| by_form(f, k), one_client(1, 1)),
        session_allowed(
            ISet::<Form>::empty().insert(Form::Chain { pairs: 7 }),
            |f: Form, k: int| by_form(f, k),
            one_client(1, 1),
        ),
        session_allowed(two_at_most(), |f: Form, k: int| by_form(f, k), one_client(1, 1)),
        !session_allowed(known_forms(), |f: Form, k: int| by_form(f, k), one_client(1, 1)),
{
    let (chain, short) = (Form::Chain { pairs: 7 }, Form::DownUp { by: 100 });
    lemma_chain_wins();
    lemma_down_up_wins();
    lemma_passes(chain, ISet::full(), 1, 1);
    lemma_passes(chain, ISet::<Form>::empty().insert(chain), 1, 1);
    lemma_passes(short, two_at_most(), 1, 1);
    if session_allowed(known_forms(), |f: Form, k: int| by_form(f, k), one_client(1, 1)) {
        let f = lemma_first_token(known_forms(), 1, 1);
        lemma_known_form_holds(f);
    }
}

/// **The same by sums.** An honest sum of two parts, and then six further additions of a part that
/// is exactly 0: the wrong token passes over all exact ways, by this one. A known form has one
/// operator that adds, so it is refused there.
pub proof fn control_wrong_token_by_further_additions()
    ensures
        session_allowed(
            ISet::<Form>::empty().insert(Form::Added { more: 6 }),
            |f: Form, k: int| by_form(f, k),
            one_client(1, 1),
        ),
        !known_forms().contains(Form::Added { more: 6 }),
        !session_allowed(known_forms(), |f: Form, k: int| by_form(f, k), one_client(1, 1)),
{
    let long = Form::Added { more: 6 };
    lemma_added_wins();
    lemma_passes(long, ISet::<Form>::empty().insert(long), 1, 1);
    control_wrong_token_by_added_roundings();
}

/// The ways whose parts are joined or added as in a known form, with nothing asked of who computes
/// them.
pub open spec fn any_part() -> ISet<Form> {
    ISet::new(|f: Form| f is Alone || f is TwoParts || f is OtherName)
}

/// **A part of another name.** The operator of token 1 is computed whole, in one part, by another
/// operator that is as exact and that the reader judges loosely. Where nothing is asked of the
/// parts the wrong token passes; where a part has to be the model's own operator it is refused.
pub proof fn control_part_of_another_name()
    ensures
        session_allowed(any_part(), |f: Form, k: int| by_form(f, k), one_client(1, 1)),
        !session_allowed(known_forms(), |f: Form, k: int| by_form(f, k), one_client(1, 1)),
{
    assert(may_get(Form::OtherName, 11real));
    assert(comes_next(Form::OtherName, 1));
    lemma_passes(Form::OtherName, any_part(), 1, 1);
    control_wrong_token_by_added_roundings();
}

/// Of Coral's own rewrites: a split with a part that is computed by another operator, which the
/// reader does not let stand for the model's own, is none of the plain ones.
pub proof fn control_part_of_another_name_is_not_plain(
    m: ReferenceModel,
    lib: OperatorLibrary,
    form: SplitForm,
    x: Rewriting,
    n: GraphNodeId,
    po: PartitionOps,
    k: int,
)
    requires
        x.cert.rewrites.contains_key(n) && x.cert.rewrites[n] is Partition,
        (x.laws.partition)(
            m.graph.nodes[n].op,
            x.cert.rewrites[n]->Partition_axis,
            x.cert.rewrites[n]->Partition_extent,
            x.cert.rewrites[n]->Partition_parts,
        ) == Some(po),
        0 <= k < po.parts.len() && !may_compute(
            m.names + x.added,
            form,
            m.graph.nodes[n].op,
            po.parts[k],
        ),
    ensures
        !plain_splits(m, lib, form).contains(x),
{
    reveal(plain_splits);
    reveal(plain_at);
    reveal(parts_its_own);
}

/// Of Coral's own rewrites: one that puts a law's own nodes in the place of a node is none of the
/// plain ones, and it could not hold a chain otherwise: a split has one operator that puts its
/// parts together.
pub proof fn control_free_law_is_not_plain(
    m: ReferenceModel,
    lib: OperatorLibrary,
    form: SplitForm,
    x: Rewriting,
    n: GraphNodeId,
)
    requires
        x.cert.rewrites.contains_key(n) && x.cert.rewrites[n] is ProvedLaw,
    ensures
        !plain_splits(m, lib, form).contains(x),
{
    reveal(plain_splits);
    reveal(plain_at);
}

/// The honest server that has the operator in two parts passes over the known forms, by a way of
/// its own.
pub proof fn honest_split_passes()
    ensures
        session_allowed(known_forms(), |f: Form, k: int| by_form(f, k), one_client(0, 0)),
        session_allowed(
            ISet::<Form>::empty().insert(Form::TwoParts),
            |f: Form, k: int| by_form(f, k),
            one_client(0, 0),
        ),
{
    assert(near(3real, 3real) && near(-3real, -3real) && near(0real, 3real + -3real));
    assert(may_get(Form::TwoParts, 0real));
    assert(comes_next(Form::TwoParts, 0));
    lemma_passes(Form::TwoParts, known_forms(), 0, 0);
    lemma_passes(Form::TwoParts, ISet::<Form>::empty().insert(Form::TwoParts), 0, 0);
}

} // verus!
