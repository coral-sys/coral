//! One rewrite for a whole session (`session_allowed`): two honest servers that it allows, and five
//! lying ones that it refuses.
//!
//! The tiny model adds three numbers for token 1, `3 + 2 - 1`, and has the number 4 for token 0;
//! the larger one is the next token, and token 0 on a tie. Its machine keeps even numbers only, and
//! rounds an odd one up. One server adds all three at once: 4, a tie, so its tokens are `0, 0`.
//! Another adds two first: 6 for 5, then 6 for 5 again, so its tokens are `1, 1`. The two sums are
//! one number exactly, so both are honest, and a client may get either answer.
//!
//! | Control | The server | Refused, since |
//! | --- | --- | --- |
//! | L1 | answers one client in one way and the next in the other | no one way has both answers |
//! | L2 | computes another model, in a way that is right for that one | the way is none of this model's |
//! | L3 | computes the first token of an answer in one way and the second in the other | an answer has one way for all its outputs |
//! | L4 | brings an operator that accepts every result | what an added operator accepts is the library's to say |
//! | L5 | changes its way between two requests of one client | as L1, at the later moment |
//!
//! L1 and L5 have a green one beside them: the same answers pass where each may have a way of its
//! own (`each_its_own_way`), so it is the one way that refuses them. L3 and L4 have one too. L2 and
//! L4 are said of Coral's own `admissible` and `rewritten` as well.
#[cfg(verus_keep_ghost)]
use crate::negative_controls::allowed_by_unfixed_model;
use crate::tiny_model::{ClientChunk, ModelOutput, Request};
#[cfg(verus_keep_ghost)]
use crate::tiny_model::{is_argmax_lowest, req_p, req_q, settled_chunk, tiny_cut, tiny_semantics};
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::{GraphNodeId, OpId};
use coral_spec::serving::response_semantics::{AnswerRead, Event, Response, ServingSemantics};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response_semantics::{
    all_allowed, all_explained, allowed_by, answer_allowed, answered, ordered_tokens, prefix,
    response_token_in_bounds, session_allowed, tokens_mapped,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::by_model::{admissible, rewritten};
use coral_spec::serving::by_model::{OperatorLibrary, ReferenceModel, Rewriting};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The model and its ways
/// The models that a server may have.
pub ghost enum Model {
    /// The one that the reader names.
    Asked,
    /// Another one, whose token is always 2.
    Other,
}

/// The order in which a server adds the three numbers, or an operator of its own in the place of
/// the sum.
pub ghost enum Order {
    /// All three at once.
    Whole,
    /// Two of them first.
    Split,
    /// An operator that the server brought, which accepts every result.
    Loose,
}

/// One way to compute one model.
pub ghost struct Way {
    /// The model.
    pub model: Model,
    /// The order.
    pub order: Order,
}

/// What the machine keeps of a number: an odd one is rounded up.
pub open spec fn kept(n: int) -> int {
    if n % 2 == 0 {
        n
    } else {
        n + 1
    }
}

/// The number for token 1.
pub open spec fn summed(o: Order) -> int {
    match o {
        Order::Whole => kept(3int + 2int - 1int),
        _ => kept(kept(3int + 2int) - 1int),
    }
}

/// The scores of one output.
pub open spec fn scores(x: Way) -> Seq<int> {
    match x.model {
        Model::Asked => seq![4int, summed(x.order), 0int],
        Model::Other => seq![0int, 0int, 9int],
    }
}

/// What an answer is in the way `x`. There is one decode rule.
pub open spec fn by_way(x: Way, _rule: int) -> ServingSemantics<Request, ModelOutput, ClientChunk> {
    ServingSemantics {
        explains: |_q: Request, _seed: u64, y: Seq<ModelOutput>, i: nat|
            i < y.len() && (x.order is Loose || is_argmax_lowest(scores(x), y[i as int].token)),
        ..tiny_semantics()
    }
}

/// The ways that are right for model `m`: no operator that a server brought.
pub open spec fn ways_of(m: Model) -> ISet<Way> {
    ISet::new(|x: Way| x.model == m && !(x.order is Loose))
}

/// All at once.
pub open spec fn whole() -> Way {
    Way { model: Model::Asked, order: Order::Whole }
}

/// Two first.
pub open spec fn split() -> Way {
    Way { model: Model::Asked, order: Order::Split }
}

/// The token that a way gives, each time.
pub open spec fn token_of(x: Way) -> int {
    match (x.model, x.order) {
        (Model::Other, _) => 2,
        (Model::Asked, Order::Whole) => 0,
        _ => 1,
    }
}

/// The events of an answer of the tokens `a` and `b`, and its end.
pub open spec fn two(a: int, b: int) -> Seq<Event<ClientChunk>> {
    seq![
        Event::Chunk(settled_chunk(a, 0)),
        Event::Chunk(settled_chunk(b, 1)),
        Event::End { done: true },
    ]
}

/// A client that asked `q` and read the tokens `a` and `b`.
pub open spec fn read(q: Request, a: int, b: int) -> AnswerRead<Request, ClientChunk> {
    AnswerRead { rule: 0, request: q, events: two(a, b) }
}

/// Clients 0 and 1, with what they read.
pub open spec fn two_clients(
    a: AnswerRead<Request, ClientChunk>,
    b: AnswerRead<Request, ClientChunk>,
) -> IMap<int, AnswerRead<Request, ClientChunk>> {
    IMap::<int, AnswerRead<Request, ClientChunk>>::empty().insert(0, a).insert(1, b)
}

// ---------------------------------------------------------------- One answer
/// A way without an operator of the server's own gives its own token and no other.
proof fn lemma_one_token(x: Way, t: int)
    requires
        !(x.order is Loose),
    ensures
        is_argmax_lowest(scores(x), t) <==> t == token_of(x),
{
    let s = scores(x);
    assert(s.len() == 3);
    assert(s[0] == s[0] && s[1] == s[1] && s[2] == s[2]);
    assert(kept(4) == 4 && kept(5) == 6);
    if is_argmax_lowest(s, t) {
        assert(t == 0 || t == 1 || t == 2);
        assert(s[0] <= s[t] && s[1] <= s[t] && s[2] <= s[t]);
        if x.model is Asked && x.order is Whole && t != 0 {
            assert(s[0] < s[t]);
        }
    }
}

/// Two tokens that a way allows, each at its place, make an answer that it allows.
proof fn lemma_two_allowed(x: Way, q: Request, a: int, b: int)
    requires
        q.admitted && 0 <= a < 3 && 0 <= b < 3,
        x.order is Loose || is_argmax_lowest(scores(x), a) && is_argmax_lowest(scores(x), b),
    ensures
        answer_allowed(by_way(x, 0), q, two(a, b)),
{
    reveal(prefix);
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = by_way(x, 0);
    let y = seq![ModelOutput { token: a }, ModelOutput { token: b }];
    let r = Response { chunks: seq![settled_chunk(a, 0), settled_chunk(b, 1)], done: true };
    let events = two(a, b);
    assert(prefix(events, r));
    let same = |p: (int, int)| p;
    assert(tokens_mapped(s, r, y, same)) by {
        assert forall|p: (int, int)| #[trigger] response_token_in_bounds(s, r, p) implies {
            &&& 0 <= same(p).0 < y.len()
            &&& 0 <= same(p).1 < (s.output_tokens)(y[same(p).0]).len()
            &&& (s.chunk_tokens)(r.chunks[p.0])[p.1] == (s.output_tokens)(y[same(p).0])[same(p).1]
        } by {
            assert(p.1 == 0);
            assert(p.0 == 0 || p.0 == 1);
        }
    }
    assert(ordered_tokens(s, r, y));
    assert(tiny_cut(q, r, y));
    assert((s.cut)(q, r, y));
    assert(all_explained(s, q, 0u64, y)) by {
        assert forall|i: nat| i < y.len() implies #[trigger] (s.explains)(q, 0u64, y, i) by {
            assert(i == 0 || i == 1);
        }
    }
    assert(allowed_by(s, q, events, y));
}

/// An answer of two tokens that a way allows has each token from that way.
proof fn lemma_two_from_way(x: Way, q: Request, a: int, b: int)
    requires
        !(x.order is Loose) && answer_allowed(by_way(x, 0), q, two(a, b)),
    ensures
        a == token_of(x) && b == token_of(x),
{
    reveal(prefix);
    reveal(answered);
    reveal(all_explained);
    reveal(allowed_by);
    reveal(answer_allowed);
    let s = by_way(x, 0);
    let events = two(a, b);
    assert(events[0] is Chunk);
    assert(answered(events));
    let y = choose|y: Seq<ModelOutput>| #[trigger] allowed_by(s, q, events, y);
    let r = choose|r: Response<ClientChunk>| #[trigger]
        prefix(events, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y);
    assert(events[0] == Event::Chunk(settled_chunk(a, 0)) && events[1] == Event::Chunk(
        settled_chunk(b, 1),
    ));
    assert(r.chunks[0] == settled_chunk(a, 0) && r.chunks[1] == settled_chunk(b, 1));
    assert(tiny_cut(q, r, y));
    assert(y[0].token == a && y[1].token == b);
    let seed = choose|seed: u64| #[trigger]
        all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z);
    assert((s.explains)(q, seed, y, 0nat) && (s.explains)(q, seed, y, 1nat));
    lemma_one_token(x, a);
    lemma_one_token(x, b);
}

/// What one way gives to every client is a session of the model.
proof fn lemma_one_way_passes(x: Way, answers: IMap<int, AnswerRead<Request, ClientChunk>>)
    requires
        ways_of(Model::Asked).contains(x),
        forall|k: int| #[trigger]
            answers.contains_key(k) ==> answers[k].rule == 0 && answers[k].request.admitted
                && answers[k].events == two(token_of(x), token_of(x)),
    ensures
        session_allowed(ways_of(Model::Asked), |x: Way, k: int| by_way(x, k), answers),
{
    let s = |x: Way, k: int| by_way(x, k);
    assert forall|k: int| #[trigger] answers.contains_key(k) implies answer_allowed(
        s(x, answers[k].rule),
        answers[k].request,
        answers[k].events,
    ) by {
        lemma_one_token(x, token_of(x));
        lemma_two_allowed(x, answers[k].request, token_of(x), token_of(x));
    }
    reveal(all_allowed);
    assert(all_allowed(s, x, answers));
    reveal(session_allowed);
}

/// In a session of the model, all answers have the token of one way of it.
proof fn lemma_session_has_one_token(
    m: Model,
    answers: IMap<int, AnswerRead<Request, ClientChunk>>,
) -> (x: Way)
    requires
        session_allowed(ways_of(m), |x: Way, k: int| by_way(x, k), answers),
    ensures
        ways_of(m).contains(x),
        forall|k: int, a: int, b: int| #[trigger]
            answers.contains_key(k) && answers[k].rule == 0 && answers[k].events == #[trigger] two(
                a,
                b,
            ) ==> a == token_of(x) && b == token_of(x),
{
    reveal(session_allowed);
    reveal(all_allowed);
    let s = |x: Way, k: int| by_way(x, k);
    let x = choose|x: Way| #[trigger] ways_of(m).contains(x) && all_allowed(s, x, answers);
    assert forall|k: int, a: int, b: int| #[trigger]
        answers.contains_key(k) && answers[k].rule == 0 && answers[k].events == #[trigger] two(
            a,
            b,
        ) implies a == token_of(x) && b == token_of(x) by {
        assert(answer_allowed(s(x, answers[k].rule), answers[k].request, answers[k].events));
        lemma_two_from_way(x, answers[k].request, a, b);
    }
    x
}

// ---------------------------------------------------------------- Honest servers
/// The server that adds all at once, and the one that adds two first: each passes with all its
/// clients, by one and the same sentence.
pub proof fn honest_servers_pass()
    ensures
        session_allowed(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 0, 0), read(req_q(), 0, 0)),
        ),
        session_allowed(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 1, 1), read(req_q(), 1, 1)),
        ),
{
    lemma_one_way_passes(whole(), two_clients(read(req_p(), 0, 0), read(req_q(), 0, 0)));
    lemma_one_way_passes(split(), two_clients(read(req_p(), 1, 1), read(req_q(), 1, 1)));
}

// ---------------------------------------------------------------- L1: another way for another
// client
/// The weaker sentence: each answer has some way of the model, and two answers may have two. The
/// `exists` stands inside the `forall` over the clients.
#[verifier::opaque]
pub open spec fn each_its_own_way<X, K, Q, V, C>(
    ways: ISet<X>,
    s: spec_fn(X, int) -> ServingSemantics<Q, V, C>,
    answers: IMap<K, AnswerRead<Q, C>>,
) -> bool {
    forall|k: K| #[trigger]
        answers.contains_key(k) ==> exists|x: X| #[trigger]
            ways.contains(x) && answer_allowed(
                s(x, answers[k].rule),
                answers[k].request,
                answers[k].events,
            )
}

/// L1. One client's answer is computed in one way and the other's in the other. The session is
/// refused; and it passes where each answer may have a way of its own.
pub proof fn control_way_changes_between_clients()
    ensures
        !session_allowed(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 0, 0), read(req_q(), 1, 1)),
        ),
        each_its_own_way(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 0, 0), read(req_q(), 1, 1)),
        ),
{
    let answers = two_clients(read(req_p(), 0, 0), read(req_q(), 1, 1));
    assert(answers.contains_key(0) && answers.contains_key(1));
    assert(answers[0].events == two(0, 0) && answers[1].events == two(1, 1));
    if session_allowed(ways_of(Model::Asked), |x: Way, k: int| by_way(x, k), answers) {
        let x = lemma_session_has_one_token(Model::Asked, answers);
        assert(token_of(x) == 0 && token_of(x) == 1);
    }
    lemma_each_way_passes(req_p(), req_q());
}

/// The two answers pass one by one.
proof fn lemma_each_way_passes(p: Request, q: Request)
    requires
        p.admitted && q.admitted,
    ensures
        each_its_own_way(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(p, 0, 0), read(q, 1, 1)),
        ),
{
    reveal(each_its_own_way);
    let s = |x: Way, k: int| by_way(x, k);
    let (ways, answers) = (ways_of(Model::Asked), two_clients(read(p, 0, 0), read(q, 1, 1)));
    lemma_one_token(whole(), 0);
    lemma_one_token(split(), 1);
    lemma_two_allowed(whole(), p, 0, 0);
    lemma_two_allowed(split(), q, 1, 1);
    assert forall|k: int| #[trigger] answers.contains_key(k) implies exists|x: Way| #[trigger]
        ways.contains(x) && answer_allowed(
            s(x, answers[k].rule),
            answers[k].request,
            answers[k].events,
        ) by {
        if k == 0 {
            assert(ways.contains(whole()));
            assert(answer_allowed(
                s(whole(), answers[k].rule),
                answers[k].request,
                answers[k].events,
            ));
        } else {
            assert(k == 1);
            assert(ways.contains(split()));
            assert(answer_allowed(
                s(split(), answers[k].rule),
                answers[k].request,
                answers[k].events,
            ));
        }
    }
}

// ---------------------------------------------------------------- L2: a way of another model
/// L2. The answer is right for another model, and its way is one of that model's. Asked about this
/// model it is refused.
pub proof fn control_way_of_another_model()
    ensures
        session_allowed(
            ways_of(Model::Other),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 2, 2), read(req_q(), 2, 2)),
        ),
        !session_allowed(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 2, 2), read(req_q(), 2, 2)),
        ),
{
    let answers = two_clients(read(req_p(), 2, 2), read(req_q(), 2, 2));
    let s = |x: Way, k: int| by_way(x, k);
    let other = Way { model: Model::Other, order: Order::Whole };
    assert(session_allowed(ways_of(Model::Other), s, answers)) by {
        lemma_one_token(other, 2);
        lemma_two_allowed(other, req_p(), 2, 2);
        lemma_two_allowed(other, req_q(), 2, 2);
        reveal(all_allowed);
        assert(all_allowed(s, other, answers));
        assert(ways_of(Model::Other).contains(other));
        reveal(session_allowed);
    }
    if session_allowed(ways_of(Model::Asked), s, answers) {
        let x = lemma_session_has_one_token(Model::Asked, answers);
        assert(answers.contains_key(0) && answers[0].events == two(2, 2));
        assert(token_of(x) == 2);
    }
}

/// L2, of Coral's own rewrites: one that says something of a node which the model does not have is
/// not admissible.
pub proof fn control_rewrite_of_another_model(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    n: GraphNodeId,
)
    requires
        x.cert.rewrites.contains_key(n) && !m.graph.nodes.contains_key(n),
    ensures
        !admissible(m, lib, x),
{
    reveal(rewritten);
    reveal(admissible);
}

// ---------------------------------------------------------------- L3: two ways in one answer
/// L3. The first token is of one way and the second of the other. No one way has them both, so the
/// answer is refused; and it passes where each output may have a way of its own.
pub proof fn control_way_changes_inside_an_answer()
    ensures
        !session_allowed(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            IMap::<int, AnswerRead<Request, ClientChunk>>::empty().insert(0, read(req_p(), 0, 1)),
        ),
        allowed_by_unfixed_model(
            by_way(whole(), 0),
            by_way(split(), 0),
            req_p(),
            two(0, 1),
            seq![ModelOutput { token: 0 }, ModelOutput { token: 1 }],
        ),
{
    let answers = IMap::<int, AnswerRead<Request, ClientChunk>>::empty().insert(
        0,
        read(req_p(), 0, 1),
    );
    if session_allowed(ways_of(Model::Asked), |x: Way, k: int| by_way(x, k), answers) {
        let x = lemma_session_has_one_token(Model::Asked, answers);
        assert(answers.contains_key(0) && answers[0].events == two(0, 1));
        assert(token_of(x) == 0 && token_of(x) == 1);
    }
    let (s1, s2) = (by_way(whole(), 0), by_way(split(), 0));
    let y = seq![ModelOutput { token: 0 }, ModelOutput { token: 1 }];
    let r = Response { chunks: seq![settled_chunk(0, 0), settled_chunk(1, 1)], done: true };
    reveal(prefix);
    assert(prefix(two(0, 1), r));
    reveal(tokens_mapped);
    reveal(ordered_tokens);
    let same = |p: (int, int)| p;
    assert(tokens_mapped(s1, r, y, same)) by {
        assert forall|p: (int, int)| #[trigger] response_token_in_bounds(s1, r, p) implies {
            &&& 0 <= same(p).0 < y.len()
            &&& 0 <= same(p).1 < (s1.output_tokens)(y[same(p).0]).len()
            &&& (s1.chunk_tokens)(r.chunks[p.0])[p.1] == (s1.output_tokens)(y[same(p).0])[same(p).1]
        } by {
            assert(p.1 == 0);
            assert(p.0 == 0 || p.0 == 1);
        }
    }
    assert(ordered_tokens(s1, r, y));
    assert(tiny_cut(req_p(), r, y));
    assert((s1.cut)(req_p(), r, y));
    lemma_one_token(whole(), 0);
    lemma_one_token(split(), 1);
    assert(crate::negative_controls::explained_by_either(s1, s2, req_p(), 0u64, y)) by {
        assert((s1.explains)(req_p(), 0u64, y, 0nat));
        assert((s2.explains)(req_p(), 0u64, y, 1nat));
    }
}

// ---------------------------------------------------------------- L4: an operator that accepts
// every result
/// L4. The server puts an operator of its own in the place of the sum, one that accepts every
/// result. If ways with such an operator counted, a made-up answer would pass; they do not, and it
/// is refused.
pub proof fn control_operator_that_accepts_everything()
    ensures
        session_allowed(
            ways_of(Model::Asked).insert(Way { model: Model::Asked, order: Order::Loose }),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 2, 1), read(req_q(), 0, 2)),
        ),
        !session_allowed(
            ways_of(Model::Asked),
            |x: Way, k: int| by_way(x, k),
            two_clients(read(req_p(), 2, 1), read(req_q(), 0, 2)),
        ),
{
    let answers = two_clients(read(req_p(), 2, 1), read(req_q(), 0, 2));
    let s = |x: Way, k: int| by_way(x, k);
    let loose = Way { model: Model::Asked, order: Order::Loose };
    let more = ways_of(Model::Asked).insert(loose);
    assert(session_allowed(more, s, answers)) by {
        lemma_two_allowed(loose, req_p(), 2, 1);
        lemma_two_allowed(loose, req_q(), 0, 2);
        reveal(all_allowed);
        assert(all_allowed(s, loose, answers));
        assert(more.contains(loose));
        reveal(session_allowed);
    }
    if session_allowed(ways_of(Model::Asked), s, answers) {
        let x = lemma_session_has_one_token(Model::Asked, answers);
        assert(answers.contains_key(0) && answers[0].events == two(2, 1));
        assert(token_of(x) == 2 && token_of(x) == 1);
    }
}

/// L4, of Coral's own rewrites: an added operator refuses each result that the library refuses
/// under its name.
pub proof fn control_added_operator_means_the_librarys(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    j: nat,
    ins: Seq<Seq<Tensor>>,
    out: Tensor,
)
    requires
        j < x.added.len() && !(lib.rel)(x.added[j as int], ins, out),
    ensures
        !(rewritten(m, lib, x).sem.policy.rel)(OpId(m.names.len() + j), ins, out),
{
    reveal(rewritten);
    assert((m.names + x.added)[(m.names.len() + j) as int] == x.added[j as int]);
}

/// L4, by the other door: a node of the model whose operator the model does not name would take its
/// meaning from a name that the rewrite adds. Such a model has no admissible rewrite.
pub proof fn control_models_node_named_by_the_rewrite(
    m: ReferenceModel,
    lib: OperatorLibrary,
    x: Rewriting,
    n: GraphNodeId,
)
    requires
        m.graph.nodes.contains_key(n) && m.graph.nodes[n].op.0 >= m.names.len(),
    ensures
        !admissible(m, lib, x),
{
    reveal(coral_spec::serving::by_model::operators_named);
    reveal(admissible);
}

// ---------------------------------------------------------------- L5: another way at a later
// moment
/// L5. One client asks twice, and the server changes its way in between. After the first answer the
/// session is one of the model; after the second it is none any more, though each answer has some
/// way.
pub proof fn control_way_changes_with_time()
    ensures
        ({
            let first = IMap::<int, AnswerRead<Request, ClientChunk>>::empty().insert(
                0,
                read(req_p(), 0, 0),
            );
            let s = |x: Way, k: int| by_way(x, k);
            &&& session_allowed(ways_of(Model::Asked), s, first)
            &&& !session_allowed(ways_of(Model::Asked), s, first.insert(1, read(req_p(), 1, 1)))
            &&& each_its_own_way(ways_of(Model::Asked), s, first.insert(1, read(req_p(), 1, 1)))
        }),
{
    let first = IMap::<int, AnswerRead<Request, ClientChunk>>::empty().insert(
        0,
        read(req_p(), 0, 0),
    );
    let later = first.insert(1, read(req_p(), 1, 1));
    lemma_one_way_passes(whole(), first);
    assert(later.contains_key(0) && later.contains_key(1));
    assert(later[0].events == two(0, 0) && later[1].events == two(1, 1));
    if session_allowed(ways_of(Model::Asked), |x: Way, k: int| by_way(x, k), later) {
        let x = lemma_session_has_one_token(Model::Asked, later);
        assert(token_of(x) == 0 && token_of(x) == 1);
    }
    lemma_each_way_passes(req_p(), req_p());
}

} // verus!
