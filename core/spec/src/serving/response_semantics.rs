//! Pure generic serving specification: client-visible stream events, logical responses,
//! semantic interpretations, and the `allowed_by` / `answer_allowed` / `session_allowed`
//! predicates.
//!
//! Depends only on `vstd`; zero imports from graph, release, request, runtime, planner,
//! hardware, or operator modules.
use vstd::prelude::*;

mod event {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// One client-visible event in a response stream.
pub ghost enum Event<C> {
    /// One client chunk.
    Chunk(C),
    /// End of stream.
    End {
        /// What the server says: whether it calls the response finished. It does not say why the
        /// response ended (`Response::done`).
        done: bool,
    },
}

} // verus!
}

pub use event::Event;

verus! {

/// A whole logical response: its chunks in order, and whether the server calls it finished.
pub ghost struct Response<C> {
    /// The chunks of the response, in order.
    pub chunks: Seq<C>,
    /// What the server says: whether it calls the response finished. Why it ended is not said here.
    /// Which value is allowed with which outputs is for `ServingSemantics::cut` to say, and an end
    /// with `true` counts as an answer also where there is no chunk (`answered`).
    pub done: bool,
}

/// Semantic interpretation parameterized by request `Q`, model output `V`, and client chunk `C`.
#[verifier::reject_recursive_types(Q)]
#[verifier::reject_recursive_types(V)]
#[verifier::reject_recursive_types(C)]
pub ghost struct ServingSemantics<Q, V, C> {
    /// Whether the request is admitted.
    pub admits: spec_fn(Q) -> bool,
    /// Whether a model output value is valid.
    pub valid: spec_fn(V) -> bool,
    /// Optional caller-pinned seed for the request.
    pub seed: spec_fn(Q) -> Option<u64>,
    /// Whether output `i` of `y` is explained for request `q` under `seed`.
    pub explains: spec_fn(Q, u64, Seq<V>, nat) -> bool,
    /// Whether response `r` is an allowed cut of outputs `y` for request `q`.
    pub cut: spec_fn(Q, Response<C>, Seq<V>) -> bool,
    /// Token projection of a model output.
    pub output_tokens: spec_fn(V) -> Seq<int>,
    /// Token projection of a client chunk.
    pub chunk_tokens: spec_fn(C) -> Seq<int>,
}

/// Observed `events` are a prefix of `r`: each chunk at index `i` equals `r.chunks[i]` with
/// `i < r.chunks.len()`, and an `End` occurs only as the final event at index `r.chunks.len()`
/// with `done == r.done`. A response may have no observed end.
#[verifier::opaque]
pub open spec fn prefix<C>(events: Seq<Event<C>>, r: Response<C>) -> bool {
    forall|i: int|
        0 <= i < events.len() ==> match #[trigger] events[i] {
            Event::Chunk(c) => i < r.chunks.len() && c == r.chunks[i],
            Event::End { done } => i == r.chunks.len() && i == events.len() - 1 && done == r.done,
        }
}

/// True iff `events` contains a `Chunk(_)` or `End { done: true }`, even if a chunk has zero
/// tokens.
#[verifier::opaque]
pub open spec fn answered<C>(events: Seq<Event<C>>) -> bool {
    exists|i: int|
        0 <= i < events.len() && ((#[trigger] events[i]) is Chunk || events[i] matches Event::End {
            done: true,
        })
}

/// Lexicographic order on `(index, offset)` token positions.
pub open spec fn token_pos_before(a: (int, int), b: (int, int)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// True iff `pos` is an in-bounds `(chunk_index, token_offset)` in `r`.
pub open spec fn response_token_in_bounds<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    r: Response<C>,
    pos: (int, int),
) -> bool {
    0 <= pos.0 < r.chunks.len() && 0 <= pos.1 < (s.chunk_tokens)(r.chunks[pos.0]).len()
}

/// True iff `from` maps every response token position `(chunk, offset)` in `r` to an in-bounds
/// output token position `(output, offset)` in `y` with the same token value, strictly preserving
/// lexicographic order.
#[verifier::opaque]
pub open spec fn tokens_mapped<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    r: Response<C>,
    y: Seq<V>,
    from: spec_fn((int, int)) -> (int, int),
) -> bool {
    &&& forall|a: (int, int)| #[trigger]
        response_token_in_bounds(s, r, a) ==> {
            let src = from(a);
            &&& 0 <= src.0 < y.len()
            &&& 0 <= src.1 < (s.output_tokens)(y[src.0]).len()
            &&& (s.chunk_tokens)(r.chunks[a.0])[a.1] == (s.output_tokens)(y[src.0])[src.1]
        }
    &&& forall|a: (int, int), b: (int, int)| #[trigger]
        response_token_in_bounds(s, r, a) && #[trigger] response_token_in_bounds(s, r, b)
            && token_pos_before(a, b) ==> token_pos_before(from(a), from(b))
}

/// True iff there exists a strictly increasing map from each response token position
/// `(chunk, offset)` to an in-bounds output token position `(output, offset)` with equal token
/// value. No bijection is required; equal token values from distinct positions are legal.
#[verifier::opaque]
pub open spec fn ordered_tokens<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    r: Response<C>,
    y: Seq<V>,
) -> bool {
    exists|from: spec_fn((int, int)) -> (int, int)| #[trigger] tokens_mapped(s, r, y, from)
}

/// True iff every in-range output `y[i]` is explained for `q` under `seed`.
#[verifier::opaque]
pub open spec fn all_explained<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    seed: u64,
    y: Seq<V>,
) -> bool {
    forall|i: nat| i < y.len() ==> #[trigger] (s.explains)(q, seed, y, i)
}

/// True iff `observed` is allowed for request `q` with logical model outputs `y` under `s`.
#[verifier::opaque]
pub open spec fn allowed_by<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    observed: Seq<Event<C>>,
    y: Seq<V>,
) -> bool {
    &&& (s.admits)(q)
    &&& forall|i: int| 0 <= i < y.len() ==> (s.valid)(#[trigger] y[i])
    &&& exists|r: Response<C>| #[trigger]
        prefix(observed, r) && ordered_tokens(s, r, y) && (s.cut)(q, r, y)
    &&& exists|seed: u64| #[trigger]
        all_explained(s, q, seed, y) && ((s.seed)(q) matches Some(z) ==> seed == z)
}

/// True iff `observed` is a well-formed prefix of some response and, whenever answered, is
/// justified by some logical model output sequence `y` under `s`.
#[verifier::opaque]
pub open spec fn answer_allowed<Q, V, C>(
    s: ServingSemantics<Q, V, C>,
    q: Q,
    observed: Seq<Event<C>>,
) -> bool {
    &&& exists|r: Response<C>| #[trigger] prefix(observed, r)
    &&& answered(observed) ==> exists|y: Seq<V>| #[trigger] allowed_by(s, q, observed, y)
}

// ---------------------------------------------------------------- A whole session
/// What one client of a session asked and what it has read so far.
#[verifier::reject_recursive_types(Q)]
#[verifier::reject_recursive_types(C)]
pub ghost struct AnswerRead<Q, C> {
    /// The number of the decode rule that the request names.
    pub rule: int,
    /// The request.
    pub request: Q,
    /// The events that the client has read.
    pub events: Seq<Event<C>>,
}

/// Every answer of the session is allowed under `x`, one way to compute the model: `s(x, k)` is
/// what decode rule `k` means under it.
#[verifier::opaque]
pub open spec fn all_allowed<X, K, Q, V, C>(
    s: spec_fn(X, int) -> ServingSemantics<Q, V, C>,
    x: X,
    answers: IMap<K, AnswerRead<Q, C>>,
) -> bool {
    forall|k: K| #[trigger]
        answers.contains_key(k) ==> answer_allowed(
            s(x, answers[k].rule),
            answers[k].request,
            answers[k].events,
        )
}

/// **The answers of a session are those of one model**: some way `x` out of `ways` allows all of
/// them. The way is chosen once, before any client is named. So a server that computes one client's
/// answer in one way and the next one's in another is refused, although each of the two answers is
/// allowed by some way.
#[verifier::opaque]
pub open spec fn session_allowed<X, K, Q, V, C>(
    ways: ISet<X>,
    s: spec_fn(X, int) -> ServingSemantics<Q, V, C>,
    answers: IMap<K, AnswerRead<Q, C>>,
) -> bool {
    exists|x: X| #[trigger] ways.contains(x) && all_allowed(s, x, answers)
}

} // verus!
