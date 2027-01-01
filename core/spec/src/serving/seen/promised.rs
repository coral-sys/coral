//! **A kernel promises a number for each token that it gives** (`sources_promised`), read off a
//! contract term by term, as the premises of the claim's theorem ask it.
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
use crate::execution::memory::{ParamId, WordKind};
#[cfg(verus_keep_ghost)]
use crate::execution::memory::View;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::serving::seen::joins::is_source;
#[cfg(verus_keep_ghost)]
use crate::serving::seen::TokenSources;
use vstd::prelude::*;

verus! {

/// **View `v` reads whole words of kind `k`, and each of them is a number.** `coral-plan-ir`'s
/// `lemma_format_of` gives the last clause for an integer format.
#[verifier::opaque]
pub open spec fn word_view(cx: CodecEnv, args: Args, v: View, k: WordKind) -> bool {
    &&& forall|b: Seq<u8>|
        b.len() == word_width(k) ==> #[trigger] (cx.decode)(v.codec, 0, seq![b]) is Finite
    &&& v.cells.len() == 1 && v.cells[0].dtype.width == word_width(k)
    &&& forall|pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) matches Some(l) ==> l == 0
}

/// `by` for each item: the only term is the point's first coordinate.
#[verifier::opaque]
pub open spec fn by_item(by: int) -> Linear {
    Linear { constant: 0, terms: seq![(by, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// The number `n`.
#[verifier::opaque]
pub open spec fn just(n: int) -> Linear {
    Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// The value of parameter `p`.
#[verifier::opaque]
pub open spec fn count_of(p: ParamId) -> Linear {
    Linear { constant: 0, terms: seq![(1, Var::Param(p))], stride_terms: Seq::empty() }
}

/// The fact that parameter `p` is `n` or less, as a launch asks it of a count that changes with the
/// step.
#[verifier::opaque]
pub open spec fn count_kept(p: ParamId, n: int) -> MemAssert {
    let room = Linear { constant: n, terms: seq![(-1, Var::Param(p))], stride_terms: Seq::empty() };
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: Affine { linear: room, words: Seq::empty() },
    }
}

/// Where the promise stands: the kind of the word, the number of the fact, and the place of the
/// word in its sum.
pub ghost struct PromiseAt {
    /// The kind of the word.
    pub kind: WordKind,
    /// The fact, among those that the last event gives.
    pub fact: int,
    /// The word, among those of the fact's conclusion.
    pub word: int,
    /// How many items the promise is for.
    pub items: int,
    /// Where the output has as many items as a parameter says: the parameter, and the fact among
    /// those that the last event asks which keeps it to `items`.
    pub live: Option<(ParamId, int)>,
}

/// The output's items, `bound` of them, are among the `at.items` that the promise is for.
#[verifier::opaque]
pub open spec fn items_kept(asked: Seq<MemAssert>, bound: Linear, at: PromiseAt) -> bool {
    match at.live {
        None => bound == just(at.items),
        Some((p, f)) => bound == count_of(p) && 0 <= f < asked.len() && asked[f] == count_kept(
            p,
            at.items,
        ),
    }
}

/// **The kernel promises something of every word of output `o`**: the output is one word an item,
/// and a fact that the last event leaves, over the same items or more, reads that word.
#[verifier::opaque]
pub open spec fn word_promised(k: KernelContract, o: int, at: PromiseAt) -> bool {
    let (v, post, by) = (k.outputs[o].view, k.events.last().int_post, word_width(at.kind) as int);
    &&& k.events.len() > 0 && v.rank == 3 && v.bounds.len() == 3 && items_kept(
        k.events.last().int_pre,
        v.bounds[0],
        at,
    )
    &&& v.cells.len() == 1 && v.cells[0].dtype.width == word_width(at.kind) && v.cells[0].offset
        == (Affine { linear: by_item(by), words: Seq::empty() })
    &&& 0 <= at.fact < post.len() && match post[at.fact] {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            &&& rank == 1 && bounds == seq![just(at.items)] && guards.len() == 0
            &&& 0 <= at.word < conclusion.words.len() && conclusion.words[at.word].1 == (Word {
                buffer: v.cells[0].buffer,
                index: by_item(1),
                kind: at.kind,
            })
        },
        _ => false,
    }
}

/// Output `o` of the contract is such a word, and its bytes are a number whatever they are.
#[verifier::opaque]
pub open spec fn output_promised(cx: CodecEnv, k: KernelContract, o: int) -> bool {
    exists|at: PromiseAt| #[trigger]
        word_promised(k, o, at) && forall|args: Args| #[trigger]
            word_view(cx, args, k.outputs[o].view, at.kind)
}

/// **Each unit that computes a fed output has promised a number for it, and stores it once.**
#[verifier::opaque]
pub open spec fn sources_promised(cx: CodecEnv, d: Deployment, a: TokenSources) -> bool {
    forall|q: nat, u: int, o: int|
        #![trigger contract_of(d, q, u).outputs[o]]
        q < d.plans.len() && 0 <= u < d.plans[q as int].units.len() && 0 <= o < contract_of(
            d,
            q,
            u,
        ).outputs.len() && contract_of(d, q, u).body.len() > 0 && is_source(
            a,
            plan_unit(d, q, u).binding.outputs[o].node,
        ) ==> output_promised(cx, contract_of(d, q, u), o) && node_once(
            contract_of(d, q, u),
            plan_unit(d, q, u).binding,
            o,
        )
}

/// No other output of the unit is of the same node.
#[verifier::opaque]
pub open spec fn node_once(k: KernelContract, b: Binding, o: int) -> bool {
    forall|x: int|
        0 <= x < k.outputs.len() && x != o ==> (#[trigger] b.outputs[x]).node != b.outputs[o].node
}

} // verus!
