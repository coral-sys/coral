//! **The values of a request's own leaves, computed once at its admission** ([`KeptLeaves`]). A
//! sampling setting is one value for all steps of a request, so no step asks the rule for it again.
//! The emitter keeps it beside the request, and a step's record points at it.
use super::step_rule::{Depths, StepRule};
use super::tensor::TensorData;
use super::Request;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::plugin::links::Links;
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::reference_node_id;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::EdgeId;
use coral_spec::serving::links::LeafDependence;
use coral_collections::ragged::Ragged;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{Depth, ReqInput};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// `t` is an integer tensor of the words `w`.
#[verifier::opaque]
pub open spec fn holds_words(t: TensorDataV, w: Seq<u32>) -> bool {
    &&& t.codec is Int && t.words().len() == w.len()
    &&& forall|i: int| 0 <= i < w.len() ==> #[trigger] t.words()[i] == w[i] as int
}

/// Leaf `n` has one value for a request at all its steps: what `StepRule::leaf_stays_exec` promises
/// of it.
pub closed spec fn leaf_stays<O: OpList, R: StepRule<O>>(rule: R, n: NodeIx) -> bool {
    forall|q: ReqInput, seed: u64, a: Depth, c: Depth|
        #![trigger rule.request_leaf(q, seed, a, reference_node_id(n.0)), rule.request_leaf(q, seed, c, reference_node_id(n.0))]
        rule.request_leaf(q, seed, a, reference_node_id(n.0)) == rule.request_leaf(
            q,
            seed,
            c,
            reference_node_id(n.0),
        )
}

/// By the marks of the links the rule gives each of `nodes` by the request, and its value stays the
/// same at every step.
#[verifier::opaque]
pub open spec fn leaves_asked<O: OpList, R: StepRule<O>>(rule: R, nodes: Seq<NodeIx>) -> bool {
    forall|i: int|
        0 <= i < nodes.len() ==> R::links(rule.words()).marks(
            reference_node_id((#[trigger] nodes[i]).0),
            LeafDependence::ByRequestLocal,
        ) && leaf_stays::<O, R>(rule, nodes[i])
}

/// Why a leaf by the request cannot be kept from a request's admission on ([`take_leaf`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeafUnkept {
    /// The rule does not say that it has one value at all steps of a request
    /// (`StepRule::leaf_stays_exec`).
    Moves,
    /// The plan's column does not hold every 32-bit word, so it might not hold a request's value.
    Narrow,
}

/// The links mark leaf `n` by the request.
fn by_request(l: &Links, n: NodeIx) -> (r: bool)
    ensures
        r ==> l@.marks(reference_node_id(n.0), LeafDependence::ByRequestLocal),
{
    let mut i: usize = 0;
    while i < l.leaves.len()
        invariant
            i <= l.leaves@.len(),
        decreases l.leaves@.len() - i,
    {
        if l.leaves[i].node.0 == n.0 && matches!(l.leaves[i].mark, LeafDependence::ByRequestLocal) {
            assert(l@.leaves[i as int] == (reference_node_id(n.0), LeafDependence::ByRequestLocal));
            return true;
        }
        i += 1;
    }
    false
}

/// `n` is in the list.
fn listed(v: &[NodeIx], n: NodeIx) -> (r: bool) {
    let mut i: usize = 0;
    while i < v.len()
        invariant
            i <= v@.len(),
        decreases v@.len() - i,
    {
        if v[i].0 == n.0 {
            return true;
        }
        i += 1;
    }
    false
}

/// **Adds leaf `x.0` to the list `v` of those that are kept**, if the rule gives it by the request.
/// `x.1` is the kind of the column from which a plan of batch tokens reads it. A session does this
/// for each such leaf when it opens, so that no record is refused for a rule that does not fit.
pub fn take_leaf<O: OpList, R: StepRule<O>>(
    rule: &R,
    l: &Links,
    x: (NodeIx, WordKindData),
    v: &mut Vec<NodeIx>,
) -> (r: Result<(), LeafUnkept>)
    requires
        l@ == R::links(rule.words()) && leaves_asked::<O, R>(*rule, old(v)@),
    ensures
        leaves_asked::<O, R>(*rule, final(v)@),
{
    let (n, word) = x;
    if !by_request(l, n) {
        return Ok(());
    }
    if !holds_all(word) {
        return Err(LeafUnkept::Narrow);
    }
    if listed(v.as_slice(), n) {
        return Ok(());
    }
    if !rule.leaf_stays_exec(n) {
        return Err(LeafUnkept::Moves);
    }
    let ghost was = v@;
    v.push(n);
    proof {
        reveal(leaves_asked);
        assert forall|i: int| 0 <= i < v@.len() implies R::links(rule.words()).marks(
            reference_node_id((#[trigger] v@[i]).0),
            LeafDependence::ByRequestLocal,
        ) && leaf_stays::<O, R>(*rule, v@[i]) by {
            if i < was.len() {
                assert(v@[i] == was[i]);
            }
        }
    }
    Ok(())
}

/// A column of this kind holds every word of 32 bits without a sign.
fn holds_all(k: WordKindData) -> (r: bool) {
    matches!(k, WordKindData::U32 | WordKindData::U64 | WordKindData::I64)
}

/// The words of a request's own leaves, each with its node.
pub struct KeptLeaves {
    nodes: Vec<NodeIx>,
    /// The words of `nodes[i]` are row `i`.
    words: Ragged<u32>,
}

impl KeptLeaves {
    #[verifier::type_invariant]
    spec fn one_row_each(&self) -> bool {
        self.nodes@.len() == self.words@.len()
    }

    /// Each leaf with its words.
    pub closed spec fn all(self) -> Seq<(NodeIx, Seq<u32>)> {
        Seq::new(self.nodes@.len(), |i: int| (self.nodes@[i], self.words@[i]))
    }

    /// **Each is what `rule` gives that leaf at every step of the request `q` whose resolved seed
    /// is `seed`.**
    #[verifier::opaque]
    pub open spec fn right<O: OpList, R: StepRule<O>>(
        self,
        rule: R,
        q: ReqInput,
        seed: u64,
    ) -> bool {
        forall|i: int, at: Depth|
            0 <= i < self.all().len() ==> holds_words(
                #[trigger] rule.request_leaf(q, seed, at, reference_node_id(self.all()[i].0.0)),
                self.all()[i].1,
            )
    }

    /// **Asks the rule for each leaf of `asked`**, for an admitted request. `None`: a word of one
    /// does not fit 32 bits, so this request, and no other, is refused.
    pub fn at_admission<O: OpList, R: StepRule<O>>(
        rule: &R,
        asked: &[NodeIx],
        q: &Request,
        seed: u64,
    ) -> (k: Option<KeptLeaves>)
        requires
            rule.admits_ok(q.den()) && leaves_asked::<O, R>(*rule, asked@),
        ensures
            k matches Some(k) ==> k.right::<O, R>(*rule, q.den(), seed),
    {
        let mut nodes: Vec<NodeIx> = Vec::with_capacity(asked.len());
        // A sampling setting is one word.
        let mut words: Ragged<u32> = Ragged::with_capacity(asked.len(), asked.len());
        let ghost at0: Depth = |e: EdgeId| 0nat;
        let on = Depths { across: 0, within: 0, input: 0 };
        let mut i: usize = 0;
        while i < asked.len()
            invariant
                i <= asked@.len() && nodes@.len() == words@.len(),
                rule.admits_ok(q.den()) && leaves_asked::<O, R>(*rule, asked@),
                on == (Depths { across: 0, within: 0, input: 0 }) && at0 == |e: EdgeId| 0nat,
                forall|j: int, at: Depth|
                    0 <= j < nodes@.len() ==> holds_words(
                        #[trigger] rule.request_leaf(
                            q.den(),
                            seed,
                            at,
                            reference_node_id(nodes@[j].0),
                        ),
                        words@[j],
                    ),
            decreases asked.len() - i,
        {
            let n = asked[i];
            i += 1;
            proof {
                reveal(leaves_asked);
                assert(n == asked@[i - 1] && leaf_stays::<O, R>(*rule, n));
                assert(on.agree(at0, R::links(rule.words())));
            }
            let t = rule.request_leaf_exec(q, seed, &on, Ghost(at0), n);
            let ghost (ns, ws) = (nodes@, words@);
            if !push_words(&t, &mut words) {
                return None;
            }
            nodes.push(n);
            proof {
                assert forall|j: int, at: Depth| 0 <= j < nodes@.len() implies holds_words(
                    #[trigger] rule.request_leaf(q.den(), seed, at, reference_node_id(nodes@[j].0)),
                    words@[j],
                ) by {
                    if j < ns.len() {
                        assert(nodes@[j] == ns[j] && words@[j] == ws[j]);
                        assert(holds_words(
                            rule.request_leaf(q.den(), seed, at, reference_node_id(ns[j].0)),
                            ws[j],
                        ));
                    } else {
                        assert(rule.request_leaf(q.den(), seed, at, reference_node_id(n.0))
                            == rule.request_leaf(q.den(), seed, at0, reference_node_id(n.0)));
                    }
                }
            }
        }
        let k = KeptLeaves { nodes, words };
        proof {
            reveal(KeptLeaves::right);
            assert forall|j: int, at: Depth| 0 <= j < k.all().len() implies holds_words(
                #[trigger] rule.request_leaf(q.den(), seed, at, reference_node_id(k.all()[j].0.0)),
                k.all()[j].1,
            ) by {
                assert(k.all()[j] == (k.nodes@[j], k.words@[j]));
                assert(holds_words(
                    rule.request_leaf(q.den(), seed, at, reference_node_id(k.nodes@[j].0)),
                    k.words@[j],
                ));
            }
        }
        Some(k)
    }

    /// The words of the leaf at node `n`, with its place among them.
    pub fn find(&self, n: NodeIx) -> (r: Option<(Ghost<int>, &[u32])>)
        ensures
            r matches Some((j, w)) ==> 0 <= j@ < self.all().len() && self.all()[j@].0.0 == n.0
                && self.all()[j@].1 == w@,
    {
        proof {
            use_type_invariant(self);
        }
        let mut j: usize = 0;
        while j < self.nodes.len()
            invariant
                j <= self.nodes@.len() && self.nodes@.len() == self.words@.len(),
            decreases self.nodes@.len() - j,
        {
            if self.nodes[j].0 == n.0 {
                return Some((Ghost(j as int), self.words.row(j)));
            }
            j += 1;
        }
        None
    }
}

/// Appends the words of an integer tensor as one more entry of `out`. `false`: it is no integer
/// tensor, or a word does not fit an unsigned 32-bit number.
fn push_words(t: &TensorData, out: &mut Ragged<u32>) -> (r: bool)
    ensures
        r ==> final(out)@ == old(out)@.push(final(out)@.last()) && holds_words(
            t@,
            final(out)@.last(),
        ),
{
    let Some(words) = t.as_ref().words() else {
        return false;
    };
    let ghost was = out@;
    out.open_row();
    assert(out@.last() == Seq::<u32>::empty());
    let mut i: usize = 0;
    while i < words.len()
        invariant
            words@ == t@.words() && t@.codec is Int,
            out@.len() > 0 && out@ == was.push(out@.last()),
            i <= words@.len() && out@.last().len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] t@.words()[j] == out@.last()[j] as int,
        decreases words@.len() - i,
    {
        let Some(v) = words.word(i) else {
            return false;
        };
        if v < 0 || v > u32::MAX as i128 {
            return false;
        }
        let ghost row = out@.last();
        out.push_item(v as u32);
        proof {
            assert(out@.last() == row.push(v as u32));
            assert(out@ =~= was.push(out@.last()));
        }
        i += 1;
    }
    proof {
        reveal(holds_words);
    }
    true
}

} // verus!
