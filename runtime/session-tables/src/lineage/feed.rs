//! The edge over which a step reads its token on the GPU, when the host has not read it: what a
//! graph and a link say of it.
#[cfg(verus_keep_ghost)]
use super::{fed_bytes, new_steps, record, shape_ok, StepHandle, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
use super::{FedToken, Lineage, StepsToLink, StepSchema};
use crate::refused::CallRefusal;
use vstd::prelude::*;

verus! {

/// The edge over which a step reads its token on the GPU, and what its leaf holds then.
pub struct DeviceFeed {
    /// The edge, as an index into `edges`. A step fed on the GPU has there the parent it has on the
    /// input edge; any other step has none.
    pub at: usize,
    /// The bytes of one input token, which are no token of the rule.
    pub filler: Vec<u8>,
}

impl StepSchema {
    /// Edge `k` is the one over which a step reads its token on the GPU.
    // verus-lint: allow(no-new-open-spec): one comparison
    pub open spec fn feeds_on(self, k: int) -> bool {
        self.rule.feed matches Some(f) && f.at == k
    }

    /// `filler`, executable.
    pub fn filler_bytes(&self) -> (r: &[u8])
        ensures
            r@ == self.filler(),
    {
        match &self.rule.feed {
            Some(f) => f.filler.as_slice(),
            None => &[],
        }
    }
}

/// The feed edge is one of the schema's, but not the input edge or the chain edge. It neither
/// chains nor is kept, and the filler is as wide as one input token.
// verus-lint: allow(no-new-open-spec): a clause of `schema_ok`, read where that is
pub(super) open spec fn feed_edge_ok(g: StepSchema) -> bool {
    g.rule.feed matches Some(f) ==> {
        &&& f.at < g.edges@.len() && f.at != g.input && f.at != g.chain
        &&& !g.edges@[f.at as int].chains && !g.edges@[f.at as int].kept
        &&& f.filler@.len() == g.input_form.width
    }
}

/// `feed_edge_ok`, executable.
pub(super) fn check_feed_edge(g: &StepSchema) -> (ok: bool)
    ensures
        ok == feed_edge_ok(*g),
{
    match &g.rule.feed {
        Some(f) => f.at < g.edges.len() && f.at != g.input && f.at != g.chain
            && !g.edges[f.at].chains && !g.edges[f.at].kept && f.filler.len() == g.input_form.width,
        None => true,
    }
}

/// The link feeds its step a token that only the GPU has.
// verus-lint: allow(no-new-open-spec): one case of what a link takes in
pub open spec fn from_step(l: StepsToLink) -> bool {
    l.take matches LinkInputs::Fed { token_id, .. } && token_id is FromStep
}

/// **The link feeds tokens after its request's input**: outputs of the run itself, or the tokens
/// delivered to the client of a later run before it. The record says of both that the engine fed
/// them.
// verus-lint: allow(no-new-open-spec): two cases of what a link takes in
pub open spec fn feeds_input_tokens(l: StepsToLink) -> bool {
    l.take is Fed || l.take is Delivered
}

/// The host knows the fed token `w`.
// verus-lint: allow(no-new-open-spec): a verified policy says with it which steps an input may follow
pub open spec fn host_knows(w: FedToken) -> bool {
    let known = w is Known;
    known
}

impl Lineage {
    /// The bytes of all the tokens that link `l` feeds, one token for each new step: its own, or
    /// the delivered ones that it names.
    // verus-lint: allow(bytes): a request's rows as the lineage has them
    pub(super) open spec fn fed_token_bytes(&self, l: StepsToLink) -> Seq<u8> {
        match l.take {
            LinkInputs::Fed { token_count: rows, token_id } => fed_bytes(
                self.schema().filler(),
                token_id,
            ),
            LinkInputs::Delivered { root, lo, hi } => self.fact_of(*root).delivered.subrange(
                lo * self.width(),
                hi * self.width(),
            ),
            _ => Seq::empty(),
        }
    }

    /// Token `j` of the delivered tokens `lo..hi` is token `lo + j` of all of them, and the first
    /// `j + 1` are those from `lo` on.
    pub(super) proof fn lemma_delivered_tokens(&self, l: StepsToLink, j: int)
        requires
            shape_ok(self.schema(), l),
            self.inputs_continue_request(l),
            0 <= j < new_steps(self.schema(), l),
        ensures
            l.take matches LinkInputs::Delivered { root, lo, hi } ==> ({
                let (delivered, w) = (self.fact_of(*root).delivered, self.width() as int);
                &&& 0 <= lo * w <= (lo + j) * w <= (lo + j + 1) * w <= hi * w <= delivered.len()
                &&& (lo + j) * w == lo * w + j * w && (lo + j + 1) * w == lo * w + (j + 1) * w && (
                lo + j + 1) * w == (lo + j) * w + w && hi * w == lo * w + (hi - lo) * w
                &&& delivered.subrange((lo + j) * w, (lo + j + 1) * w) == self.fed_token_bytes(
                    l,
                ).subrange(j * w, (j + 1) * w)
                &&& delivered.subrange(lo * w, (lo + j + 1) * w) == self.fed_token_bytes(
                    l,
                ).subrange(0, (j + 1) * w)
                &&& record::input_token_at(self.schema(), delivered, lo + j)
                    == record::input_token_at(self.schema(), self.fed_token_bytes(l), j)
            }),
    {
        if let LinkInputs::Delivered { root, lo, hi } = l.take {
            let (delivered, w, a) = (self.fact_of(*root).delivered, self.width() as int, lo as int);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, a, j);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, a, j + 1);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, a + j, 1);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, j, 1);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(w, a, hi - lo);
            vstd::arithmetic::mul::lemma_mul_inequality(0, a, w);
            vstd::arithmetic::mul::lemma_mul_inequality(a, a + j, w);
            vstd::arithmetic::mul::lemma_mul_inequality(a + j, a + j + 1, w);
            vstd::arithmetic::mul::lemma_mul_inequality(a + j + 1, hi as int, w);
            vstd::arithmetic::mul::lemma_mul_inequality(0, j, w);
            let all = self.fed_token_bytes(l);
            assert(delivered.subrange((a + j) * w, (a + j + 1) * w) =~= all.subrange(
                j * w,
                (j + 1) * w,
            ));
            assert(delivered.subrange(a * w, (a + j + 1) * w) =~= all.subrange(0, (j + 1) * w));
            assert(delivered.subrange((a + j) * w, (a + j) * w + w) =~= all.subrange(
                j * w,
                j * w + w,
            ));
        }
    }

    /// The request that a link works for: the root's if it takes in input tokens, otherwise the
    /// input-edge parent's.
    // verus-lint: allow(no-new-open-spec): a verified policy proves `parents_ok` with it
    pub open spec fn taker(&self, l: StepsToLink) -> ReqId {
        match l.take {
            LinkInputs::Input { root, lo, hi } => self.fact_of(*root).req,
            _ => self.fact_of(l.parent(self.input_parent_index(l))).req,
        }
    }

    /// The parent `t` on edge `k`, not the input edge, of a link that takes in tokens: the
    /// request's root, or the step whose output the link's step reads on the GPU.
    // verus-lint: allow(no-new-open-spec): a verified policy proves `parents_ok` with it
    pub open spec fn other_parent_ok(&self, l: StepsToLink, t: StepHandle, k: int) -> bool {
        let same = self.fact_of(t).step == self.fact_of(l.parent(self.input_parent_index(l))).step;
        &&& self.fact_of(t).req == self.taker(l)
        &&& if from_step(l) && self.schema().feeds_on(k) {
            self.fact_of(t).step is Some && same
        } else {
            self.fact_of(t).step is None
        }
    }

    /// The parent of `l` on the feed edge, when the graph has one, is a root.
    #[verifier::opaque]
    pub(super) open spec fn feed_at_root(&self, l: StepsToLink) -> bool {
        self.schema().rule.feed matches Some(f) ==> self.fact_of(l.parent(f.at as int)).step is None
    }

    /// Tests [`Lineage::feed_at_root`], which is asked of a link that takes in no token: one array
    /// access, and none without a feed edge.
    pub(super) fn check_feed_at_root(&self, l: &StepsToLink) -> (r: Result<(), CallRefusal>)
        requires
            self.inv(),
            shape_ok(self.schema(), *l),
        ensures
            r is Ok ==> self.feed_at_root(*l),
            r matches Err(why) ==> !(why is Faulted),
    {
        proof {
            reveal(Lineage::feed_at_root);
        }
        let Some(f) = &self.schema.rule.feed else {
            return Ok(());
        };
        let Some(line) = self.find(l.parents[f.at].1[0]) else {
            return Err(CallRefusal::NotLive);
        };
        proof {
            assert(self.live_step_ok(self.slots@[l.parent(f.at as int).slot as int].step->0));
        }
        if !line.is_root() {
            return Err(CallRefusal::BadBinding);
        }
        Ok(())
    }

    /// A parent that keeps its facts stays a root.
    pub(super) proof fn lemma_feed_at_root_kept(old: Lineage, new: Lineage, l: StepsToLink)
        requires
            old.inv(),
            shape_ok(old.schema(), l),
            old.feed_at_root(l),
            new.schema() == old.schema(),
            forall|k: int|
                0 <= k < l.parents@.len() ==> new.fact_of(#[trigger] l.parent(k)) == old.fact_of(
                    l.parent(k),
                ),
        ensures
            new.feed_at_root(l),
    {
        reveal(Lineage::feed_at_root);
        if let Some(f) = old.schema().rule.feed {
            assert(new.fact_of(l.parent(f.at as int)) == old.fact_of(l.parent(f.at as int)));
        }
    }
}

/// `fed_bytes`, executable.
pub fn leaf_bytes<'t>(filler: &'t [u8], w: &FedToken<'t>) -> (r: &'t [u8])
    ensures
        r@ == fed_bytes(filler@, *w),
{
    match w {
        FedToken::Known(b) => b,
        FedToken::FromStep(_) => filler,
    }
}

} // verus!
