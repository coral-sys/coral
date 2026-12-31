//! **What ties a trace to the published files.** An [`OpenSeal`] says what one session was opened
//! from: the deployment, what its operators and number formats mean, the contracts that its library
//! declares, the weights, the decode rules, and the SHA-256 of each file.
//!
//! **It has one maker, `OpenSeal::of`.** The maker takes the certified deployment and the files
//! themselves, not a copy of what they say. It requires that the weights are those of the files
//! that the seal names by digest (`serves_checkpoint`). And it uses up the session's `SealRight`,
//! which came with the session's devices: so a session has one seal, and nobody makes one for a
//! session whose devices somebody else opened. Adding a second maker would change the claim.
//!
//! **The rules of the claim are the served ones.** The claim knows a decode rule as a `ClaimRule`,
//! which says among other things what a client may be told (its `cut`). The maker gives the seal
//! `rule_served` of the rule that the server runs and no other (`rules_served`), so the claim's cut
//! is that rule's own `output_cut_ok`. A seal cannot be made of a rule whose cut allows anything
//! (`cut_refuses`): the claim would then say nothing to a client.
#[cfg(verus_keep_ghost)]
use crate::plugin::checkpoint::{
    file::CheckpointFile,
    served::{serves_checkpoint, Checkpoint},
    CheckpointFormat,
};
#[cfg(verus_keep_ghost)]
use crate::plugin::open::SealRight;
#[cfg(verus_keep_ghost)]
use crate::plugin::request_map::{rule_place, rule_request};
#[cfg(verus_keep_ghost)]
use crate::plugin::step_rule::{rule_of_row, StepRule};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{data::DeploymentData, model::ModelData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::{
    contract_bytes::key::tree_bytes,
    declared::{declared_by, places_of},
    model_bytes::model_tree,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::served_library::ServedLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use coral_spec::execution::kernel_contract::ContractId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
use coral_spec::model::eval::Tensor;
use coral_spec::model::graph::GraphNodeId;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
use coral_spec::execution::session::PinnedStartup;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::{ClaimRule, PinnedFiles};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::ClientOutput;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqInput;
use coral_spec::execution::run::SessionId;
use coral_spec::model::value::RuleIx;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;

verus! {

/// **Decode rule `r` as the claim has it**, where it stands in the graph as `links`. Each part is
/// what the rule itself says.
#[verifier::opaque]
pub open spec fn rule_served<O: OpList, R: StepRule<O>>(r: R, links: LinksV) -> ClaimRule {
    ClaimRule {
        links,
        valid: r.valid_set(),
        place: rule_place::<O, R>(r),
        request: rule_request::<O, R>(r),
        admits: |q: ReqInput| r.admits_ok(q),
        seed: |q: ReqInput| r.client_seed(q),
        cut: |q: ReqInput, x: ClientOutput, outs: Seq<TensorDataV>| r.output_cut_ok(q, x, outs),
    }
}

/// **The rules of `o` are what the server runs**: the one rule `r`, at its number `k`, and no
/// other. Whoever makes an [`OpenSeal`] for a session with rule `r` ensures this of it: the seal's
/// own invariant refuses a cut that allows anything, but not another rule's.
// verus-lint: allow(no-new-open-spec): one equation, the duty of the seal's one maker, which a reader has to see
pub open spec fn rules_served<O: OpList, R: StepRule<O>>(
    o: PinnedStartup,
    k: int,
    r: R,
    links: LinksV,
) -> bool {
    o.rules == IMap::<int, ClaimRule>::empty().insert(k, rule_served(r, links))
}

/// The cut of `c` refuses something, for every request that `c` admits.
#[verifier::opaque]
pub open spec fn cut_refuses(c: ClaimRule) -> bool {
    forall|q: ReqInput| #[trigger]
        (c.admits)(q) ==> exists|x: ClientOutput, outs: Seq<TensorDataV>|
            !#[trigger] (c.cut)(q, x, outs)
}

/// Every served rule has such a cut: `StepRule::lemma_cut_refuses`, which each rule proves of
/// itself.
pub proof fn lemma_served_refuses<O: OpList, R: StepRule<O>>(r: R, links: LinksV)
    ensures
        cut_refuses(rule_served(r, links)),
{
    reveal(cut_refuses);
    reveal(rule_served);
    let c = rule_served(r, links);
    assert forall|q: ReqInput| #[trigger] (c.admits)(q) implies exists|
        x: ClientOutput,
        outs: Seq<TensorDataV>,
    |
        !#[trigger] (c.cut)(q, x, outs) by {
        let (x, outs) = r.lemma_cut_refuses(q);
        assert(!(c.cut)(q, x, outs));
    }
}

/// The digests of the files that a server with model `m` was opened from: those pinned for the
/// checkpoint's files, `pins`, and that of the model's bytes.
// verus-lint: allow(no-new-open-spec): two equations; whoever reads which files a claim is about opens it
pub open spec fn pins_of(m: ModelData, pins: Seq<[u8; 32]>) -> PinnedFiles {
    PinnedFiles {
        checkpoint: pins.map_values(|p: [u8; 32]| p@),
        model: spec_sha256(tree_bytes(model_tree(m))),
    }
}

/// What declarations say of plans (`declared_of`): the contracts that are declared, each as its
/// plan runs it, and of each the ports that place other rows.
pub type DeclaredContracts = (ISet<(nat, ContractId)>, spec_fn((nat, ContractId)) -> ISet<int>);

/// **What the library's own declarations of its kernels say of the plans `raw`**: the contracts, as
/// each plan runs them, that are declared, and of each the ports whose cells place other rows. The
/// one definition of both: a session's trace and its seal name it, and nobody chooses either.
// verus-lint: allow(no-new-open-spec): two names side by side; whoever compares a trace with its seal opens it
pub open spec fn declared_of<L: ServedLibrary>(raw: DeploymentData) -> DeclaredContracts {
    (declared_by::<L>(raw), |at: (nat, ContractId)| places_of::<L>(raw, at))
}

/// **What a session was opened from**, when it runs the certified deployment `v` with the rule
/// `at.1`, which is number `at.0`, on `weights`; `pins` says which files. The one place where a
/// startup becomes the claim's: a session's trace says it of the session's own startup, and the
/// gate compares.
// verus-lint: allow(no-new-open-spec): one equation a field; the gate's caller compares it with the trace
pub open spec fn startup_says<L: ServedLibrary, R: StepRule<L::Ops>>(
    v: VerifiedDeployment<'_, L>,
    at: (RuleIx, R),
    weights: IMap<GraphNodeId, Tensor>,
    pins: PinnedFiles,
) -> PinnedStartup {
    let (declared, placing) = declared_of::<L>(v.raw());
    let rules = IMap::<int, ClaimRule>::empty().insert(
        at.0.0 as int,
        rule_served(at.1, R::links(at.1.words())),
    );
    PinnedStartup {
        d: v.d(),
        sem: Sem { policy: v.pe().policy, codecs: v.pe().codecs },
        declared,
        placing,
        weights,
        rules,
        pins,
    }
}

/// What a startup found, beside the deployment and the files that it holds.
pub ghost struct StartupFound<R> {
    /// The rule that the server runs, and its number.
    pub rule: (RuleIx, R),
    /// The weights that the session loads.
    pub weights: IMap<GraphNodeId, Tensor>,
    /// The SHA-256 that is pinned for each file of the checkpoint, in order.
    pub pins: Seq<[u8; 32]>,
}

/// **What one session was opened from.**
///
/// A seal says what the files hold: these weights are those of the files with these digests. It
/// does not say that the session loaded them. Two others say that: startup's promise, that the seal
/// which it hands on was made of the very startup that the session starts with (`seal_for`, in
/// coral-runtime-execution); and the claim that
/// [`Gate::release_token`](super::gate::Gate::release_token) asks of every token, that what this
/// session's devices computed are the reference's values at these weights. No reader may take the
/// seal alone for it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub tracked struct OpenSeal {
    ghost sid: SessionId,
    ghost o: PinnedStartup,
}

impl OpenSeal {
    /// No rule's cut allows anything.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        forall|k: int| self.o.rules.contains_key(k) ==> cut_refuses(#[trigger] self.o.rules[k])
    }

    /// What it says.
    pub closed spec fn says(&self) -> PinnedStartup {
        self.o
    }

    /// The session that it is of.
    pub closed spec fn session(&self) -> SessionId {
        self.sid
    }

    /// **The one maker of a seal**, for the checked startup of a server. `right` is the session's
    /// own, and is used up. `v` is the certified deployment and `files` are the checkpoint's files,
    /// both the very values that the server runs on: each of the two exists only after its check.
    /// `x` is what startup found.
    ///
    /// It asks:
    /// - the session's devices were opened for this deployment;
    /// - the rule is the one that row `x.rule.0` of the deployment's decode table describes;
    /// - **the weights are those of the files that the seal names by digest**: every weight leaf
    ///   has the decoded elements of its own tensors in `files`, and `x.pins` are the digests of
    ///   `files`.
    pub proof fn of<L: ServedLibrary, R: StepRule<L::Ops>, F: CheckpointFormat>(
        tracked right: SealRight,
        tracked v: &VerifiedDeployment<'_, L>,
        tracked files: &[CheckpointFile<F>],
        x: StartupFound<R>,
    ) -> (tracked s: OpenSeal)
        requires
            SealRight::d(&right) == v.d(),
            rule_of_row::<L::Ops, R>(v.raw(), x.rule.1, x.rule.0),
            serves_checkpoint::<F, L::Codecs>(
                v.d(),
                x.weights,
                Checkpoint { model: v.model(), files: files@, pins: x.pins },
            ),
        ensures
            OpenSeal::session(&s) == SealRight::sid(&right),
            OpenSeal::says(&s) == startup_says::<L, R>(
                *v,
                x.rule,
                x.weights,
                pins_of(v.model(), x.pins),
            ),
            rules_served(
                OpenSeal::says(&s),
                x.rule.0.0 as int,
                x.rule.1,
                R::links(x.rule.1.words()),
            ),
    {
        let o = startup_says::<L, R>(*v, x.rule, x.weights, pins_of(v.model(), x.pins));
        lemma_served_refuses::<L::Ops, R>(x.rule.1, R::links(x.rule.1.words()));
        OpenSeal { sid: right.sid(), o }
    }

    /// Each rule that it names refuses something to be told, for every request that the rule
    /// admits.
    pub proof fn lemma_refuses(tracked &self, k: int)
        requires
            self.says().rules.contains_key(k),
        ensures
            cut_refuses(self.says().rules[k]),
    {
        use_type_invariant(self);
    }
}

} // verus!
