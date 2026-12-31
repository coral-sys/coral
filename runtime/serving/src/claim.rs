//! **What a client of a running session has: the one theorem to read first** (`theorem_served`). Of
//! a session that was opened for `c`, and of the client whose stream is `x`, what that client read
//! is its answer. It asks nothing but what the calls that the caller made ensure. No code that runs
//! calls it. What an answer is: `coral_spec::model::explanation`, over the reference, the rule and
//! this client's request alone. What is claimed of the whole session: `release_claim`
//! (`coral_spec::{claim, execution::session, serving::session}`), in the groups of
//! `coral_spec::claim`.
//!
//! What it does not say:
//! - nothing of the value of an output that rests on a missing or non-finite number or on a missed
//!   result (finite, and not one that the operator accepts): how many outputs that leaves is not
//!   said either;
//! - no answer of a request that got no chunk and no finished end: only that its client read no
//!   more than the server gave out for it;
//! - it speaks of one client whose stream the caller holds. Of every client of a session, with no
//!   stream in hand, `RunningSession::answers` speaks, which says too that all have their answers
//!   on one valuation.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::PageReusePolicy;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::same_devices;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::lemma_graph_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::model_wire::same_model;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::open::OpenConfig;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::HostKernel;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{Checkpoint, serves_checkpoint};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::open::AtDevice;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::gate::Gate;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seal::{declared_of, rule_served};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::serving::seen::world_is;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::target::ServedTarget;
#[cfg(verus_keep_ghost)]
use coral_theorems::serving::response::any::theorem_client_answered;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::any_relation::claimed_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::all_runs::answered_by_any;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::graph_fits;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::client_may_have_read;
#[cfg(verus_keep_ghost)]
use coral_spec::claim::release_claim;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use crate::{RequestStream, RunningSession};
#[cfg(verus_keep_ghost)]
use crate::opened::{opened_by, read_as, read_from, weights_are};
use vstd::prelude::*;

verus! {

/// **The session `s`, opened for `c`, has a trace that the release claim holds of**, by every
/// measure of an acceptable result that fits, and that trace is of the caller's own: all that it
/// was opened from was read from what `c` gave, with the decode rule that `s` runs, and its world
/// is what the handles of `s` hold and nothing beside it, which are as many as `c` names, and whose
/// communicators' tokens are their own. They were opened by the very target of `s`, for the plan
/// that `c` holds (`opened_by`): not by some target, which could have other pins.
#[verifier::opaque]
pub open spec fn claimed<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, c: OpenConfig) -> bool {
    let (t, o) = (s.trace(), s.execution_state().startup());
    &&& release_claim(t) && claimed_by_any(t) && read_from::<L, R, F>(
        t.opened,
        c,
        (o.spec_rule_index(), o.step_rule()),
    )
    &&& world_is(
        t.world,
        Gate::session(&s.ghost_gate()),
        s.execution_state().devices(),
        s.execution_state().host_rows(),
    )
    &&& s.tokens_held()
    &&& exists|f: T::Files, at: Seq<AtDevice<T::Opener>>, devs: Seq<T::B>| #[trigger]
        opened_by::<T>(s.target(), f, at, devs, o.served().raw(), c) && same_devices(
            devs,
            s.execution_state().devices(),
        )
}

/// **What a session that is `claimed` was opened from, written out**: there is a deployment of the
/// model that its caller named, and files with the bytes that its caller gave, such that
/// - each weight leaf has the decoded elements of its own tensors in those files
///   (`serves_checkpoint`);
/// - the contracts of which the claim's rows speak, and the ports that place other rows, are those
///   that the library's own kernels declare of that deployment, and the checked copies
///   (`declared_of`). The caller names the library.
///
/// The release claim alone says none of it: it names no file's bytes. So the sentence about
/// verified startup has to.
pub proof fn lemma_read_from_the_files<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, c: OpenConfig) -> (r: (
    VerifiedDeployment<'static, L>,
    (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
))
    requires
        claimed(s, c),
    ensures
        ({
            let (o, v, files) = (s.trace().opened, r.0, r.1);
            &&& same_model(c.model, v.model()) && o.d == v.d()
            &&& weights_are(files.0, c.weights@) && serves_checkpoint::<F, L::Codecs>(
                o.d,
                o.weights,
                Checkpoint { model: v.model(), files: files.0, pins: files.1 },
            )
            &&& (o.declared, o.placing) == declared_of::<L>(v.raw())
        }),
{
    reveal(claimed);
    let (o, at) = (
        s.trace().opened,
        (
            s.execution_state().startup().spec_rule_index(),
            s.execution_state().startup().step_rule(),
        ),
    );
    reveal(read_from);
    reveal(read_as);
    choose|v: VerifiedDeployment<'static, L>, files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>)|
     #[trigger]
        read_as::<L, R, F>(o, c, v, at, files)
}

/// Every word and every end that went out, to any client, is what the trace of `s` tells that
/// client.
#[verifier::opaque]
pub open spec fn deliver_tokens<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>) -> bool {
    forall|q: ReqId| #[trigger]
        s.given(q).len() > 0 ==> s.trace().asked.contains_key(q) && client_may_have_read(
            s.trace(),
            q,
            s.given(q),
        )
}

/// The client of `x` asked what the trace has for it, and what it read is what the trace tells it,
/// from the first item on. Also when it read nothing yet.
// verus-lint: allow(no-new-open-spec): what the one theorem concludes; a reader of it has to see it
pub open spec fn heard<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, x: RequestStream) -> bool {
    let t = s.trace();
    t.asked.contains_key(x.req()) && t.asked[x.req()] == x.request() && client_may_have_read(
        t,
        x.req(),
        x.read(),
    )
}

/// **What the client of `x` read is its answer**: in every run that the trace can be, if the rows
/// about devices, host and kernels hold of it, and by every measure of what is an acceptable result
/// that fits (`answered_by_any`). There are the steps and the outputs of this very client's answer
/// (`client_output_from_segments`), and each output with no fault and no miss among what it was
/// computed from is explained by the reference, the client's own request and the outputs before it
/// (`answer_by`). The steps are named, not left open: "for some set of clean outputs" would be met
/// by the empty set.
// verus-lint: allow(no-new-open-spec): what the one theorem concludes; a reader of it has to see it
pub open spec fn answered<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, x: RequestStream) -> bool {
    answered_by_any(s.trace(), x.req(), x.read())
}

/// **What verified startup found of the graph fits the rule** that the server runs: the trace was
/// read from the files of `c` as a deployment that the plan verifier accepted (`verified`), and its
/// rule was checked against it (`rule_checked`).
pub proof fn lemma_opened_fits<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, c: OpenConfig)
    requires
        claimed(s, c),
    ensures
        forall|k: int| #[trigger]
            s.trace().opened.rules.contains_key(k) ==> graph_fits(
                s.trace().opened.d,
                s.trace().opened.rules[k].links,
            ),
{
    reveal(claimed);
    let (o, at) = (
        s.trace().opened,
        (
            s.execution_state().startup().spec_rule_index(),
            s.execution_state().startup().step_rule(),
        ),
    );
    reveal(read_from);
    reveal(read_as);
    let (v, files) = choose|
        v: VerifiedDeployment<'static, L>,
        files: (Seq<CheckpointFile<F>>, Seq<[u8; 32]>),
    | #[trigger]
        read_as::<L, R, F>(o, c, v, at, files);
    // The trace has one rule, and it stands where the opened rule says.
    reveal(rule_served);
    assert forall|k: int| #[trigger] o.rules.contains_key(k) implies graph_fits(
        o.d,
        o.rules[k].links,
    ) by {
        lemma_graph_opened::<L::Ops, R>(v.d(), v.pe(), at.1);
    }
}

/// **The one theorem.** `claimed`: the release claim holds of the trace of `s`, which was read from
/// the files of `c`. `deliver_tokens`: that trace tells every word that went out. `heard`: it has
/// this client's question, and tells what the client read. `answered`: that is the answer to the
/// question.
///
/// Of the whole session `claimed` says:
/// 1. The certified rewrites keep the exact values of the reference, however the model's open
///    choices fall. That exact values are equal does not make rounded ones equal.
/// 2. Under the assumptions about devices, host and kernels, made of the whole run, for every run
///    that the trace can be, up to the last read record (`upto` of the trace): the graph that the
///    server runs explains it under the allowed rounding, but for faults and misses. Each output
///    that depends on no fault and no miss in that graph has the value of one valuation, and a miss
///    is a declared kernel's.
/// 3. Under those about devices and host alone, each such run was physically safe, up to the last
///    read record.
/// 4. With no assumption about devices, host or kernels: each request took in its whole input; by
///    the graph of steps it reads no other request's values, but for the steps of a beginning that
///    they share; each client's tokens are of its own outputs, in order and none twice, and which
///    are left out is the rule's to say; and the GPUs were given launches of the plan alone. What
///    requests took in, read and were given is said of the records up to the last read one.
///
/// Of this client `answered` says, under the assumptions of 2: what it read, if it has a chunk or a
/// finished end, is its answer, be it only a part. Each of its outputs that depends on no fault and
/// no miss in the graph is explained by the graph that the server runs, a rewrite of the reference
/// model, on this request alone; in exact arithmetic the two graphs have the same values. It is
/// explained on the outputs before it as they were, right or wrong: a token that the host fed back
/// is an input there, and through it this output does not depend on what that token depended on.
///
/// What still stands under a condition stands there by name: in
/// `coral_spec::serving::all_runs::answered`, the execution assumptions (`execution_assumptions`)
/// and the kernel assumption (`kernel_assumption`).
pub proof fn theorem_served<
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    T: ServedTarget,
    K: HostKernel<T::B>,
    P: PageReusePolicy,
>(s: RunningSession<L, R, F, T, K, P>, c: OpenConfig, x: RequestStream)
    requires
        s.whole() && s.opened_for(c),
        s.stream_read_and_claimed(x) && x.gate() == s.gate(),
        // Each call that may change the session ensures it.
        s.all_claimed(),
    ensures
        claimed(s, c) && deliver_tokens(s) && heard(s, x) && answered(s, x),
{
    reveal(claimed);
    reveal(deliver_tokens);
    reveal(RunningSession::stream_read_and_claimed);
    s.lemma_client_tokens_claimed(x);
    let _of = s.lemma_opened_from(c);
    s.lemma_all_claimed();
    lemma_opened_fits(s, c);
    theorem_client_answered(s.trace(), x.req(), x.read());
}

} // verus!
