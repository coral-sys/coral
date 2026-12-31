//! The skeleton's test plugin. `chain` is a step rule written as an outside author writes one, with
//! every obligation of `StepRule` proved. With it this crate shows that the plugin premises hold
//! together on a run that delivered something, and instantiates the theorem. Nothing that ships may
//! use it.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate (publish.py checks
// this guard).
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod chain;

#[cfg(verus_keep_ghost)]
use chain::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::checkpoint::weights_loaded;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::served::{Checkpoint, serves_checkpoint};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::premises::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::codec::CodecList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::theorem_e2e;
#[cfg(verus_keep_ghost)]
use coral_policy_prefix_cache::RadixCache;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    env_matches, policy_env_ok, seal_data, seal_physical, SemanticsEnv, PlanInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{EdgeId, StageId, Step, StepGraph, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_serving;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::{lemma_cut_whole, lemma_reachable_unfinished};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{lemma_map_upto_whole, rule_requests_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::decode::DecodeSpec;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqId, ReqSpec, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;

mod abort_controls;
mod control_assumptions;
mod control_fixture;
mod deployment_controls;
mod device_feed_controls;
mod device_ok_controls;
mod emission_read_controls;
mod cut_assumption_controls;
mod host_half_run;
mod host_race_controls;
mod host_race_run;
mod collective_controls;
pub mod long_list;
mod point_controls;
mod race_controls;
mod unstaged_load_controls;
mod early_record_controls;
mod needs_order_controls;
mod no_kept_uploads;
mod run_prefix_controls;
mod small_plan;
mod small_plan_facts;
mod small_plan_outbox;
mod unfinished_run;
mod slot_reuse_controls;
mod submit_controls;
mod submit_order_controls;
mod upload_assumption_controls;
mod vendor_assumption_controls;
mod submit_rule_controls;
mod staged_bytes_controls;
pub mod stream_controls;
mod staged_controls;
mod meet_controls;

verus! {

/// A run of one record with one step, which emitted the word `t`; everything else is `r`'s.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn one_step_run(sem: coral_spec::model::eval::Sem, r: Run, t: TensorDataV) -> Run {
    Run {
        step_graph: StepGraph {
            steps: seq![Step { stage: StageId(0), parents: IMap::empty(), last: StepId(0) }],
            group: EdgeId(0),
        },
        invocations: seq![PlanInvocation { steps: seq![StepId(0)], ..r.invocations[0] }],
        emitted: seq![
            Emission {
                value: ValueId { step: StepId(0), node: out_node() },
                out: t.meaning(sem.codecs)->0,
                invocation: 0,
                ..r.emitted[0]
            },
        ],
        ..r
    }
}

/// The history entry for that step: request `q`'s first output, sent as it is.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn first_entry(q: ReqId, t: TensorDataV, x: GhostCut) -> Delivered<()> {
    Delivered {
        req: q,
        record: 0,
        judged: None,
        commit: GhostCommit { req: q, outs: seq![t], steps: seq![StepId(0)] },
        cut: x,
        before: (),
        after: (),
    }
}

/// Control: the plugin premises hold together on a run that delivered something. The engine's
/// condition `delivered` and the rule's history condition are true of a request whose first step
/// emitted one word, for any deployment.
pub proof fn lemma_plugin_premises_hold_together(
    w0: Served,
    q: ReqId,
    spec_: ReqSpec,
    t: TensorDataV,
    x: GhostCut,
)
    requires
        one_word(t),
        spec_.first_out == 0 && spec_.own == ISet::empty().insert(StepId(0)),
        <OneByOne as StepRule<()>>::admits_ok(&OneByOne, spec_.input),
        one_word_cut(
            GhostCommit { req: q, outs: seq![t], steps: seq![StepId(0)] },
            spec_.input,
            0,
            x,
        ),
    ensures
        ({
            let m = Map::<ReqId, ReqSpec>::empty().insert(q, spec_);
            let w = Served { r: one_step_run(w0.sem, w0.r, t), m, ..w0 };
            let s = first_entry(q, t, x);
            let h = Seq::<Delivered<()>>::empty().push(s);
            &&& delivered(chain_shape(), w, Seq::empty(), s)
            &&& steps_owned(w.m, h)
            &&& <OneByOne as StepRule<()>>::log_ok(&OneByOne, w, h)
            &&& sent(h).len() == 1
        }),
{
    reveal(delivered_steps::<()>);
    reveal(delivered::<()>);
    reveal(commit_ran::<()>);
    reveal(emitted_at);
    reveal(entry_owned::<()>);
    reveal(steps_owned::<()>);
    reveal(ended::<()>);
    reveal(chain_links);
    reveal(one_step_run);
    reveal(first_entry);
    let m = Map::<ReqId, ReqSpec>::empty().insert(q, spec_);
    let w = Served { r: one_step_run(w0.sem, w0.r, t), m, ..w0 };
    let s = first_entry(q, t, x);
    let none = Seq::<Delivered<()>>::empty();
    let h = none.push(s);
    assert(w.r.invocations[0].steps.contains(StepId(0))) by {
        assert(w.r.invocations[0].steps[0] == StepId(0));
    }
    assert(in_invocation(w.r, 0, StepId(0)));
    assert(w.r.emitted[0].invocation == 0);
    assert(emitted_at(w.sem, w.r, 0, StepId(0), out_node(), t));
    assert(chain_shape().valid.contains(t));
    assert(entry_owned(w.m, s));
    assert(delivered(chain_shape(), w, none, s));
    <OneByOne as StepRule<()>>::lemma_init(&OneByOne, w);
    <OneByOne as StepRule<()>>::lemma_append(&OneByOne, w, none, s);
    assert(steps_owned(w.m, none));
    lemma_owned_push(chain_shape(), w, none, s);
    lemma_sent_push(none, s);
    assert(sent(h) =~= s.chunks());
}

/// The end-to-end theorem instantiated at the radix policy and the test rule, which meet its trait
/// bounds; the core's and the engine's premises stay premises here.
pub proof fn lemma_e2e_for_test_plugins<F: CheckpointFormat, C: CodecList>(
    pe: SemanticsEnv,
    w: Served,
    rule: OneByOne,
    k: Checkpoint<F>,
)
    requires
        seal_data(w.d, pe),
        seal_physical(w.d),
        policy_env_ok(pe),
        env_matches(pe, w.sem),
        reachable(w.sem, w.d, w.r),
        w.r.invocations.len() > 0,
        run_wf(w.d, w.r),
        device_trace_ok(w.d, w.r),
        startup_ints_ok(w.d, w.r),
        invocations_args_ok(w.d, w.r),
        int_carry_ok(w.d, w.r),
        unordered_invocations_disjoint(w.d, w.r),
        rule_requests_ok::<(), OneByOne>(w, rule),
        rule_checked::<(), OneByOne>(w.d, pe, rule),
    ensures
        serve_holds(w.sem, w.d, w.r),
        physical_safety_holds(w.d, w.r),
        weights_loaded::<F, C>(w.d, w.r, k) ==> serves_checkpoint::<F, C>(w.d, w.r.weights, k),
{
    let last = (w.r.invocations.len() - 1) as nat;
    lemma_reachable_unfinished(w.sem, w.d, w.r);
    lemma_cut_whole(w.sem, w.d, w.r);
    lemma_map_upto_whole(
        w,
        <OneByOne as DecodeSpec<()>>::links(<OneByOne as DecodeSpec<()>>::words(&rule)),
    );
    assert(cut_served(w, last) == w);
    reveal(unfinished_serving);
    reveal(e2e_physical);
    reveal(e2e_serving);
    theorem_e2e::<RadixCache, (), OneByOne, F, C>(pe, w, rule, k, last);
}

} // verus!
#[cfg(test)]
mod tests {
    use crate::chain::OneByOne;
    use coral_runtime_execution::session::opened_rule::{open_rule, RuleRefusal};
    use coral_graph_ir::data::{GraphData, PaddingSpecData, RegisteredSpec};
    use coral_plan_ir::data::{DeploymentData, PolicyData};
    use coral_graph_ir::ids::NodeIx;
    use coral_plan_ir::plugin::decode::DecodeSpec;
    use coral_plan_ir::plugin::links::{FeedLink, Links};
    use coral_graph_ir::plugin::list::{Cons, Named};
    use coral_plan_ir::plugin::Plugins;
    use coral_runtime_plugin::plugin::step_rule::{
        Advance, Candidates, Commit, CommitOutput, Depths, StepRule,
    };
    use coral_spec::serving::request::Depth;
    use coral_runtime_plugin::plugin::{Request, TensorData, TensorRef};
    use vstd::prelude::*;

    /// The library the test deployment is checked against: the test rule alone.
    type Lib = Plugins<(), (), (), Cons<OneByOne, ()>>;

    /// The decode table with one row for each `(id, words)`, in an otherwise empty deployment.
    fn with_rows(rows: &[(&str, &[u64])]) -> DeploymentData {
        let decode = rows
            .iter()
            .map(|(id, w)| RegisteredSpec {
                id: (*id).to_string(),
                attributes: w.to_vec(),
            })
            .collect();
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode,
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        }
    }

    /// The session takes its rule from the deployment: the first row that names it. A table without
    /// such a row, and a row whose words the rule refuses, are refused by name; a later good row
    /// does not rescue the first.
    #[test]
    fn the_rule_is_the_first_row_that_names_it() {
        let id = "test.rules/one-by-one";
        let open = |rows: &[(&str, &[u64])]| {
            open_rule::<Lib, OneByOne, _>(&with_rows(rows)).map(|(OneByOne, row)| row.0)
        };
        assert_eq!(open(&[(id, &[])]), Ok(0));
        assert_eq!(open(&[("test.rules/other", &[]), (id, &[])]), Ok(1));
        assert_eq!(open(&[]), Err(RuleRefusal::NoRow));
        assert_eq!(open(&[("test.rules/other", &[])]), Err(RuleRefusal::NoRow));
        assert_eq!(open(&[(id, &[7]), (id, &[])]), Err(RuleRefusal::Words));
    }

    /// `OneByOne`, except that a record may add `WIDTH` steps to a request, and that an input step
    /// before the last row is of stage `INPUT`. Its one word, if it has one, says that no step
    /// takes in a word that the host feeds (0), or that a step may read one on the GPU (1). A test
    /// rule, unverified.
    #[derive(Debug, PartialEq)]
    struct Like<const WIDTH: u32, const INPUT: u64>;

    impl<const WIDTH: u32, const INPUT: u64> Named for Like<WIDTH, INPUT> {
        fn id_exec() -> &'static str {
            "test.rules/like"
        }
    }

    impl<const WIDTH: u32, const INPUT: u64> DecodeSpec<()> for Like<WIDTH, INPUT> {
        fn of_words(w: &[u64]) -> Option<Self> {
            matches!(w, [] | [0] | [1]).then_some(Like)
        }

        fn links_exec(w: &[u64]) -> Links {
            let links = Links {
                input_stage: INPUT,
                ..<OneByOne as DecodeSpec<()>>::links_exec(&[])
            };
            match w.first() {
                None => links,
                Some(0) => Links {
                    fed: false,
                    ..links
                },
                Some(_) => Links {
                    feed: Some(FeedLink {
                        edge: 2,
                        join: NodeIx(0),
                        from: links.output,
                    }),
                    ..links
                },
            }
        }

        fn check_matches_deployment(_: &[u64], d: &DeploymentData) -> Result<(), &'static str> {
            <OneByOne as DecodeSpec<()>>::check_matches_deployment(&[], d)
        }
    }

    impl<const WIDTH: u32, const INPUT: u64> StepRule<()> for Like<WIDTH, INPUT> {
        type ReqState = ();

        fn width_exec(&self) -> u32 {
            WIDTH
        }

        fn valid(&self, out: &TensorRef<'_>) -> bool {
            <OneByOne as StepRule<()>>::valid(&OneByOne, out)
        }

        fn admits(&self, q: &Request) -> bool {
            <OneByOne as StepRule<()>>::admits(&OneByOne, q)
        }

        fn max_steps_exec(&self, q: &Request) -> Option<u64> {
            <OneByOne as StepRule<()>>::max_steps_exec(&OneByOne, q)
        }

        fn client_seed_exec(&self, q: &Request) -> Option<u64> {
            <OneByOne as StepRule<()>>::client_seed_exec(&OneByOne, q)
        }

        fn leaf_shape_exec(&self, n: NodeIx, by_place: bool) -> Vec<u64> {
            <OneByOne as StepRule<()>>::leaf_shape_exec(&OneByOne, n, by_place)
        }

        fn place_leaf_exec(&self, on: &Depths, at: Ghost<Depth>, n: NodeIx) -> TensorData {
            <OneByOne as StepRule<()>>::place_leaf_exec(&OneByOne, on, at, n)
        }

        fn request_leaf_exec(
            &self,
            q: &Request,
            seed: u64,
            on: &Depths,
            at: Ghost<Depth>,
            n: NodeIx,
        ) -> TensorData {
            <OneByOne as StepRule<()>>::request_leaf_exec(&OneByOne, q, seed, on, at, n)
        }

        fn start(&self, q: &Request) {
            <OneByOne as StepRule<()>>::start(&OneByOne, q)
        }

        fn feed_check(
            &self,
            last: &[Option<TensorRef<'_>>],
            up: &[Option<u32>],
            fed: &[TensorRef<'_>],
        ) -> bool {
            <OneByOne as StepRule<()>>::feed_check(&OneByOne, last, up, fed)
        }

        fn commit<'a>(&self, c: &Candidates<'a>, state: &mut ()) -> Advance<'a> {
            <OneByOne as StepRule<()>>::commit(&OneByOne, c, state)
        }

        fn cut(&self, c: &Commit<'_>, q: &Request, before: u64) -> CommitOutput {
            <OneByOne as StepRule<()>>::cut(&OneByOne, c, q, before)
        }
    }

    /// What verified startup says of a deployment whose one row names such a rule with the words
    /// `words`, good but for the rule itself.
    fn open_like<const WIDTH: u32, const INPUT: u64>(words: &[u64]) -> Result<u64, RuleRefusal> {
        let d = with_rows(&[("test.rules/like", words)]);
        open_rule::<Plugins<(), (), (), Cons<Like<WIDTH, INPUT>, ()>>, Like<WIDTH, INPUT>, _>(&d)
            .map(|(_, row)| row.0)
    }

    /// A rule whose record may add two steps to a request opens if the host feeds each step its
    /// word. It is refused by name if its steps take in no such word, and if a step may read its
    /// word on the GPU.
    #[test]
    fn a_rule_of_width_two_opens_only_if_the_host_feeds_it() {
        assert_eq!(open_like::<2, 2>(&[]), Ok(0));
        assert_eq!(open_like::<2, 2>(&[0]), Err(RuleRefusal::Width));
        assert_eq!(open_like::<2, 2>(&[1]), Err(RuleRefusal::Width));
        assert_eq!(open_like::<1, 2>(&[]), Ok(0));
    }

    /// A rule whose output steps are of the stage of an input step is refused by name: `OneByOne`'s
    /// output steps are of stage 0. So is one of two steps a record.
    #[test]
    fn a_rule_with_one_stage_for_input_and_output_is_refused() {
        assert_eq!(open_like::<1, 0>(&[]), Err(RuleRefusal::OneStage));
        assert_eq!(open_like::<2, 0>(&[]), Err(RuleRefusal::OneStage));
    }
}
