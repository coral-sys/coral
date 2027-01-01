//! **A token that a step takes on the device, asked once at verified startup**
//! ([`check_fed_token`], for a rule with a feed edge). Such a step takes the token from the picks
//! of the step before it, and the host reads the same picks. The claim reads the run as if the host
//! had given each token that it has read since. Two checks of the plans show that this changes no
//! other value:
//! - `check_join_apart`: whatever else a program computes, it sees the token through the value of
//!   the node that takes it in, and it takes the token from memory as the program found it;
//! - `check_fed_outputs_promised`: a program that computes the picks leaves one number for each,
//!   whatever its inputs were, and stores it in one place.
//!
//! A rule without a feed edge is asked nothing, and `fed_token_ok` says nothing of its plans.
use super::VerifiedStartupError;
use coral_graph_ir::data::NodeIdData;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{cert_den, reference_node_id};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::IdList;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::lemma_contracts_named;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::fed_outputs_promised::{is_fed, lemma_fed_outputs_promised};
use coral_plan_dataflow::fed_outputs_promised::check_fed_outputs_promised;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::values_src::contracts_named;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::derived_links::{lemma_output_alone, links_at_bases, output_alone, words_kept};
use coral_plan_ir::plugin::decode::DecodeAt;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::{decode_ok, decode_spec_ok};
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
use coral_plan_ir::refusal::{Refusal, Site};
use coral_plan_ir::word_join::check_join_apart;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::word_join::lemma_join_apart;
use coral_plan_verifier::verify::VerifiedDeployment;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::{lemma_plan_rule_facts, library_facts};
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::rule_of_row;
use coral_runtime_table_checks::session_library::SessionLibrary;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{optimized_graph, Deployment};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::GraphNodeId;
use coral_spec::model::value::RuleIx;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::word_at;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::every_word;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{
    joins::{is_source, join_apart, sources_apart},
    promised::sources_promised,
};
use vstd::prelude::*;

verus! {

/// **A step that takes its token on the device takes the token that the host reads**, as far as the
/// plans decide it, for a rule with links `l`. Without a feed edge it says nothing.
// verus-lint: allow(no-new-open-spec): what verified startup gives, which the session's proof of the run as it is read opens
#[verifier::opaque]
pub open spec fn fed_token_ok(cx: CodecEnv, d: Deployment, l: LinksV) -> bool {
    l.feed is Some ==> {
        let a = word_at(d, l, every_word());
        join_apart(d, a) && sources_promised(cx, d, a) && sources_apart(d, a)
    }
}

/// Why the picks of a plan cannot be a later step's token (`check_fed_outputs_promised`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FedOutputRefused {
    /// What is wrong, in the words of the check.
    pub cause: &'static str,
    /// The plan, the unit and the output, as its port.
    pub site: Site,
}

/// The refusal as a startup says it.
fn refused(e: Refusal) -> (r: FedOutputRefused) {
    match e {
        Refusal::Failed { cause, site, .. } => FedOutputRefused { cause, site },
        Refusal::Unsupported(cause) => FedOutputRefused { cause, site: Site::none() },
        Refusal::Library(_) => FedOutputRefused {
            cause: "the library refused the policy table",
            site: Site::none(),
        },
    }
}

/// What the plan verifier found of the links of row `ix`, on the graph and on the certificate.
proof fn lemma_links_checked<L: SessionLibrary, R: StepRule<L::Ops>, I>(
    dd: DeploymentData,
    rule: R,
    ix: RuleIx,
) where L::Decodes: DecodeAt<L::Ops, R, I>
    requires
        library_facts::<L>(dd),
        admissible_data(dd.den().reference_graph, dd.den().cert),
        rule_of_row::<L::Ops, R>(dd, rule, ix),
        L::Decodes::index_of(dd.policy.decode@[ix.0 as int].id@) == <L::Decodes as DecodeAt<
            L::Ops,
            R,
            I,
        >>::pos(),
    ensures
        ({
            let (g, cert, l) = (dd.den().reference_graph, dd.den().cert, R::links(rule.words()));
            links_ok(g, l) && links_at_bases(l) && words_kept(g, cert, l) && output_alone(
                optimized_graph(dd.den()),
                l,
            )
        }),
{
    <L::Decodes as DecodeAt<L::Ops, R, I>>::lemma_at();
    reveal(decode_ok);
    assert(decode_spec_ok::<L::Ops, L::Decodes>(dd, ix.0 as int));
    assert(dd.den().reference_graph == dd.reference_graph.den() && dd.den().cert == cert_den(
        dd.cert@,
    ));
    lemma_output_alone(dd.den().reference_graph, dd.den().cert, R::links(rule.words()));
}

/// **Asks both checks of a rule with a feed edge**, or refuses by the name of the check that did.
/// `rule` is the rule of row `ix`, whose links are `links`.
pub fn check_fed_token<L: SessionLibrary, R: StepRule<L::Ops>, I>(
    deployment: &VerifiedDeployment<'_, L>,
    links: &Links,
    rule: Ghost<R>,
    ix: RuleIx,
) -> (r: Result<(), VerifiedStartupError>) where L::Decodes: DecodeAt<L::Ops, R, I>
    requires
        links@ == R::links(rule@.words()),
        rule_of_row::<L::Ops, R>(deployment.raw(), rule@, ix),
        L::Decodes::index_of(deployment.raw().policy.decode@[ix.0 as int].id@)
            == <L::Decodes as DecodeAt<L::Ops, R, I>>::pos(),
    ensures
        r is Ok ==> fed_token_ok(deployment.pe().codecs, deployment.d(), links@),
{
    let Some(f) = links.feed else {
        proof {
            reveal(fed_token_ok);
        }
        return Ok(());
    };
    let d = deployment.data();
    deployment.sealed_facts();
    deployment.rule_facts();
    proof {
        lemma_plan_rule_facts::<L>(deployment.raw(), deployment.keys());
        assert forall|q: int| 0 <= q < d.plans@.len() implies #[trigger] contracts_named(*d, q) by {
            lemma_contracts_named(*d, q);
        }
    }
    if let Err(e) = check_join_apart(d, links) {
        return Err(VerifiedStartupError::Join(e));
    }
    let fed = [NodeIdData { base: f.from, sub: 0 }];
    if let Err(e) = check_fed_outputs_promised::<L::Ops, L::Codecs>(d, &fed, &mut 0) {
        return Err(VerifiedStartupError::FedOutput(refused(e)));
    }
    proof {
        let a = word_at(d.den(), links@, every_word());
        lemma_links_checked::<L, R, I>(*d, rule@, ix);
        lemma_join_apart(*d, *links, every_word());
        assert forall|n: GraphNodeId| #[trigger] is_source(a, n) implies is_fed(fed@, n) by {
            reveal(is_source);
            reveal(is_fed);
            assert(a.feeds[0].output == reference_node_id(f.from.0));
            assert(fed@[0].den() == n);
        }
        lemma_fed_outputs_promised(deployment.pe().codecs, d.den(), fed@, a);
        reveal(fed_token_ok);
    }
    Ok(())
}

} // verus!
