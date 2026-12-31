//! **Of which tokens the rows are made that the drafter's first pass keeps.** The session holds one
//! table of tokens against the text behind a page's end, so a start asks that every lookup in front
//! of the last row that the first pass keeps takes its token from that table alone. The drafter's
//! kernel does more than look up: it reads the row that the model left and the weights of two
//! norms, which are numbers of 16 bits. So a start asks the decode rule too whether the model has a
//! token that needs more.
use super::*;
use coral_decode_rules::token::rule::token_links_exec;
use coral_decode_rules::token::sample_one::VOCAB_WORD;
use coral_runtime_execution::session::opened_plans::wide_tokens::check_has_wide_token;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_uploads::open_uploads;
use coral_runtime_table_checks::staged_facts::record_writer::plain::open_plain_writer;
use coral_runtime_table_checks::staged_facts::record_writer::WriterFault;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::library::Library;
use coral_test_plans::libraries::Fp8Rule;

/// What a start says of plan `q`'s writer, had the model `tokens` tokens: whether the rows that it
/// keeps are of a table that somebody holds.
fn said(d: &DeploymentData, q: usize, tokens: u64) -> Result<Result<bool, WriterFault>, String> {
    let places = open_places(d, q, &mut 0).map_err(|e| format!("plan {q}: {e:?}"))?;
    let uploads = open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0)
        .map_err(|e| format!("plan {q}: {e:?}"))?;
    let mut words = d.policy.decode[0].attributes.clone();
    words[VOCAB_WORD] = tokens;
    let rule =
        <Fp8Rule as DecodeSpec<<Fp8Library as Library>::Ops>>::of_words(&words).ok_or("no rule")?;
    let wide = check_has_wide_token::<<Fp8Library as Library>::Ops, Fp8Rule>(&rule);
    let writer = open_plain_writer(
        d,
        q,
        &places,
        &uploads,
        token_links_exec(&words).input_node,
        wide,
        &mut 0,
    );
    Ok(writer.map(|w| w.first_pass_tokens.is_some()))
}

/// **Every plan of the drafter is taken, and its first pass's tokens are those of the table that
/// the session holds.** **Planted**: each plan for a model with 60,000 tokens or with 65,536, any
/// of which a number of 16 bits could be, is refused by that name; with one token more it is taken.
#[test]
fn the_first_pass_takes_its_tokens_from_the_table_that_the_session_holds() -> Result<(), String> {
    let (p, _) = built()?;
    let d = &p.deployment;
    let mut plans = 0;
    for q in (0..d.plans.len()).filter(|q| proposes_x(d, *q, &mut 0)) {
        for tokens in [d.policy.decode[0].attributes[VOCAB_WORD], 65_537] {
            assert_eq!(said(d, q, tokens)?, Ok(true), "plan {q}, {tokens} tokens");
        }
        for few in [60_000, 65_536] {
            let said = said(d, q, few)?;
            assert!(
                matches!(said, Err(WriterFault::NarrowTokens { .. })),
                "plan {q}, {few} tokens: {said:?}"
            );
        }
        plans += 1;
    }
    let several = CLASSES.into_iter().filter(|(_, n)| *n > 1).count();
    assert_eq!(plans, CLASSES.len() + several);
    println!("FIRST TOKENS: {plans} plans");
    Ok(())
}
