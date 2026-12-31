//! **What a record says of the values that its batch tokens read**, and of the batch tokens that
//! are computed together (`TokenAuxiliaryInput`). It is read off the keys of the input tokens and
//! the units that hold the values. In a session without a kind of value the list is empty and
//! nothing is looked at.
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::batch_tokens_match_lineage::{
    batch_token_matches_lineage, some_batch_token_matches_lineage, batch_tokens_match_lineage,
};
use coral_runtime_execution::session::control::rows::{InvocationPart, BatchedRequestNumbers};
use coral_runtime_execution::session::control::{FedToken, OpList, LinkInputs, CallRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    apart_rows::{lemma_links_ready, links_next},
    rows::lemma_next_first,
    writes::steps_before_request,
};
use coral_runtime_table_checks::staged_facts::record_aux_inputs::TokenAuxiliaryInput;
use coral_runtime_session_tables::lineage::keys::key_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::schema_ok;
use vstd::prelude::*;

verus! {

/// **One entry for each batch token of `parts`, in the order of the table**, about the value that
/// it reads. `xs`: how many steps each part runs, and after how many. Refused: a batch token whose
/// value no unit holds, and numbers that do not fit 32 bits.
pub(super) fn aux_input_words<O: OpList, R: StepRule<O>>(
    h: &EngineHandle<O, R>,
    parts: &[InvocationPart<'_>],
    xs: &[BatchedRequestNumbers],
) -> (r: Result<Vec<TokenAuxiliaryInput>, CallRefusal>)
    requires
        h.inv() && links_next(h.steps(), parts@, xs@),
    ensures
        r matches Ok(v) ==> batch_tokens_match_lineage(h.steps(), parts@, xs@, v@),
        h.steps().schema().values@.len() == 0 ==> (r matches Ok(v) && v@.len() == 0),
        r matches Err(why) ==> !(why is Faulted),
{
    let mut out: Vec<TokenAuxiliaryInput> = Vec::new();
    let g = h.schema();
    if g.values.is_empty() {
        proof {
            reveal(batch_tokens_match_lineage);
        }
        return Ok(out);
    }
    let ghost (d, n0) = (h.steps(), h.steps().step_graph().steps.len() as int);
    proof {
        h.lemma_steps();
        d.lemma_schema();
        lemma_links_ready(d, parts@, xs@);
    }
    let mut i: usize = 0;
    while i < parts.len()
        invariant
            i <= parts@.len() && h.inv() && d == h.steps() && d.inv() && parts@.len() == xs@.len()
                && *g == d.schema() && g.values@.len() > 0 && schema_ok(*g),
            n0 == d.step_graph().steps.len() && links_next(d, parts@, xs@) && out@.len()
                == steps_before_request(xs@, n0, i as int),
            forall|t: int|
                0 <= t < out@.len() ==> #[trigger] some_batch_token_matches_lineage(
                    d,
                    parts@,
                    xs@,
                    t,
                    out@[t],
                ),
        decreases parts@.len() - i,
    {
        proof {
            lemma_links_ready(d, parts@, xs@);
            lemma_next_first(
                d,
                parts@[i as int].link,
                xs@[i as int].steps.first as int,
                xs@[i as int].steps,
            );
        }
        let (p, s) = (&parts[i], &xs[i].steps);
        if s.count > u32::MAX - s.previous_step_count {
            return Err(CallRefusal::OutOfRange);
        }
        let token_ids = match &p.link.take {
            LinkInputs::Input { root, lo, hi } => match h.input_token_ids(root) {
                Some(w) if *hi as usize <= w.len() / 4 && *lo <= *hi && *hi - *lo
                    == s.count => Some((w, *lo as usize)),
                _ => return Err(CallRefusal::OutOfRange),
            },
            _ => None,
        };
        let mut j: u32 = 0;
        while j < s.count
            invariant
                i < parts@.len() == xs@.len() && *p == parts@[i as int] && *s == xs@[i as int].steps
                    && j <= s.count,
                h.inv() && d == h.steps() && d.inv() && *g == d.schema() && g.values@.len() > 0
                    && schema_ok(*g) && s.previous_step_count + s.count <= u32::MAX,
                p.link.take is Input == token_ids is Some,
                token_ids matches Some((w, lo)) ==> lo + s.count <= w@.len() / 4 && w@.len()
                    <= usize::MAX && (p.link.take matches LinkInputs::Input { root, lo: from, .. }
                    && d.fact_of(*root).input == w@ && from == lo),
                n0 == d.step_graph().steps.len() && xs@[i as int].steps.first == n0
                    + steps_before_request(xs@, n0, i as int) && out@.len() == steps_before_request(
                    xs@,
                    n0,
                    i as int,
                ) + j,
                forall|t: int|
                    0 <= t < out@.len() ==> #[trigger] some_batch_token_matches_lineage(
                        d,
                        parts@,
                        xs@,
                        t,
                        out@[t],
                    ),
            decreases s.count - j,
        {
            let pos = s.previous_step_count + j;
            // A token that the engine feeds is a token of text. A token that only the GPU has is
            // not known here: a plan with the table `at` opens no such batch token.
            let fed = match &p.link.take {
                LinkInputs::Fed { token_id: FedToken::Known(b), .. } if (j as usize) < b.len()
                    / 4 => key_at(b, j as usize),
                _ => 0,
            };
            let mut token = TokenAuxiliaryInput {
                unit: None,
                at: fed,
                first: pos,
                last: pos,
                req: p.batch_index,
                pos,
            };
            if let Some((w, lo)) = &token_ids {
                let x = key_at(w, *lo + j as usize);
                token.at = x;
                let read = g.value_read_by_key(x);
                proof {
                    d.lemma_row_read(p.link, j as int, w@, x, read);
                }
                if let Some((kind, number, place)) = read {
                    let Some((unit, _)) = h.value_unit(kind, number) else {
                        return Err(CallRefusal::NotStored);
                    };
                    let v = &g.values[kind];
                    // The value's row in unit 0, and the rows of the units before this one.
                    let (Some(token_id), Some(more)) = (
                        v.first.checked_add(place),
                        v.tokens.checked_mul(unit),
                    ) else {
                        return Err(CallRefusal::OutOfRange);
                    };
                    let Some(at) = token_id.checked_add(more) else {
                        return Err(CallRefusal::OutOfRange);
                    };
                    token.at = at;
                    token.unit = Some((kind, unit));
                    if v.together {
                        if place > pos || place >= v.tokens || v.tokens - 1 - place > u32::MAX
                            - pos {
                            return Err(CallRefusal::OutOfRange);
                        }
                        token.first = pos - place;
                        token.last = pos + (v.tokens - 1 - place);
                    }
                }
            }
            proof {
                if token_ids is None {
                    d.lemma_row_none(p.link, j as int);
                }
                assert(batch_token_matches_lineage(
                    d,
                    parts@[i as int],
                    xs@[i as int].steps,
                    j as int,
                    token,
                )) by {
                    reveal(batch_token_matches_lineage);
                }
                assert(some_batch_token_matches_lineage(d, parts@, xs@, out@.len() as int, token));
            }
            out.push(token);
            j += 1;
        }
        i += 1;
    }
    proof {
        reveal(batch_tokens_match_lineage);
    }
    Ok(out)
}

} // verus!
