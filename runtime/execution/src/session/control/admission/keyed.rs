//! **The keys of a request's rows** (`keyed_rows`): the tokens of its prompt, with the number of an
//! auxiliary input added at each place where one stands. If the graph takes no kind of auxiliary
//! input, a row's key is its token and nothing is changed.
#[cfg(verus_keep_ghost)]
use super::{input_tokens_of, input_tokens, input_tokens_mean_same};
use super::{Request, StepSchema, SubmitError};
use coral_runtime_session_tables::lineage::keys::{key_at, put_key};
use coral_runtime_session_tables::lineage::requests::keyed::collect_number_facts;
use coral_runtime_session_tables::numbers::AuxiliaryInput;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    aux_inputs::lists_aux_inputs,
    lineage::{
        step_graph_links, schema_links, schema_ok,
        keys::{lemma_no_kind, input_tokens_computed_after, value_links, token_id_in},
        lemma_step_graph_links, lemma_link_kinds, keys, one_named,
        requests::{
            keyed::{
                tokens_keyed_below, lemma_keyed_all, lemma_keyed_begins, lemma_keyed_none,
                lemma_keyed_place, lemma_keyed_text, PendingValue, KeyingProgress, Keying,
            },
            map::aux_inputs_keyed,
            values::{lemma_input_tokens_plain, input_tokens_keyed},
            ReqLine,
        },
    },
    numbers::named_by,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::aux_inputs::lemma_tokens_alone;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::together_end;
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
use vstd::prelude::*;
use vstd::resource::Loc;

verus! {

/// The bytes `b` are the keys of request `r`'s rows: what the lineage requires of them
/// (`input_tokens_keyed`), and what the release claim says of them (`aux_inputs_keyed`).
// verus-lint: allow(no-new-open-spec): the two facts that registering a request takes
// verus-lint: allow(bytes): a request's rows as the lineage has them
pub(super) open spec fn keys_right(
    g: StepSchema,
    l: LinksV,
    r: Request,
    b: Seq<u8>,
    aux_inputs: Map<(nat, nat), TensorDataV>,
) -> bool {
    &&& input_tokens_keyed(g.links(), r.den(), input_tokens_of(g, b), aux_inputs)
    &&& forall|rl: ReqLine|
        rl.input == r.den() && rl.tokens == input_tokens_of(g, b) && rl.aux_inputs == aux_inputs
            ==> #[trigger] aux_inputs_keyed(l, rl)
}

/// If the schema takes no kind of auxiliary input, the tokens are the keys.
proof fn lemma_no_kind_keyed(
    g: StepSchema,
    l: LinksV,
    r: Request,
    b: Seq<u8>,
    aux_inputs: Map<(nat, nat), TensorDataV>,
)
    requires
        g.values@.len() == 0 && schema_links(g) == step_graph_links(l) && r.inputs@.len() == 1,
        input_tokens_mean_same(input_tokens(r.den()), input_tokens_of(g, b)),
    ensures
        keys_right(g, l, r, b, aux_inputs),
{
    lemma_step_graph_links(l);
    lemma_link_kinds(g);
    let vs = value_links(l);
    assert(vs.len() == 0 && l.aux_input_kinds.len() == 0);
    lemma_input_tokens_plain(g.links(), r.den(), input_tokens_of(g, b), aux_inputs);
    lemma_tokens_alone(l, r.den());
    assert forall|rl: ReqLine|
        rl.input == r.den() && rl.tokens == input_tokens_of(g, b) && rl.aux_inputs
            == aux_inputs implies #[trigger] aux_inputs_keyed(l, rl) by {
        reveal(aux_inputs_keyed);
        assert forall|i: int| 0 <= i < rl.tokens.len() implies #[trigger] together_end(
            l,
            rl.input,
            i,
        ) == i + input_tokens_computed_after(vs, token_id_in(rl.tokens[i])) < rl.tokens.len() by {
            lemma_no_kind(vs, token_id_in(rl.tokens[i]));
        }
    }
}

/// **The rows `token_ids` of request `r` as keys**: at each place of an auxiliary input, the token
/// with the number of that input, and every other token unchanged. `aux_inputs`: the auxiliary
/// inputs of the request, as they were judged when it was received. `Err`: a second input in a
/// session without a kind of auxiliary input, a key that does not fit 32 bits, or a token outside
/// every auxiliary input that is not below the lowest placeholder token.
pub(super) fn keyed_rows(
    g: &StepSchema,
    token_ids: Vec<u8>,
    r: &Request,
    aux_inputs: &[AuxiliaryInput],
    Ghost(l): Ghost<LinksV>,
    Ghost(at): Ghost<Loc>,
) -> (res: Result<Vec<u8>, SubmitError>)
    requires
        schema_ok(*g) && schema_links(*g) == step_graph_links(l),
        input_tokens_mean_same(input_tokens(r.den()), input_tokens_of(*g, token_ids@))
            && r.inputs@.len() > 0,
        lists_aux_inputs(l, at, r.den(), aux_inputs@),
    ensures
        res matches Ok(b) ==> b@.len() == token_ids@.len() && keys_right(
            *g,
            l,
            *r,
            b@,
            named_by(aux_inputs@),
        ) && (g.values@.len() == 0 ==> b@ == token_ids@),
        res matches Err(e) ==> e is Invalid,
{
    if g.values.is_empty() {
        if r.inputs.len() != 1 {
            return Err(SubmitError::Invalid);
        }
        proof {
            lemma_no_kind_keyed(*g, l, *r, token_ids@, named_by(aux_inputs@));
        }
        return Ok(token_ids);
    }
    let mut token_ids = token_ids;
    let (low, span) = g.key_range();
    let tokens = token_ids.len() / 4;
    // How many places of the auxiliary input that began last are still to come, and what its number
    // adds to each token.
    let (mut left, mut add): (u32, u64) = (0, 0);
    let (mut token_index, mut next): (usize, usize) = (0, 0);
    let Ghost(known) = collect_number_facts(aux_inputs, Ghost(l), Ghost(at), Ghost(r.den()));
    let ghost (q, named, first) = (r.den(), named_by(aux_inputs@), token_ids@);
    let ghost mut due = PendingValue { kind: 0, number: 0, left: 0, key_offset: 0 };
    let ghost of = Keying { g: *g, l, q, named, token_ids: first };
    proof {
        lemma_keyed_none(of, at, aux_inputs@, due);
    }
    while token_index < tokens
        invariant
            tokens == token_ids@.len() / 4 && token_index <= tokens && next <= aux_inputs@.len(),
            of == (Keying { g: *g, l, q, named, token_ids: first }) && token_ids@.len()
                == first.len() && low == keys::low(g.links()) && span == keys::span(g.links()),
            lists_aux_inputs(l, at, q, aux_inputs@) && named == named_by(aux_inputs@),
            forall|j: int|
                0 <= j < aux_inputs@.len() ==> one_named(#[trigger] aux_inputs@[j], known),
            tokens_keyed_below(of, KeyingProgress { b: token_ids@, i: token_index as int, d: due })
                && due.left == left && due.key_offset == add,
            add <= 18446744065119617025,  // (2^32 - 1)^2

        decreases tokens - token_index,
    {
        let w = key_at(token_ids.as_slice(), token_index);
        if next < aux_inputs.len() && aux_inputs[next].token_index == token_index {
            let v = &aux_inputs[next];
            if v.kind >= g.values.len() {
                return Err(SubmitError::Invalid);
            }
            let number = v.value.number();
            assert(number * span <= 18446744065119617025) by {
                vstd::arithmetic::mul::lemma_mul_upper_bound(
                    number as int,
                    4294967295,
                    span as int,
                    4294967295,
                );
            }
            left = g.values[v.kind].tokens;
            add = number as u64 * span as u64;
            proof {
                let ghost was = due;
                due =
                PendingValue {
                    kind: v.kind as int,
                    number: number as nat,
                    left: left as nat,
                    key_offset: add as nat,
                };
                lemma_keyed_begins(
                    of,
                    at,
                    aux_inputs@,
                    known,
                    KeyingProgress { b: token_ids@, i: token_index as int, d: was },
                    next as int,
                    due,
                );
            }
            next += 1;
        }
        if left > 0 {
            let key = w as u64 + add;
            if key > u32::MAX as u64 {
                return Err(SubmitError::Invalid);
            }
            let ghost before = token_ids@;
            put_key(&mut token_ids, token_index, key as u32);
            left -= 1;
            proof {
                lemma_keyed_place(
                    of,
                    KeyingProgress { b: before, i: token_index as int, d: due },
                    token_ids@,
                    w,
                    key as u32,
                );
                due = PendingValue { left: left as nat, ..due };
            }
        } else if w >= low {
            return Err(SubmitError::Invalid);
        } else {
            proof {
                lemma_keyed_text(
                    of,
                    KeyingProgress { b: token_ids@, i: token_index as int, d: due },
                    w,
                );
            }
        }
        token_index += 1;
    }
    proof {
        lemma_keyed_all(of, token_ids@, due);
    }
    Ok(token_ids)
}

} // verus!
#[cfg(test)]
#[path = "keyed_tests.rs"]
mod tests;
