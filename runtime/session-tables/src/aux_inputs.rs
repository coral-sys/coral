//! **The auxiliary inputs of a request, as they come in** ([`AuxiliaryInputLedger::of`]): whether
//! they fit the prompt, and the number of each value. The client's own thread does this, because it
//! compares values of some megabytes each; the engine's thread only gets the numbers. In a session
//! whose rule takes no auxiliary input it costs one look at a length.
use crate::numbers::{AuxiliaryInput, ValueNumbers};
use coral_plan_ir::plugin::links::Links;
use coral_graph_ir::plugin::text::same_text;
use coral_runtime_plugin::plugin::aux_inputs::{aux_inputs_check, AuxiliaryInputRefusal};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::aux_inputs::prompt_tokens_are;
use coral_runtime_plugin::plugin::{Request, SubmitError};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{begun, aux_inputs_fit, place_at, uses};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{input_tokens, ReqInput};
use std::sync::Arc;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;

mod of_proof;
#[cfg(verus_keep_ghost)]
use of_proof::*;

verus! {

/// The value `v` is the one that request `q` has at the input token where `v` says it stands: a
/// value of its kind begins there, and the claim's `uses` reads this very value at that input
/// token.
// verus-lint: allow(no-new-open-spec): the clause of lists_aux_inputs, which admission reads of each value
pub open spec fn aux_input_placed_correctly(l: LinksV, q: ReqInput, v: AuxiliaryInput) -> bool {
    &&& v.kind < l.aux_input_kinds.len() && v.token_index < input_tokens(q).len() && place_at(
        l.aux_input_kinds[v.kind as int],
        q,
        v.token_index as int,
    ) == Some(0nat)
    &&& uses(l.aux_input_kinds[v.kind as int], q, v.token_index as int) matches Some(j) && 0 < j
        < q.inputs.len() && q.inputs[j as int].data == v.value.spec_data()
}

/// **`vs` is the list of the auxiliary inputs of request `q`**, for a rule with the links `l` and
/// with numbers of the ledger `at`: they fit the prompt (`aux_inputs_fit`), each value stands where
/// it says, and the list has a value wherever one begins in the prompt. For a rule that takes no
/// auxiliary input it says only that the list is empty; a request with an auxiliary input is then
/// refused where its input tokens are read.
#[verifier::opaque]
pub open spec fn lists_aux_inputs(
    l: LinksV,
    at: Loc,
    q: ReqInput,
    vs: Seq<AuxiliaryInput>,
) -> bool {
    &&& forall|i: int| 0 <= i < vs.len() ==> (#[trigger] vs[i]).value.ledger() == at
    &&& l.aux_input_kinds.len() == 0 ==> vs.len() == 0
    &&& l.aux_input_kinds.len() > 0 ==> {
        &&& aux_inputs_fit(l, q)
        &&& forall|i: int| 0 <= i < vs.len() ==> aux_input_placed_correctly(l, q, #[trigger] vs[i])
        &&& forall|r: int, k: int|
            0 <= r < input_tokens(q).len() && 0 <= k < l.aux_input_kinds.len()
                && #[trigger] place_at(l.aux_input_kinds[k], q, r) == Some(0nat) ==> exists|i: int|
                0 <= i < vs.len() && (#[trigger] vs[i]).token_index == r && vs[i].kind == k
    }
}

/// **What the clients of a session need to give auxiliary inputs**: the kinds that its rule takes,
/// and the ledger of its numbers.
pub struct AuxiliaryInputLedger {
    links: Links,
    numbers: Arc<ValueNumbers>,
}

impl AuxiliaryInputLedger {
    /// The rule's links.
    pub closed spec fn links(&self) -> LinksV {
        self.links@
    }

    /// The ledger that gives the numbers.
    pub closed spec fn ledger(&self) -> Loc {
        self.numbers.id()
    }

    /// For a session whose rule has the links `links` and whose steps know the numbers of
    /// `numbers`.
    pub fn new(links: Links, numbers: Arc<ValueNumbers>) -> (r: Self)
        ensures
            r.links() == links@ && r.ledger() == numbers.id(),
    {
        AuxiliaryInputLedger { links, numbers }
    }

    /// **The auxiliary inputs of request `r`**, each value with its number, in the order of the
    /// prompt. `Err`: they do not fit the prompt, and why; or there is no number left for a new
    /// value, and waiting does not help.
    pub fn of(&self, r: &Request) -> (v: Result<Vec<AuxiliaryInput>, SubmitError>)
        ensures
            v matches Ok(vs) ==> lists_aux_inputs(self.links(), self.ledger(), r.den(), vs@),
            v matches Err(e) ==> !(e is Faulted),
    {
        let kinds = &self.links.aux_input_kinds;
        let mut out: Vec<AuxiliaryInput> = Vec::new();
        if kinds.is_empty() {
            proof {
                reveal(lists_aux_inputs);
            }
            return Ok(out);
        }
        if let Err(f) = aux_inputs_check(&self.links, r) {
            return Err(SubmitError::AuxiliaryInputRefused { why: f.why, at: f.at as u64 });
        }
        let Some(words) = r.inputs[0].data.as_ref().words() else {
            return Err(SubmitError::Invalid);
        };
        let ghost (l, at, q) = (self.links@, self.numbers.id(), r.den());
        proof {
            assert(q.inputs[0] == r.inputs@[0]@);
        }
        // For each kind, the place in the list of inputs after the value of that kind that was
        // taken last.
        let mut next: Vec<usize> = Vec::with_capacity(kinds.len());
        while next.len() < kinds.len()
            invariant
                next@.len() <= kinds@.len(),
                forall|x: int| 0 <= x < next@.len() ==> next@[x] == 1,
            decreases kinds@.len() - next@.len(),
        {
            next.push(1);
        }
        let mut row: usize = 0;
        proof {
            assert(out@ =~= Seq::empty());
            lemma_walk_starts(l, at, q, next@);
        }
        while row < words.len()
            invariant
                next@.len() == kinds@.len() && *kinds == self.links.aux_input_kinds,
                l == self.links@ && at == self.numbers.id() && q == r.den() && aux_inputs_fit(l, q),
                prompt_tokens_are(q, words@) && row <= words@.len(),
                forall|x: int| 0 <= x < next@.len() ==> 1 <= #[trigger] next@[x] <= r.inputs@.len(),
                all_next(l, q, next@, row as int, 0) && taken(l, at, q, out@, row as int, 0),
            decreases words@.len() - row,
        {
            let w = words.word(row);
            let mut k: usize = 0;
            while k < kinds.len()
                invariant
                    k <= kinds@.len() && next@.len() == kinds@.len() && *kinds
                        == self.links.aux_input_kinds,
                    l == self.links@ && at == self.numbers.id() && q == r.den() && aux_inputs_fit(
                        l,
                        q,
                    ),
                    prompt_tokens_are(q, words@) && row < words@.len() && w is Some && w->0
                        == words@[row as int],
                    forall|x: int|
                        0 <= x < next@.len() ==> 1 <= #[trigger] next@[x] <= r.inputs@.len(),
                    all_next(l, q, next@, row as int, k as int) && taken(
                        l,
                        at,
                        q,
                        out@,
                        row as int,
                        k as int,
                    ),
                decreases kinds@.len() - k,
            {
                let begins = match (&kinds[k].places, w) {
                    (Some(p), Some(w)) => w == p.first as i128,
                    _ => false,
                };
                let ghost b = l.aux_input_kinds[k as int];
                proof {
                    assert(b == kinds@[k as int]@);
                    assert(coral_spec::serving::aux_inputs::prompt_token_at(q, row as int)
                        == words@[row as int]);
                }
                if begins {
                    let mut j = next[k];
                    let ghost c = begun(b, q, row - 1);
                    proof {
                        reveal(all_next);
                        assert(next_right(q.inputs, b.name, next@[k as int] as nat, c));
                    }
                    while j < r.inputs.len() && !same_text(
                        r.inputs[j].name.as_str(),
                        kinds[k].name.as_str(),
                    )
                        invariant
                            1 <= j <= r.inputs@.len() && k < kinds@.len() && b.name
                                == kinds@[k as int].name@ && q == r.den(),
                            next_right(q.inputs, b.name, j as nat, c),
                        decreases r.inputs@.len() - j,
                    {
                        proof {
                            assert(q.inputs[j as int] == r.inputs@[j as int]@);
                            lemma_walk_past(q.inputs, b.name, j as nat, c);
                        }
                        j += 1;
                    }
                    if j >= r.inputs.len() {
                        return Err(SubmitError::Invalid);
                    }
                    let Some(value) = self.numbers.number(&r.inputs[j].data) else {
                        return Err(
                            SubmitError::AuxiliaryInputRefused {
                                why: AuxiliaryInputRefusal::NoNumber,
                                at: j as u64,
                            },
                        );
                    };
                    let v = AuxiliaryInput { kind: k, token_index: row, value };
                    proof {
                        assert(q.inputs[j as int] == r.inputs@[j as int]@);
                        lemma_walk_takes(l, at, q, next@, out@, v, j);
                    }
                    out.push(v);
                    next.set(k, j + 1);
                } else {
                    proof {
                        lemma_walk_skips(l, at, q, next@, out@, row as int, k as int);
                    }
                }
                k += 1;
            }
            proof {
                lemma_walk_row(l, at, q, next@, out@, row as int);
            }
            row += 1;
        }
        proof {
            lemma_walk_ends(l, at, q, out@);
        }
        Ok(out)
    }
}

/// Control: a value that stands at an input token where no value of its kind begins is refused.
proof fn lemma_other_position_refused(l: LinksV, at: Loc, q: ReqInput, vs: Seq<AuxiliaryInput>)
    requires
        l.aux_input_kinds.len() > 0 && vs.len() > 0 && vs[0].kind < l.aux_input_kinds.len(),
        place_at(l.aux_input_kinds[vs[0].kind as int], q, vs[0].token_index as int) != Some(0nat),
    ensures
        !lists_aux_inputs(l, at, q, vs),
{
    reveal(lists_aux_inputs);
    assert(!aux_input_placed_correctly(l, q, vs[0]));
}

} // verus!
#[cfg(test)]
mod tests;
