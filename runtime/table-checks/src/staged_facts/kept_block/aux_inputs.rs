//! **The tables of the values that batch tokens read and of the batch tokens that are computed
//! together**, column by column (`record_aux_inputs`): one word for each batch token, as the
//! session says it. The words after the last batch token are 0.
use super::super::record_aux_inputs::TokenAuxiliaryInput;
use coral_plan_input_tables::column::{put, Column};
use coral_plan_input_tables::table::clear;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::empty_from,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

#[allow(
    missing_docs,
    reason = "verus! makes methods for the fields of the cases, without docs"
)]
mod aux_input_column {
    use vstd::prelude::*;
    verus! {

/// Which word of a batch token a column has.
#[derive(Clone, Copy)]
pub enum AuxiliaryInputColumn {
    /// Whether it reads a value.
    Has,
    /// The unit that holds it.
    Unit,
    /// Which row a kernel takes for it, among the kernel's own rows and the kept units
    /// together.
    ValueIndex,
    /// One past the last position of its group.
    High,
    /// Its batch index.
    Req,
    /// Its position in the request.
    Pos,
}

} // verus!
}
pub use aux_input_column::AuxiliaryInputColumn;

verus! {

impl AuxiliaryInputColumn {
    /// The word of batch token `r`.
    // verus-lint: allow(no-new-open-spec): a few words that every use unfolds
    pub open spec fn of(self, r: TokenAuxiliaryInput) -> int {
        match self {
            AuxiliaryInputColumn::Has => if r.unit is Some {
                1
            } else {
                0
            },
            AuxiliaryInputColumn::Unit => if r.unit is Some {
                (r.unit->0).1 as int
            } else {
                0
            },
            AuxiliaryInputColumn::ValueIndex => r.at as int,
            AuxiliaryInputColumn::High => r.last + 1,
            AuxiliaryInputColumn::Req => r.req as int,
            AuxiliaryInputColumn::Pos => r.pos as int,
        }
    }

    /// `of`, computed.
    fn word(self, r: &TokenAuxiliaryInput) -> (v: i64)
        ensures
            v == self.of(*r),
    {
        match self {
            AuxiliaryInputColumn::Has => match r.unit {
                Some(_) => 1,
                None => 0,
            },
            AuxiliaryInputColumn::Unit => match r.unit {
                Some((_, unit)) => unit as i64,
                None => 0,
            },
            AuxiliaryInputColumn::ValueIndex => r.at as i64,
            AuxiliaryInputColumn::High => r.last as i64 + 1,
            AuxiliaryInputColumn::Req => r.req as i64,
            AuxiliaryInputColumn::Pos => r.pos as i64,
        }
    }
}

/// The word of step `t`, and 0 after the last step.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the steps do
pub open spec fn aux_input_word(
    tokens: Seq<TokenAuxiliaryInput>,
    w: AuxiliaryInputColumn,
    t: int,
) -> int {
    if 0 <= t < tokens.len() {
        w.of(tokens[t])
    } else {
        0
    }
}

/// The word `w` of each step, and 0 after the last step.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn aux_inputs_are(
    b: Seq<u8>,
    c: Column,
    tokens: Seq<TokenAuxiliaryInput>,
    w: AuxiliaryInputColumn,
) -> bool {
    forall|t: int| 0 <= t < c.n ==> #[trigger] word_of(b, c, t) == aux_input_word(tokens, w, t)
}

/// There is an entry for each of the record's `steps` steps, whose number fits a word, and a table
/// of `n` words has room for them.
#[verifier::opaque]
pub open spec fn aux_inputs_room(
    tokens: Seq<TokenAuxiliaryInput>,
    w: AuxiliaryInputColumn,
    steps: int,
    n: int,
) -> bool {
    tokens.len() == steps <= n && forall|t: int|
        0 <= t < tokens.len() ==> #[trigger] aux_input_word(tokens, w, t) <= i32::MAX
}

/// Whether a table of `n` words has room for the word `w` of the batch tokens of a record of
/// `steps` steps.
pub(super) fn aux_inputs_have_room(
    tokens: &[TokenAuxiliaryInput],
    w: AuxiliaryInputColumn,
    steps: usize,
    n: usize,
) -> (r: bool)
    ensures
        r ==> aux_inputs_room(tokens@, w, steps as int, n as int),
{
    if tokens.len() != steps || steps > n {
        return false;
    }
    let mut t: usize = 0;
    while t < tokens.len()
        invariant
            t <= tokens@.len() && forall|k: int|
                0 <= k < t ==> #[trigger] aux_input_word(tokens@, w, k) <= i32::MAX,
        decreases tokens@.len() - t,
    {
        if w.word(&tokens[t]) > i32::MAX as i64 {
            return false;
        }
        t += 1;
    }
    proof {
        reveal(aux_inputs_room);
    }
    true
}

/// **Writes the word `w` of each batch token.** `was`: how many the last record wrote.
pub(super) fn write_aux_inputs(
    b: &mut [u8],
    c: &Column,
    tokens: &[TokenAuxiliaryInput],
    w: AuxiliaryInputColumn,
    was: usize,
)
    requires
        c.wf(old(b)@.len() as int) && was <= c.n && c.kind == WordKindData::I32 && aux_inputs_room(
            tokens@,
            w,
            tokens@.len() as int,
            c.n as int,
        ),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        aux_inputs_are(final(b)@, *c, tokens@, w),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = tokens.len();
    let mut t: usize = 0;
    proof {
        reveal(aux_inputs_room);
        lemma_only_same(b@, *c);
    }
    while t < n
        invariant
            n == tokens@.len() && t <= n <= c.n && c.kind == WordKindData::I32,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            forall|k: int| 0 <= k < n ==> #[trigger] aux_input_word(tokens@, w, k) <= i32::MAX,
            forall|k: int|
                0 <= k < t ==> #[trigger] word_of(b@, *c, k) == aux_input_word(tokens@, w, k),
            forall|k: int|
                t <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - t,
    {
        let ghost mid = b@;
        assert(aux_input_word(tokens@, w, t as int) <= i32::MAX);
        put(b, c, t, w.word(&tokens[t]));
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
        }
        t += 1;
    }
    let ghost mid = b@;
    let end = if was < n {
        n
    } else {
        was
    };
    assert(empty_from(mid, *c, end as int, 0)) by {
        reveal(empty_from);
    }
    clear(b, c, n, end, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
        assert forall|k: int| 0 <= k < c.n implies #[trigger] word_of(b@, *c, k) == aux_input_word(
            tokens@,
            w,
            k,
        ) by {
            if k < n {
                assert(word_of(b@, *c, k) == word_of(mid, *c, k));
            }
        }
    }
}

} // verus!
