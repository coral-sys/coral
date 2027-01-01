//! What each operator is in StableHLO: one function an operator, a composition of the builder's
//! calls, one module a family.
//!
//! A step has many items, and an operator of the graph speaks of one. So a lowering takes all items
//! at once: a value that each item has its own of is an array `[rows, length]` (or with the length
//! cut into dimensions), row `i` for item `i`. Rows past the live ones are computed as the others
//! are and mean nothing.
//!
//! An operator here is about one chip's arrays, with the words that it has there: in a plan that is
//! cut over chips, a node of G2 is one chip's part. What joins the chips is an operator of its own.
//! A choice is the one exception: the first chip makes it for all ([`chosen_by_the_first_chip`]),
//! and where each chip has a part of a token's logits, the chips share the rows.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
use crate::builder::ModuleBuilder;
use crate::ir::{Element, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, HloMeaning};
#[cfg(verus_keep_ghost)]
use crate::proofs::{given_bits::*, rows::OperandMeaning};
use crate::why::EmitError;
use vstd::prelude::*;

pub mod blocks;
pub mod chosen;
pub mod coded_rows;
pub mod dense;
pub mod ended_places;
pub mod entries;
pub mod exchange;
pub mod experts;
pub mod latent;
pub mod listed;
pub mod lists;
pub mod lying_rows;
pub mod pages;
pub mod part_scores;
pub mod raw_entry;
pub mod reads;
pub mod recurrent;
pub mod rounding;
pub mod row_lines;
pub mod rows;
pub mod rows_left;
pub mod search;
pub mod shared_out;
pub mod together;

verus! {

/// **What a norm computes on where it is given a sum that was rounded**: a word of the target,
/// since it changes the text. The numbers are the same over the reals. In f32 the second reads what
/// the reference engine's norm does, a rounding less between two layers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NormInput {
    /// The sum in the format that it is stored in.
    AsStored,
    /// The sum in f32, as `coral/add` computed it.
    BeforeRounding,
}

/// An input of an operator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OperatorInput {
    /// Each item's own: `[rows, length]`.
    Rows(Val),
    /// The same for all items, as its array lies: a weight, a table.
    Flat(Val),
}

impl OperatorInput {
    /// The value.
    // verus-lint: allow(no-new-open-spec): one field, which each operator's proof reads
    pub open spec fn val(self) -> Val {
        match self {
            OperatorInput::Rows(v) | OperatorInput::Flat(v) => v,
        }
    }

    /// What it is, as far as the builder has come.
    // verus-lint: allow(no-new-open-spec): one view of an operand, which each operator's proof unfolds
    pub open spec fn meaning(self, b: ModuleBuilder) -> OperandMeaning {
        match self {
            OperatorInput::Rows(v) => OperandMeaning::Rows(b.m(v)),
            OperatorInput::Flat(v) => OperandMeaning::Flat(b.m(v)),
        }
    }
}

/// The module has every input.
#[verifier::opaque]
pub open spec fn all_had(b: ModuleBuilder, inputs: Seq<OperatorInput>) -> bool {
    forall|k: int| 0 <= k < inputs.len() ==> b.has((#[trigger] inputs[k]).val())
}

/// The module has every input. It is asked before an operator adds a value of its own: a number
/// that no value had would name that one.
pub(crate) fn have_all(b: &ModuleBuilder, inputs: &[OperatorInput]) -> (r: bool)
    ensures
        r ==> all_had(*b, inputs@),
{
    let mut k: usize = 0;
    while k < inputs.len()
        invariant
            k <= inputs@.len(),
            forall|j: int| 0 <= j < k ==> b.has((#[trigger] inputs@[j]).val()),
        decreases inputs@.len() - k,
    {
        let known = match inputs[k] {
            OperatorInput::Rows(v) | OperatorInput::Flat(v) => b.knows(v),
        };
        if !known {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(all_had);
    }
    true
}

/// What the inputs are.
// verus-lint: allow(no-new-open-spec): what each lowering asks, which its proof unfolds
pub open spec fn meanings(b: ModuleBuilder, inputs: Seq<OperatorInput>) -> Seq<OperandMeaning> {
    inputs.map_values(|x: OperatorInput| x.meaning(b))
}

} // verus!
/// The operators whose result is a choice: a token, the experts of a row, or the entries of a text
/// that a row reads. Numbers that differ in
/// their last bits between two chips can give two choices, and then the chips would go on with
/// different ones.
const CHOICES: [&str; 4] = [
    "coral/sample",
    "coral/expert-choice",
    "coral/choice-by-scores",
    "coral/routed-choice",
];

/// Operator `id` chooses, and its result is given to all chips by [`operator`].
#[must_use]
pub fn is_choice(id: &str) -> bool {
    CHOICES.contains(&id)
}

/// The integers `x` of chip 0, on every chip: the sum over all chips, of which the others give
/// zeros.
///
/// # Errors
/// `x` is no integer: a choice is given on as the number that it is.
pub fn chosen_by_the_first_chip(b: &mut ModuleBuilder, x: Val) -> Result<Val, EmitError> {
    b.given_by_the_first_chip(x)
}

verus! {

/// The numbers `x` of chip 0, on every chip, as the bits that they are there. What each chip
/// computes from the same numbers is only believed to be the same.
///
/// # Errors
/// `x` is of a type whose bits are no integer's.
pub fn bits_of_the_first_chip(b: &mut ModuleBuilder, x: Val) -> (r: Result<Val, EmitError>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && old(b).has(x) ==> (r matches Ok(v) ==> {
            &&& final(b).has(v) && final(b).type_of(v) == old(b).type_of(x)
            &&& float_format(old(b).type_of(x).element) ==> numbers_given(
                final(b).m(v),
                old(b).m(x),
                old(b).on() as int,
            )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let element = b.element(x);
    let bits = match element {
        Element::I32 | Element::U32 | Element::F32 => Element::U32,
        Element::U16 | Element::Bf16 | Element::F16 => Element::U16,
        _ => Element::U8,
    };
    let own = b.bits_as(x, bits)?;
    let ghost m_own = b.m(own);
    let first = b.given_by_the_first_chip(own)?;
    let ghost m_first = b.m(first);
    let made = b.bits_as(first, element);
    proof {
        if was.wf() && was.has(x) && float_format(was.type_of(x).element) && made is Ok {
            let to = Ty { element: bits, shape: was.type_of(x).shape };
            was.lemma_typed_as(x);
            b.lemma_typed_as(first);
            b.lemma_typed_as(own);
            assert(m_own == means::bits_as(was.m(x), to));
            lemma_all_given(m_first, m_own, to, was.on() as int);
            lemma_numbers_given(was.m(x), m_first, (was.type_of(x), to), was.on() as int);
        }
    }
    made
}

} // verus!
verus! {

/// What is given of `x`, a value of four bytes a number.
pub(crate) open spec fn is_given(y: HloMeaning, x: HloMeaning, of: Ty, chips: int) -> bool {
    &&& of.element is F32 ==> numbers_given(y, x, chips)
    &&& of.element is I32 ==> counts_given(y, x, chips)
}

/// [`bits_of_the_first_chip`] of several values of each row, `[rows, n]` each, in one sum over the
/// chips. Each is of four bytes a number; integers are given as the numbers that they are.
///
/// # Errors
/// A value is no row of such numbers.
pub(crate) fn rows_of_the_first_chip(b: &mut ModuleBuilder, parts: &[Val]) -> (r: Result<
    Vec<Val>,
    EmitError,
>)
    ensures
        old(b).wf() ==> final(b).grows(*old(b)),
        old(b).wf() && (forall|j: int| 0 <= j < parts@.len() ==> old(b).has(#[trigger] parts@[j]))
            ==> (r matches Ok(vs) ==> {
            &&& vs@.len() == parts@.len()
            &&& forall|j: int|
                0 <= j < vs@.len() ==> final(b).has(#[trigger] vs@[j]) && final(b).type_of(vs@[j])
                    == old(b).type_of(parts@[j]) && is_given(
                    final(b).m(vs@[j]),
                    old(b).m(parts@[j]),
                    old(b).type_of(parts@[j]),
                    old(b).on() as int,
                )
        }),
{
    broadcast use {
        ModuleBuilder::lemma_keeps,
        ModuleBuilder::lemma_keeps_itself,
        ModuleBuilder::lemma_keeps_through,
    };

    let ghost was = *b;
    let ghost all = was.wf() && forall|j: int|
        0 <= j < parts@.len() ==> was.has(#[trigger] parts@[j]);
    let mut own: Vec<Val> = Vec::new();
    let mut j: usize = 0;
    while j < parts.len()
        invariant
            j <= parts@.len() && own@.len() == j && was == *old(b),
            all ==> forall|k: int| 0 <= k < parts@.len() ==> was.has(#[trigger] parts@[k]),
            all ==> was.wf(),
            was.wf() ==> b.grows(was),
            all ==> forall|k: int|
                0 <= k < j ==> b.has(#[trigger] own@[k]) && ({
                    let bits = Ty { element: Element::U32, shape: was.type_of(parts@[k]).shape };
                    b.type_of(own@[k]) == bits && b.m(own@[k]) == means::bits_as(
                        was.m(parts@[k]),
                        bits,
                    )
                }),
        decreases parts@.len() - j,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        let bits = b.bits_as(parts[j], Element::U32)?;
        own.push(bits);
        j += 1;
    }
    let ghost taken = *b;
    let first = b.rows_given_by_the_first_chip(own.as_slice())?;
    let ghost given = *b;
    let mut made: Vec<Val> = Vec::new();
    let mut k: usize = 0;
    while k < parts.len()
        invariant
            k <= parts@.len() && made@.len() == k && own@.len() == parts@.len(),
            was == *old(b),
            all ==> first@.len() == parts@.len(),
            all ==> forall|k: int| 0 <= k < parts@.len() ==> was.has(#[trigger] parts@[k]),
            all ==> was.wf() && given.wf(),
            was.wf() ==> b.grows(was) && given.grows(was) && b.grows(given),
            all ==> forall|k: int|
                0 <= k < parts@.len() ==> given.has(#[trigger] first@[k]) && ({
                    let bits = Ty { element: Element::U32, shape: was.type_of(parts@[k]).shape };
                    given.type_of(first@[k]) == bits && all_given(
                        given.m(first@[k]),
                        means::bits_as(was.m(parts@[k]), bits),
                        bits,
                        was.on() as int,
                    )
                }),
            all ==> forall|k: int|
                0 <= k < made@.len() ==> b.has(#[trigger] made@[k]) && b.type_of(made@[k])
                    == was.type_of(parts@[k]) && is_given(
                    b.m(made@[k]),
                    was.m(parts@[k]),
                    was.type_of(parts@[k]),
                    was.on() as int,
                ),
        decreases parts@.len() - k,
    {
        broadcast use {
            ModuleBuilder::lemma_keeps,
            ModuleBuilder::lemma_keeps_itself,
            ModuleBuilder::lemma_keeps_through,
        };

        if k >= first.len() {
            return Err(EmitError::Shape { at: "choice", why: "a part that was not given" });
        }
        let element = b.element(parts[k]);
        let v = b.bits_as(first[k], element)?;
        proof {
            if all {
                let of = was.type_of(parts@[k as int]);
                let bits = Ty { element: Element::U32, shape: of.shape };
                was.lemma_typed_as(parts@[k as int]);
                given.lemma_typed_as(first@[k as int]);
                if of.element is F32 {
                    lemma_numbers_given(
                        was.m(parts@[k as int]),
                        given.m(first@[k as int]),
                        (of, bits),
                        was.on() as int,
                    );
                }
                if of.element is I32 {
                    lemma_counts_given(
                        was.m(parts@[k as int]),
                        given.m(first@[k as int]),
                        (of, bits),
                        was.on() as int,
                    );
                }
            }
        }
        made.push(v);
        k += 1;
    }
    Ok(made)
}

} // verus!
/// The value of operator `id` with these words for each of `rows` items, `[rows, length]`; `None`
/// where no lowering has it. A choice is the first chip's, on every chip.
///
/// # Errors
/// Inputs that do not fit the words.
pub fn operator(
    b: &mut ModuleBuilder,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    operator_for(b, NormInput::AsStored, id, words, rows, inputs)
}

/// [`operator`] for a target whose norms read `norms`.
pub(crate) fn operator_for(
    b: &mut ModuleBuilder,
    norms: NormInput,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    match made_on_this_chip(b, norms, id, words, rows, inputs)? {
        Some(v) if is_choice(id) => chosen_by_the_first_chip(b, v).map(Some),
        made => Ok(made),
    }
}

/// [`operator`] as each chip computes it for itself. A choice is then the chip's own.
pub(crate) fn on_this_chip(
    b: &mut ModuleBuilder,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    made_on_this_chip(b, NormInput::AsStored, id, words, rows, inputs)
}

fn made_on_this_chip(
    b: &mut ModuleBuilder,
    norms: NormInput,
    id: &str,
    words: &[u64],
    rows: u64,
    inputs: &[OperatorInput],
) -> Result<Option<Val>, EmitError> {
    if let Some(v) = dense::operator(b, norms, id, words, rows, inputs)? {
        return Ok(Some(v));
    }
    experts::operator(b, id, words, rows, inputs)
}
