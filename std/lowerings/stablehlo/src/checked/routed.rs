//! **The nodes of a routed sum, by one note** (`LoweringNote::Routed`). The contract weighs the
//! experts of a row node by node: on each chip two slices, two products, the gate and the product
//! back; then the sum over the chips, and the weighed sum behind it. The text has one value for all
//! of them. So the note is of the last node, and the others have the values that the contract
//! itself asks of them ([`crate::proofs::exact_rows`]), made of what the note is of. The walk says
//! which of them a node is ([`super::unit::SeenAs`]).
//!
//! With a shared expert in the same sum (`LoweringNote::Gated`) the routed one is a node between
//! too, and so are the shared expert's own nodes ([`SharedRole`]).
//!
//! Here is such a node by the module's values (`inside_group`).
//! What the check asks of each is in [`node`], and in [`shared`] for the shared expert.
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use super::note::ModuleValues;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    exact_rows::rows_of,
    experts::{
        contract::RoutedWords,
        gated_nodes::{gates_as_first, GatedGroup},
        nodes::RoutedGroup,
        program::{ExpertTypes, ExpertValues},
        routed::{routes, words_fit},
        shared::{one_each, routes_with},
    },
    rows::typed_as,
};
use vstd::prelude::*;

pub mod node;
pub mod shared;

verus! {

// ---------------------------------------------------------------- What the group is of
/// The counts that the words of all its nodes share, and the word of the number format.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RoutedCounts {
    /// The rows of the step.
    pub rows: u64,
    /// The experts that a row can take: the arrays may have more.
    pub experts: u64,
    /// How many a row takes.
    pub chosen: u64,
    /// The numbers of a row.
    pub width: u64,
    /// A chip's part of the numbers inside an expert.
    pub inner: u64,
    /// The word of the number format.
    pub format: u64,
}

/// The values that a routed sum is of.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RoutedOperands {
    /// The rows.
    pub x: Val,
    /// The numbers of each row's experts.
    pub ids: Val,
    /// Their weights.
    pub weights: Val,
    /// Of each expert the chip's part of its gate matrix, then of its up matrix.
    pub gate_up: Val,
    /// Of each expert the chip's part of its down matrix.
    pub down: Val,
}

/// The shared expert of a sum: what stands beside the routed ones.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SharedExpert {
    /// The line of weights of its gate.
    pub share: Val,
    /// The experts of the arrays. The shared one is the last.
    pub count: u64,
}

/// Which node of the shared expert, or of the sum with it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SharedRole {
    /// A chip's score of the row, which its gate is made of.
    OwnScore,
    /// All chips' scores side by side.
    Scores,
    /// The first of them.
    Score,
    /// The row through its gate matrix, or with `true` its up matrix.
    Into(bool),
    /// The numbers inside it.
    Inside,
    /// What a chip has of its result.
    Part,
    /// All chips' parts added up.
    Whole,
    /// That as far as the row opens it.
    Opened,
    /// The routed sum beside it.
    Chosen,
}

/// Which node of the group: of one chip's part all but the last two.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RoutedRole {
    /// The slice that takes the gate matrices, or with `true` the up matrices.
    Matrices(bool),
    /// The product of the row with these.
    Through(bool),
    /// The numbers inside the experts, let through by the gate.
    Inside,
    /// What the chip has of the experts' results.
    Part,
    /// The results: all chips' parts added up.
    Results,
    /// A node of the shared expert in the same sum.
    Beside(SharedRole, SharedExpert),
}

/// A node between, which no line of the text has. It has no list, so that a node's place can be
/// copied; the check holds it against the note.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct InsideGroup {
    /// Which node.
    pub role: RoutedRole,
    /// The counts.
    pub sizes: RoutedCounts,
    /// What the group is of.
    pub of: RoutedOperands,
}

impl InsideGroup {
    /// Every chip has the node: what all of them made together.
    pub(crate) open spec fn everywhere(self) -> bool {
        match self.role {
            RoutedRole::Results => true,
            RoutedRole::Beside(part, _) => part is Scores || part is Whole,
            _ => false,
        }
    }

    /// Whether it has.
    pub(crate) fn is_everywhere(&self) -> (r: bool)
        ensures
            r == self.everywhere(),
    {
        matches!(
            self.role,
            RoutedRole::Results
            | RoutedRole::Beside(SharedRole::Scores, _)
            | RoutedRole::Beside(SharedRole::Whole, _)
        )
    }
}

impl RoutedCounts {
    /// They as words.
    pub(crate) open spec fn words(self) -> RoutedWords {
        RoutedWords {
            experts: self.experts as nat,
            chosen: self.chosen as nat,
            width: self.width as nat,
            inner: self.inner as nat,
            format: self.format as nat,
        }
    }
}

/// The values, by what they are.
pub(crate) open spec fn routed_values(f: ModuleValues, x: RoutedOperands) -> ExpertValues {
    ExpertValues {
        x: (f.m)(x.x),
        ids: (f.m)(x.ids),
        weights: (f.m)(x.weights),
        gate_up: (f.m)(x.gate_up),
        down: (f.m)(x.down),
    }
}

/// Their types.
pub(crate) open spec fn routed_types(f: ModuleValues, x: RoutedOperands) -> ExpertTypes {
    ExpertTypes {
        x: f.ty(x.x),
        ids: f.ty(x.ids),
        weights: f.ty(x.weights),
        gate_up: f.ty(x.gate_up),
        down: f.ty(x.down),
    }
}

/// The module has them all.
pub(crate) open spec fn has_routed_operands(f: ModuleValues, x: RoutedOperands) -> bool {
    f.has(x.x) && f.has(x.ids) && f.has(x.weights) && f.has(x.gate_up) && f.has(x.down)
}

/// The group as the contract has it.
pub(crate) open spec fn routed_group(
    f: ModuleValues,
    s: RoutedCounts,
    x: RoutedOperands,
) -> RoutedGroup {
    RoutedGroup { z: s.words(), rows: s.rows, chips: f.chips as nat, of: routed_values(f, x) }
}

/// The group with the shared expert.
pub(crate) open spec fn gated_group(
    f: ModuleValues,
    s: RoutedCounts,
    x: RoutedOperands,
    by: SharedExpert,
) -> GatedGroup {
    GatedGroup { routed: routed_group(f, s, x), count: by.count as nat, share: (f.m)(by.share) }
}

/// What a node of the shared expert is.
pub(crate) open spec fn beside(g: GatedGroup, part: SharedRole) -> HloMeaning {
    match part {
        SharedRole::OwnScore => g.own_score(),
        SharedRole::Scores => g.scores(),
        SharedRole::Score => g.score(),
        SharedRole::Into(up) => g.into(up),
        SharedRole::Inside => g.inside(),
        SharedRole::Part => g.part(),
        SharedRole::Whole => g.whole(),
        SharedRole::Opened => g.opened(),
        SharedRole::Chosen => g.chosen(),
    }
}

/// **What a node between is**: the contract's own value of its operands.
pub(crate) open spec fn inside_group(f: ModuleValues, n: InsideGroup) -> HloMeaning {
    let g = routed_group(f, n.sizes, n.of);
    match n.role {
        RoutedRole::Matrices(up) => g.cut(up),
        RoutedRole::Through(up) => g.through(up),
        RoutedRole::Inside => g.gated(),
        RoutedRole::Part => g.part(),
        RoutedRole::Results => g.sum(),
        RoutedRole::Beside(part, by) => beside(gated_group(f, n.sizes, n.of, by), part),
    }
}

/// How many numbers it has for a row, on so many chips.
pub(crate) open spec fn inside_length(n: InsideGroup, chips: int) -> nat {
    let z = n.sizes.words();
    match n.role {
        RoutedRole::Matrices(_) => z.experts * z.half(),
        RoutedRole::Through(_) | RoutedRole::Inside => z.chosen * z.inner,
        RoutedRole::Part | RoutedRole::Results => z.chosen * z.width,
        RoutedRole::Beside(part, _) => match part {
            SharedRole::OwnScore | SharedRole::Score => 1,
            SharedRole::Scores => chips as nat,
            SharedRole::Into(_) | SharedRole::Inside => z.inner,
            _ => z.width,
        },
    }
}

/// Its type.
pub(crate) open spec fn inside_type(f: ModuleValues, n: InsideGroup) -> Ty {
    rows_of(n.sizes.rows, inside_length(n, f.chips))
}

/// It has its type.
pub(crate) proof fn lemma_inside_typed(f: ModuleValues, n: InsideGroup)
    ensures
        typed_as(inside_group(f, n), inside_type(f, n)),
{
    reveal(typed_as);
}

/// **What the note of a routed sum says**: `value` is the contract's routed sum of these, on each
/// chip that has the same weights of a row as all others.
pub(crate) open spec fn is_routed(
    f: ModuleValues,
    s: RoutedCounts,
    x: RoutedOperands,
    value: Val,
) -> bool {
    let t = routed_types(f, x);
    &&& has_routed_operands(f, x) && f.has(value) && 0 < f.chips
    &&& t.agree() && f.ty(value) == t.x && t.x.shape[0] == s.rows
    &&& words_fit(s.words(), t.sizes(), t.ids.shape[1])
    &&& routes(s.words(), f.chips, s.rows as int, routed_values(f, x), (f.m)(value))
}

/// **What the note of a sum with the shared expert says**: `value` is the contract's routed sum of
/// these and the last expert of the arrays, weighed by `gate`, on each chip that has the same
/// weights and the same gate as all others.
pub(crate) open spec fn is_gated_sum(
    f: ModuleValues,
    s: RoutedCounts,
    x: RoutedOperands,
    by: SharedExpert,
    gate: Val,
    value: Val,
) -> bool {
    let t = routed_types(f, x);
    &&& has_routed_operands(f, x) && f.has(by.share) && f.has(gate) && f.has(value) && 0 < f.chips
    &&& t.agree() && f.ty(value) == t.x && t.x.shape[0] == s.rows
    &&& words_fit(s.words(), t.sizes(), t.ids.shape[1])
    &&& 1 <= by.count == t.sizes().count && f.ty(gate) == one_each(s.rows, Element::F32)
    &&& routes_with(
        s.words(),
        t.sizes(),
        (f.chips, s.rows as int),
        routed_values(f, x),
        (f.m)(gate),
        (f.m)(value),
    )
}

/// **What the note of a gate says**: `value` is on every chip how far the first chip's score opens
/// each row, the sigmoid of `x` times `share`.
pub(crate) open spec fn is_gate_for_all(f: ModuleValues, x: Val, share: Val, value: Val) -> bool {
    let rows = f.ty(x).shape[0];
    &&& f.has(x) && f.has(share) && f.has(value) && 0 < f.chips
    &&& f.ty(value) == one_each(rows, Element::F32)
    &&& gates_as_first((f.m)(value), (f.m)(x), (f.m)(share), (f.chips, rows as int))
}

} // verus!
