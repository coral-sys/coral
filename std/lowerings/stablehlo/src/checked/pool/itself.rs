//! **A pinned kernel that stores the step's rows itself**, whichever it is: what its note names
//! (`storing_vals`), the sizes of the step as the kernel's types have them ([`sizes_of_step`]), and
//! what is asked of the kernel before anything of it is believed (`is_known_storing`). The one with
//! one key head ([`LoweringNote::StoredAndAttended`]) takes the pool in its library's order, the
//! one with key heads, a window and a scale of its own ([`LoweringNote::StoredWindowed`]) as it
//! lies.
use super::super::asked::{No, UNLISTED};
use super::super::note::LoweringNote;
#[cfg(verus_keep_ghost)]
use super::super::note::ModuleValues;
#[cfg(verus_keep_ghost)]
use crate::calls::believed::{is_listed_with, sighted::sight_of};
use crate::calls::believed::{listed_attention, sighted::sight};
use crate::calls::PinnedCall;
use crate::ir::Val;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::proofs::{store::is_pool, storing_call::*, windowed_storing::*};
use vstd::prelude::*;

verus! {

/// What such a note names of the module.
#[derive(Clone, Copy)]
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs alone read the queries and the rows"))]
pub(crate) struct StoringVals {
    /// The rows that ask.
    pub queries: Val,
    /// Each row's key, in floats.
    pub keys: Val,
    /// Each row's value, in floats.
    pub values: Val,
    /// The pool as it was before the step.
    pub pool: Val,
    /// Each request's pages.
    pub pages: Val,
    /// Each request's length.
    pub lens: Val,
    /// Each request's first row.
    pub starts: Val,
    /// The table of the launch's slots.
    pub slots: Val,
    /// The rows that came back.
    pub value: Val,
    /// The pool that came back.
    pub left: Val,
}

impl LoweringNote {
    /// A pinned kernel stored the step's rows.
    pub(crate) open spec fn stores_itself(self) -> bool {
        self is StoredAndAttended || self is StoredWindowed
    }

    /// Which one.
    pub(crate) open spec fn storing_call(self) -> PinnedCall {
        match self {
            LoweringNote::StoredAndAttended { call, .. } => call,
            LoweringNote::StoredWindowed(n) => n.call,
            _ => arbitrary(),
        }
    }

    /// What the note names.
    pub(crate) open spec fn storing_vals(self) -> StoringVals {
        match self {
            LoweringNote::StoredAndAttended {
                queries,
                keys,
                values,
                pool,
                pages,
                lens,
                starts,
                slots,
                value,
                left,
                ..
            } => StoringVals {
                queries,
                keys,
                values,
                pool,
                pages,
                lens,
                starts,
                slots,
                value,
                left,
            },
            LoweringNote::StoredWindowed(n) => n.vals(),
            _ => arbitrary(),
        }
    }

    /// The kernel and what the note names, if one stored the rows.
    #[allow(non_shorthand_field_patterns, reason = "Verus writes the fields of a pattern out")]
    pub(crate) fn storing(&self) -> (r: Option<(&PinnedCall, StoringVals)>)
        ensures
            r is Some == self.stores_itself(),
            r matches Some((call, v)) ==> *call == self.storing_call() && v == self.storing_vals(),
    {
        match self {
            LoweringNote::StoredAndAttended {
                call,
                queries,
                keys,
                values,
                pool,
                pages,
                lens,
                starts,
                slots,
                value,
                left,
                ..
            } => Some(
                (
                    call,
                    StoringVals {
                        queries: *queries,
                        keys: *keys,
                        values: *values,
                        pool: *pool,
                        pages: *pages,
                        lens: *lens,
                        starts: *starts,
                        slots: *slots,
                        value: *value,
                        left: *left,
                    },
                ),
            ),
            LoweringNote::StoredWindowed(n) => Some(
                (
                    &n.call,
                    StoringVals {
                        queries: n.queries,
                        keys: n.keys,
                        values: n.values,
                        pool: n.pool,
                        pages: n.pages,
                        lens: n.lens,
                        starts: n.starts,
                        slots: n.slots,
                        value: n.value,
                        left: n.left,
                    },
                ),
            ),
            LoweringNote::Made { .. } => None,
            LoweringNote::SharedOut { .. } => None,
            LoweringNote::RoundedSum { .. } => None,
            LoweringNote::Joined { .. } => None,
            LoweringNote::LookedUpInPart { .. } => None,
            LoweringNote::LookedUpInWords { .. } => None,
            LoweringNote::OwnRun { .. } => None,
            LoweringNote::OwnRows { .. } => None,
            LoweringNote::Weighed { .. } => None,
            LoweringNote::Taken { .. } => None,
            LoweringNote::Put { .. } => None,
            LoweringNote::GivenOn { .. } => None,
            LoweringNote::Experts { .. } => None,
            LoweringNote::Routed { .. } => None,
            LoweringNote::Gated { .. } => None,
            LoweringNote::GateForAll { .. } => None,
            LoweringNote::Stepped { .. } => None,
            LoweringNote::Stored { .. } => None,
            LoweringNote::StoredRows(_) => None,
            LoweringNote::EndedPlaces(_) => None,
            LoweringNote::LastRows(_) => None,
            LoweringNote::OfLines(_) => None,
            LoweringNote::AttendWindow(_) | LoweringNote::AttendEntries(_) => None,
            LoweringNote::Coded(_) => None,
            LoweringNote::PartScores(_) | LoweringNote::PartCount(_) => None,
            LoweringNote::Codes(_) => None,
            LoweringNote::Fed { .. } => None,
            LoweringNote::Attended { .. } => None,
            LoweringNote::AttendedWindowed(_) => None,
            LoweringNote::Tiled(_) => None,
            LoweringNote::Chosen { .. } => None,
        }
    }

    /// **What is believed of the kernel is said of this one**: it is on the list of its kind,
    /// and the one with one key head is called with heads of the listed length. And where its rows
    /// see through a window, the step has no more rows than that: of a longer one the kernel would
    /// leave out the first, without a word.
    pub(crate) open spec fn is_known_storing(self) -> bool {
        match self {
            LoweringNote::StoredAndAttended { call, .. } => is_listed_with(
                call.kernel(),
                call.inputs@[0].spec().shape[2] as int,
            ),
            LoweringNote::StoredWindowed(n) => sight_of(n.call.kernel()) matches Some(s) && (
            s.window > 0 ==> n.call.inputs@[0].spec().shape[0] <= s.window),
            _ => false,
        }
    }
}

/// The sizes of a step, by the types of the kernel that stores its rows.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct StepSizes {
    /// Rows of the call.
    pub rows: u64,
    /// Pages of the pool.
    pub many: u64,
    /// Positions of a page.
    pub page: u64,
    /// Key heads.
    pub heads: u64,
    /// Numbers of a head.
    pub head: u64,
}

impl StepSizes {
    /// The type of the pool in the module.
    pub(crate) open spec fn pool_ty(self) -> Ty {
        Ty { element: Element::U16, shape: seq![self.many, self.page, 2, self.heads, self.head] }
    }
}

/// They are these.
pub(crate) open spec fn sizes_of_step(note: LoweringNote) -> StepSizes {
    let call = note.storing_call();
    let p = call.inputs@[3].spec().shape;
    StepSizes {
        rows: call.inputs@[0].spec().shape[0],
        many: p[0],
        page: p[1],
        heads: if note is StoredWindowed {
            p[3]
        } else {
            1
        },
        head: p[4],
    }
}

/// **What such a note says of the types**: the pool that comes in and the one that comes back are
/// one type, and a key and a value are rows of as many numbers as a position has of them.
pub(crate) proof fn lemma_storing_note(note: LoweringNote, f: ModuleValues)
    requires
        note.holds(f) && note.stores_itself(),
    ensures
        ({
            let (call, v, z) = (note.storing_call(), note.storing_vals(), sizes_of_step(note));
            let (q, p) = (call.inputs@[0].spec().shape, call.inputs@[3].spec().shape);
            &&& call.inputs@.len() == 7 && q.len() == 3 && p.len() == 5 && p[4] == q[2]
            &&& f.has(v.pool) && f.has(v.left) && f.ty(v.pool) == z.pool_ty() && f.ty(v.left)
                == z.pool_ty()
            &&& 0 < z.heads && 0 < z.head && z.heads * z.head <= u64::MAX && 0 < z.page
            &&& f.ty(v.keys).shape == seq![z.rows, (z.heads * z.head) as u64]
            &&& f.ty(v.values).shape == seq![z.rows, (z.heads * z.head) as u64]
        }),
{
    reveal(LoweringNote::holds);
    match note {
        LoweringNote::StoredAndAttended { call, .. } => {
            reveal(stores_and_attends);
            lemma_storing_types(call);
            assert(0 < call.inputs@[3].spec().shape[1]) by {
                lemma_a_page_has_positions(call);
            }
            vstd::arithmetic::mul::lemma_mul_basics(call.inputs@[3].spec().shape[4] as int);
        },
        LoweringNote::StoredWindowed(n) => {
            reveal(stores_windowed);
            lemma_storing_shapes(n.call, coral_graph_ir::plugin::op::attr_words(n.words@));
            assert(n.call.inputs@[3].spec() == sizes_of_step(note).pool_ty());
        },
        _ => {},
    }
}

/// A page of a storing kernel has positions.
proof fn lemma_a_page_has_positions(call: PinnedCall)
    requires
        crate::proofs::attention_stores::is_storing(
            call,
            crate::proofs::attention_stores::storing_sizes(call),
        ),
    ensures
        0 < call.inputs@[3].spec().shape[1],
{
    reveal(crate::proofs::attention_stores::is_storing);
}

/// Whether the kernel of the note is a known one, for its own rows.
///
/// # Errors
/// A text that is on no list, or on it with heads of another length, or a step of more rows than
/// its window.
pub(crate) fn check_known(note: &LoweringNote) -> (r: Result<(), No>)
    requires
        note.stores_itself() ==> note.storing_call().inputs@.len() == 7
            && note.storing_call().inputs@[0].spec().shape.len() == 3,
    ensures
        r is Ok ==> note.is_known_storing(),
{
    match note {
        LoweringNote::StoredAndAttended { call, .. } => if listed_attention(call) {
            Ok(())
        } else {
            Err(UNLISTED)
        },
        LoweringNote::StoredWindowed(n) => {
            let Some(own) = sight(&n.call) else {
                return Err(UNLISTED);
            };
            if own.window > 0 && n.call.inputs[0].shape[0] > own.window {
                return Err(
                    "a step of more rows than its window, which would leave the first of them out",
                );
            }
            Ok(())
        },
        LoweringNote::Made { .. }
        | LoweringNote::SharedOut { .. }
        | LoweringNote::RoundedSum { .. }
        | LoweringNote::Joined { .. }
        | LoweringNote::LookedUpInPart { .. }
        | LoweringNote::LookedUpInWords { .. }
        | LoweringNote::OwnRun { .. }
        | LoweringNote::OwnRows { .. }
        | LoweringNote::Weighed { .. }
        | LoweringNote::Taken { .. }
        | LoweringNote::Put { .. }
        | LoweringNote::GivenOn { .. }
        | LoweringNote::Experts { .. }
        | LoweringNote::Routed { .. }
        | LoweringNote::Gated { .. }
        | LoweringNote::GateForAll { .. }
        | LoweringNote::Stepped { .. }
        | LoweringNote::Stored { .. }
        | LoweringNote::StoredRows(_)
        | LoweringNote::EndedPlaces(_)
        | LoweringNote::LastRows(_)
        | LoweringNote::OfLines(_)
        | LoweringNote::PartScores(_)
        | LoweringNote::PartCount(_)
        | LoweringNote::AttendWindow(_)
        | LoweringNote::AttendEntries(_)
        | LoweringNote::Coded(_)
        | LoweringNote::Codes(_)
        | LoweringNote::Fed { .. }
        | LoweringNote::Attended { .. }
        | LoweringNote::AttendedWindowed(_)
        | LoweringNote::Tiled(_)
        | LoweringNote::Chosen { .. } => Err("a step whose rows no pinned kernel stores"),
    }
}

} // verus!
