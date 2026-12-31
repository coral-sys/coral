//! Coral's verified flat containers, for use in place of nested `Vec<Vec<T>>`. Their types rule out
//! rows of the wrong width, stale items and lost tokens.
//!
//! - [`grid::Grid`] (views [`grid::GridRef`], [`grid::GridMut`]): a `rows x cols` table in one flat
//!   row-major buffer, so every row has the same width.
//! - [`ragged::Ragged`] (view [`ragged::RaggedRef`]): rows of different lengths as flat items plus
//!   row offsets, for rows written once and then read; producers refill a caller-owned buffer each
//!   step without allocating.
//! - [`lent::LentLists`]: lists of different lengths that stay where they are, each one borrowed;
//!   no item is copied.
//! - [`nested_lists::NestedLists`]: lists that each grow and shrink on their own, one buffer per
//!   list, for lists edited often and independently (a push or pop on any list is amortized O(1));
//!   `T` may be a move-only token.
//! - [`few::Few`], and [`few::FewOwned`] for entries that are moved: a list whose first entry lies
//!   in the value itself, for lists that mostly have a single entry.
//! - [`short::ShortBytes`]: bytes that lie in the value itself while there are at most eight of
//!   them.
//! - [`by_number::NumberMap`]: a map from numbers that are given out one after another; it computes
//!   no hash.
//! - [`parts`]: a buffer filled in parts, one after another or by whoever has threads for it.
//! - [`pieces::BytePieces`]: bytes that lie in several places, read as one sequence and copied by
//!   nobody.
//! - [`same`]: whether two lists are the same.
//! - [`try_lock::TryLock`]: a value for one holder at a time, which can be asked for without
//!   waiting.
//! - [`row_major`]: the two index laws the flat tables rest on (a row lies inside the table,
//!   distinct cells never share an index).
//!
//! Grid, Ragged, LentLists and NestedLists view as `Seq<Seq<T>>`. Functions take the
//! borrowed views as parameters, never a reference to the owning type, and producers write into a
//! caller-owned `&mut Ragged<T>` (or `&mut Grid<T>`) sink. This crate depends on vstd only, so
//! every layer, the specification included, can use it.
//!
//! # What is established, and what is not
//!
//! Verus proves that each method does to the sequence view what its `ensures` says. Trusted: Verus,
//! and what vstd says of the standard library. The caller supplies the preconditions (a row index
//! below the number of rows, for one). Verus checks them for a verified caller. A plain Rust caller
//! gets no such check: a call that breaks one may panic or give a wrong answer. It cannot break
//! memory safety, since the crate has no `unsafe`.
//!
//! # Example
//!
//! ```
//! use coral_collections::ragged::Ragged;
//!
//! let mut rows: Ragged<u32> = Ragged::new();
//! rows.push_row(&[1, 2, 3]);
//! rows.push_row(&[]);
//! rows.push_row(&[4]);
//! assert_eq!(rows.rows(), 3);
//! assert_eq!(rows.row(0), &[1, 2, 3]);
//! assert!(rows.row(1).is_empty());
//! assert_eq!(rows.items(), &[1, 2, 3, 4]);
//! ```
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

pub mod by_number;
pub mod few;
pub mod grid;
pub mod lent;
pub mod parts;
pub mod pieces;
pub mod ragged;
pub mod nested_lists;
pub mod row_major;
pub mod same;
pub mod short;
pub mod try_lock;
