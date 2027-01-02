//! The words a kernel's contract is written with. Each is a function whose `ensures` says, in the
//! words of `coral-spec`, what it adds to the contract; none has a `requires`, since plain Rust
//! calls them. A refusal is kept in the value and comes out of `Builder::finish`.
#![forbid(unsafe_code)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
#![allow(
    clippy::ptr_arg,
    clippy::vec_init_then_push,
    clippy::len_zero,
    clippy::needless_range_loop,
    clippy::manual_map,
    clippy::manual_find,
    clippy::manual_is_multiple_of,
    clippy::manual_unwrap_or,
    clippy::manual_ok_err,
    clippy::match_like_matches_macro,
    reason = "a proof speaks of `Vec` by its view, of a list by its places and its length, of `%`, and of each arm of a match; Verus has no `vec!` literal"
)]
#![allow(
    clippy::result_large_err,
    reason = "a Refusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for enum variants that carry data; plain cargo still checks every written item"
    )
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "fields read only by spec functions, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod across;
pub mod alike;
pub mod alike_beside;
pub mod boxes;
pub mod buffer;
pub mod build;
pub mod built;
pub mod card;
pub mod carry;
pub mod checks;
pub mod contract;
mod declares;
pub mod fields;
pub mod finished;
mod for_value;
pub mod formats;
pub mod grid;
mod halves;
pub mod ids;
pub mod key;
pub mod known;
pub mod launch;
pub mod launches;
mod legal;
pub mod listed;
pub mod marks;
pub mod masks;
pub mod mirrors;
pub mod num;
pub mod once;
pub mod own_reads;
pub mod own_row;
pub mod ops;
pub mod order;
pub mod part_counts;
pub mod picked;
pub mod pieces;
pub mod pin;
pub mod places;
pub mod proved;
pub mod ranks;
pub mod rows_told;
pub mod said;
pub mod scaled;
pub mod shape;
pub mod sizes;
pub mod slots;
mod sorted;
pub mod split;
pub mod store;
mod swaps;
pub mod table;
pub mod twice;
pub mod used;
pub mod variant;
pub mod whole;
pub mod wire;
pub mod words;

// All that a contract's text names stands here: the attributes use this root directly or through a
// re-export.
pub use boxes::{apart, and, bounds, eq, fact, facts, implies, le, lt, Bounds, Cond, Facts, ViewOf};
pub use buffer::{
    all_rows, code, dim, least, live_rows, in_port, rows, rows_of, size, word, Buf, NumFormat,
    OnGpu,
};
pub use build::{build, each, looked_for, one, Builds};
pub use carry::{item, pinned};
pub use contract::{
    bits, bits64, both, null, plus_bytes, reads, seen, slot, tmap, writes, written, AskedSizes,
    Builder, LaunchBuild, LaunchRef, NamedSlot, ValueRef,
};
pub use coral_plan_schema::binary::{Binary, NamedBuilds};
pub use coral_plan_schema::declared::{DeclaredText, DeclaredWire};
pub use coral_plan_schema::ids::ParamIxWire;
pub use formats::*;
pub use grid::{div_floor, map_size, within};
pub use own_reads::all_of;
pub use num::{add, div, div_ceil, mul, neg, num, rem, round_up, sub, Coord, LiveCount, Num, WhyNot};
pub use part_counts::PartCounts;
pub use pieces::{over, Pieces};
pub use ranks::{blocks, rows_from, times_word, wide_rows, with_words, Nth, SlotsOfGpu};
pub use table::StatedWord;
pub use scaled::{by_blocks, by_group, by_row, flat_by_blocks};
pub use variant::{Contract, Gpus, Saying, Variant};
pub use whole::{flat, space};
pub use words::{fields, mindiv, shown_as, stated, with};
