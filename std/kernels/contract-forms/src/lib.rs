//! The attributes of a kernel contract as a rewriting of syntax alone. `forms.rs` is the whole
//! language: each form of the text and the call of a builder that it becomes. `rewrite.rs` applies
//! that table and knows no contract. Nothing is computed: no size, no shape, no place, no number of
//! a coordinate, and no type is known. A text that no form reads is an error at the token where the
//! reading ends.
//!
//! By default both attributes call `::coral_plan_contract_builders`. For a re-export, use
//! `#[part(builders = ::my_sdk::builders)]` and put `builders = ::my_sdk::builders,`
//! before the first argument of `#[kernel_contract(...)]`.
#![forbid(unsafe_code)]

mod forms;
mod rewrite;

use proc_macro::TokenStream;

/// A contract: its variants, and one function that says it to a builder.
#[proc_macro_attribute]
pub fn kernel_contract(attr: TokenStream, item: TokenStream) -> TokenStream {
    rewrite::rewrite(forms::FORMS, "contract", attr, item)
}

/// A part: its buffers and what it computes, or the facts that it says.
#[proc_macro_attribute]
pub fn part(attr: TokenStream, item: TokenStream) -> TokenStream {
    rewrite::rewrite(forms::FORMS, "part", attr, item)
}
