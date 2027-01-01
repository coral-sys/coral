//! **What every check asks of the plans of the served targets, in one program**, so that a target's
//! plans are built once for all of it (`served_plans::started_once`): that each kernel of theirs is
//! declared ([`declared_kernels`]), that a server opens each build that they launch
//! ([`h100_lists`]), what limit (8) of the guarantee has to name ([`left_in_scratch`]), the
//! vendors' blocks ([`vendor_grids`]), the rules that the plans go by ([`served_rules`]), the words
//! that a kernel reads without a bound ([`index_words`]) that no kernel takes one place twice
//! ([`kernel_overlap`]), that no kernel is offered at a size of which nothing can be made
//! ([`offered_sizes`]), that each operand names rows of its step ([`operands_within`]), that the
//! words of a step's block that go by positions are the older writers' ([`kept_columns`]), that
//! what a compiled program copies lies inside what its event names ([`copies_named`]), that no
//! plan on a TPU has an operator that rounds in groups ([`no_rounding`]), and that a weight's copy
//! which is none is refused ([`false_copies`]). Building the plans of a target is most of the time
//! of each of these tests. The check runs those of `ci/bar_gate_tests.tsv` together, in one
//! process.
#[path = "../support/served_plans.rs"]
mod served_plans;
#[path = "support/written.rs"]
mod written;

#[path = "served/blocks_counted_here.rs"]
mod blocks_counted_here;
#[path = "served/copies_named.rs"]
mod copies_named;
#[path = "served/declared_kernels.rs"]
mod declared_kernels;
#[path = "served/false_copies.rs"]
mod false_copies;
#[path = "served/h100_lists.rs"]
mod h100_lists;
#[path = "served/index_words.rs"]
mod index_words;
#[path = "served/kernel_overlap.rs"]
mod kernel_overlap;
#[path = "served/kept_columns.rs"]
mod kept_columns;
#[path = "served/left_in_scratch.rs"]
mod left_in_scratch;
#[path = "served/no_rounding.rs"]
mod no_rounding;
#[path = "served/offered_sizes.rs"]
mod offered_sizes;
#[path = "served/one_key_cuts.rs"]
mod one_key_cuts;
#[path = "served/operands_within.rs"]
mod operands_within;
#[path = "served/served_rules.rs"]
mod served_rules;
#[path = "served/vendor_grids.rs"]
mod vendor_grids;
