//! **What every check asks of the plans of the served targets, in one program**, so that a target's
//! plans are built once for all of it (`served_plans::started_once`): that each kernel of theirs is
//! declared ([`declared_kernels`]), that a server opens each build that they launch
//! ([`h100_lists`]), what limit (8) of the guarantee has to name ([`left_in_scratch`]), the
//! vendors' blocks ([`vendor_grids`]), the rules that the plans go by ([`served_rules`]), the words
//! that a kernel reads without a bound ([`index_words`]) that no kernel takes one place twice
//! ([`kernel_overlap`]), and that no kernel is offered at a size of which nothing can be made
//! ([`offered_sizes`]). Building the plans of a target is most of the time of each of these tests.
//! The check runs those of `ci/bar_gate_tests.tsv` together, in one process.
#[path = "../support/served_plans.rs"]
mod served_plans;

#[path = "served/declared_kernels.rs"]
mod declared_kernels;
#[path = "served/h100_lists.rs"]
mod h100_lists;
#[path = "served/index_words.rs"]
mod index_words;
#[path = "served/kernel_overlap.rs"]
mod kernel_overlap;
#[path = "served/left_in_scratch.rs"]
mod left_in_scratch;
#[path = "served/offered_sizes.rs"]
mod offered_sizes;
#[path = "served/served_rules.rs"]
mod served_rules;
#[path = "served/vendor_grids.rs"]
mod vendor_grids;
