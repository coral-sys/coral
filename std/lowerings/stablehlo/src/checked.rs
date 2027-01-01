//! **A finished module is held against its unit's contract** ([`unit::refusals`]), and what passes
//! meets it (`meets_unit`).
//!
//! The walk that emits a unit is plain Rust: it changes with each model, and nothing of it is
//! proved. What it can not do is lie. Each proved lowering writes down what the value is that it
//! made ([`note`]), in the builder's own books, where Verus lets no false one in. The finished
//! module goes out with its notes, in one struct that nobody can change
//! ([`crate::builder::finished`]). The check then reads the contract itself, and asks the module
//! and its notes for every node, every port, every output and every byte that the contract does not
//! name. The walk only says where to look ([`unit::WhoHasWhat`]): a wrong hint is refused and
//! proves nothing.
//!
//! Each part of the check has a file, and in it the statement that it has to show:
//!
//! | File | What it shows |
//! | --- | --- |
//! | [`tables`] | what the plan's names of operators and codecs mean; the rest is a condition |
//! | [`asked`] | what the launch points at, and how many items it may have |
//! | [`origin`] | who made a value, and in which words its place in the arguments is said |
//! | [`traced`] | where a value stands in the program's arguments, read from the module's steps |
//! | [`places`] | the arithmetic of that: numbers at even steps, their parts and other shapes |
//! | [`ports`] | a value of the module is what a port reads |
//! | [`nodes`] | each node of the body is a noted operator of its operands |
//! | [`body`] | the nodes, and what they ask of the ports, together |
//! | [`held`] | what a node is held against, and that all nodes together are the part |
//! | [`attended`] | an attention behind the step's own store, and the contract's tables |
//! | [`made`], [`joined`] | a node by a note of one chip's operands, and of all chips' parts |
//! | [`part_scores`] | a chip's list of scores, by the entries of a text that two ports show |
//! | [`tokens`] | a node of the tokens that the items take in |
//! | [`first_member`] | no operand goes on from a window, so nothing is left out for places before one |
//! | [`for_some`] | what a node is whose value the text makes for some items alone |
//! | [`fed`] | the two ports of a fed word: the host's token, and the pick of an earlier step |
//! | [`parts`] | a node that is all chips' parts, and that no operation makes |
//! | [`chosen`] | a node of a token's choice, and that each row of it is known |
//! | [`cold`] | the contract says of a launch that every item's temperature is 0 |
//! | [`named`] | the row numbers that a port reads name rows of their table |
//! | [`noted`] | what a note, whose operands are found, is worth to a node |
//! | [`blocks`] | which values a result of the module is made of, rows and columns |
//! | [`choices`] | no node reads a token that another one drew, and what is chosen is what is stored |
//! | [`mod@experts`] | a node of a choice of experts, by the first chip's logits |
//! | [`given_on`] | a node that the first chip makes and gives to all: the experts' weights |
//! | [`routed`] | the nodes inside a sum over a row's experts, with a shared one or without |
//! | [`outputs`] | the module leaves each node's value where an output's view reads |
//! | [`bytes`] | everything that no write view names comes back, and copies are exact |
//! | [`paged`] | a port over a pool of pages shows a request's old rows, and how many the operand has |
//! | [`pool`] | the pool comes back with the rows stored that the contract's slots name |
//! | [`facts`] | the contract's facts about whole numbers hold afterwards, by the bounds of a note |
//! | [`mod@unit`] | the parts together are the unit's statement (`theorem_checked`) |
//!
//! **[`unit::refusals`] gives all that the check has against a module, each by its place and in
//! words. If that is nothing, the unit's statement holds** (`unit_is_right`), under two
//! conditions that stand in it by name: what the plan's tables mean (`reads_the_tables`), and what
//! the pinned kernels give (`kernels_keep`). A kind of note that has no case is refused. `emit`
//! asks nothing of this module.
pub mod alike;
pub mod alike_made;
pub mod asked;
pub mod attend_entries;
pub mod attend_taken;
pub mod attend_window;
pub mod attended;
pub mod blocks;
pub mod body;
pub mod bytes;
pub(crate) mod bytes_brought;
pub mod carried;
pub mod choices;
pub mod chosen;
pub mod closed;
pub mod closing;
pub mod coded;
pub mod cold;
pub mod ended_places;
pub mod ending_view;
pub mod entries;
pub mod entries_kept;
pub mod entries_note;
pub mod entry_stores;
pub mod experts;
pub mod facts;
pub mod fed;
pub mod first_member;
pub mod first_rows;
pub mod for_some;
pub mod given_on;
pub mod held;
pub mod in_part;
pub mod in_words;
pub mod joined;
pub mod known_ids;
pub mod kept_lines;
pub mod last_rows;
#[allow(
    dead_code,
    reason = "the stores of entries call it, which are written beside it"
)]
pub(crate) mod listed_brought;
pub mod of_lines;
pub mod read_lines;
pub mod made;
pub mod named;
pub mod nodes;
pub mod noted;
pub mod note;
pub mod origin;
pub mod outputs;
pub mod own_run;
pub mod paged;
pub mod part_scores;
pub mod parts;
pub mod places;
pub mod pool;
pub mod ports;
pub mod rounded_experts;
pub mod roundings;
pub mod routed;
pub mod rows_found;
pub mod run_behind;
pub mod scores_behind;
pub mod seats;
pub mod settings;
pub mod shared_out;
pub mod step_entries;
pub mod taken_choice;
pub mod step_owed;
pub mod stepped;
pub mod stored_rows;
pub mod tables;
pub mod tokens;
pub mod traced;
pub mod unit;
pub mod window_note;
