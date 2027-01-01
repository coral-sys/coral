//! **A text says one module**, cut into pieces ([`crate::meaning::text`]). A text is read from its
//! front: what stands before a sign that the piece itself cannot have is the same in two equal
//! texts, and so is what stands behind ([`cut`]).
pub mod abbreviations;
pub mod cut;
pub mod file_lines;
pub mod follows;
pub mod follows_runs;
pub mod follows_steps;
pub mod follows_values;
pub mod fractions;
pub mod lines;
pub mod lines_run;
pub mod lists;
pub mod names;
pub mod numbers;
pub mod operation_names;
pub mod operations;
pub mod own_unread;
pub mod run_values;
pub mod same_meaning;
pub mod whole;
