//! What the plans of every model are asked when a session opens: the places of a record, the
//! parameters and keys, the pages and request slots, the kept homes and the packed launches. Each
//! module checks one of these over the served and the test plans, in one program, so that the plans
//! of the real Llama 3.1 8B (`coral_test_plans::llama::plans`) are built once for all of them. The
//! block table's tests are in `tests/open_table`, and how a record's block is written in
//! `tests/block_writer.rs` and `tests/feed_places.rs`: the bar stops a program at 30 s.

mod key_forms;
mod llama_verify_plan;
#[path = "../support/names.rs"]
mod names;
mod packed_once;
mod pages_and_buffer_part;
mod record_places;
