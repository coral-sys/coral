//! The block table against the plans when a session opens: the plans that update it, every plan
//! that reads it, and each cache by the table of its own store. One program, so that the plans of
//! the real Llama 3.1 8B are built once for all of these (see `tests/at_open`).

mod table_of;
mod table_opens;
mod table_reads;
