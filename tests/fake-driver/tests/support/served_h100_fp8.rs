//! **What the programs that serve Qwen3.6-35B-A3B on its FP8 weights, without draft tokens, on the
//! fake NVIDIA driver share**: the root by its own source, the small model, the chats, the card,
//! and the server with its watchers. Each program names all of it at its own root
//! (`use served::*`), where the root and these files look for it.
pub use coral_fake_driver::h100::qwen36_fp8_two_layers as small;
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as H100Kernels;
// What the root names of its startup, and takes from the program.
pub use h100_server::H100Target;
pub use real_h100::{a_step_is_late, constants, pins};

#[path = "after_the_wait.rs"]
pub mod after_the_wait;
#[path = "chats_again.rs"]
pub mod chats_again;
#[path = "fake_server.rs"]
pub mod fake_server;
#[path = "h100_server.rs"]
pub mod h100_server;
#[path = "heap_at_steps.rs"]
pub mod heap_at_steps;
#[path = "kept_places.rs"]
pub mod kept_places;
#[path = "own_server.rs"]
pub mod own_server;
/// The root that this program's server runs, by its own source.
#[path = "root_h100_fp8.rs"]
#[allow(unused_imports, reason = "names of a root that no program uses")]
pub mod root;
#[path = "token_of_place.rs"]
pub mod sampler;
#[path = "states_followed.rs"]
pub mod states_followed;

#[global_allocator]
static HEAP: heap_at_steps::Counting = heap_at_steps::Counting;

/// The most after the wait: clients, heap requests, driver calls (`after_the_wait::no_more_than`).
pub const MOST_AFTER_WAIT: [(usize, u64, u64); 2] = [(1, 21, 3), (8, 21, 3)];

/// The server that `words` ask for, its states, convolutions and pages followed and its work after
/// the wait counted.
pub fn serve(words: &[String]) -> Result<i32, String> {
    states_followed::install();
    states_followed::install_convolution();
    states_followed::install_pages();
    let (words, seen) = kept_places::asked(words)?;
    if seen {
        h100_server::IN_FRONT
            .set(kept_places::edit)
            .map_err(|_| "one card a start")?;
    }
    after_the_wait::watched(words, sampler::serve)
}
