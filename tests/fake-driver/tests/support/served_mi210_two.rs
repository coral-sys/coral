//! **What the programs that serve on two MI210s on the fake GPU share**: the root by its own
//! source, the servers of the two models, the chats, and the tokens that the fake GPU samples. Each
//! program names all of it at its own root (`use served::*`), where the root and these files look
//! for it.
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares. A
/// program that keeps the published widths names the card's own in their place.
pub type Mi210Kernels = coral_test_plans::made_up::Kernels;
// What the root names of its startup, and takes from the program.
pub use mi210_server::Mi210Target;
pub use real_mi210::{a_step_is_late, constants, look_first, pins};

#[path = "chats_again.rs"]
pub mod chats_again;
#[path = "fake_server.rs"]
pub mod fake_server;
#[path = "mi210_server.rs"]
pub mod mi210_server;
#[path = "own_server.rs"]
pub mod own_server;
#[path = "two_gpus/pick.rs"]
pub mod pick;
/// The root that this program's servers run, by its own source.
#[path = "root_mi210_lm.rs"]
#[allow(unused_imports, reason = "names of a root that no program uses")]
pub mod root;
#[path = "two_gpus/story.rs"]
pub mod story;
#[path = "two_gpus/widths.rs"]
pub mod widths;

/// The tokens that the fake GPU samples.
pub mod sampler {
    /// The first `n` tokens behind `prompt`.
    pub fn tokens(prompt: &[u64], n: u64) -> Vec<u64> {
        let prompt: Vec<u32> = prompt
            .iter()
            .filter_map(|w| u32::try_from(*w).ok())
            .collect();
        let tokens = crate::story::story(&prompt, usize::try_from(n).unwrap_or(0));
        tokens
            .into_iter()
            .filter_map(|w| u64::try_from(w).ok())
            .collect()
    }
}
