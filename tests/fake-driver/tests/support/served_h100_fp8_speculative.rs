//! **What the programs that serve Qwen3.6-35B-A3B on its FP8 weights with draft tokens on the fake
//! NVIDIA driver share**: the root by its own source, the small model, the chats, the card, and the
//! server with its watchers. Each program names all of it at its own root (`use served::*`), where
//! the root and these files look for it.
pub use coral_fake_driver::h100::qwen36_fp8_speculative as small;
/// The kernels that the root names: the card's own, for the model has its published widths. What
/// each one is declared to be the card's table says, as at a real start; its code is a stand-in.
pub type H100Kernels = coral_test_plans::card_kernels::OfCard<real_h100::H100Kernels>;
// What the root names of its startup, and takes from the program.
pub use h100_server::H100Target;
pub use real_h100::{a_step_is_late, constants, pins};

#[path = "card_table.rs"]
pub mod card_table;
#[path = "chats_again.rs"]
pub mod chats_again;
#[path = "drafts_beside_prompt.rs"]
pub mod drafts_beside_prompt;
#[path = "fake_server.rs"]
pub mod fake_server;
#[path = "h100_server.rs"]
pub mod h100_server;
#[path = "kept_places.rs"]
pub mod kept_places;
#[path = "own_server.rs"]
pub mod own_server;
/// The root that this program's server runs, by its own source.
#[path = "root_h100_fp8.rs"]
#[allow(unused_imports, reason = "names of a root that no program uses")]
pub mod root;
/// The tokens that the fake GPU samples.
#[path = "token_of_place.rs"]
pub mod sampler;
#[path = "states_followed.rs"]
pub mod states_followed;

/// The option of the server that says how many draft tokens a request may have, and that with which
/// its own text goes on behind the drafter's: what the target does by itself.
pub const DRAFTS: &str = "--draft-tokens";
#[allow(dead_code, reason = "for the program that asks for it")]
pub const WITH_TEXT: [&str; 2] = [DRAFTS, "8"];

/// The server that `words` ask for, what its start asked of the card's table told, its states
/// followed, and its kept places when they are asked for. **A case that does not ask for more has
/// the drafter's three draft tokens alone**, so it can count them: with a text the server's own
/// times say how many go.
pub fn serve(words: &[String]) -> Result<i32, String> {
    let three = [DRAFTS, "3"].map(str::to_string);
    let more = if words.iter().any(|w| w == DRAFTS) {
        &[][..]
    } else {
        &three[..]
    };
    let words = &[words, more].concat();
    states_followed::install();
    let (words, seen) = kept_places::asked(words)?;
    if seen {
        states_followed::install_pages();
        h100_server::IN_FRONT
            .set(kept_places::edit)
            .map_err(|_| "one card a start")?;
    }
    card_table::told(sampler::serve(states_followed::keeps::asked(words)?))
}
