//! **The server of a DeepSeek-V4 cut to a few layers, at its real widths, on the fake NVIDIA
//! driver** (compiled only with `--cfg coral_fake_driver`): a whole start of the target of the
//! experiment on one GPU, or of V4's own target on four, over the source of its root, a request and
//! the close; and **what its load puts on each GPU**, held against a checkpoint in which every
//! tensor has numbers of its own (`coral_fake_driver::loads`): FP4 experts in tiles with their
//! scales, FP8 codes with 32-bit scales, everything else as the file has it.
//!
//! What it does not show: a kernel, a word, or which place of a GPU has which bytes. Nobody serves
//! the target.
//!
//! It is its own server (`support/own_server.rs`), of 20 GB of memory on one GPU and some 50 on
//! four: `RUSTFLAGS="--cfg coral_fake_driver" cargo test --features only-by-run-sh --test
//! fake_serve_h100_deepseek4 [part of a name]`, a name at a time. A run that names none has the
//! first alone, a request on one GPU; the others are asked by hand, by a name or `-- --all`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_h100 as real_h100;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_h100;

// What the root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use h100_server::H100Target;
#[cfg(coral_fake_driver)]
pub use real_h100::{a_step_is_late, constants, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
#[cfg(coral_fake_driver)]
pub use coral_test_plans::made_up::Kernels as H100Kernels;

/// The root that this program's server runs, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_h100_deepseek4.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
#[allow(dead_code, reason = "other ways to read a server")]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/h100_server.rs"]
#[allow(dead_code, reason = "the faults of a start of Llama")]
mod h100_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/v4_target.rs"]
#[allow(dead_code, reason = "the target with stand-ins")]
mod target;

/// The variable of a start that says on how many GPUs it serves: 1, or 4.
#[cfg(coral_fake_driver)]
const CARDS: &str = "CORAL_V4_CARDS";

/// The model that a start serves, of three layers, one of each kind.
#[cfg(coral_fake_driver)]
fn small() -> Result<coral_fake_driver::h100::SmallServed, String> {
    of(if std::env::var(CARDS).is_ok_and(|n| n == "4") {
        4
    } else {
        1
    })
}

/// On one GPU a GPU's part of four as a model of its own, with the first 64 of 256 experts; on four
/// V4's own target.
#[cfg(coral_fake_driver)]
fn of(cards: usize) -> Result<coral_fake_driver::h100::SmallServed, String> {
    use coral_fake_driver::h100::{of_its_launches, of_its_launches_on};
    use coral_test_plans::v4_slice::{cut, SliceForm};
    match cards {
        4 => of_its_launches_on(
            4,
            coral_deepseek4_h100::H100_DEEPSEEK4,
            cut(SliceForm::AsStored)?,
        ),
        _ => of_its_launches(target::one_of_four(), target::one_of_four_config()?),
    }
}

/// This program's own option: every tensor has numbers of its own, and what goes to a GPU is noted.
/// Behind it `as-named`, or `replaced` for a checkpoint whose expert 0 has the numbers of
/// expert 63.
#[cfg(coral_fake_driver)]
const LOADS: &str = "--loads";

/// Another one: `<tensor>=<byte>`, a tensor of scales or a table of experts and the byte in its
/// last place.
#[cfg(coral_fake_driver)]
const LAST_BYTE: &str = "--last-byte";

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use coral_fake_driver::{ckpt, loads};
    use std::sync::atomic::Ordering::Relaxed;
    let all: [(&str, own_server::Test); 5] = [
        ("one_gpu_answers_a_request", tests::a_request_is_answered),
        (
            "one_gpu_refuses_a_scale_out_of_range",
            tests::a_scale_out_of_range_is_refused,
        ),
        (
            "one_gpu_refuses_a_table_with_no_expert",
            tests::a_table_with_no_expert_is_refused,
        ),
        ("one_gpu_has_every_weight", || {
            tests::each_gpu_has_its_share_of_every_weight(1)
        }),
        ("four_gpus_have_their_shares_of_every_weight", || {
            tests::each_gpu_has_its_share_of_every_weight(4)
        }),
    ];
    own_server::first_or_named(&all, |words| {
        let words = match words {
            [name, how, more @ ..] if name == LOADS => {
                ckpt::OWN_NUMBERS.store(true, Relaxed);
                loads::NOTES.store(true, Relaxed);
                if how == "replaced" {
                    ckpt::REPLACED
                        .set([".experts.0.", ".experts.63."])
                        .map_err(|_| "one fault a start")?;
                }
                more
            }
            [name, what, more @ ..] if name == LAST_BYTE => {
                let (tensor, byte) = what.split_once('=').ok_or("a tensor and its byte")?;
                let byte = byte.parse::<u8>().map_err(|e| format!("{byte}: {e}"))?;
                ckpt::LAST_BYTE
                    .set((tensor.to_string(), byte))
                    .map_err(|_| "one fault a start")?;
                more
            }
            _ => words,
        };
        let code = h100_server::serve(words);
        eprint!("{}", loads::told());
        code
    })
}

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
mod tests {
    use crate::fake_server::ask;
    use crate::fake_server::Running;
    use crate::own_server::{command, listening, refused_with};
    use coral_fake_driver::loads::{v4, CardShare, LoadNotes};
    use std::io::Error;

    /// A start on `cards` GPUs, with the root's own list of tested contracts, which has none.
    fn start(cards: usize, more: &[&str]) -> Result<Running, Error> {
        let gpus = (0..cards)
            .map(|g| g.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let on: &[&str] = if cards == 1 { &[] } else { &["--gpus", &gpus] };
        let mut server = command(&[more, on].concat())?;
        server.env(crate::CARDS, cards.to_string());
        listening(server)
    }

    /// The words of each prompt: a few; one more than the 8 that an entry of 4 words is made of,
    /// from where the two windows read from other places; and more than a page and a window have.
    const PROMPTS: [usize; 3] = [3, 9, 130];

    /// Three words behind each of [`PROMPTS`], one after the other, and the close.
    pub fn a_request_is_answered() -> Result<(), Error> {
        let running = start(1, &[])?;
        let one = |words: usize| {
            // Each prompt begins with another word, so none takes up the pages of the one before.
            let prompt = (0..words)
                .map(|w| (100 * words + w).to_string())
                .collect::<Vec<_>>()
                .join(",");
            ask(
                &running.at,
                &format!(
                    r#"{{"prompt":[{prompt}],"max_tokens":3,"temperature":0,"ignore_eos":true}}"#
                ),
            )
        };
        let got: Vec<Result<String, Error>> = PROMPTS.into_iter().map(one).collect();
        let (last, code, log) = running.stop()?;
        for (words, got) in PROMPTS.into_iter().zip(got) {
            let got = got?;
            let right = got.starts_with("HTTP/1.1 200") && got.contains(r#""completion_tokens":3"#);
            assert!(right, "{words} tokens: {got}; {last}; {log}");
        }
        assert_eq!(code, Some(coral_server_command::CLEAN), "{last}");
        Ok(())
    }

    /// **A file with a scale that the experts cannot count with ends the start**: startup reads the
    /// scales in a format that has 118 to 129 alone, so another byte is no number, as a NaN is
    /// none, and the last line names the weight's row and the tensor in it. The byte is the last
    /// one of the last such tensor. With 129 there the server listens.
    pub fn a_scale_out_of_range_is_refused() -> Result<(), Error> {
        let weights = crate::of(1).map_err(Error::other)?.small.weights;
        let last = weights
            .iter()
            .enumerate()
            .rfind(|(_, w)| w.dtype == "F8_E8M0");
        let (row, scales) = last.ok_or(Error::other("no weight is a scale of an expert"))?;
        let place = scales.tensors.len() - 1;
        let with = |byte: u8| format!("{}={byte}", scales.tensors[place].name);
        for byte in [117, 130, 255] {
            let (code, said) = refused_with(&[crate::LAST_BYTE, &with(byte)])?;
            let last = said.lines().last().unwrap_or_default();
            println!("{byte}: the server's last line: {last}");
            let named = last.contains("an infinity or a NaN")
                && last.contains(&format!("[{row}, {place}]"));
            assert!(
                code == Some(coral_server_command::REFUSED) && named,
                "{byte}, row {row}, {place}: {code:?}: {last}"
            );
        }
        let running = start(1, &[crate::LAST_BYTE, &with(129)])?;
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(coral_server_command::CLEAN), "{last}: {written}");
        Ok(())
    }

    /// **So does a table that names an expert that is not there**: the tables of the first layers
    /// are read in a format that has the experts' numbers alone. One in the highest byte of a
    /// table's last number makes it 2^56, and 128 a number below 0; of the first the card's launch
    /// would have taken the low bits, expert 0, and said nothing.
    pub fn a_table_with_no_expert_is_refused() -> Result<(), Error> {
        let weights = crate::of(1).map_err(Error::other)?.small.weights;
        let last = weights.iter().enumerate().rfind(|(_, w)| w.dtype == "I64");
        let (row, table) = last.ok_or(Error::other("no weight is a table of experts"))?;
        for byte in [1, 128] {
            let wrong = format!("{}={byte}", table.tensors[0].name);
            let (code, said) = refused_with(&[crate::LAST_BYTE, &wrong])?;
            let last = said.lines().last().unwrap_or_default();
            println!("{byte}: the server's last line: {last}");
            let named = last.contains("that its number format does not have")
                && last.contains(&format!("[{row}, 0]"));
            assert!(
                code == Some(coral_server_command::REFUSED) && named,
                "{byte}, row {row}: {code:?}: {last}"
            );
        }
        Ok(())
    }

    /// What the server noted that loaded a checkpoint with numbers of its own, held against what
    /// each GPU should have of it.
    fn loaded(
        cards: usize,
        how: &str,
        wanted: &[CardShare],
    ) -> Result<(usize, Result<usize, String>), Error> {
        let running = start(cards, &[crate::LOADS, how])?;
        let (last, code, written) = running.stop()?;
        assert_eq!(code, Some(coral_server_command::CLEAN), "{last}: {written}");
        let notes = LoadNotes::read(&written).map_err(Error::other)?;
        let tables: Vec<CardShare> = (0..cards as i32)
            .flat_map(|gpu| notes.tables(gpu))
            .collect();
        let all: Vec<CardShare> = wanted.iter().cloned().chain(tables).collect();
        println!("{how}: {} weights and tables on {cards} GPUs", all.len());
        Ok((all.len(), notes.held_against(&all)))
    }

    /// **Each GPU got its share of every weight, once**, and nothing else but zeros. Control: with
    /// the numbers of the last expert in the files of the first, the four weights of the experts of
    /// each layer are named, and no other.
    pub fn each_gpu_has_its_share_of_every_weight(cards: usize) -> Result<(), Error> {
        let weights = crate::of(cards).map_err(Error::other)?.small.weights;
        let wanted = v4::wanted(&weights, cards).map_err(Error::other)?;
        let (asked, right) = loaded(cards, "as-named", &wanted)?;
        println!("{right:?} of {asked}");
        let have = weights.iter().map(|w| v4::holders(w, cards)).sum::<usize>();
        assert_eq!(
            (right, asked),
            (Ok(asked), have),
            "every weight is asked for on every GPU that has some of it"
        );
        let wrong = loaded(cards, "replaced", &wanted)?
            .1
            .expect_err("expert 0 has the numbers of expert 63");
        println!("replaced: {wrong}");
        let experts = weights
            .iter()
            .filter(|w| w.tensors[0].name.contains(".ffn.experts.0."))
            .count();
        let missing: Vec<&str> = wrong
            .lines()
            .filter(|l| l.contains(" is not on GPU "))
            .collect();
        assert!(
            experts > 0 && missing.len() == experts,
            "{experts} weights of experts: {missing:?}"
        );
        assert!(
            missing.iter().all(|l| l.contains(".ffn.experts.0.")),
            "{missing:?}"
        );
        Ok(())
    }
}
