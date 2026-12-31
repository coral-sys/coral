//! **The server of Gemma 3 with pictures on two MI210s with draft tokens from each request's own
//! text, on the fake GPU** (compiled only with `--cfg coral_fake_driver`): a whole start of
//! `mi210-gemma3-pictures` over HTTP, under the rule that judges draft tokens.
//!
//! No kernel runs but the sampler (`support/repeating_text.rs`): the words of these questions go
//! round in a circle of eight, so the look-up finds the right draft tokens. What it does not show:
//! a kernel's number, a sum of two GPUs, or anything of a time.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_mi210_two_pictures_text_drafts [part of a name]`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

// What the roots name of their startup, and take from this program.
#[cfg(coral_fake_driver)]
pub use mi210_server::Mi210Target;
#[cfg(coral_fake_driver)]
pub use real_mi210::{a_step_is_late, constants, look_first, pins};
/// The kernels that the roots name: made up from their plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as Mi210Kernels;

/// The root without draft tokens, by its own source: the stand-ins' own starts name it.
#[cfg(coral_fake_driver)]
#[path = "support/root_mi210_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/mi210_server.rs"]
#[allow(dead_code, reason = "the servers on two GPUs")]
mod mi210_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/repeating_text.rs"]
#[allow(dead_code, reason = "the texts and the judge of other programs")]
mod story;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "the small models of other programs")]
mod widths;

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use mi210_server::{serve, MODEL, PICTURES};
    /// A red PNG of one pixel.
    const RED: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    /// And a blue one.
    const BLUE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";
    const SERVED: [&str; 4] = [MODEL, PICTURES, "--pages", "512"];
    /// The answers to three chats, one behind the other and then together, and what the server says
    /// at its end.
    fn answers(options: &[&str]) -> Result<(Vec<String>, String), std::io::Error> {
        let running = own_server::start(&[&SERVED[..], options].concat())?;
        let ask = |(urls, times, more): (&[&str], usize, usize)| -> Result<String, std::io::Error> {
            let part =
                |url: &&str| format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}},"#);
            let parts: String = urls.iter().map(part).collect();
            let text = format!(
                r#"{{"type":"text","text":"{}"}}"#,
                vec!["what is this"; times].join(" ")
            );
            let body = format!(
                r#"{{"messages":[{{"role":"user","content":[{parts}{text}]}}],"max_tokens":{more},"temperature":0,"ignore_eos":true}}"#
            );
            let got = fake_server::ask_at(&running.at, "/v1/chat/completions", &body)?;
            let words = format!(
                r#""prompt_tokens":{},"completion_tokens":{more},"#,
                3 * times + 258 * urls.len()
            );
            assert!(
                got.starts_with("HTTP/1.1 200") && got.contains(&words),
                "{} pictures: {got}",
                urls.len()
            );
            let from = got
                .find(r#""content":"#)
                .ok_or_else(|| std::io::Error::other("no answer"))?;
            Ok(got[from..].chars().take_while(|c| *c != '}').collect())
        };
        let chats: [(&[&str], usize, usize); 4] = [
            (&[RED], 1, 64),
            (&[], 4, 96),
            (&[RED, BLUE], 2, 48),
            (&[RED], 1, 64),
        ];
        let mut all = chats
            .iter()
            .map(|c| ask(*c))
            .collect::<Result<Vec<_>, _>>()?;
        let ask = &ask;
        let together: Vec<_> = std::thread::scope(|s| {
            let each: Vec<_> = chats.iter().map(|c| s.spawn(move || ask(*c))).collect();
            each.into_iter()
                .map(|t| {
                    t.join()
                        .unwrap_or_else(|_| Err(std::io::Error::other("an answer is wrong")))
                })
                .collect()
        });
        all.extend(together.into_iter().collect::<Result<Vec<_>, _>>()?);
        let (said, code, log) = running.ended()?;
        println!("{said:#?}\n{log}");
        assert_eq!(code, Some(0), "{said:#?}");
        Ok((all, said.join("\n")))
    }
    /// The last number that the server said behind `name`, over all its reasons.
    fn count(said: &str, name: &str) -> Option<u64> {
        let of = |w: &str| w.strip_prefix(name)?.strip_prefix('=')?.parse().ok();
        said.split_whitespace().filter_map(of).next_back()
    }
    /// How many draft tokens were submitted, and how many accepted.
    fn of_both(said: &str) -> (Option<u64>, Option<u64>) {
        (
            count(said, "draft_tokens_submitted"),
            count(said, "draft_tokens_accepted"),
        )
    }
    /// **Chats with pictures get the same answers with draft tokens as without**, alone and beside
    /// one another, and draft tokens were judged and stood.
    fn pictures_and_draft_tokens() -> Result<(), std::io::Error> {
        let (with, said) = answers(&["--draft-tokens", "5,1"])?;
        let (without, silent) = answers(&["--draft-tokens", "0,1"])?;
        assert_eq!(with, without, "an answer with draft tokens is another one");
        // As the server starts by itself: as many as are worth their time.
        let (by_worth, own) = answers(&[])?;
        assert_eq!(
            by_worth, without,
            "an answer with draft tokens by their worth is another one"
        );
        assert!(
            count(&own, "draft_tokens_accepted").is_some_and(|n| n > 0),
            "none by their worth: {own}"
        );
        println!(
            "draft tokens judged, and stood: {:?}; without: {:?}",
            of_both(&said),
            of_both(&silent)
        );
        let (Some(judged), Some(stood)) = of_both(&said) else {
            panic!("the server does not say its draft tokens: {said}")
        };
        assert!(
            stood > 100 && judged >= stood,
            "{judged} judged, {stood} stood"
        );
        assert!(
            count(&silent, "draft_tokens_submitted").unwrap_or(0) == 0,
            "{silent}"
        );
        Ok(())
    }
    own_server::main(
        &[("pictures_and_draft_tokens", pictures_and_draft_tokens)],
        serve,
    )
}

#[cfg(not(coral_fake_driver))]
fn main() {}
