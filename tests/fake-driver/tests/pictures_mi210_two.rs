//! **The server of Gemma 3 27B with pictures for two MI210s, on the fake GPU** (compiled only with
//! `--cfg coral_fake_driver`): chats with pictures over HTTP, alone and together, the step that a
//! picture goes by, chats that go on from kept pages, and a start refused by the one thing that it
//! lacks. Two layers with few tokens, as `fake_serve_mi210_two.rs` says, which has the same
//! servers' chats of text.
//!
//! What it does not show: that a kernel computes a token or a picture, that a collective adds the
//! halves of two GPUs, or anything of the real RCCL.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test pictures_mi210_two [part of a name]`. The starts that are
//! refused are a program of their own, `pictures_mi210_two_refused.rs`, which takes this file in.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

#[cfg(coral_fake_driver)]
#[path = "support/served_mi210_two.rs"]
#[allow(dead_code, reason = "what the other programs of these servers ask for")]
mod served;
#[cfg(coral_fake_driver)]
pub use served::*;

#[cfg(coral_fake_driver)]
pub(crate) fn main() -> std::process::ExitCode {
    use chats_again::{go_on, ALIKE_AT_ONCE};
    use mi210_server::{
        serve, BIAS, MODEL, NO_KERNEL, NO_WEIGHT, NO_WORDS, OTHER_CODE, OTHER_PIN, PICTURES, PLANT,
    };
    /// A red PNG of one pixel.
    const RED: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    /// And a blue one.
    const BLUE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";
    /// And two more.
    const GREEN: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNg+M8AAAICAQB7CYF4AAAAAElFTkSuQmCC";
    const YELLOW: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4/58BAAT/Af9dfQKHAAAAAElFTkSuQmCC";
    /// And one that no other chat has.
    const WHITE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4//8/AAX+Av4zEpUUAAAAAElFTkSuQmCC";
    const PICTURED: [&str; 4] = [MODEL, PICTURES, "--pages", "512"];
    /// A chat with the pictures `urls` and `times` times three tokens, which asks for `more`
    /// tokens.
    fn chat(urls: &[&str], times: usize, more: usize) -> String {
        let part = |url: &&str| format!(r#"{{"type":"image_url","image_url":{{"url":"{url}"}}}},"#);
        let parts: String = urls.iter().map(part).collect();
        let text = format!(
            r#"{{"type":"text","text":"{}"}}"#,
            vec!["what is this"; times].join(" ")
        );
        format!(
            r#"{{"messages":[{{"role":"user","content":[{parts}{text}]}}],"max_tokens":{more},"temperature":0,"ignore_eos":true}}"#
        )
    }
    /// Each start with pictures that lacks one thing is refused by its name, before it listens.
    fn refused_by_name() -> Result<(), std::io::Error> {
        let faults = [
            // By its row: the message has no text of the model's.
            (NO_WEIGHT, "no one tensor is the one that the model names"),
            (NO_WORDS, "PictureToken(\"<image_soft_token>\")"),
            (NO_KERNEL, BIAS),
            (OTHER_CODE, "KernelDeclared"),
            (OTHER_PIN, "in the tree are not the pinned ones"),
        ];
        let start = |fault| {
            own_server::refused_with(&[&PICTURED[..2], &[PLANT, fault], &PICTURED[2..]].concat())
        };
        let mut wrong = vec![];
        // Each start is a process of its own, two at once.
        for two in faults.chunks(2) {
            let said: Vec<_> = std::thread::scope(|s| {
                let all: Vec<_> = two
                    .iter()
                    .map(|(fault, _)| s.spawn(move || start(fault)))
                    .collect();
                all.into_iter()
                    .map(|t| {
                        t.join()
                            .unwrap_or_else(|_| Err(std::io::Error::other("a panic")))
                    })
                    .collect()
            });
            for ((fault, says), got) in two.iter().zip(said) {
                let (code, said) = got?;
                let last = said.lines().last().unwrap_or_default().to_string();
                println!("{fault}: {code:?}: {last}");
                if code != Some(coral_server_command::REFUSED)
                    || !last.contains("refused: ")
                    || !last.contains(says)
                {
                    wrong.push(format!("{fault}: {code:?}: {last}"));
                }
            }
        }
        assert!(wrong.is_empty(), "{wrong:#?}");
        Ok(())
    }
    /// **A chat with a picture is answered over HTTP, and the picture was computed before**: a long
    /// chat with one picture twice, whose second time goes on after the picture from kept pages; a
    /// short one with that picture twice and one with another; a chat without any; one with both;
    /// and one with more pictures than a chat may bring, which is refused. The short prompt has the
    /// picture's 256 places, its two marks and the three tokens. What the tokens of the answer are
    /// is not asked: no kernel computes them.
    fn a_picture_is_answered() -> Result<(), std::io::Error> {
        let running = own_server::start(&PICTURED)?;
        let mut wrong = None;
        for (urls, times, status, says) in [
            // First: after a chat that ends inside the last page of the same picture none is kept.
            (vec![RED], 14, "HTTP/1.1 200", r#""prompt_tokens":300"#),
            (vec![RED], 14, "HTTP/1.1 200", r#""prompt_tokens":300"#),
            (vec![RED], 1, "HTTP/1.1 200", r#""prompt_tokens":261"#),
            (vec![RED], 1, "HTTP/1.1 200", r#""completion_tokens":4"#),
            (vec![BLUE], 1, "HTTP/1.1 200", r#""prompt_tokens":261"#),
            (vec![], 1, "HTTP/1.1 200", r#""prompt_tokens":3"#),
            (vec![RED, BLUE], 1, "HTTP/1.1 200", r#""prompt_tokens":519"#),
            (
                vec![RED; 9],
                1,
                "HTTP/1.1 400",
                "the chat has 9 pictures and this server takes 8 a request",
            ),
        ] {
            let got =
                fake_server::ask_at(&running.at, "/v1/chat/completions", &chat(&urls, times, 4))?;
            println!("{} pictures: {got}", urls.len());
            if !got.starts_with(status) || !got.contains(says) {
                wrong = Some(format!("{} pictures: {got}", urls.len()));
                break;
            }
        }
        // The server says why it stopped after its close, so what is wrong is said once it has
        // ended.
        let (said, code, log) = running.ended()?;
        println!("{said:#?}\n{log}");
        assert_eq!(wrong, None);
        // Of the chats asked again, one has whole pages after its picture: the kept ones of the
        // first time stand for them and for the picture.
        let kept = said
            .iter()
            .find_map(|line| chats_again::count(line, "prompt_tokens_cached"));
        assert_eq!(
            kept,
            Some(288),
            "a question goes on behind a picture from kept pages: {said:#?}"
        );
        assert_eq!(code, Some(0), "{said:#?}");
        // A record that computes a picture has no request in its line. A server that never asks for
        // one answers all the same, with tokens from nowhere.
        let records: Vec<usize> = log
            .lines()
            .filter(|l| l.starts_with("REC "))
            .map(|l| l.split(' ').count())
            .collect();
        let computed = records.iter().filter(|n| **n == 3).count();
        assert!(
            (2..=3).contains(&computed),
            "{computed} records computed one of the two pictures, asked seven times: {log}"
        );
        assert_eq!(
            records.first(),
            Some(&3),
            "the first record computes the picture that the first chat waits for: {log}"
        );
        Ok(())
    }
    /// **Chats with pictures that come together are all answered**, beside one of text that runs
    /// already: four pictures at one moment, and one of them again in a chat that is asked once the
    /// first with it is answered. Each picture is computed once, by a record of its own, and goes
    /// in whole, beside the answers. Said for a reader: how many prompts with a picture the records
    /// held.
    ///
    /// **Then two chats bring one new picture at one moment**: that is one computation or two. Each
    /// connection's thread looks the bytes up by itself and enters them when it finds none, so two
    /// at once may each get a number of their own (`runtime/session-tables/src/numbers.rs`), and a
    /// picture is computed once a number. That is work done twice and no wrong picture: both are
    /// answered. After that the picture has a number, and a third chat with it computes none.
    fn pictures_that_come_together() -> Result<(), std::io::Error> {
        let running = own_server::start(&PICTURED)?;
        let ask = |urls: &[&str], more: usize| -> Result<(), std::io::Error> {
            let got =
                fake_server::ask_at(&running.at, "/v1/chat/completions", &chat(urls, 1, more))?;
            let words = format!(
                r#""prompt_tokens":{},"completion_tokens":{more},"#,
                3 + 258 * urls.len()
            );
            assert!(
                got.starts_with("HTTP/1.1 200") && got.contains(&words),
                "{} pictures: {got}",
                urls.len()
            );
            Ok(())
        };
        let ask = &ask;
        let each = |t: std::thread::ScopedJoinHandle<'_, Result<(), std::io::Error>>| {
            t.join().unwrap_or_else(|_| {
                Err(std::io::Error::other(
                    "a chat was not answered as it should be",
                ))
            })
        };
        let mut all: Vec<Result<(), std::io::Error>> = std::thread::scope(|s| {
            let text = s.spawn(move || ask(&[], 2000));
            std::thread::sleep(std::time::Duration::from_millis(100));
            let red_and_again = s.spawn(move || ask(&[RED], 8).and_then(|()| ask(&[RED], 8)));
            let others = [BLUE, GREEN, YELLOW].map(|url| s.spawn(move || ask(&[url], 8)));
            [text, red_and_again]
                .into_iter()
                .chain(others)
                .map(each)
                .collect()
        });
        // Every chat until here has its whole answer, so what the records do from here on is of the
        // next three.
        all.extend(std::thread::scope(|s| {
            [WHITE, WHITE]
                .map(|url| s.spawn(move || ask(&[url], 8)))
                .map(each)
        }));
        all.push(ask(&[WHITE], 8));
        let (said, code, log) = running.ended()?;
        println!("{said:#?}\n{log}");
        all.into_iter().collect::<Result<(), _>>()?;
        assert_eq!(code, Some(0), "{said:#?}");
        let records: Vec<Vec<&str>> = log
            .lines()
            .filter(|l| l.starts_with("REC "))
            .map(|l| l.split(' ').skip(3).collect())
            .collect();
        // Behind the last record of the requests `from..to`, which are numbered as they come.
        let behind = |from: usize, to: usize| {
            let of = |row: &&str| {
                let request = row.split(':').next().and_then(|n| n.parse().ok());
                request.is_some_and(|n: usize| (from..to).contains(&n))
            };
            let last = records.iter().rposition(|rows| rows.iter().any(of));
            last.map_or(0, |at| at + 1)
        };
        let (first_six, both) = (behind(0, 6), behind(6, 8));
        assert!(
            0 < first_six && first_six < both && both < records.len(),
            "the chats did not run one group behind the other: {log}"
        );
        let computed = |records: &[Vec<&str>]| records.iter().filter(|r| r.is_empty()).count();
        // A prompt may go in two pieces, with the cut in front of its picture: that begins behind
        // the first token.
        let prompts = |rows: &Vec<&str>| {
            rows.iter()
                .filter(|r| r.ends_with(":0:261") || r.ends_with(":1:260"))
                .count()
        };
        let held = |records: &[Vec<&str>]| -> Vec<usize> {
            records.iter().map(prompts).filter(|n| *n > 0).collect()
        };
        let together = &records[..first_six];
        assert_eq!(
            computed(together),
            4,
            "each picture is computed once: {log}"
        );
        println!(
            "prompts with a picture, record by record: {:?}",
            held(together)
        );
        let beside = together
            .iter()
            .filter(|rows| prompts(rows) > 0 && rows.iter().any(|r| r.ends_with(":w:1")))
            .count();
        assert!(beside > 0, "no picture went in beside an answer: {log}");
        assert_eq!(
            held(together).iter().sum::<usize>(),
            5,
            "each picture goes in whole and once: {log}"
        );
        let at_one_moment = computed(&records[first_six..both]);
        println!("one picture in two chats at one moment: computed {at_one_moment} times");
        assert!(
            (1..=2).contains(&at_one_moment),
            "a picture that two chats bring at one moment is computed once for each of them at most, and {at_one_moment} records did: {log}"
        );
        assert_eq!(
            computed(&records[both..]),
            0,
            "a picture that was computed is computed for no later chat: {log}"
        );
        assert_eq!(
            held(&records[first_six..]).iter().sum::<usize>(),
            3,
            "the picture goes in whole and once for each of the three chats: {log}"
        );
        Ok(())
    }
    /// **Two pictures with a short question go in by one step, behind both**: 519 tokens, for which
    /// the step of 576 rows is smaller than two of 320. Alone, so that no step stands between the
    /// two pictures.
    fn two_pictures_go_in_by_one_step() -> Result<(), std::io::Error> {
        let running = own_server::start(&[&PICTURED[..], &["--prefix-cache", "off"]].concat())?;
        let got = fake_server::ask_at(
            &running.at,
            "/v1/chat/completions",
            &chat(&[RED, BLUE], 1, 4),
        )?;
        let (said, code, log) = running.ended()?;
        let right = got.starts_with("HTTP/1.1 200")
            && got.contains(r#""prompt_tokens":519,"completion_tokens":4,"#);
        assert!(right && code == Some(0), "{got} {said:#?} {log}");
        // `REC <record> <plan> <request>:<from>:<tokens> ..`; a record that computes a picture
        // names no request.
        let of: Vec<(&str, &str)> = log
            .lines()
            .filter_map(|l| l.strip_prefix("REC ")?.split_once(' '))
            .map(|(_, of)| of.split_once(' ').unwrap_or((of, "")))
            .collect();
        let at = of.iter().position(|(_, rows)| rows.ends_with(":0:519"));
        let at = at.unwrap_or_else(|| panic!("the prompt is no one piece: {log}"));
        assert!(
            at >= 2 && of[at - 2].1.is_empty() && of[at - 1].1.is_empty(),
            "not right behind both pictures: {log}"
        );
        assert_eq!(of[at - 2].0, of[at - 1].0, "{log}");
        Ok(())
    }

    /// **A text of 257 to 320 tokens goes by the step of 320 rows, and one of 321 to 384 by that of
    /// 384**, by the numbers of their plans: those that a picture with a short question and with a
    /// longer one went by. A shorter text and a longer one go by others. No kept page: the texts
    /// begin alike.
    fn a_text_goes_by_the_pictures_step() -> Result<(), std::io::Error> {
        let running = own_server::start(&[&PICTURED[..], &["--prefix-cache", "off"]].concat())?;
        let all: [(&[&str], usize, usize); 8] = [
            (&[RED], 1, 261),
            (&[], 86, 258),
            (&[], 106, 318),
            (&[RED], 24, 330),
            (&[], 107, 321),
            (&[], 127, 381),
            (&[], 80, 240),
            (&[], 129, 387),
        ];
        let mut wrong = None;
        for (urls, times, prompt) in all {
            let got =
                fake_server::ask_at(&running.at, "/v1/chat/completions", &chat(urls, times, 4))?;
            let words = format!(r#""prompt_tokens":{prompt},"completion_tokens":4,"#);
            wrong = wrong.or((!got.starts_with("HTTP/1.1 200") || !got.contains(&words))
                .then_some((prompt, got)));
        }
        let (said, code, log) = running.ended()?;
        println!("{said:#?}\n{log}");
        assert_eq!((wrong, code), (None, Some(0)), "{said:#?}");
        // `REC <record> <plan> <request>:<from>:<words> ..`: each prompt is one piece and alone.
        let plan_of = |n: usize| {
            let end = format!(":0:{n}");
            let of: Vec<&str> = log
                .lines()
                .filter(|l| l.starts_with("REC ") && l.ends_with(&end))
                .filter_map(|l| l.split(' ').nth(2))
                .collect();
            assert_eq!(of.len(), 1, "a prompt of {n} tokens is one record: {log}");
            of[0].to_string()
        };
        let [picture, least, most, picture_more, least_more, most_more, shorter, longer] =
            all.map(|(_, _, n)| plan_of(n));
        println!("plans: pictures {picture} and {picture_more}, texts of 258 and 318 tokens {least} and {most}, of 321 and 381 {least_more} and {most_more}, of 240 {shorter}, of 387 {longer}");
        assert_eq!(
            (&least, &most),
            (&picture, &picture),
            "a text of 258 to 318 tokens goes by the step of a picture"
        );
        assert_eq!(
            (&least_more, &most_more),
            (&picture_more, &picture_more),
            "and one of 321 to 381 by the next one"
        );
        let four = std::collections::BTreeSet::from([&shorter, &picture, &picture_more, &longer]);
        assert_eq!(four.len(), 4, "{shorter} {picture} {picture_more} {longer}");
        Ok(())
    }
    let tests: &[(&str, own_server::Test)] = match env!("CARGO_CRATE_NAME") {
        "pictures_mi210_two_refused" => &[(
            "gemma3_with_pictures_is_refused_by_what_it_lacks",
            refused_by_name,
        )],
        _ => &[
            ("gemma3_with_pictures_is_served_on_two_mi210s", || {
                go_on(ALIKE_AT_ONCE, &PICTURED)
            }),
            (
                "gemma3_answers_a_chat_with_a_picture",
                a_picture_is_answered,
            ),
            (
                "gemma3_answers_chats_with_pictures_that_come_together",
                pictures_that_come_together,
            ),
            (
                "two_pictures_with_a_short_question_go_in_by_one_step",
                two_pictures_go_in_by_one_step,
            ),
            (
                "a_text_of_a_few_hundred_words_goes_by_the_pictures_step",
                a_text_goes_by_the_pictures_step,
            ),
        ],
    };
    own_server::main(tests, serve)
}

#[cfg(not(coral_fake_driver))]
pub(crate) fn main() {}
