//! **The step record of a server says who has each page behind the window, step by step**: the
//! small server of the target `tpu-gemma3`, with one step under way and with two, in a process of
//! its own that writes the record (`CORAL_RECORD_LOG=1`). Its texts need more pages than the
//! window's store has, so pages go from one request to another. The program `read-record-pages`
//! reads the record and finds no page that was given on while a step under way had it, and it finds
//! one that is planted.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
use coral_tpu_sim::chips::EmittedPrograms;
use coral_tpu_sim::client::{start_for, start_with};
use coral_tpu_sim::gemma::{model::WINDOW, GemmaWhole as Model, PAGE, STORES, WINDOW_KEPT};
use coral_tpu_sim::sure::Sure;
use std::process::Command;
use std::time::Duration;

/// Set in the process that serves: how many steps it may have under way.
const SERVES: &str = "CORAL_TEST_SERVES";

/// Serves texts that fill the window's store more than once, and writes the record.
fn serve(under_way: &str) {
    let two = &["--max-in-flight", "2", "--window-kept-pages", "20"];
    assert_eq!(two[3], WINDOW_KEPT[1].to_string());
    let server = match under_way {
        "1" => start_for::<Model, EmittedPrograms>("gemma-record-one"),
        _ => start_with::<Model, EmittedPrograms>("gemma-record-two", two),
    };
    let server = server.unwrap_or_else(|e| panic!("the server is not ready: {e:#?}"));
    let all = Sure::found::<Model>(700_000, &[30, 90, 61, 45], 16, 8);
    let pages = |s: &Sure| (s.prompt.len() + s.words.len() - 1).div_ceil(PAGE);
    let want: usize = all.iter().map(pages).sum();
    assert!(want > STORES[1], "{want} pages");
    server.right(&all);
    // The record is written by a thread of its own, and this process ends with the test.
    std::thread::sleep(Duration::from_secs(1));
}

/// What the program says of the record `lines`, and whether it found a fault.
fn read(name: &str, lines: &[&str]) -> (String, Option<i32>) {
    let file = format!("coral-record-{name}-{}", std::process::id());
    let at = std::env::temp_dir().join(file);
    std::fs::write(&at, lines.join("\n")).expect("a file");
    let said = Command::new(env!("CARGO_BIN_EXE_read-record-pages"))
        .arg(&at)
        .args([PAGE.to_string(), WINDOW.to_string()])
        .output()
        .expect("the program runs");
    let _gone = std::fs::remove_file(&at);
    let text = [said.stdout, said.stderr].concat();
    (
        String::from_utf8_lossy(&text).into_owned(),
        said.status.code(),
    )
}

/// Each list of pages in `line`, by its request.
fn lists(line: &str) -> Vec<(&str, Vec<&str>)> {
    let words = line.split(' ').skip(2).filter_map(|w| w.split_once(':'));
    words.map(|(q, p)| (q, p.split(',').collect())).collect()
}

/// The place of a record's line of pages and the line with a planted fault: a request that got a
/// page has instead one that another request has in the record before it, which is under way.
fn early(lines: &[&str]) -> Option<(usize, String)> {
    let wins = lines.iter().enumerate();
    let wins: Vec<_> = wins.filter(|(_, l)| l.starts_with("WIN ")).collect();
    wins.windows(2).find_map(|two| {
        let ((from, before), (at, now)) = (two[0], two[1]);
        let was = lists(before);
        let record = before.split(' ').nth(1)?;
        let ended = format!("BACK {record}");
        if lines[from..at].iter().any(|l| **l == ended) {
            return None;
        }
        lists(now).iter().find_map(|(q, pages)| {
            let (_, had) = was.iter().find(|(x, _)| x == q)?;
            let new = pages.last().filter(|p| !had.contains(p))?;
            let (_, other) = was.iter().find(|(x, _)| x != q)?;
            let list = |last: &str| {
                let rest = &pages[..pages.len() - 1];
                format!("{q}:{}", [rest, &[last]].concat().join(","))
            };
            let line = now.replacen(&list(new), &list(other.last()?), 1);
            (line != **now).then_some((at, line))
        })
    })
}

#[test]
fn the_record_says_who_has_each_page_behind_the_window() {
    if let Ok(under_way) = std::env::var(SERVES) {
        return serve(&under_way);
    }
    let this = std::env::current_exe().expect("this program");
    for under_way in ["1", "2"] {
        let served = Command::new(&this)
            .args([
                "--exact",
                "the_record_says_who_has_each_page_behind_the_window",
            ])
            .arg("--nocapture")
            .env(SERVES, under_way)
            .env("CORAL_RECORD_LOG", "1")
            .output()
            .expect("the server's process runs");
        let text = String::from_utf8_lossy(&served.stderr);
        assert!(served.status.success(), "{under_way} under way: {text}");
        // The process may have ended in the middle of a line.
        let whole = text.rsplit_once('\n').expect("lines").0;
        let lines: Vec<&str> = whole.lines().collect();
        let (said, code) = read(under_way, &lines);
        println!("{under_way} under way: {said}");
        assert_eq!(code, Some(0), "{said}");
        assert!(
            said.contains(&format!("at the most {under_way} under way")),
            "{said}"
        );
        // The numbers that the program says: records, those with pages, and how pages went on.
        let words = said.split(|c: char| !c.is_ascii_digit());
        let numbers: Vec<usize> = words.filter_map(|w| w.parse().ok()).collect();
        let [all, with_pages, _, again, left, beside, unplaced, faults] = numbers[..] else {
            panic!("{said}");
        };
        assert!(all > 0 && with_pages == all && faults == 0, "{said}");
        assert_eq!(unplaced, 0, "{said}");
        assert!(again >= left && left > 0, "no page left a window: {said}");
        assert_eq!(beside > 0, under_way == "2", "{said}");
        if under_way == "2" {
            let (at, line) = early(&lines).expect("a request that gets a page beside another");
            let mut planted = lines.clone();
            planted[at] = &line;
            let (said, code) = read("planted", &planted);
            assert_eq!(code, Some(1), "{said}");
            assert!(
                said.contains("FAULT: ") && said.contains(" writes page "),
                "{said}"
            );
        }
    }
}
