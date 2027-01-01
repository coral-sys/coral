//! `read-record-pages LOG PAGE WINDOW`: **whether a server gave a page behind a window to another
//! request while a step that reads it was under way**, by the lines that it wrote with
//! `CORAL_RECORD_LOG=1`. `PAGE`: the positions of a page. `WINDOW`: how many positions a step reads
//! back. Gemma 3 27B on a TPU has 128 and 1024.
//!
//! It prints what it counted and each fault. It ends with 0 if there is none and every record with
//! requests says its pages, with 1 if there is a fault, and with 2 if nothing can be said.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program says its answer"
)]
use coral_server_worker::record_pages::{read, RecordSizes, RecordTold};
use std::process::ExitCode;

fn told() -> Result<RecordTold, String> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    let [log, page, window] = &words[..] else {
        return Err("read-record-pages LOG PAGE WINDOW".into());
    };
    let size = |w: &String| {
        let n = w.parse().ok().filter(|n| *n > 0);
        n.ok_or_else(|| format!("no number of positions: {w}"))
    };
    let sizes = RecordSizes {
        page: size(page)?,
        window: size(window)?,
    };
    let text = std::fs::read(log).map_err(|e| format!("{log}: {e}"))?;
    read(String::from_utf8_lossy(&text).lines(), sizes)
}

fn main() -> ExitCode {
    let told = match told() {
        Ok(told) => told,
        Err(why) => {
            eprintln!("NO VERDICT: {why}");
            return ExitCode::from(2);
        }
    };
    let [all, with_pages] = told.records;
    println!("{all} records with requests, {with_pages} of them with their pages; at the most {} under way", told.under_way);
    println!(
        "{} times a page was written for another request than before; {} of these had left a window; {} while another record was under way",
        told.written_again, told.left_a_window, told.beside_another
    );
    println!(
        "{} lists of a request whose place in its text is not known, behind draft tokens: their length was not asked",
        told.unplaced
    );
    told.faults.iter().for_each(|f| println!("FAULT: {f}"));
    println!("{} faults", told.faults.len());
    if all == 0 || with_pages < all {
        eprintln!("NO VERDICT: a record without its pages");
        return ExitCode::from(2);
    }
    ExitCode::from(u8::from(!told.faults.is_empty()))
}
