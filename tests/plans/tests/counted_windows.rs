//! **No window of a target counts its old rows by a word of the host, but those of one that is
//! named for it** ([`BY_A_WORD`]), by the fact that the join of contracts looks for (`no_fewer` of
//! `plan/devices/src/declared/goes_on.rs`): the first one that says of a word that it is no less
//! than the rows from before the step. A target whose contract had such a fact by chance would have
//! its windows joined by that word. The count of the windows is printed, and there are some.
#![allow(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "a test that is read by its lines, and fails loudly"
)]

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the targets and their plans alone")]
mod as_started;

use as_started::{quick, started, TARGETS};
use coral_plan_schema::contract_data::{
    AffineWire, AssertWire, ContractWire, LinearWire, PortWire, VarWire, WordWire,
};

/// The targets whose windows count their old rows by a word of the host, as they are meant to:
/// DeepSeek-V4's contracts on the mesh have the table `had`, one word a row, and the facts that say
/// what it is. One that does so and is not named here stays red.
const BY_A_WORD: [&str; 1] = ["tpu-deepseek4"];

/// The table that a word is an entry of, and where the table begins in its buffer.
fn table(w: &WordWire) -> (u64, i64) {
    (w.buffer.0, w.index.constant)
}

/// The port reads through a window: its count is `len - T' - low`, and it has a pin.
fn through_a_window(p: &PortWire) -> bool {
    let factors: Vec<i64> = p.members.words.iter().map(|(k, _)| *k).collect();
    p.pin.is_some() && factors == [1, -1, -1] && p.view.rank == 6
}

/// The contract says of a word that it is no less than the rows that the port had before the step:
/// `w - len + T' - T + low >= 0`, for an item and its request, with the port's own tables.
fn counts_by_a_word(k: &ContractWire, p: &PortWire) -> bool {
    let [(_, len), (_, end), (_, low)] = &p.members.words[..] else {
        return false;
    };
    let first = |w: &WordWire| (w.buffer.0, w.index.constant + 1) == table(end);
    k.events.iter().flat_map(|e| &e.int_pre).any(|f| match f {
        AssertWire::AllHold {
            bounds, conclusion, ..
        } => {
            let c = &conclusion.words;
            let factors: Vec<i64> = c.iter().map(|(k, _)| *k).collect();
            bounds.len() == 2
                && factors == [1, -1, 1, -1, 1]
                && table(&c[1].1) == table(len)
                && table(&c[2].1) == table(end)
                && first(&c[3].1)
                && table(&c[4].1) == table(low)
                && c[0].1.index.terms == [(1, VarWire::Dim(0))]
        }
        _ => false,
    })
}

/// The contract with such a fact about its port `p`: what the search has to find.
fn with_a_word(k: &ContractWire, p: &PortWire) -> ContractWire {
    let mut words = p.members.words.clone();
    let mut first = words[1].1.clone();
    first.index.constant -= 1;
    let mut had = words[2].1.clone();
    had.index.constant += 1 << 20;
    words.insert(0, (-1, had));
    words.insert(3, (1, first));
    words.iter_mut().for_each(|(k, _)| *k = -*k);
    let plain = |constant| LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let mut k = k.clone();
    k.events[0].int_pre.push(AssertWire::AllHold {
        rank: 2,
        bounds: vec![plain(1), plain(1)],
        guards: vec![],
        conclusion: AffineWire {
            linear: plain(0),
            words,
        },
    });
    k
}

#[test]
fn no_window_of_a_target_has_a_counted_word() {
    let told: Vec<(String, usize, usize, usize)> = std::thread::scope(|s| {
        let all: Vec<_> = TARGETS
            .iter()
            .map(|(t, text)| {
                s.spawn(move || {
                    let text = quick(text).expect("the model's config");
                    let plans = started(t, &text).expect("the target's plans").plans;
                    let (mut ports, mut windows, mut words) = (0, 0, 0);
                    for k in &plans.deployment.contracts {
                        ports += k.inputs.len();
                        for p in k.inputs.iter().filter(|p| through_a_window(p)) {
                            windows += 1;
                            assert!(
                                counts_by_a_word(&with_a_word(k, p), p),
                                "a counted word is not found"
                            );
                            words += usize::from(counts_by_a_word(k, p));
                        }
                    }
                    let name = format!("{} on {}", t.name, t.config.world.devices);
                    (name, ports, windows, words)
                })
            })
            .collect();
        all.into_iter()
            .map(|t| t.join().expect("a target's plans"))
            .collect()
    });
    for (target, ports, windows, words) in &told {
        println!("TOLD {target}: {windows} windows of {ports} ports, {words} by a counted word");
    }
    let windows: usize = told.iter().map(|t| t.2).sum();
    println!(
        "TOLD all: {} targets, {windows} windows, {} by a counted word",
        told.len(),
        told.iter().map(|t| t.3).sum::<usize>()
    );
    assert_eq!(told.len(), TARGETS.len());
    assert!(windows > 0, "the form of a window has changed");
    for (target, _, _, words) in &told {
        let named = BY_A_WORD
            .iter()
            .any(|n| target.split(' ').next() == Some(n));
        assert_eq!(
            *words > 0,
            named,
            "{target}: {words} windows by a counted word"
        );
    }
}
