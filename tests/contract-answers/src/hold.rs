//! **The contracts held against the lists of this tree**, in parts ([`FILES`]): a test file for
//! each, since one that asks them all takes a minute.
use crate::offers::{in_short, offers_of_row, OfferedSizes, Offers, PINNED};
use crate::*;

/// The cards of a test file's contracts, which share of them it has, counted from 0, and of how
/// many.
pub type FilePart = (&'static [&'static str], usize, usize);

/// The part of each test file: `tests/pinned.rs`, then `tests/pinned_h100_1.rs` and so on.
pub const FILES: &[FilePart] = &[
    (&["MI210", "TPU", "CPU"], 0, 1),
    (&["H100"], 0, 3),
    (&["H100"], 1, 3),
    (&["H100"], 2, 3),
];

/// The contracts of the part `of`.
pub fn part((cards, nth, of): FilePart) -> Vec<&'static ContractText> {
    let own = contracts::ALL.iter().filter(|t| cards.contains(&t.0));
    own.skip(nth).step_by(of.max(1)).collect()
}

/// What is wrong with a contract whose digest in the list is `pinned` and which says `now`. None:
/// nothing.
pub fn moved(pinned: &str, now: Result<&SaidContract, String>) -> Option<String> {
    let now = match now {
        Ok(now) => now,
        Err(why) => return Some(why),
    };
    let new = digest_of(now);
    let why = if pinned.is_empty() {
        "is new and has no digest"
    } else {
        "says something else than before"
    };
    (new != pinned).then(|| format!("{} {why}: {new}, the list has `{pinned}`", now.name))
}

/// What is wrong with the sizes `now` that the contract `name` offers, where `list` has the lines
/// of all contracts. None: nothing.
pub fn sizes_moved(
    list: &[(&str, usize, usize, &str)],
    name: &str,
    now: &OfferedSizes,
) -> Option<String> {
    let OfferedSizes {
        offered,
        built,
        digest,
    } = now;
    let says = format!("{offered} sizes, {built} of them to be built ({digest})");
    match list.iter().find(|l| l.0 == name) {
        None => Some(format!(
            "{name} offers {says}, and the list of sizes has no line of it"
        )),
        Some(old) if (old.1, old.2, old.3) == (*offered, *built, digest) => None,
        Some(old) => Some(format!(
            "{name} offers {says}, the list has {}, {} of them to be built ({})",
            old.1, old.2, old.3
        )),
    }
}

/// What is wrong with the line `list` of a contract that was asked, which says where its search
/// begins. None: nothing.
pub fn start_moved(list: SearchStart<'_>, now: &SearchedContract) -> Option<String> {
    let name = &now.said.name;
    if !list.firsts.iter().eq(now.firsts.values()) {
        return Some(format!(
            "{name}: the first sizes of its rows are {:?}, the list has {:?}",
            now.firsts, list.firsts
        ));
    }
    let listed: BTreeSet<&str> = list.never.iter().copied().collect();
    let apart: Vec<_> = listed.symmetric_difference(&now.never).collect();
    (!apart.is_empty()).then(|| {
        format!("{name}: builds that it launches and the list says it never does, or the other way round: {apart:?}")
    })
}

/// What the contracts of a part were held against.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct HeldPart {
    /// How many contracts were asked.
    pub contracts: usize,
    /// How many sizes they offer.
    pub sizes: usize,
    /// How many answers were said to a plan's own numbers too.
    pub plans: usize,
    /// Each fault, with its contract.
    pub wrong: Vec<String>,
}

/// **Every contract of the part `of` says what its digest was made of**, offers the sizes of its
/// line, begins its search where its line says, and says the same to a plan's own numbers.
pub fn hold(of: FilePart) -> HeldPart {
    hold_to(&part(of), start_of, offered::ALL, said_from)
}

/// The contracts `texts`, each with the digest that it is held to, where `start` gives the line of
/// a contract's first sizes, `offered` has the lines of sizes, and `says` is what a contract says
/// to given numbers, as [`said_from`].
pub fn hold_to<'a>(
    texts: &[&ContractText],
    start: impl Fn(&str) -> SearchStart<'a> + Sync,
    offered: &[(&str, usize, usize, &str)],
    says: impl Fn(u64, &str, u64, &[i64]) -> Option<Result<String, String>>,
) -> HeldPart {
    let all = each(texts, |t| asked(t, start(&name_of(t))));
    // The sizes row by row: a contract can take half of the time that the others take together.
    let rows = texts
        .iter()
        .zip(&all)
        .enumerate()
        .flat_map(|(at, (t, now))| {
            let now = now.as_ref().ok();
            now.into_iter()
                .flat_map(move |now| (0..t.3).map(move |row| (at, *t, now, row)))
        });
    let rows: Vec<_> = rows.collect();
    let offered_by = each(
        &rows,
        |(at, t, SearchedContract { said, known, .. }, row)| {
            let most = said.most.as_deref();
            (
                *at,
                offers_of_row(t, *row, most, &said.asked, known, PINNED),
            )
        },
    );
    let mut sizes = vec![Offers::new(); texts.len()];
    for (at, offers) in offered_by {
        if let Some(own) = sizes.get_mut(at) {
            own.extend(offers);
        }
    }
    let mut out = HeldPart {
        contracts: texts.len(),
        ..HeldPart::default()
    };
    for ((t, now), sizes) in texts.iter().zip(&all).zip(&sizes) {
        out.wrong.extend(moved(
            t.4,
            now.as_ref().map(|n| &n.said).map_err(String::clone),
        ));
        let Ok(now) = now else {
            continue;
        };
        let sizes = in_short(sizes);
        out.wrong.extend(start_moved(start(&now.said.name), now));
        out.wrong
            .extend(sizes_moved(offered, &now.said.name, &sizes));
        let plans = held_to_a_plan(&now.said, &says);
        out.sizes += sizes.offered;
        out.plans += plans.asked;
        out.wrong.extend(plans.wrong);
    }
    out
}

/// What a red test says to do.
pub const PIN: &str = "If that is meant, `cargo run -p coral-test-contract-answers --bin contract-judge -- pin` writes the new lists, and the request says which contracts changed and why. If it is not, `contract-judge write` on main and `hold` here show the places.";
