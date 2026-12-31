//! Two answers held against each other ([`parted`]): every place where they part.
use crate::places::{places, PrintedPlace};
use std::collections::BTreeMap;

/// The lists of an event whose order means nothing.
const SETS: [&str; 4] = ["reads", "writes", "int_pre", "int_post"];

/// An entry of a set: its values, each by its path within the entry.
type Entry = Vec<PrintedPlace>;

/// The set of an event in which `path` lies, the number of the entry there, and the path within
/// that. Without a number the set is empty.
fn in_set(path: &str) -> Option<(&str, Option<(usize, &str)>)> {
    let event = path.strip_prefix("contract.events[")?;
    let (_, of_event) = event.split_once("].")?;
    let name = SETS.iter().find(|s| {
        of_event
            .strip_prefix(**s)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('['))
    })?;
    let end = path.len() - of_event.len() + name.len();
    let (set, rest) = path.split_at(end);
    let numbered = rest.strip_prefix('[').and_then(|r| r.split_once(']'));
    let entry = numbered.and_then(|(n, within)| Some((n.parse().ok()?, within)));
    Some((set, entry))
}

/// The values of `text` outside of the sets, and the entries of each set.
fn split(text: &str) -> (Entry, BTreeMap<String, Vec<Entry>>) {
    let (mut bare, mut sets) = (vec![], BTreeMap::<String, Vec<Entry>>::new());
    for p in places(text) {
        match in_set(&p.path) {
            None => bare.push(p),
            Some((set, entry)) => {
                let all = sets.entry(set.to_owned()).or_default();
                if let Some((n, within)) = entry {
                    all.resize(all.len().max(n + 1), vec![]);
                    all[n].push(PrintedPlace {
                        path: within.to_owned(),
                        value: p.value,
                    });
                }
            }
        }
    }
    (bare, sets)
}

/// Each place where the printed answers `old` and `new` part. The sets are held entry by entry: an
/// entry that one side alone has stands beside the entry of the other that is most like it, at
/// `{..}`.
pub fn parted(old: &str, new: &str) -> Vec<String> {
    let ((a, ours), (b, mut theirs)) = (split(old), split(new));
    let mut out = differ("", &a, &b);
    for (at, a) in ours {
        let mut b = theirs.remove(&at).unwrap_or_default();
        let own: Vec<Entry> = a
            .into_iter()
            .filter(|x| match b.iter().position(|y| y == x) {
                Some(n) => {
                    b.remove(n);
                    false
                }
                None => true,
            })
            .collect();
        for x in own {
            let like = (0..b.len()).min_by_key(|n| differ("", &x, &b[*n]).len());
            match like {
                Some(n) => out.extend(differ(&format!("{at}{{..}}"), &x, &b.remove(n))),
                None => out.push(format!("{at}: an entry is missing: {}", line(&x))),
            }
        }
        for x in b {
            out.push(format!("{at}: an entry too many: {}", line(&x)));
        }
    }
    for (at, b) in theirs {
        if !b.is_empty() {
            out.push(format!("{at}: only new, {} entries", b.len()));
        }
    }
    out
}

/// An entry on one line.
fn line(x: &Entry) -> String {
    let all: Vec<String> = x
        .iter()
        .map(|p| format!("{}={}", p.path.trim_start_matches('.'), p.value))
        .collect();
    all.join(" ")
}

/// The places where `a` and `b` part, each by its path behind `under`.
fn differ(under: &str, a: &[PrintedPlace], b: &[PrintedPlace]) -> Vec<String> {
    let of = |all: &[PrintedPlace]| -> BTreeMap<String, String> {
        all.iter()
            .map(|p| (p.path.clone(), p.value.clone()))
            .collect()
    };
    let (old, new) = (of(a), of(b));
    let mut out = vec![];
    // In the order of the answer: today's places, and then those that only the new one has.
    for p in a {
        match new.get(&p.path) {
            Some(value) if *value == p.value => {}
            Some(value) => out.push(format!("{under}{}: today {}, new {value}", p.path, p.value)),
            None => out.push(format!("{under}{}: only today, {}", p.path, p.value)),
        }
    }
    let more = b.iter().filter(|p| !old.contains_key(&p.path));
    out.extend(more.map(|p| format!("{under}{}: only new, {}", p.path, p.value)));
    out
}
