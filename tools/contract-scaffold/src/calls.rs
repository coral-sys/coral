//! **The calls of all ranks that run code objects of ours.** Which kernels one rank runs for a
//! call, on how many ranks and for which rows no manifest says. A folder of kernels that has such
//! calls lists them in `calls.txt`:
//! - `call <entry> <ranks> <numbers of a row> <first row count> <last row count> <kernel> [<kernel
//!   behind the last call of a step>]`. The second kernel gets all that it takes from the backend.
//! - `given <parameter>`: what the backend gives the first kernel, a struct's field by its path. A
//!   contract cannot name it.
//!
//! [`listed`] reads the list and refuses a row count that no call takes or that two take; [`built`]
//! makes the entry of a call, which a contract names as any other build, from the manifest of its
//! first kernel.
use super::BuildEntry;

/// The `BinaryCall` of such a call. It ends on no rank before every rank began: each waits for the
/// others' rows.
pub(super) const FUSED: &str = "Collective(BinaryCollective { code: 5, barrier: Full })";

/// A `call` line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListedCall {
    /// Its name.
    pub entry: String,
    /// The ranks that make it.
    pub ranks: u64,
    /// Numbers of a row.
    pub width: u64,
    /// The first and the last row count that it takes.
    pub rows: (u64, u64),
    /// The kernels that one rank runs: for each call, and behind the last one of a step.
    pub launches: Vec<String>,
}

impl ListedCall {
    /// The name that it shares with the calls that differ from it in their rows alone.
    pub(super) fn list(&self) -> &str {
        self.entry
            .strip_suffix(&format!("_r{}", self.rows.1))
            .unwrap_or(&self.entry)
    }
}

/// What a `calls.txt` says.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallList {
    /// The calls, in the order written.
    pub calls: Vec<ListedCall>,
    /// The parameters that the backend gives.
    pub given: Vec<String>,
}

/// The call that the words behind `call` say.
fn call(words: &[&str]) -> Result<ListedCall, String> {
    let [entry, ranks, width, first, last, launches @ ..] = words else {
        return Err(
            "a call has a name, its ranks, the numbers of a row, its first and last row count and its kernels".into()
        );
    };
    if launches.iter().any(|l| l.is_empty())
        || !matches!(launches, [_]) && !matches!(launches, [a, b] if a != b)
    {
        return Err(
            "a call runs one kernel a rank, or that and another one behind the last call of a step"
                .into(),
        );
    }
    let number = |n: &str| {
        n.parse::<u64>()
            .ok()
            .filter(|v| *v > 0)
            .ok_or(format!("`{n}` is no number from 1 on"))
    };
    let (ranks, width, rows) = (
        number(ranks)?,
        number(width)?,
        (number(first)?, number(last)?),
    );
    if rows.1 < rows.0 {
        return Err(format!("it takes no row count: {} to {}", rows.0, rows.1));
    }
    let end = format!("_w{ranks}_h{width}_r{}", rows.1);
    if !entry.ends_with(&end) {
        return Err(format!("its name does not end with `{end}`"));
    }
    let launches = launches.iter().map(|l| l.to_string()).collect();
    Ok(ListedCall {
        entry: entry.to_string(),
        ranks,
        width,
        rows,
        launches,
    })
}

/// **What `text`, a `calls.txt`, lists.** The calls of one name but for their rows stand together,
/// the smallest first, and take every row count from 1 to the last one's once.
///
/// # Errors
/// The first line that says nothing here, or a call whose rows do not start after the line before
/// it.
pub fn listed(text: &str) -> Result<CallList, String> {
    let mut out = CallList::default();
    for (n, l) in text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.starts_with('#') && !l.is_empty())
    {
        let named = |e: String| format!("line {}: {e}", n + 1);
        let words = match l.split(' ').collect::<Vec<_>>()[..] {
            ["given", name] if !name.is_empty() && !out.given.iter().any(|g| g == name) => {
                out.given.push(name.to_string());
                continue;
            }
            ["call", ref words @ ..] => words.to_vec(),
            _ => {
                return Err(named(format!(
                    "`{l}` is neither a call nor what the backend gives, said once"
                )))
            }
        };
        let c = call(&words).map_err(named)?;
        let before = out.calls.last().filter(|b| b.list() == c.list());
        if before.is_none() && out.calls.iter().any(|b| b.list() == c.list()) {
            return Err(named(format!(
                "{}: the calls of its list do not stand together",
                c.entry
            )));
        }
        let from = before.map_or(0, |b| b.rows.1);
        if c.rows.0 > from + 1 {
            return Err(named(format!(
                "no call takes {} to {} rows on {} ranks",
                from + 1,
                c.rows.0 - 1,
                c.ranks
            )));
        }
        if c.rows.0 <= from {
            return Err(named(format!(
                "{}: the call before it takes {} rows too",
                c.entry, c.rows.0
            )));
        }
        out.calls.push(c);
    }
    if out.calls.is_empty() {
        return Err("it lists no call".into());
    }
    Ok(out)
}

/// **The entry of `call`**: what its first kernel takes but for `given`, whose places become gaps
/// of the struct, and as constants its rows, its ranks and the numbers of a row. `code` are the
/// builds of its folder.
///
/// # Errors
/// A kernel without a manifest, one that was built with a constant that no contract would be asked
/// for, a parameter that is `given` and that the kernel does not take or takes outside a struct.
pub fn built(
    call: &ListedCall,
    given: &[String],
    code: &[BuildEntry],
) -> Result<BuildEntry, String> {
    let named = |e: String| format!("{}: {e}", call.entry);
    let mut kernels = vec![];
    for l in &call.launches {
        let e = code
            .iter()
            .find(|e| e.entry == *l)
            .ok_or(named(format!("no manifest is of {l}")))?;
        let said = e
            .consts
            .iter()
            .map(|(n, v)| (n, v.to_string()))
            .chain(e.texts.iter().map(|(n, w)| (n, w.clone())));
        if let Some((name, value)) = said.into_iter().next() {
            return Err(named(format!(
                "{l} was built with {name} = {value}, which the call does not say"
            )));
        }
        kernels.push(e);
    }
    let first = kernels.first().ok_or(named("it runs nothing".into()))?;
    let (mut params, mut structs) = (first.params.clone(), first.structs.clone());
    for name in given {
        let at = params.iter().position(|p| p.name == *name);
        let p = params.remove(at.ok_or(named(format!(
            "{} takes no `{name}` that could be given",
            first.entry
        )))?);
        let of = p
            .field
            .and_then(|(of, at)| Some((structs.iter_mut().find(|s| s.param == of)?, at)));
        let (of, at) = of.ok_or(named(format!("`{name}` is no field of a struct")))?;
        of.gaps.push((at, p.bytes));
        of.gaps.sort_unstable();
    }
    let consts = [
        ("ROWS_LO", call.rows.0 - 1),
        ("ROWS_HI", call.rows.1),
        ("WORLD", call.ranks),
        ("HIDDEN", call.width),
    ];
    Ok(BuildEntry {
        entry: call.entry.clone(),
        call: FUSED,
        block: [1, 1, 1],
        consts: consts.map(|(n, v)| (n.to_string(), v)).to_vec(),
        tune: vec![],
        texts: vec![],
        shown: kernels
            .iter()
            .flat_map(|l| l.shown.iter().map(|s| format!("{} of {}", s, l.entry)))
            .collect(),
        params,
        structs,
    })
}

#[cfg(test)]
#[path = "calls_tests.rs"]
mod tests;
