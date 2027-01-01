//! **The programs of merged units**: which program does what several kernels do one after the other
//! ([`PROGRAMS`]). A row says the kernels with their sizes, in their order, and how they are wired
//! ([`question`]), and the name of the program, whose digest stands in [`PROGRAM_DIGESTS`].
//! [`DIGESTS`] has those of the single kernels too.
//!
//! Not typed by hand: a script writes the rows from the texts that the lowering writes for merged
//! plans. A unit without a row has no program, and a start refuses it. The rows are those of Llama
//! 3.1 8B over eight ranks with the pinned kernels, and a list for each form for v6e ([`FORMS`]).
use coral_plan_schema::origin::JoinOriginWire;

mod rows;
pub use rows::{PROGRAMS, PROGRAM_DIGESTS};
use crate::launch_digests::LAUNCH_DIGESTS;
use crate::v6e::{
    deepseek2_digests, deepseek2_rows, deepseek4_digests, deepseek4_rows, gemma3_digests,
    gemma3_rows, llama31_digests, llama31_rows, pictures_digests, pictures_rows,
};

/// Rows of names or questions, each with what it says.
type Rows = &'static [(&'static str, &'static str)];

/// The word by which a plan names v5e chips.
pub const V5E: &str = "tpu:v5e";

/// The word by which it names v6e chips.
pub const V6E: &str = "tpu:v6e";

/// **The merged units of every form**, each with its own programs: (chips, questions, digests).
pub const FORMS: [(&str, Rows, Rows); 6] = [
    (V5E, PROGRAMS, PROGRAM_DIGESTS),
    (V6E, llama31_rows::PROGRAMS, llama31_rows::PROGRAM_DIGESTS),
    (
        V6E,
        deepseek2_rows::PROGRAMS,
        deepseek2_rows::PROGRAM_DIGESTS,
    ),
    (V6E, gemma3_rows::PROGRAMS, gemma3_rows::PROGRAM_DIGESTS),
    (V6E, pictures_rows::PROGRAMS, pictures_rows::PROGRAM_DIGESTS),
    (
        V6E,
        deepseek4_rows::PROGRAMS,
        deepseek4_rows::PROGRAM_DIGESTS,
    ),
];

/// Every list of digests.
const LISTS: [Rows; 12] = [
    LAUNCH_DIGESTS,
    PROGRAM_DIGESTS,
    llama31_digests::LAUNCH_DIGESTS,
    llama31_rows::PROGRAM_DIGESTS,
    deepseek2_digests::LAUNCH_DIGESTS,
    deepseek2_rows::PROGRAM_DIGESTS,
    gemma3_digests::LAUNCH_DIGESTS,
    gemma3_rows::PROGRAM_DIGESTS,
    pictures_digests::LAUNCH_DIGESTS,
    pictures_rows::PROGRAM_DIGESTS,
    deepseek4_digests::LAUNCH_DIGESTS,
    deepseek4_rows::PROGRAM_DIGESTS,
];

const COUNT: usize = {
    let (mut rows, mut i) = (0, 0);
    while i < LISTS.len() {
        rows += LISTS[i].len();
        i += 1;
    }
    rows
};

/// A static: with the programs of three models it is too large to be copied where it is named.
static ALL: [(&str, &str); COUNT] = {
    let mut all = [("", ""); COUNT];
    let (mut at, mut i) = (0, 0);
    while i < LISTS.len() {
        let mut row = 0;
        while row < LISTS[i].len() {
            all[at] = LISTS[i][row];
            (at, row) = (at + 1, row + 1);
        }
        i += 1;
    }
    all
};

/// **The digest of every program of the mesh**, of all forms, by its name: of each form those of
/// single kernels, and behind them those of merged units.
pub const DIGESTS: &[(&str, &str)] = &ALL;

/// One kernel of a merged unit.
pub struct PartOfUnit<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its variant.
    pub variant: u64,
    /// Its sizes.
    pub sizes: &'a [i64],
    /// For each buffer of its declaration which buffer of the unit it is, and from which byte. The
    /// buffers are counted from 0 over all parts, in the order in which the parts name them.
    pub wires: &'a [(u64, i64)],
    /// For each parameter of its declaration the plan's.
    pub params: &'a [u64],
}

/// What a row is found by: each part, then for each buffer of the unit whether it lies inside.
/// `add:0:32:0+0,1+0,2+0:1` is the kernel `add`, variant 0, for 32 rows, of the buffers 0, 1 and 2
/// from their first bytes, whose parameter is the plan's 1.
#[must_use]
pub fn question(parts: &[PartOfUnit<'_>], inside: &[bool]) -> String {
    let list = |all: Vec<String>| all.join(",");
    let mut said = String::new();
    for p in parts {
        let sizes = list(p.sizes.iter().map(i64::to_string).collect());
        let wires = list(p.wires.iter().map(|(b, at)| format!("{b}+{at}")).collect());
        let params = list(p.params.iter().map(u64::to_string).collect());
        said += &format!("{}:{}:{sizes}:{wires}:{params} ", p.name, p.variant);
    }
    said.extend(inside.iter().map(|i| if *i { '1' } else { '0' }));
    said
}

/// The [`question`] of the merged unit that `join` says, in a plan of `buffers` buffers. `None`: a
/// buffer of a part begins at a byte that hangs on a parameter.
#[must_use]
pub fn question_of(join: &JoinOriginWire, buffers: u64) -> Option<String> {
    let mut named: Vec<u64> = vec![];
    let mut all = vec![];
    for part in &join.parts {
        let mut wires = vec![];
        for p in &part.origin.places {
            if !p.offset.terms.is_empty() || !p.offset.stride_terms.is_empty() {
                return None;
            }
            let at = named.iter().position(|b| *b == p.buffer.0);
            let at = at.unwrap_or_else(|| {
                named.push(p.buffer.0);
                named.len() - 1
            });
            wires.push((at as u64, p.offset.constant));
        }
        let params: Vec<u64> = part.origin.params.iter().map(|p| p.0).collect();
        all.push((&part.origin, wires, params));
    }
    let parts: Vec<PartOfUnit<'_>> = all
        .iter()
        .map(|(o, wires, params)| PartOfUnit {
            name: &o.name,
            variant: o.variant,
            sizes: &o.sizes,
            wires,
            params,
        })
        .collect();
    let inside: Vec<bool> = named.iter().map(|b| *b >= buffers).collect();
    Some(question(&parts, &inside))
}

/// The digest of the program for `question` on the chips that `chips` names; none where no form of
/// theirs in [`FORMS`] has a row, or its name no digest. A program is compiled for one kind of
/// chips, so the forms of others are not asked.
#[must_use]
pub fn digest_for(chips: &str, question: &str) -> Option<[u8; 32]> {
    let theirs = FORMS.iter().filter(|form| form.0 == chips);
    let (name, digests) = theirs.into_iter().find_map(|(_, rows, digests)| {
        let row = rows.iter().find(|(asked, _)| *asked == question)?;
        Some((row.1, digests))
    })?;
    let (_, digest) = digests.iter().find(|(of, _)| *of == name)?;
    let mut out = [0; 32];
    for (byte, digits) in out.iter_mut().zip(digest.as_bytes().chunks_exact(2)) {
        let digits = std::str::from_utf8(digits).ok()?;
        *byte = u8::from_str_radix(digits, 16).ok()?;
    }
    (digest.len() == 64).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn part<'a>(name: &'a str, wires: &'a [(u64, i64)]) -> PartOfUnit<'a> {
        PartOfUnit {
            name,
            variant: 0,
            sizes: &[32],
            wires,
            params: &[1],
        }
    }

    /// Another order, another wiring, another byte and another buffer inside are other questions.
    #[test]
    fn a_question_tells_units_apart() {
        let (a, b) = (
            part("norm", &[(0, 0), (1, 0)]),
            part("add", &[(1, 0), (0, 0), (2, 0)]),
        );
        let own = question(&[a, b], &[false, true, false]);
        assert_eq!(own, "norm:0:32:0+0,1+0:1 add:0:32:1+0,0+0,2+0:1 010");
        let norm = || part("norm", &[(0, 0), (1, 0)]);
        let others = [
            question(
                &[part("add", &[(1, 0), (0, 0), (2, 0)]), norm()],
                &[false, true, false],
            ),
            question(
                &[norm(), part("add", &[(0, 0), (1, 0), (2, 0)])],
                &[false, true, false],
            ),
            question(
                &[norm(), part("add", &[(1, 0), (0, 256), (2, 0)])],
                &[false, true, false],
            ),
            question(
                &[norm(), part("add", &[(1, 0), (0, 0), (2, 0)])],
                &[false, false, false],
            ),
        ];
        assert!(others.iter().all(|o| *o != own));
    }

    /// Each row has a program with a digest on its own chips alone, and no question two, in one
    /// form or in two of them.
    #[test]
    fn each_row_has_its_digest() {
        let mut questions = std::collections::BTreeSet::new();
        for (chips, rows, _) in FORMS {
            assert!(
                rows.windows(2).all(|w| w[0].0 < w[1].0),
                "sorted, each once"
            );
            for (asked, name) in rows {
                for asks in [V5E, V6E, "tpu"] {
                    let has = digest_for(asks, asked).is_some();
                    assert_eq!(has, asks == chips, "{name}, asked for {asks}");
                }
                assert!(questions.insert(*asked), "{name}: asked for in two forms");
            }
        }
        assert_eq!(digest_for(V5E, "norm:0:32:0+0,1+0:1 010"), None);
    }
}
