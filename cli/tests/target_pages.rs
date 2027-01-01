//! Each served target has a page of the claim, `docs/guarantee/05k-target-<name>.md`, and no other
//! target has one: a page of a target that nobody can start would say that it is served. A
//! withdrawn one (`WITHDRAWN`) keeps its page, which says so in its first lines, and an unfinished
//! one (`UNFINISHED`) may have one that says there that it is not served. The claim's first page
//! lists the served targets. And each page says for each trust assumption that speaks of "each
//! served target's page" what was seen. A kernel that waits for the launches it depends on stands
//! on a page by its name, as far as its manifest says that it waits: FlashAttention-3's does not
//! say it.
use coral_cli::{SERVED, UNFINISHED, WITHDRAWN};
use std::collections::BTreeMap;
use std::io::Error;

/// Where the H100's startups have their lists of kernels, and where the kernels' manifests lie.
const OPEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../std/devices/h100/kernels.txt"
);
const OPEN_FP8: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../engines/qwen36/h100-fp8-pins/kernels.txt"
);
const OPEN_V4: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../engines/deepseek4/h100-pins/kernels.txt"
);
const KERNELS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../std/kernels/h100");
const PAGES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/guarantee");
/// The rows of the trust list whose text sends the reader to a target's page.
const ROWS: [&str; 4] = [
    "device-runs",
    "graph-faithful-replay",
    "kernel-contracts",
    "pdl-wait-first",
];

/// Whether `page` says in its first lines that its target is not served any more.
fn says_withdrawn(page: &str) -> bool {
    page.lines()
        .take(10)
        .any(|l| l.starts_with("**Not served since "))
}

/// Whether `page` says in its first lines that its target was never served.
fn says_unfinished(page: &str) -> bool {
    page.lines()
        .take(10)
        .any(|l| l.starts_with("**Not claimed, not served"))
}

/// Whether `page` has a place that is still to be filled in: `[[what belongs here]]`, or a name in
/// capitals between two at signs, `@NAME@`.
fn has_blank(page: &str) -> bool {
    let name = |word: &str| {
        word.starts_with(|c: char| c.is_ascii_uppercase())
            && word
                .chars()
                .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
    };
    let words: Vec<&str> = page.split('@').collect();
    // The first piece and the last one have an at sign on one side only.
    page.contains("[[") || (words.len() > 2 && words[1..words.len() - 1].iter().any(|w| name(w)))
}

/// What is wrong with the page of the target `name` by itself.
fn misformed(name: &str, page: &str) -> Vec<String> {
    let mut found = vec![];
    if !page.starts_with(&format!("### The target `{name}`: ")) {
        found.push(format!("{name}: the page has another title"));
    }
    if has_blank(page) {
        found.push(format!(
            "{name}: the page has a blank that nobody filled in"
        ));
    }
    found
}

/// What is wrong with the pages `pages` and the first page `first` for the targets `served` and
/// those of [`WITHDRAWN`], by name.
fn wrong(served: &[&str], pages: &BTreeMap<String, String>, first: &str) -> Vec<String> {
    let mut found = vec![];
    let withdrawn: Vec<&str> = WITHDRAWN.iter().map(|t| t.name()).collect();
    for name in served.iter().chain(&withdrawn) {
        let Some(page) = pages.get(*name) else {
            found.push(format!("{name}: no page"));
            continue;
        };
        found.extend(misformed(name, page));
        if says_withdrawn(page) != withdrawn.contains(name) || says_unfinished(page) {
            found.push(format!(
                "{name}: the list and the page differ on whether it is served"
            ));
        }
        for row in ROWS {
            let line = page
                .lines()
                .filter_map(|l| l.strip_prefix(&format!("| `{row}` | ")))
                .collect::<Vec<_>>();
            if line.len() != 1 || line[0].trim_end_matches('|').trim().is_empty() {
                found.push(format!("{name}: {} lines of the row {row}", line.len()));
            }
        }
    }
    if has_blank(first) {
        found.push("the first page has a blank that nobody filled in".to_string());
    }
    let unfinished: Vec<&str> = UNFINISHED.iter().map(|t| t.name()).collect();
    for (name, page) in pages {
        let on = |list: &[&str]| list.contains(&name.as_str());
        if on(served) || on(&withdrawn) {
            continue;
        }
        if on(&unfinished) && says_unfinished(page) {
            found.extend(misformed(name, page));
        } else {
            found.push(format!("{name}: a page of a target that is not served"));
        }
    }
    let after = first
        .split_once("**Main serves these targets and no other.**")
        .map_or("", |x| x.1);
    let list = after
        .lines()
        .skip_while(|l| !l.starts_with("- `"))
        .take_while(|l| !l.is_empty());
    let mut listed: Vec<&str> = list
        .filter_map(|l| l.strip_prefix("- `")?.split_once("`: "))
        .map(|x| x.0)
        .collect();
    let mut want = served.to_vec();
    listed.sort_unstable();
    want.sort_unstable();
    if listed != want {
        found.push(format!(
            "the first page lists {listed:?}, served are {want:?}"
        ));
    }
    found
}

/// The entries of the list `kernels` of an H100's startup whose manifest says that they wait
/// (`pdl wait-first`) and that none of `pages` names.
fn unnamed(
    kernels: &str,
    pages: &str,
    manifest: impl Fn(&str) -> Result<String, Error>,
) -> Result<Vec<String>, Error> {
    let mut found = vec![];
    for line in kernels.lines().filter(|l| !l.starts_with('#')) {
        let [entry, path, _] = line.split(' ').collect::<Vec<_>>()[..] else {
            return Err(Error::other(line));
        };
        let waits = manifest(path)?.lines().any(|l| l.starts_with("pdl "));
        if waits && !pages.contains(&format!("`{entry}`")) {
            found.push(entry.to_string());
        }
    }
    Ok(found)
}

/// The pages of the tree by their targets' names, and the claim's first page.
fn read() -> Result<(BTreeMap<String, String>, String), Error> {
    let mut pages = BTreeMap::new();
    for file in std::fs::read_dir(PAGES)? {
        let path = file?.path();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if let Some(name) = name
            .strip_prefix("05k-target-")
            .and_then(|n| n.strip_suffix(".md"))
        {
            pages.insert(name.to_string(), std::fs::read_to_string(&path)?);
        }
    }
    Ok((
        pages,
        std::fs::read_to_string(format!("{PAGES}/05-what-is-claimed.md"))?,
    ))
}

#[test]
fn each_served_target_has_its_page_and_no_other_has_one() -> Result<(), Error> {
    let served: Vec<&str> = SERVED.iter().map(|t| t.name()).collect();
    let (pages, first) = read()?;
    assert_eq!(wrong(&served, &pages, &first), Vec::<String>::new());

    // Each fault by itself is named.
    let (name, last) = (served[0], served[served.len() - 1]);
    let without = |what: &str| {
        let mut p = pages.clone();
        p.remove(what);
        p
    };
    assert_eq!(
        wrong(&served, &without(name), &first),
        [format!("{name}: no page")]
    );
    let less = wrong(&served[..served.len() - 1], &pages, &first);
    assert_eq!(less.len(), 2, "{less:?}");
    assert_eq!(
        less[0],
        format!("{last}: a page of a target that is not served")
    );
    for row in ROWS {
        let mut p = pages.clone();
        p.insert(
            name.to_string(),
            pages[name].replace(&format!("| `{row}` |"), "| a row |"),
        );
        assert_eq!(
            wrong(&served, &p, &first),
            [format!("{name}: 0 lines of the row {row}")]
        );
    }
    for blank in ["[[a number]]", "@A_NUMBER_1@"] {
        let mut p = pages.clone();
        p.insert(name.to_string(), format!("{}{blank}\n", pages[name]));
        assert_eq!(
            wrong(&served, &p, &first),
            [format!(
                "{name}: the page has a blank that nobody filled in"
            )]
        );
        assert_eq!(
            wrong(&served, &pages, &format!("{first}{blank}\n")),
            ["the first page has a blank that nobody filled in"]
        );
    }
    // An address, or one at sign alone, is no blank.
    assert!(!has_blank("a@b.c and @NAME"));
    // A served target whose page says that it is not, and a withdrawn one whose page does not say
    // it.
    let differ = |name: &str, page: String| {
        let mut p = pages.clone();
        p.insert(name.to_string(), page);
        assert_eq!(
            wrong(&served, &p, &first),
            [format!(
                "{name}: the list and the page differ on whether it is served"
            )]
        );
    };
    differ(
        name,
        pages[name].replacen("\n\n", "\n\n**Not served since a day.**\n\n", 1),
    );
    for gone in WITHDRAWN.iter().map(|t| t.name()) {
        differ(gone, pages[gone].replace("**Not served since ", "**Since "));
    }
    let first_words = "**Not claimed, not served";
    differ(
        name,
        pages[name].replacen("\n\n", &format!("\n\n{first_words}.**\n\n"), 1),
    );
    // The page of an unfinished target that does not say it, and one with a blank.
    for new in UNFINISHED.iter().map(|t| t.name()) {
        let Some(page) = pages.get(new) else {
            continue;
        };
        let mut p = pages.clone();
        p.insert(new.to_string(), page.replacen(first_words, "**Claimed", 1));
        assert_eq!(
            wrong(&served, &p, &first),
            [format!("{new}: a page of a target that is not served")]
        );
        p.insert(new.to_string(), format!("{page}[[a number]]\n"));
        assert_eq!(
            wrong(&served, &p, &first),
            [format!("{new}: the page has a blank that nobody filled in")]
        );
    }
    let unlisted = wrong(
        &served,
        &pages,
        &first.replace(&format!("- `{name}`: "), "- "),
    );
    assert!(
        unlisted.len() == 1 && unlisted[0].starts_with("the first page lists"),
        "{unlisted:?}"
    );
    Ok(())
}

/// Each startup of an H100 by its list of kernels, and the targets with a page that open with it.
const KERNEL_LISTS: [(&str, &[&str]); 3] = [
    (
        OPEN,
        &[
            "h100",
            "h100-qwen36",
            "h100-deepseek-v2",
            "h100-deepseek-v2-drafter",
        ],
    ),
    (OPEN_FP8, &["h100-qwen36-fp8", "h100-qwen36-fp8-mtp"]),
    (OPEN_V4, &["h100-deepseek4-drafts"]),
];

#[test]
fn a_kernel_that_says_it_waits_is_on_a_page() -> Result<(), Error> {
    let (pages, _) = read()?;
    for name in pages.keys().filter(|n| n.starts_with("h100")) {
        assert!(
            KERNEL_LISTS
                .iter()
                .any(|(_, of)| of.contains(&name.as_str())),
            "{name}: by which list does it open?"
        );
    }
    let manifest = |path: &str| std::fs::read_to_string(format!("{KERNELS}/{path}"));
    let opens = |list: &str| std::fs::read_to_string(list);
    for (list, of) in KERNEL_LISTS {
        let text: String = of
            .iter()
            .filter_map(|name| pages.get(*name))
            .cloned()
            .collect();
        if !text.is_empty() {
            assert_eq!(
                unnamed(&opens(list)?, &text, manifest)?,
                Vec::<String>::new(),
                "{list}"
            );
        }
    }
    // Control: the list of the FP8 weights has two that say it, which the page of another target
    // does not name.
    let fp8 = unnamed(&opens(OPEN_FP8)?, &pages["h100"], manifest)?;
    assert_eq!(
        fp8,
        [
            "fi_cute_fused_add_rmsnorm_wb1_bf16_h2048",
            "fi_cute_rmsnorm_wb1_bf16_h2048"
        ]
    );
    Ok(())
}
