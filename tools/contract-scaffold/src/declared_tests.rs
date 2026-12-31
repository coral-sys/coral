//! Which declarations hold for a build: its own, and those of the same source and symbol.
use super::*;

const SET: &str = "a/kernels/set";

fn manifest(symbol: &str, sha256: &str) -> String {
    format!("coral-code-object 1\nentry b\nsymbol {symbol}\nprovenance source src/x.hip {sha256}\n")
}

fn declared(entry: &str, symbol: &str, sha256: &str) -> Declaration {
    let text = format!("# a note\nentry {entry}\ndims rows\nparam x buf read bf16 contiguous rows\nparam n i64 rows\nparam y null\nend\n");
    let said = entries(&text).expect("a declaration");
    let [(entry, SaidKernel { pointers, built })] = &said[..] else {
        panic!("one entry")
    };
    let made = made(&manifest(symbol, sha256));
    let (pointers, built) = (pointers.clone(), built.clone());
    Declaration {
        file: "f.family".into(),
        entry: entry.clone(),
        set: SET.into(),
        made,
        pointers,
        built,
    }
}

#[test]
fn a_declaration_says_the_format_of_each_buffer() {
    let text = "entry a\nparam x buf read bf16 row_major rows*n\nparam err buf readwrite u32 contiguous 1\nparam s opt read f32 contiguous 1\n\
                param none null\nparam n i64 n\nend\n\nentry b\nparam pool buf readwrite\nend\n";
    let some = |name: &str, word: &str| (name.to_string(), Some(word.to_string()));
    let a = vec![
        some("x", "bf16"),
        some("err", "u32"),
        some("s", "f32"),
        ("none".into(), None),
    ];
    let of = |pointers| SaidKernel {
        pointers,
        built: vec![],
    };
    let b = of(vec![("pool".into(), None)]);
    assert_eq!(
        entries(text),
        Ok(vec![("a".to_string(), of(a)), ("b".to_string(), b)])
    );
}

/// The numbers of a kernel's text, and the most rows by its relation. An entry without such a line
/// gives none, whatever its relations. Refused: a word for the number, a name twice, a line cut
/// short, and the most rows with a number of its own or of an entry that bounds none.
#[test]
fn a_declaration_says_the_numbers_of_the_kernels_text() {
    let built = |lines: &str| {
        let text = format!("entry a\ndims rows\nrel AtLeast rows 1\nrel AtMost rows 65536\n{lines}end\nentry b\nrel AtMost rows 7\nend\n");
        entries(&text).map(|all| all.into_iter().map(|e| e.1.built).collect::<Vec<_>>())
    };
    let some = |name: &str, n: u64| (name.to_string(), n);
    assert_eq!(built(""), Ok(vec![vec![], vec![]]));
    let of_a = vec![some("WIDTH", 7168), some(ROWS_MOST, 65536)];
    assert_eq!(
        built("built WIDTH 7168 # stands as x // 7168\nbuilt ROWS_MOST\n"),
        Ok(vec![of_a, vec![]])
    );
    for wrong in [
        "built WIDTH\n",
        "built WIDTH wide\n",
        "built WIDTH 1 2\n",
        "built WIDTH 1\nbuilt WIDTH 1\n",
    ] {
        let why = built(wrong).expect_err(wrong);
        assert!(
            why.starts_with("a: `built WIDTH") && why.ends_with("said once"),
            "{wrong}: {why}"
        );
    }
    assert!(
        built("built ROWS_MOST 9\n").is_err(),
        "a second number for the rows"
    );
    assert!(
        entries("entry a\nrel AtLeast rows 1\nbuilt ROWS_MOST\nend\n").is_err(),
        "no bound"
    );
}

/// Planted, each a declaration of something else: another source, another symbol, other names, one
/// pointer more. Its own entry holds whatever its source, in its own set alone.
#[test]
fn a_declaration_holds_for_its_entry_and_for_the_same_source_and_symbol() {
    let all = [declared("a", "f", "11")];
    let of = |set: &str, entry: &str, m: String, names: &[&str]| {
        of_build(&all, Path::new(set), entry, m.as_bytes(), names).len()
    };
    let there = "b/kernels/set";
    assert_eq!(
        of(SET, "a", manifest("g", "22"), &["x"]),
        1,
        "its own entry"
    );
    assert_eq!(
        of(there, "a", manifest("g", "22"), &["x", "y"]),
        0,
        "the same name in another set"
    );
    assert_eq!(
        of(there, "b", manifest("f", "11"), &["y", "x"]),
        1,
        "the same kernel elsewhere"
    );
    assert_eq!(
        of(there, "b", manifest("f", "12"), &["x", "y"]),
        0,
        "another source"
    );
    assert_eq!(
        of(there, "b", manifest("g", "11"), &["x", "y"]),
        0,
        "another function of that source"
    );
    assert_eq!(
        of(there, "b", manifest("f", "11"), &["x", "z"]),
        0,
        "another name"
    );
    assert_eq!(
        of(there, "b", manifest("f", "11"), &["x"]),
        0,
        "a pointer less"
    );
    assert_eq!(
        of(there, "b", "entry b\nsymbol f\n".into(), &["x", "y"]),
        0,
        "a build that names no source"
    );
    // A header that both sources include is no source: the file around it declares the kernel's
    // types.
    let header = "entry b\nsymbol f\nprovenance include x.cuh 11\n";
    assert_eq!(
        of(there, "b", header.into(), &["x", "y"]),
        0,
        "a header in common"
    );
    let other = manifest("f", "12") + "provenance include x.cuh 11\n";
    assert_eq!(
        of(there, "b", other, &["x", "y"]),
        0,
        "another source with a header in common"
    );
}

/// One source built for two formats: a build takes its own entry and never the other's; one without
/// an entry gets both, which disagree.
#[test]
fn a_build_with_an_entry_of_its_own_takes_no_other() {
    let mut all = [declared("a", "f", "11"), declared("b", "f", "11")];
    all[1].pointers[0].1 = Some("f32".into());
    let words = |entry: &str| -> Vec<Option<String>> {
        let of = of_build(
            &all,
            Path::new(SET),
            entry,
            manifest("f", "11").as_bytes(),
            &["x", "y"],
        );
        of.iter().map(|d| d.pointers[0].1.clone()).collect()
    };
    assert_eq!(words("a"), [Some("bf16".to_string())]);
    assert_eq!(words("b"), [Some("f32".to_string())]);
    assert_eq!(
        words("c"),
        [Some("bf16".to_string()), Some("f32".to_string())]
    );
}
