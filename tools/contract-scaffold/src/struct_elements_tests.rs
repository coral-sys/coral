//! The kinds that the lines give a real build, and each refusal by them with one thing changed.
use super::super::code_object;
use super::*;
use std::path::Path;

/// FlashAttention-3's combine of a split step: one struct, 12 pointers.
const ENTRY: &str = "fa3_combine_bf16_k128_s32";

fn at(rel: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../std/kernels/h100/kernels/sm90-fa3")
        .join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The build, and a line for each pointer of its field table: i32 but for the first, which has the
/// word `first`.
fn build(first: &str) -> (BuildEntry, String) {
    let fields = at(&format!("structs/{ENTRY}.fields"));
    let manifest = at(&format!("manifests/{ENTRY}.manifest"));
    let e = code_object(manifest.as_bytes(), &fields).expect("a build");
    let mut lines = String::from("# a comment\n");
    let mut word = first;
    for l in fields.lines() {
        if let ["field", of, byte, "ptr", path, ..] = l.split_whitespace().collect::<Vec<_>>()[..] {
            lines += &format!("element {of} {byte} {word} {path}\n");
            word = "i32";
        }
    }
    (e, lines)
}

/// The kinds of the struct's pointers with `lines`, or why not.
fn typed(mut e: BuildEntry, lines: &str) -> Result<Vec<String>, String> {
    let names: Vec<usize> = (0..e.params.len())
        .filter(|i| e.params[*i].kind == UNTYPED)
        .collect();
    assert!(names.len() > 9, "{} pointers", names.len());
    in_structs(&mut e, Some(lines))?;
    Ok(names
        .into_iter()
        .map(|i| e.params[i].kind.clone())
        .collect())
}

#[test]
fn each_word_is_a_kind() {
    for (word, kind) in [
        ("bf16", "PtrTo(bf16)"),
        ("fp8e4m3", "PtrTo(fp8_e4m3)"),
        ("null", "NullPtr"),
        ("none", UNTYPED),
    ] {
        let (e, lines) = build(word);
        let kinds = typed(e, &lines).expect("typed");
        assert_eq!(kinds[0], kind);
        assert!(kinds[1..].iter().all(|k| k == "PtrTo(i32)"), "{kinds:?}");
    }
    let (mut e, _) = build("bf16");
    let before = e.clone();
    in_structs(&mut e, None).expect("no file");
    assert_eq!(e, before, "without the file nothing is said");
}

#[test]
fn a_file_of_another_build_is_refused() {
    let first = |lines: &str| lines.lines().nth(1).expect("a line").to_string();
    let with = |change: &dyn Fn(&str) -> String| {
        let (e, lines) = build("bf16");
        let line = first(&lines);
        typed(e, &lines.replacen(&line, &change(&line), 1)).expect_err("refused")
    };
    let words: Vec<String> = first(&build("bf16").1)
        .split(' ')
        .map(str::to_string)
        .collect();
    let (of, byte, path) = (&words[1], &words[2], &words[4]);
    let none =
        |line: &str| format!("its elements: `{line}` is of no pointer that is left in a struct");
    assert_eq!(
        with(&|_| "# gone".into()),
        format!(
            "{}: its elements have no line of this pointer",
            field_name(of, path)
        )
    );
    let line = format!("element {of} {byte} bf16 {path}");
    assert_eq!(with(&|l| format!("{l}\n{l}")), none(&line), "a line twice");
    let moved = format!("element {of} 4 bf16 {path}");
    assert_eq!(with(&|_| moved.clone()), none(&moved), "another byte");
    let other = format!("element {of} {byte} bf16 {path}x");
    assert_eq!(with(&|_| other.clone()), none(&other), "another name");
    let param = format!("element {of}2 {byte} bf16 {path}");
    assert_eq!(with(&|_| param.clone()), none(&param), "another parameter");
    assert_eq!(
        with(&|l| l.replace("bf16", "bf32")),
        format!("{}: the table has no format `bf32`", field_name(of, path))
    );
    let short = format!("element {of} {byte} {path}");
    assert_eq!(
        with(&|_| short.clone()),
        format!("its elements: cannot read `{short}`")
    );
}
