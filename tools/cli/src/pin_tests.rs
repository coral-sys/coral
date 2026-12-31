//! The closure behind the pins: scrubbing hides comments and literals, an item's text ends at
//! its brace or semicolon, declared names are no references, only words that can name an item are
//! followed, the closure follows helpers transitively and refuses an ambiguous or missing name by
//! name.

use super::*;

#[test]
fn scrub_blanks_comments_and_literals_and_keeps_lines() {
    let src = "fn a() { let s = \"fn hidden() {}\"; } // fn b()\n/* fn c() /* nested */ */ fn d() {}\nlet c = '{'; let r = r#\"}\"#;";
    let s = scrub(src);
    assert!(!s.contains("hidden") && !s.contains("fn b") && !s.contains("fn c"));
    assert!(s.contains("fn d()") && s.contains("fn a()"));
    assert_eq!(
        s.matches('\n').count(),
        src.matches('\n').count(),
        "lines survive"
    );
    assert!(
        !s.contains("'{'") && !s.contains("r#"),
        "char and raw string blanked"
    );
    assert!(
        scrub("fn f<'a>(x: &'a u8) {}").contains("'a"),
        "a lifetime is no char literal"
    );
}

#[test]
fn item_text_ends_at_its_brace_or_semicolon() {
    let code = scrub("pub open spec fn f(x: int) -> int { if x > 0 { g(x) } else { 0 } }\nstruct S;\ntype T = u8;\nfn g(x: int) -> int { x }");
    assert_eq!(
        item_text(&code, "f"),
        Some("fn f(x: int) -> int { if x > 0 { g(x) } else { 0 } }")
    );
    assert_eq!(item_text(&code, "S"), Some("struct S;"));
    assert_eq!(item_text(&code, "T"), Some("type T = u8;"));
    assert_eq!(item_text(&code, "missing"), None);
    assert_eq!(
        item_text("fn f(x: &'static str) {}\nstatic Z: u8 = 0;", "Z"),
        Some("static Z: u8 = 0;")
    );
    let arr = "fn m() -> [u8; 32] { [0; 32] }\nfn g<T: Fn() -> u8>(t: T) -> u8 { t() }\nfn h(a: u8) -> bool { a >= 1 }";
    assert_eq!(
        item_text(arr, "m"),
        Some("fn m() -> [u8; 32] { [0; 32] }"),
        "a `;` inside brackets is no end"
    );
    assert_eq!(
        item_text(arr, "g"),
        Some("fn g<T: Fn() -> u8>(t: T) -> u8 { t() }"),
        "an arrow inside generics"
    );
    assert_eq!(item_text(arr, "h"), Some("fn h(a: u8) -> bool { a >= 1 }"));
}

#[test]
fn declared_names_are_no_references() {
    let t = "pub enum E {\n    Output(Seq<u8>),\n    op { x: nat },\n}";
    let r = refs_text(t);
    assert!(
        !words(&r).contains("Output") && !words(&r).contains("op"),
        "{r}"
    );
    assert!(words(&r).contains("Seq"), "a payload type is kept");
    let s = refs_text("struct P {\n    pub ghost value: Foo,\n    pub(crate) n: u64,\n}");
    assert!(!words(&s).contains("value") && words(&s).contains("Foo"));
}

fn index(src: &[(&str, &str)]) -> Index {
    let files: Vec<(String, String)> = src
        .iter()
        .map(|(p, t)| ((*p).to_string(), scrub(t)))
        .collect();
    Index::build(&files)
}

fn start(t: &str) -> Refs {
    Refs::of(t)
}

#[test]
fn closure_follows_helpers_transitively() {
    let ix = index(&[(
        "a.rs",
        "spec fn rel(x: int) -> bool { accepts(x) }\nspec fn accepts(x: int) -> bool { bound(x) && Kind::A == pick() }\n\
         spec fn bound(x: int) -> bool { x < LIMIT }\nconst LIMIT: int = 7;\nenum Kind { A, rel }\nspec fn pick() -> Kind { Kind::A }\n\
         spec fn unrelated() -> bool { true }",
    )]);
    let c = closure(
        &ix,
        "test",
        "a.rs",
        start("spec fn root(x: int) -> bool { rel(x) }"),
    )
    .expect("all defined");
    let set: BTreeSet<&str> = c.keys().map(String::as_str).collect();
    assert_eq!(
        set,
        BTreeSet::from(["rel", "accepts", "bound", "LIMIT", "Kind", "pick"])
    );
}

#[test]
fn only_words_that_can_name_an_item_are_followed() {
    let t = "spec fn field_val(s: Scalar, real: int) -> int { match s { Scalar::Finite(v) => v.real() + get(real), \
             _ => { let key = 1; key } } }";
    let w = reference_words(t);
    assert!(
        w.contains("Scalar") && w.contains("get"),
        "a type and a call: {w:?}"
    );
    assert!(!w.contains("Finite"), "a variant after its enum");
    assert!(
        !w.contains("real"),
        "a method after a dot and a parameter of the same name"
    );
    assert!(
        !w.contains("key") && !w.contains("v"),
        "a let binding and a pattern binding"
    );
    assert!(
        !reference_words("spec fn f() -> int { seq![1].len() as int + int::MAX }").contains("seq"),
        "a macro"
    );
}

#[test]
fn an_ambiguous_or_missing_name_is_refused_by_name() {
    let ix = index(&[
        (
            "a/src/lib.rs",
            "pub fn row(x: u8) -> u8 { x }\npub trait T {}",
        ),
        (
            "b/src/lib.rs",
            "pub spec fn row(x: int) -> int { x }\npub fn other() -> T { Missing::new() }",
        ),
    ]);
    assert_eq!(
        closure(&ix, "test", "a.rs", start("spec fn f() -> int { row(1) }")),
        Err(ClosureError::Ambiguous {
            name: "row".into(),
            files: vec!["a/src/lib.rs".into(), "b/src/lib.rs".into()]
        })
    );
    assert_eq!(
        ix.resolve("T", "a/src/lib.rs"),
        Resolved::NotFollowed,
        "a trait is defined once and not followed"
    );
    assert_eq!(
        ix.resolve("row", "a/src/x.rs"),
        Resolved::Found("a/src/lib.rs", "fn row(x: u8) -> u8 { x }"),
        "its own crate first"
    );
    assert!(
        matches!(ix.resolve("row", "c/src/x.rs"), Resolved::Ambiguous(_)),
        "from a third crate, ambiguous"
    );
    assert_eq!(
        closure(&ix, "test", "a.rs", start("spec fn f() -> int { other() }")),
        Err(ClosureError::Missing {
            name: "Missing".into(),
            from: "other".into()
        })
    );
}

#[test]
fn pinned_text_ignores_white_space_and_no_word() {
    assert_eq!(
        pinned_text("fn f( x : int )\n  { x }"),
        pinned_text("fn f(x:int){x}")
    );
    assert_ne!(
        pinned_text("fn f(x: int) { x }"),
        pinned_text("fn f(x: int) { y }")
    );
}

/// Two layouts of one text have one pin: a list over several lines has a comma behind its last
/// entry, and on one line it has none.
#[test]
fn a_comma_that_means_nothing_moves_no_pin() {
    for (one_line, broken) in [
        ("f(a, b)", "f(\n    a,\n    b,\n)"),
        ("f(x)", "f(\n    x,\n)"),
        ("g::<A, B>(x)", "g::<\n    A,\n    B,\n>(x,)"),
        ("S { a, b: 1 }", "S {\n    a,\n    b: 1,\n}"),
        ("[a, b][0]", "[a, b,][0]"),
        (
            "fn h<T: P>(a: T) -> (r: T)",
            "fn h<T: P,>(\n    a: T,\n) -> (r: T)",
        ),
        (
            "forall|a: int, b: int| p(a, b)",
            "forall|\n    a: int,\n    b: int,\n| p(a, b)",
        ),
        (
            "Seq::new(n, |i: int| f(i))",
            "Seq::new(\n    n,\n    |i: int| f(i),\n)",
        ),
        ("(a, b)", "(\n    a,\n    b,\n)"),
        ("seq![a, f(b)]", "seq![\n    a,\n    f(b,),\n]"),
        ("Map<K, Seq<V>>", "Map<\n    K,\n    Seq<V>,\n>"),
        ("a || f(b)", "a || f(b,)"),
        (
            "match x { A | B => 1, C => 2 }",
            "match x {\n    A | B => 1,\n    C => 2,\n}",
        ),
    ] {
        assert_eq!(pinned_text(one_line), pinned_text(broken), "{one_line}");
    }
}

/// Each of these pairs differs by a comma that says something, or by one in a macro's brackets,
/// which only the macro could judge.
#[test]
fn a_comma_that_means_something_stays_in_the_pin() {
    for (with, without) in [
        ("(x,)", "(x)"),
        ("let ghost (x,) = y;", "let ghost (x) = y;"),
        ("fn f() -> (A,)", "fn f() -> (A)"),
        ("&'a (A,)", "&'a (A)"),
        ("p ==> q == (x,)", "p ==> q == (x)"),
        ("a > (x,)", "a > (x)"),
        ("f((x,))", "f((x))"),
        // rustfmt makes this tuple of a formula in brackets when it breaks the line.
        (
            "&&& (exists|k: K, f: Option<F>| p(k, f),)",
            "&&& (exists|k: K, f: Option<F>| p(k, f))",
        ),
        (
            "(forall|a: int, b: int| p(a, b),)",
            "(forall|a: int, b: int| p(a, b))",
        ),
        (
            "if n < m { (x,) } else { y }",
            "if n < m { (x) } else { y }",
        ),
        ("|a| (a,)", "|a| (a)"),
        ("f(x, |i| i)", "f(x |i| i)"),
        ("[S { a }, -1]", "[S { a } -1]"),
        ("f({ a }, *b)", "f({ a } *b)"),
        ("m!(a,)", "m!(a)"),
        ("m!([a, b,])", "m!([a, b])"),
        ("m!(f(a,))", "m!(f(a))"),
        ("m![seq![a,]]", "m![seq![a]]"),
        (
            "match x { | A => a, | B => b }",
            "match x { | A => a | B => b }",
        ),
        ("#[trigger] f(a, b)", "#[trigger] f(b, a)"),
        ("f(a, b,)", "f(b, a,)"),
        ("f(a, b,)", "f(a, c,)"),
    ] {
        assert_ne!(pinned_text(with), pinned_text(without), "{with}");
    }
}

/// A comma in a string, a raw string or a character is no comma of the code: `scrub` has blanked it
/// before a pin is taken, so it neither goes nor counts.
#[test]
fn a_comma_in_a_literal_is_no_comma() {
    let text = "f(\"(x,)\", r#\"[a,]\"#, ',', b\",)\",)";
    assert_eq!(
        pinned_text(&scrub(text)),
        pinned_text(&scrub(&text.replace(",)\",)", ",)\")")))
    );
    assert_eq!(pinned_text(&scrub(text)).matches(',').count(), 3);
    assert_ne!(
        pinned_text(&scrub("(\"a,\",)")),
        pinned_text(&scrub("(\"a,\")"))
    );
}

#[test]
fn generic_parameters_and_verus_accessors_are_no_references() {
    let w = reference_words(
        "spec fn pick<A: Clone, const N: usize>(a: A, o: Option<A>) -> A { o->Some_0 }",
    );
    assert!(
        !w.contains("A") && !w.contains("N") && !w.contains("Some_0"),
        "{w:?}"
    );
}

/// A name that the caller's crate cannot reach is no candidate, though it is the only `pub` one: a
/// digest took in the type of an unrelated model that way, and moved with one of its fields.
#[test]
fn an_item_of_a_crate_that_the_caller_does_not_depend_on_is_none() {
    let with = |dependency: &str| {
        Index::build(&[
            (
                "op/Cargo.toml".to_string(),
                format!("[package]\nname = \"op\"\n[dependencies]\n{dependency}\n"),
            ),
            (
                "op/src/lib.rs".to_string(),
                scrub("pub spec fn f() -> int { Experts::exact() }"),
            ),
            (
                "model/Cargo.toml".to_string(),
                "[package]\nname = \"model\"\n".to_string(),
            ),
            (
                "model/src/lib.rs".to_string(),
                scrub("pub struct Experts { pub gates: u8 }"),
            ),
        ])
    };
    assert_eq!(
        with("vstd = \"1\"").resolve("Experts", "op/src/lib.rs"),
        Resolved::Missing
    );
    let found = Resolved::Found("model/src/lib.rs", "struct Experts { pub gates: u8 }");
    assert_eq!(
        with("model = { path = \"../model\" }").resolve("Experts", "op/src/lib.rs"),
        found,
        "a dependency's"
    );
}

#[test]
fn a_name_from_another_crate_resolves_through_the_files_imports() {
    let ix = Index::build(&[
        (
            "a/Cargo.toml".to_string(),
            "[package]\nname = \"coral-a\"\n".to_string(),
        ),
        (
            "a/src/lib.rs".to_string(),
            scrub("pub fn row(x: u8) -> u8 { x }"),
        ),
        (
            "b/Cargo.toml".to_string(),
            "[package]\nname = \"coral-b\"\n".to_string(),
        ),
        (
            "b/src/lib.rs".to_string(),
            scrub("pub fn row(x: int) -> int { x }"),
        ),
        (
            "c/src/lib.rs".to_string(),
            scrub("use coral_a::row;\nfn f() -> u8 { row(1) }"),
        ),
        (
            "d/src/lib.rs".to_string(),
            scrub("use coral_b::*;\nfn g() -> int { row(1) }"),
        ),
    ]);
    assert_eq!(
        ix.resolve("row", "c/src/lib.rs"),
        Resolved::Found("a/src/lib.rs", "fn row(x: u8) -> u8 { x }")
    );
    assert_eq!(
        ix.resolve("row", "d/src/lib.rs"),
        Resolved::Found("b/src/lib.rs", "fn row(x: int) -> int { x }")
    );
    assert!(
        matches!(ix.resolve("row", "e/src/lib.rs"), Resolved::Ambiguous(_)),
        "no import, no guess"
    );
}

#[test]
fn methods_and_associated_items_are_members_and_a_function_value_is_a_value() {
    let r = Refs::of(
        "spec fn f(c: Cuts, s: Seq<int>) -> bool { c.keeps(1) && Cuts::band() > Self::LIMIT && all(s, pick) && c.p > 0 \
         && (0..n(2)).len() > 0 }",
    );
    for m in ["band", "LIMIT"] {
        assert!(r.members.contains(m), "{m}: {r:?}");
    }
    assert!(
        r.methods.contains("keeps") && r.methods.contains("len"),
        "{r:?}"
    );
    assert!(
        !r.methods.contains("p") && !r.members.contains("p"),
        "a field is no member"
    );
    assert!(
        r.values.contains("pick") && !r.values.contains("s") && !r.values.contains("c"),
        "{r:?}"
    );
    assert!(
        r.names.contains("n"),
        "a call after a range's `..` is a name"
    );
    assert!(r.names.contains("Cuts") && r.names.contains("all"));
}

#[test]
fn a_member_is_followed_in_every_impl_the_caller_can_reach() {
    let ix = Index::build(
        &[
            (
                "a/Cargo.toml",
                "[package]\nname = \"coral-a\"\n\n[dependencies]\ncoral-b = { path = \"../b\" }\n",
            ),
            ("a/src/lib.rs", "pub fn f(x: B) -> bool { x.keeps(1) }"),
            (
                "b/Cargo.toml",
                "[package]\nname = \"coral-b\"\n[dependencies]\ncoral-c.workspace = true\n",
            ),
            (
                "b/src/lib.rs",
                "pub struct B;\nimpl B { pub fn keeps(self, l: u8) -> bool { l < 3 } }",
            ),
            ("c/Cargo.toml", "[package]\nname = \"coral-c\"\n"),
            (
                "c/src/lib.rs",
                "pub trait K { fn keeps(self, l: u8) -> bool { l < 4 } }",
            ),
            ("d/Cargo.toml", "[package]\nname = \"coral-d\"\n"),
            (
                "d/src/lib.rs",
                "pub struct D;\nimpl D { fn keeps(self, l: u8) -> bool { l < 5 } }",
            ),
            (
                "b/src/v.rs",
                "pub struct V<T> { t: T }\nimpl<T> V<T> { pub fn len(&self) -> T { self.t } }",
            ),
        ]
        .map(|(p, t)| {
            (
                p.to_string(),
                if p.ends_with(".rs") {
                    scrub(t)
                } else {
                    t.to_string()
                },
            )
        }),
    );
    let found: Vec<&str> = ix
        .members("keeps", "a/src/lib.rs")
        .iter()
        .map(|m| m.path.as_str())
        .collect();
    assert_eq!(
        found,
        vec!["b/src/lib.rs", "c/src/lib.rs"],
        "its crate's dependencies, transitively; not d"
    );
    let c = closure(
        &ix,
        "test",
        "a/src/lib.rs",
        start("fn g(x: B) -> bool { x.keeps(2) }"),
    )
    .expect("all defined");
    let keys: Vec<&str> = c.keys().map(String::as_str).collect();
    assert_eq!(keys, vec![".keeps/0", ".keeps/1", "B"]);
    assert!(
        ix.members("size", "a/src/lib.rs").is_empty(),
        "a member no workspace impl defines is outside it"
    );
    let g = closure(
        &ix,
        "test",
        "a/src/lib.rs",
        start("fn h(v: V<u8>) -> u8 { v.len() }"),
    )
    .expect("T is the impl's");
    assert!(g.contains_key(".len/0") && !g.contains_key("T"), "{g:?}");
}

#[test]
fn spec_code_reaches_only_members_spec_code_can_call() {
    let ix = index(&[
        ("a.rs", "pub struct S;\nimpl S {\n    pub open spec fn keeps(self) -> bool { true }\n    pub fn size(&self) -> u8 { 0 }\n}"),
        ("b.rs", "pub struct E;\nimpl E {\n    pub fn keeps(&self) -> bool { false }\n    proof fn size(self) {}\n}"),
        ("c.rs", "pub struct W;\nimpl W {\n    pub open spec fn spec_size(&self) -> u8 { 2 }\n    #[verifier::when_used_as_spec(spec_size)]\n    pub fn size(&self) -> u8 { 1 }\n}"),
    ]);
    let spec = |t: &str| Refs {
        spec: true,
        ..start(t)
    };
    let c = closure(
        &ix,
        "test",
        "a.rs",
        spec("fn f(s: S) -> bool { s.keeps() && s.size() > 0 }"),
    )
    .expect("ok");
    let keys: Vec<&str> = c.keys().map(String::as_str).collect();
    assert_eq!(
        keys,
        vec![".keeps/0", ".size/0", ".spec_size/0", "S"],
        "the spec keeps, and W's size with its spec form; no exec, no proof"
    );
    assert!(c[".size/0"].contains("{ 1 }"));
    let e = closure(
        &ix,
        "test",
        "a.rs",
        start("fn f(s: S) -> bool { s.keeps() }"),
    )
    .expect("ok");
    assert_eq!(
        e.keys().filter(|k| k.starts_with(".keeps")).count(),
        2,
        "exec code reaches every keeps"
    );
}

#[test]
fn a_dot_call_reaches_only_members_that_take_self() {
    let ix = index(&[
        (
            "a.rs",
            "pub struct L;\nimpl L {\n    pub open spec fn len() -> nat { 3 }\n}",
        ),
        (
            "b.rs",
            "pub struct S;\nimpl S {\n    pub open spec fn len(&'a self) -> nat { 4 }\n}",
        ),
    ]);
    let spec = |t: &str| Refs {
        spec: true,
        ..start(t)
    };
    let dot = closure(
        &ix,
        "test",
        "a.rs",
        spec("fn f(s: Seq<u8>) -> nat { s.len() }"),
    )
    .expect("ok");
    let keys: Vec<&str> = dot.keys().map(String::as_str).collect();
    assert_eq!(keys, vec![".len/0"], "only the len that takes self");
    assert!(dot[".len/0"].contains("{ 4 }"));
    let path = closure(&ix, "test", "a.rs", spec("fn f() -> nat { L::len() }")).expect("ok");
    assert_eq!(
        path.keys().filter(|k| k.starts_with(".len")).count(),
        2,
        "a path reaches both"
    );
}
