use super::*;

/// Every id is listed once, and each relation is one the judge runs.
#[test]
fn every_op_is_listed_once() {
    for (i, e) in OPS.iter().enumerate() {
        assert!(
            OPS[..i].iter().all(|f| f.id != e.id),
            "{}: listed twice",
            e.id
        );
        assert_eq!(entry(e.id), Some(e));
    }
    assert_eq!(
        entry("coral/lookup").map(|e| e.rule),
        Some(OpRule::Exact),
        "a table lookup is a body node"
    );
    assert_eq!(entry("coral/slice").map(|e| e.rule), Some(OpRule::Exact));
    assert_eq!(
        entry("coral/kv-write"),
        None,
        "an empty-body copy is compared by copies_exact, never judged"
    );
    assert_eq!(
        entry("coral/repeat-slice").map(|e| e.rule),
        Some(OpRule::Exact),
        "rope rows: lookup and repeat-slice"
    );
}

/// Negative controls: an unknown id and a digest other than the pinned one are refused by name,
/// never judged by a default; the pinned digest admits its op.
#[test]
fn negative_controls_unknown_id_and_another_digest_are_refused() {
    let spec = [7u8; 32];
    let e = lookup("coral/rms-norm2", &spec, Elem::Bf16).expect_err("an unknown id");
    assert!(e.contains("no entry"), "{e}");
    let e = lookup("coral/rms-norm", &spec, Elem::Bf16)
        .expect_err("another digest than the pinned one");
    assert!(e.contains("is not the pinned"), "{e}");
    let rel = lookup("coral/rms-norm", &meanings::RMS_NORM, Elem::Bf16).expect("the pinned digest");
    assert!(matches!(rel, Relation::Within { .. }));
}

/// A pinned digest admits exactly itself: the same entry with another digest is refused, naming
/// both.
#[test]
fn a_pinned_digest_admits_exactly_itself() {
    let table = [OpEntry {
        id: "t",
        rule: OpRule::Exact,
        digest: Some([1u8; 32]),
    }];
    assert_eq!(
        lookup_in(&table, "t", &[1u8; 32], Elem::I32),
        Ok(Relation::Exact)
    );
    let e = lookup_in(&table, "t", &[2u8; 32], Elem::I32).expect_err("another digest");
    assert!(
        e.contains(&hex(&[2u8; 32])) && e.contains(&hex(&[1u8; 32])),
        "{e}"
    );
    assert!(
        lookup_in(&table, "u", &[1u8; 32], Elem::I32).is_err(),
        "an id the table does not list"
    );
}

/// One rule serves every floating format the plan stores (bf16 and f32 with the same class); a
/// numeric rule at an integer format is refused, never judged at a zero allowance.
#[test]
fn a_rule_takes_the_outputs_format_from_the_plan() {
    let rule = rounded("coral/matmul");
    for out in [Elem::Bf16, Elem::F32] {
        assert_eq!(
            rule.at(out),
            Ok(Relation::Within {
                class: ToleranceClass::SUMMED,
                elem: out,
                matching: OutMatch::Approximate
            })
        );
    }
    assert!(rule.at(Elem::I32).is_err());
    assert!(OpRule::Latent {
        class: ToleranceClass::SUMMED
    }
    .at(Elem::U32)
    .is_err());
    assert_eq!(OpRule::Exact.at(Elem::I64), Ok(Relation::Exact));
    let table = [OpEntry {
        id: "t",
        rule,
        digest: Some([1u8; 32]),
    }];
    assert!(lookup_in(&table, "t", &[1u8; 32], Elem::I32)
        .expect_err("integer")
        .contains("numeric relation"));
}

/// **The pinned digests are `cargo coral meanings`' digests**: the command's computation
/// (`cargo_coral::meanings`) runs on this checkout, and every pinned op's digest must equal the one
/// it computes for that op's type. A changed meaning fails here until its digest is pinned again
/// (and the judge refuses it meanwhile).
#[test]
fn the_pinned_meanings_are_cargo_coral_meanings() {
    use cargo_coral::meanings::{digest, meanings, source_folders, workspace_sources};
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the workspace");
    let files = workspace_sources(root).expect("the sources");
    // A change in a folder that is read has to start this test.
    for folder in source_folders(root).expect("the sources") {
        let reads = include_str!("../../Cargo.toml");
        assert!(
            reads.contains(&format!("\"../../{folder}\"")),
            "add \"../../{folder}\" to `reads` in Cargo.toml"
        );
    }
    let (found, refused) = meanings(&files);
    assert!(
        refused.is_empty(),
        "cargo coral meanings refused: {refused:?}"
    );
    let of_table = OPS.iter().map(|e| {
        let ty = meanings::TYPES
            .iter()
            .find(|(id, _)| *id == e.id)
            .map(|(_, t)| *t)
            .expect("every op has a type");
        (e, ty)
    });
    for (e, ty) in of_table.chain(family::operators().map(|row| (&row.entry, row.ty))) {
        let m = found
            .iter()
            .find(|m| m.ty == ty && m.file.starts_with("std/ops/"))
            .unwrap_or_else(|| panic!("{}: cargo coral meanings has no op {ty}", e.id));
        let want = digest(m);
        assert_eq!(
            e.digest,
            Some(want),
            "{}: pin {}",
            e.id,
            cargo_coral::meanings::literal(&want)
        );
    }
    assert_eq!(meanings::TYPES.len(), OPS.len(), "one type per op");
}
