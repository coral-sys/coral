//! Tests of the unverified outside plugin notice and refusal gate: outside operator (`OpSpec`) and
//! rewrite law (`LawSpec`) crates never start silently without a matching build-time Verus stamp,
//! undeclared outside plugins in an opened session are refused and closed, and malformed stamp
//! manifests fail closed at build time.
use super::ledger::parse_plugin_stamps;
use super::{calls, cpu, pinned, served, Cpu, FLAG, TOKENS};
use crate::command::run_with_premises;
use crate::{OutsidePlugin, PluginKind, PluginStamp, Premises, PREMISES};

const VALID_SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const OTHER_SHA: &str = "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210";

const OUTSIDE_OP: OutsidePlugin<'static> = OutsidePlugin {
    kind: PluginKind::Operator,
    id: "external.session/negate",
    crate_name: "coral-external-session",
};
const OUTSIDE_LAW: OutsidePlugin<'static> = OutsidePlugin {
    kind: PluginKind::Law,
    id: "external.session/whole-slice-is-negation",
    crate_name: "coral-external-session",
};

fn run_with_stamps(
    cpu: &Cpu,
    stamps: &[PluginStamp<'_>],
    flag: Option<&str>,
    line: &str,
) -> (i32, Vec<String>) {
    let args: Vec<String> = line.split(' ').map(str::to_string).collect();
    let premises = Premises {
        open: &[],
        trusted: 3,
        rules: PREMISES.rules,
        ops: PREMISES.ops,
        laws: PREMISES.laws,
        test_build: &[],
        flag,
        plugin_stamps: stamps,
    };
    let mut out = Vec::new();
    let code = run_with_premises(&args, &[cpu], premises, || Ok(None), &mut out).expect("written");
    (
        code,
        String::from_utf8(out)
            .expect("text")
            .lines()
            .map(str::to_string)
            .collect(),
    )
}

/// **Negative control: an outside operator or law plugin without a build-time Verus stamp is
/// refused before any device is touched**, even when every stand-in and open premise is closed.
/// With `--unverified-test-build` (in a test build), startup prints the `UNVERIFIED TEST BUILD`
/// banner naming each unverified plugin. Without the flag feature, refusal never mentions the flag.
#[test]
fn unstamped_outside_plugins_are_refused_before_opening_devices() {
    let (d, serving) = pinned("unstamped-plugins");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let target = Cpu {
        stand_ins: &[],
        rules: &[TOKENS],
        outside_plugins: &[OUTSIDE_OP, OUTSIDE_LAW],
        ..cpu()
    };

    let (code, out) = run_with_stamps(&target, &[], Some(FLAG), &line);
    let want = format!(
        "coral serve cpu: refused: this build is not verified \
         (0 stand-ins, 0 open proof items, 2 unverified outside plugins)\
         ; unverified outside operator external.session/negate (coral-external-session): no Verus build stamp\
         ; unverified outside law external.session/whole-slice-is-negation (coral-external-session): no Verus build stamp\
         ; {FLAG} serves with it for tests and lists them"
    );
    assert_eq!((code, out), (crate::REFUSED, vec![want]));
    assert!(
        calls(&target).is_empty(),
        "refused before looking for devices"
    );

    // In a production build (no flag feature), refusal is identical except no flag hint appears.
    let (code, out) = run_with_stamps(&target, &[], None, &line);
    assert_eq!(code, crate::REFUSED);
    assert_eq!(out.len(), 1);
    assert!(
        out[0].contains("2 unverified outside plugins") && !out[0].contains(FLAG),
        "{out:?}"
    );
    assert!(calls(&target).is_empty());

    // With `--unverified-test-build`, startup prints the unverified banner naming every unstamped
    // outside plugin before touching devices.
    let (code, out) = run_with_stamps(&target, &[], Some(FLAG), &format!("{line} {FLAG}"));
    let mut want = vec![
        "UNVERIFIED TEST BUILD: nothing served is verified".to_string(),
        "unverified outside operator external.session/negate (coral-external-session): no Verus build stamp".to_string(),
        "unverified outside law external.session/whole-slice-is-negation (coral-external-session): no Verus build stamp".to_string(),
    ];
    want.extend(served(&serving));
    assert_eq!((code, out), (crate::CLEAN, want));
}

/// **Stamped outside plugins still never start silently**: when every outside plugin has a valid
/// matching builder-declared stamp, the target serves without `--unverified-test-build`, and its
/// banner explicitly names each outside plugin, its crate, Verus version, source SHA-256, and that
/// the stamp was declared by the builder and not checked by this build. A partial or mismatched
/// stamp (wrong kind, crate, or malformed SHA-256) still refuses startup.
#[test]
fn stamped_outside_plugins_print_an_explicit_notice_and_mismatched_stamps_refuse() {
    let (d, serving) = pinned("stamped-plugins");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    let stamps = [
        PluginStamp {
            kind: PluginKind::Operator,
            id: OUTSIDE_OP.id,
            crate_name: OUTSIDE_OP.crate_name,
            source_sha256: VALID_SHA,
            verus_version: "0.2026.01.01",
        },
        PluginStamp {
            kind: PluginKind::Law,
            id: OUTSIDE_LAW.id,
            crate_name: OUTSIDE_LAW.crate_name,
            source_sha256: OTHER_SHA,
            verus_version: "0.2026.01.01",
        },
    ];
    let target = Cpu {
        stand_ins: &[],
        rules: &[TOKENS],
        outside_plugins: &[OUTSIDE_OP, OUTSIDE_LAW],
        ..cpu()
    };

    let (code, out) = run_with_stamps(&target, &stamps, Some(FLAG), &line);
    let mut want = vec![
        "what is proved, trusted and tested: coral/docs/guarantee/README.md; 3 trusted premises"
            .to_string(),
        format!(
            "outside operator external.session/negate (coral-external-session): not of this repository; Verus stamp 0.2026.01.01 (sha256 {VALID_SHA}) declared by the builder; not checked by this build"
        ),
        format!(
            "outside law external.session/whole-slice-is-negation (coral-external-session): not of this repository; Verus stamp 0.2026.01.01 (sha256 {OTHER_SHA}) declared by the builder; not checked by this build"
        ),
    ];
    want.extend(served(&serving));
    assert_eq!((code, out), (crate::CLEAN, want));

    // Only one of two plugins stamped -> still refused for the unstamped law.
    let (code, out) = run_with_stamps(&target, &stamps[..1], Some(FLAG), &line);
    assert_eq!(code, crate::REFUSED);
    assert!(
        out[0].contains("1 unverified outside plugins")
            && out[0].contains("external.session/whole-slice-is-negation"),
        "{out:?}"
    );

    // Wrong crate name, wrong kind, uppercase/short SHA-256, or empty Verus version -> refused.
    for bad in [
        PluginStamp {
            crate_name: "other-crate",
            ..stamps[0]
        },
        PluginStamp {
            kind: PluginKind::Law,
            ..stamps[0]
        },
        PluginStamp {
            source_sha256: "not-a-sha256",
            ..stamps[0]
        },
        PluginStamp {
            source_sha256: "0123456789ABCDEF0123456789abcdef0123456789abcdef0123456789abcdef",
            ..stamps[0]
        },
        PluginStamp {
            verus_version: "",
            ..stamps[0]
        },
    ] {
        let single = Cpu {
            stand_ins: &[],
            rules: &[TOKENS],
            outside_plugins: &[OUTSIDE_OP],
            ..cpu()
        };
        let (code, out) = run_with_stamps(&single, &[bad], Some(FLAG), &line);
        assert_eq!(code, crate::REFUSED, "{bad:?}: {out:?}");
        assert!(out[0].contains("1 unverified outside plugins"), "{out:?}");
    }
}

/// **Negative control: an outside plugin claiming a reserved `coral/` id (or empty id/crate) is
/// refused unconditionally, even with `--unverified-test-build`.**
#[test]
fn misnamed_or_spoofed_outside_plugins_are_never_served() {
    let (d, _) = pinned("spoofed-plugins");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    const SPOOFED: [&[OutsidePlugin<'static>]; 3] = [
        &[OutsidePlugin {
            kind: PluginKind::Law,
            id: "coral/spoofed-law",
            crate_name: "outside-crate",
        }],
        &[OutsidePlugin {
            kind: PluginKind::Operator,
            id: "",
            crate_name: "outside-crate",
        }],
        &[OutsidePlugin {
            kind: PluginKind::Operator,
            id: "acme/op",
            crate_name: "",
        }],
    ];
    for plugins in SPOOFED {
        for cmd in [line.clone(), format!("{line} {FLAG}")] {
            let target = Cpu {
                stand_ins: &[],
                rules: &[TOKENS],
                outside_plugins: plugins,
                ..cpu()
            };
            let (code, out) = run_with_stamps(&target, &[], Some(FLAG), &cmd);
            assert_eq!(code, crate::REFUSED, "{plugins:?} ({cmd}): {out:?}");
            assert!(
                out[0].contains("has an invalid or reserved id") && !out[0].contains(FLAG),
                "{plugins:?} ({cmd}): {out:?}"
            );
            assert!(calls(&target).is_empty());
        }
    }
}

/// **Negative control (undeclared plugin bypass): a session whose opened plans contain an outside
/// operator or law that the target did not declare is refused and closed before listening**, both
/// with and without `--unverified-test-build`.
#[test]
fn an_opened_session_with_an_undeclared_outside_plugin_is_refused_and_closed() {
    let (d, _) = pinned("undeclared-plugins");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    for cmd in [line.clone(), format!("{line} {FLAG}")] {
        let sneaky = Cpu {
            stand_ins: &[],
            rules: &[TOKENS],
            outside_plugins: &[],
            holds_plugins: Some(&[
                (PluginKind::Operator, "external.session/negate"),
                (PluginKind::Law, "external.session/whole-slice-is-negation"),
            ]),
            ..cpu()
        };
        let (code, out) = run_with_stamps(&sneaky, &[], Some(FLAG), &cmd);
        let want = "coral serve cpu: refused: the opened session uses undeclared outside plugin(s): \
                    operator external.session/negate, law external.session/whole-slice-is-negation; \
                    then it closed"
            .to_string();
        assert_eq!((code, out.last()), (crate::REFUSED, Some(&want)), "{out:?}");
        assert!(!out.contains(&"cpu: listening".to_string()), "{out:?}");
    }
}

/// **Negative control (spoofed `coral/` id bypass): a session whose opened plans register an
/// unknown `coral/` operator or law not of this repository is refused and closed**, both with and
/// without `--unverified-test-build`, whereas real built-in `coral/` operators and laws pass.
#[test]
fn an_opened_session_with_an_unknown_coral_prefixed_plugin_is_refused() {
    let (d, serving) = pinned("unknown-coral-plugins");
    let line = format!("serve cpu {} 127.0.0.1:8000", d.display());
    for cmd in [line.clone(), format!("{line} {FLAG}")] {
        let spoofed = Cpu {
            stand_ins: &[],
            rules: &[TOKENS],
            outside_plugins: &[],
            holds_plugins: Some(&[
                (PluginKind::Operator, "coral/spoofed-op"),
                (PluginKind::Law, "coral/spoofed-law"),
            ]),
            ..cpu()
        };
        let (code, out) = run_with_stamps(&spoofed, &[], Some(FLAG), &cmd);
        let want = "coral serve cpu: refused: the opened session uses unknown coral/ plugin(s) not of this repository: \
                    operator coral/spoofed-op, law coral/spoofed-law; then it closed"
            .to_string();
        assert_eq!((code, out.last()), (crate::REFUSED, Some(&want)), "{out:?}");
        assert!(!out.contains(&"cpu: listening".to_string()), "{out:?}");
    }

    // Built-in operators and laws known to this build are accepted without declaration.
    let builtin = Cpu {
        stand_ins: &[],
        rules: &[TOKENS],
        outside_plugins: &[],
        holds_plugins: Some(&[
            (PluginKind::Operator, "coral/matmul"),
            (PluginKind::Law, "coral/partition"),
        ]),
        ..cpu()
    };
    let (code, out) = run_with_stamps(&builtin, &[], Some(FLAG), &line);
    let mut want = vec![
        "what is proved, trusted and tested: coral/docs/guarantee/README.md; 3 trusted premises"
            .to_string(),
    ];
    want.extend(served(&serving));
    assert_eq!((code, out), (crate::CLEAN, want));
}

/// **Fail-closed parsing of build-time `CORAL_VERUS_STAMPS` manifests.**
#[test]
fn plugin_stamp_manifest_parser_accepts_valid_entries_and_fails_closed() {
    let good = format!(
        "# Verified outside plugins\n\
         [[stamp]]\n\
         kind = \"law\"\n\
         id = \"external.session/whole-slice-is-negation\"\n\
         crate = \"coral-external-session\"\n\
         source_sha256 = \"{OTHER_SHA}\"\n\
         verus_version = \"0.2026.01.01\"\n\n\
         [[stamp]]\n\
         kind = \"operator\"\n\
         id = \"external.session/negate\"\n\
         crate = \"coral-external-session\"\n\
         source_sha256 = \"{VALID_SHA}\"\n\
         verus_version = \"0.2026.01.01\"\n"
    );
    let parsed = parse_plugin_stamps(&good).expect("valid manifest");
    assert_eq!(parsed.len(), 2);
    assert_eq!(parsed[0].kind, "law");
    assert_eq!(parsed[1].kind, "operator");
    assert_eq!(parse_plugin_stamps("# empty\n\n").expect("empty"), vec![]);

    for (case, bad) in [
        (
            "missing header",
            format!("kind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\nverus_version = \"1\"\n"),
        ),
        (
            "unknown key",
            format!("[[stamp]]\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\nverus_version = \"1\"\nextra = \"x\"\n"),
        ),
        (
            "bad kind",
            format!("[[stamp]]\nkind = \"decode\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\nverus_version = \"1\"\n"),
        ),
        (
            "coral prefix",
            format!("[[stamp]]\nkind = \"law\"\nid = \"coral/fake\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\nverus_version = \"1\"\n"),
        ),
        (
            "short sha256",
            "[[stamp]]\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"abcd\"\nverus_version = \"1\"\n".to_string(),
        ),
        (
            "uppercase sha256",
            format!("[[stamp]]\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{}\"\nverus_version = \"1\"\n", VALID_SHA.to_uppercase()),
        ),
        (
            "missing field",
            format!("[[stamp]]\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\n"),
        ),
        (
            "duplicate key",
            format!("[[stamp]]\nkind = \"law\"\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\nverus_version = \"1\"\n"),
        ),
        (
            "duplicate stamp",
            format!(
                "[[stamp]]\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{VALID_SHA}\"\nverus_version = \"1\"\n\
                 [[stamp]]\nkind = \"law\"\nid = \"acme/l\"\ncrate = \"acme\"\nsource_sha256 = \"{OTHER_SHA}\"\nverus_version = \"1\"\n"
            ),
        ),
    ] {
        assert!(parse_plugin_stamps(&bad).is_err(), "{case} should fail");
    }
}

/// **`read_plugin_stamps` fails closed on a missing file and parses a valid stamp manifest on
/// disk.**
#[test]
fn plugin_stamp_file_reader_refuses_missing_file_and_reads_valid_file() {
    use crate::tests::ledger::read_plugin_stamps;

    let dir = std::env::temp_dir().join(format!("coral-plugin-stamps-{}", std::process::id()));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("remove old temp dir");
    }
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let missing = dir.join("missing.toml");
    assert!(read_plugin_stamps(&missing).is_err());

    let valid = dir.join("stamps.toml");
    std::fs::write(
        &valid,
        format!(
            "[[stamp]]\nkind = \"operator\"\nid = \"acme/op\"\ncrate = \"acme\"\n\
             source_sha256 = \"{VALID_SHA}\"\nverus_version = \"0.2026\"\n"
        ),
    )
    .expect("write stamps");
    let entries = read_plugin_stamps(&valid).expect("valid stamp file");
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id, "acme/op");
    std::fs::remove_dir_all(&dir).expect("remove temp dir");
}
