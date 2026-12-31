//! **A collective library's environment**: the list passes, and each kind of difference is refused
//! by name. No test writes the process environment.
use crate::{CollEnv, CollEnvScope, EnvVar, FfiErr, COLL_DIAGNOSTICS};

const SCOPE: CollEnvScope = CollEnvScope {
    prefixes: &["NCCL_", "CORAL_COLL_"],
    runtime: &["HSA_ENABLE_SDMA"],
};
const LIST: [(&str, &str); 2] = [
    ("CORAL_COLL_BANDS", "world=2;ar:0:max:ring:ll"),
    ("NCCL_ALGO", "ring"),
];

fn vars(v: &[(&str, &str)]) -> Vec<EnvVar> {
    v.iter()
        .map(|(n, x)| EnvVar::of(n.as_bytes(), x.as_bytes()))
        .collect()
}

/// `LIST` with `more` after it.
fn with(more: &[(&str, &str)]) -> Vec<EnvVar> {
    vars(&[&LIST[..], more].concat())
}

fn why(e: Option<FfiErr>) -> String {
    match e {
        Some(FfiErr::EnvRefused(w)) => w,
        other => panic!("not refused by name: {other:?}"),
    }
}

/// **A list holds no entry that the checks could not enforce**: no check looks at a name outside
/// the scope, though `set_alone` would set it, and of a name given twice a check would read the
/// first value while the last one is set.
#[test]
fn a_list_with_a_name_that_no_check_covers_is_refused_by_that_name() {
    let refused = |more: &[(&str, &str)]| {
        let list = [&LIST[..], more].concat();
        why(CollEnv::new(SCOPE, &list).err())
    };
    for name in [
        "LD_PRELOAD",
        "CUDA_VISIBLE_DEVICES",
        "XNCCL_ALGO",
        "nccl_algo",
        "HSA_ENABLE_SDMA_X",
        "",
    ] {
        assert!(
            refused(&[(name, "x")])
                .contains(&format!("{name:?} cannot be on the list: NotWatched")),
            "{name}"
        );
    }
    // The same value, another one, and the second entry in front of others.
    for more in [
        &[("NCCL_ALGO", "ring")][..],
        &[("NCCL_ALGO", "tree")],
        &[("NCCL_ALGO", ""), ("NCCL_PROTO", "ll")],
    ] {
        assert_eq!(
            refused(more),
            "\"NCCL_ALGO\" cannot be on the list: Twice",
            "{more:?}"
        );
    }
    for name in COLL_DIAGNOSTICS {
        assert!(refused(&[(name, "INFO")]).ends_with(": AnyValue"), "{name}");
    }
    for name in ["NCCL_A=B", "NCCL_\0"] {
        assert!(refused(&[(name, "x")]).ends_with(": NoName"), "{name:?}");
    }
    // Control: a name of the runtime, and one more of the library.
    let fine = [&LIST[..], &[("HSA_ENABLE_SDMA", "0"), ("NCCL_PROTO", "ll")]].concat();
    assert_eq!(
        CollEnv::new(SCOPE, &fine)
            .expect("a list")
            .value("HSA_ENABLE_SDMA"),
        Some("0".as_ref())
    );
}

/// A value that no variable can have may be on a list: every value that is set then clashes with
/// it. It is never set.
#[test]
fn a_value_with_a_zero_byte_is_refused_before_anything_is_set() {
    let env = CollEnv::new(
        SCOPE,
        &[("CORAL_COLL_TEST_FIRST", "1"), ("NCCL_TEST_ZERO", "a\0")],
    )
    .expect("a list");
    assert!(env.clash(&vars(&[("NCCL_TEST_ZERO", "a")]), &[]).is_some());
    assert_eq!(
        why(env.set_alone().err()),
        "NCCL_TEST_ZERO cannot be set: its value has a zero byte"
    );
    assert!(std::env::var_os("CORAL_COLL_TEST_FIRST").is_none());
}

#[test]
fn exactly_the_list_passes_with_other_programs_variables_beside_it() {
    let env = CollEnv::new(SCOPE, &LIST).expect("a list");
    assert!(env.refused(&with(&[]), &[]).is_none());
    // Outside the scope, and logging only.
    let beside = [
        ("PATH", "/bin"),
        ("XNCCL_ALGO", "tree"),
        ("NCCL_DEBUG", "INFO"),
        ("NCCL_DEBUG_FILE", "/tmp/x"),
    ];
    assert!(env.refused(&with(&beside), &vars(&beside)).is_none());
    // The process was started with the same values.
    assert!(env.refused(&with(&[]), &with(&[])).is_none());
}

#[test]
fn a_variable_that_is_not_on_the_list_is_refused_by_name() {
    let env = CollEnv::new(SCOPE, &LIST).expect("a list");
    for foreign in [
        "NCCL_PROTO",
        "NCCL_A_NAME_NO_VERSION_HAS_YET",
        "CORAL_COLL_X",
        "HSA_ENABLE_SDMA",
    ] {
        // Set now, and set only when the process began; an empty value counts.
        for (now, start) in [
            (with(&[(foreign, "")]), vec![]),
            (with(&[]), vars(&[(foreign, "1")])),
        ] {
            assert!(
                why(env.refused(&now, &start)).starts_with(&format!("{foreign} is set")),
                "{foreign}"
            );
        }
    }
}

#[test]
fn another_value_of_a_listed_variable_is_refused_by_name() {
    let env = CollEnv::new(SCOPE, &LIST).expect("a list");
    // Another band table, valid for the tuner: it would run another algorithm.
    let other = vars(&[
        ("CORAL_COLL_BANDS", "world=2;ar:0:max:tree:simple"),
        ("NCCL_ALGO", "ring"),
    ]);
    assert!(why(env.refused(&other, &[]))
        .starts_with("CORAL_COLL_BANDS=world=2;ar:0:max:tree:simple is set"));
    // The list was applied over a value the process began with.
    let start = vars(&[("NCCL_ALGO", "tree")]);
    assert!(why(env.refused(&with(&[]), &start)).starts_with("NCCL_ALGO=tree is set"));
    assert!(
        why(env.clash(&start, &[])).starts_with("NCCL_ALGO=tree is set"),
        "before the list is applied too"
    );
    // A name set twice: the second entry counts as well.
    assert!(env.refused(&with(&[("NCCL_ALGO", "tree")]), &[]).is_some());
}

#[test]
fn an_unset_listed_variable_is_refused_only_once_the_list_is_applied() {
    let env = CollEnv::new(SCOPE, &LIST).expect("a list");
    let unset = vars(&LIST[1..]);
    assert!(why(env.refused(&unset, &[]))
        .starts_with("CORAL_COLL_BANDS=world=2;ar:0:max:ring:ll is not set"));
    assert!(
        env.clash(&unset, &[]).is_none(),
        "nothing to refuse before the list is applied"
    );
}

/// **The list as a launch digest names it has the tuner's SHA-256 in place of its path**, and every
/// other entry unchanged and in its place. A tuner at another path than the list's, or with none on
/// the list, is refused.
#[test]
fn a_list_is_said_with_its_tuners_digest_and_names_that_tuner() {
    const TUNER: &str = "NCCL_TUNER_PLUGIN";
    let list = [("NCCL_ALGO", "ring"), (TUNER, "/proc/self/fd/7"), LIST[0]];
    let env = CollEnv::new(SCOPE, &list).expect("the list");
    let want = [
        ("NCCL_ALGO", "ring"),
        (TUNER, &"0a".repeat(32)[..]),
        LIST[0],
    ];
    assert_eq!(
        env.said(TUNER, &[10; 32]),
        want.map(|(n, v)| (n.to_string(), v.to_string()))
    );
    env.check_tuner_path(TUNER, "/proc/self/fd/7")
        .expect("its own tuner");
    let none = CollEnv::new(SCOPE, &LIST).expect("the list");
    for (env, path) in [
        (&env, "/proc/self/fd/8"),
        (&env, ""),
        (&none, "/proc/self/fd/7"),
    ] {
        assert!(
            why(env.check_tuner_path(TUNER, path).err()).contains(TUNER),
            "{path}"
        );
    }
}
