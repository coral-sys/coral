//! **Tests of RCCL's settings**: the list that a group runs under, its place in every launch digest
//! of a collective, and what the binding's own check accepts. They open nothing.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test: it fails loudly"
)]
use super::{
    environment_ahead, grouped, library_set_digest, rccl_env, settings, BandTable, CommRefused,
    LIBRARY_SET, RCCL_BFLOAT16, RCCL_INT32, TUNER_ENV, TUNER_SHA256,
};
use coral_backend_gpu::device::comm;
use coral_backend_gpu::key;
use coral_driver_ffi::gpu::CollOp;

/// Two tables that no card has: the shared code knows none by name. A device's own tests look at
/// its pins.
const BANDS: &str = "world=2;ar:0:4096:ring:ll;ag:0:max:ring:simple;bc:0:max:ring:ll";
const BANDS_TREE: &str = "world=2;own:64;ar:0:max:tree:ll;ag:0:max:ring:simple;bc:0:max:ring:ll";

/// The table of the text `bands`, with a number of channels that no card has.
const fn table(bands: &'static str) -> BandTable<u32> {
    BandTable { bands, with: 7 }
}

/// **The digest of the collective library set is the expected one**: RCCL's pin (the `code-sha256`
/// of every RCCL manifest of the MI210 kernel tree), then the reviewed tuner's pin. It is the
/// digest that the MI210's pins hold for the collective library. Control: the pins in the other
/// order give another digest.
#[test]
fn the_rccl_set_digest_is_the_catalogs() {
    let hex = |s: &str| -> [u8; 32] {
        let mut d = [0u8; 32];
        for (i, b) in d.iter_mut().enumerate() {
            *b = u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap();
        }
        d
    };
    let rccl = hex("807affd27507b36ef46be64d523c9e27af9f8582bfb2b52f025403d8c5c17fe4");
    let tuner = TUNER_SHA256;
    let want = hex("1525e3b6f50841467d31941736da975c7f47b541b714c61f22284b727a621c5d");
    assert_eq!(library_set_digest(rccl, tuner), want);
    assert_ne!(library_set_digest(tuner, rccl), want, "the order matters");
    assert_eq!(
        LIBRARY_SET,
        coral_driver_hip::rccl::RCCL.files,
        "an open library says the same names"
    );
}

/// **A collective's key holds exactly the list that a group is prepared with**, with the tuner's
/// pin in place of its path, and RCCL's own type codes. Control: one changed value gives another
/// key.
#[test]
fn a_collective_call_has_one_code_and_the_backends_environment() {
    let ours = settings(2, &table(BANDS)).expect("two ranks are tuned");
    let coll_code = |op, dtype| comm::coll_code(op, dtype, &ours);
    let ar = coll_code(CollOp::AllReduceSum, RCCL_BFLOAT16).expect("bf16");
    assert_eq!(
        (ar.op, ar.dtype, ar.world, ar.peers.as_slice()),
        (0, 9, 2, &[][..])
    );
    let env = ours.env.clone();
    assert_eq!(ar.env, env);
    let tuner: String = TUNER_SHA256.iter().map(|b| format!("{b:02x}")).collect();
    // The key has exactly the variables that are set, value for value, with the plugin's pin in
    // place of its sealed path.
    let set = rccl_env(2, &table(BANDS), "/sealed").expect("two ranks are tuned");
    let named = |path: &str| path.replace("/sealed", &tuner);
    let want: Vec<_> = set
        .iter()
        .map(|(n, v)| ((*n).to_string(), Some(named(v))))
        .collect();
    assert_eq!(env, want);
    assert!(env.contains(&(TUNER_ENV.into(), Some(tuner))));
    assert!(
        env.windows(2).all(|w| w[0].0 < w[1].0),
        "sorted by name, as the key requires"
    );
    assert_eq!(
        settings(3, &table(BANDS)),
        None,
        "a world with no measured tuning has no key"
    );
    assert_eq!(
        coll_code(CollOp::Broadcast { root: 1 }, RCCL_BFLOAT16)
            .expect("ok")
            .peers,
        vec![1]
    );
    assert_eq!(
        coll_code(CollOp::SendRecv { src: 0, dst: 1 }, 9)
            .expect("ok")
            .peers,
        vec![0, 1]
    );
    assert_ne!(
        coll_code(CollOp::AllGather, 9),
        Some(ar),
        "another call, another code"
    );
    assert_eq!(coll_code(CollOp::AllGather, 300), None, "a type past u8");
    assert_eq!(
        coll_code(CollOp::AllGather, 4),
        None,
        "a type that fits a u8 but no binding takes"
    );
    let i32_code = coll_code(CollOp::AllGather, RCCL_INT32).expect("i32").dtype;
    let f32_code = coll_code(CollOp::AllGather, coral_driver_hip::RCCL_FLOAT32)
        .expect("f32")
        .dtype;
    assert_eq!((i32_code, f32_code), (2, 7), "RCCL's own type codes");
    let key = key::coll_code_key(&coll_code(CollOp::AllGather, 9).expect("ok"));
    // Control: a changed band table, or any other changed value, gives another key.
    for (i, (name, _)) in env.iter().enumerate() {
        let mut other = coll_code(CollOp::AllGather, 9).expect("ok");
        other.env[i].1 = Some("x".into());
        assert_ne!(key::coll_code_key(&other), key, "{name}");
    }
}

/// **A group's variables are those of the table that was found for it**, with its channels and the
/// path that the opened plugin has. Both tables are looked for, so a fixed one in place of the
/// found one is seen.
#[test]
fn a_groups_variables_are_those_of_the_table_found_for_it() {
    let reviewed = [
        table(BANDS),
        BandTable {
            bands: BANDS_TREE,
            with: 9,
        },
    ];
    for of in reviewed {
        let open = || Ok(("/opened".to_owned(), ()));
        let ((), list) = grouped(2, &[2], &reviewed, of.bands, open).expect("a reviewed table");
        assert_eq!(Some(list), rccl_env(2, &of, "/opened").map(Vec::from));
    }
}

/// **Each table has an environment list of its own**, which differs from another's only in the
/// table and its algorithms. A table that is not on the list handed in is refused by its text, even
/// if it is well formed and names two ranks.
#[test]
fn a_group_runs_under_a_reviewed_band_table_and_no_other() {
    let of = |bands| rccl_env(2, &table(bands), "/sealed").map(|env| env.map(|(_, value)| value));
    let (ring, tree) = (
        of(BANDS).expect("two ranks"),
        of(BANDS_TREE).expect("two ranks"),
    );
    assert_eq!((ring[0].as_str(), ring[1].as_str()), (BANDS, "ring"));
    assert_eq!(
        (tree[0].as_str(), tree[1].as_str()),
        (BANDS_TREE, "ring,tree")
    );
    assert_eq!(ring[2..], tree[2..]);
    // The protocols are those that the bands name, and no other.
    let one = of("world=2;ar:0:max:ring:ll").expect("two ranks");
    assert_eq!([&ring[5], &one[5]], ["ll,simple", "ll"]);
    assert_ne!(
        settings(2, &table(BANDS)),
        settings(2, &table(BANDS_TREE)),
        "another table is another launch"
    );
    let ahead = |reviewed: &[&'static str], bands| {
        let reviewed: Vec<_> = reviewed.iter().map(|b| table(b)).collect();
        environment_ahead(2, &[2], &reviewed, bands).map(drop)
    };
    for bands in [BANDS, BANDS_TREE] {
        assert!(ahead(&[BANDS, BANDS_TREE], bands).is_ok(), "{bands}");
    }
    for (reviewed, planted) in [
        (&[BANDS, BANDS_TREE][..], ""),
        (&[BANDS, BANDS_TREE], "world=2;"),
        (&[BANDS, BANDS_TREE], &BANDS.replace("4096", "4097")),
        (&[BANDS], BANDS_TREE),
        (&[], BANDS),
    ] {
        let r = ahead(reviewed, planted);
        assert!(
            matches!(&r, Err(CommRefused::NoTable { bands }) if bands == planted),
            "{planted}: {r:?}"
        );
    }
}

/// The look before anything opens refuses a group's size as the opening does: one that was not
/// measured, though the table names it, and one that the table does not name. Control: a size that
/// is both.
#[test]
fn the_early_look_refuses_a_size_that_was_not_measured() {
    let ahead =
        |world, tuned: &[u32]| environment_ahead(world, tuned, &[table(BANDS)], BANDS).map(drop);
    assert!(ahead(2, &[2, 4]).is_ok());
    for (world, tuned) in [(2, &[][..]), (2, &[4]), (4, &[2, 4])] {
        let r = ahead(world, tuned);
        assert!(
            matches!(r, Err(CommRefused::NoTuning { world: w }) if w == world),
            "{world} of {tuned:?}: {r:?}"
        );
    }
}

/// **RCCL's environment is one full list**, sorted, and the binding's own check accepts it.
/// Controls: a variable left out, one changed and one more are each refused, and another group size
/// has no list.
#[test]
fn the_rccl_environment_is_one_full_list_and_nothing_else_passes() {
    let env = rccl_env(2, &table(BANDS), "/sealed/coral_tuner.so").expect("two ranks are tuned");
    let want = [
        ("CORAL_COLL_BANDS", BANDS),
        ("NCCL_ALGO", "ring"),
        ("NCCL_IB_DISABLE", "1"),
        ("NCCL_MAX_CTAS", "7"),
        ("NCCL_MIN_CTAS", "7"),
        ("NCCL_PROTO", "ll,simple"),
        ("NCCL_TUNER_PLUGIN", "/sealed/coral_tuner.so"),
        ("RCCL_MSCCLPP_ENABLE", "0"),
        ("RCCL_MSCCL_ENABLE", "0"),
    ];
    assert_eq!(env.each_ref().map(|(n, v)| (*n, v.as_str())), want);
    assert!(
        want.windows(2).all(|w| w[0].0 < w[1].0),
        "sorted by name, no name twice"
    );
    // None of the variables that the closure refuses is on the list.
    assert!(!want
        .iter()
        .any(|(n, _)| coral_driver_hip::closure::name_refused(n)));
    let rccl = coral_driver_hip::rccl::rccl_environment(&want).expect("RCCL's list");
    let vars = |v: &[(&str, &str)]| {
        v.iter()
            .map(|(n, x)| coral_driver_ffi::EnvVar::of(n.as_bytes(), x.as_bytes()))
            .collect::<Vec<_>>()
    };
    assert!(rccl.refused(&vars(&want), &[]).is_none());
    for i in 0..want.len() {
        let mut less = want.to_vec();
        less.remove(i);
        assert!(
            rccl.refused(&vars(&less), &[]).is_some(),
            "{} unset",
            want[i].0
        );
        let mut other = want;
        other[i].1 = "2";
        assert!(
            rccl.refused(&vars(&other), &[]).is_some(),
            "{} changed",
            want[i].0
        );
    }
    let more = [&want[..], &[("NCCL_NTHREADS", "2")]].concat();
    assert!(
        rccl.refused(&vars(&more), &[]).is_some(),
        "a variable that is not on the list"
    );
    for world in [0, 1, 3, 4, 8] {
        assert!(
            rccl_env(world, &table(BANDS), "/x").is_none(),
            "{world} ranks: no measured tuning"
        );
    }
}
