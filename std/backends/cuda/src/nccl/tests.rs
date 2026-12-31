//! **Tests of NCCL's settings**: the band table, the list that a group runs under, and its place in
//! every launch digest of a collective. They open nothing.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "a test: it fails loudly"
)]
use super::*;
use coral_driver_cuda::nccl::env::nccl_environment;
use coral_backend_gpu::device::comm::{coll_code, ABORT_LIMIT, STEP_LIMIT};
use coral_backend_gpu::key;
use std::time::Duration;

/// Two tables that no card has: the shared code knows none by name. A device's own tests look at
/// its pins.
const BANDS: &str =
    "world=2;ar:0:4096:ring:ll;ar:4097:max:ring:simple;ag:0:max:ring:ll128;bc:0:max:ring:ll";
const BANDS_FOUR: &str = "world=4;ar:0:max:tree:ll;ag:0:max:ring:simple";
const TWO: BandTable<TunerFile> = BandTable {
    bands: BANDS,
    with: TunerFile::Plain,
};
const FOUR: BandTable<TunerFile> = BandTable {
    bands: BANDS_FOUR,
    with: TunerFile::Sums {
        own_halves: [24, 4_800],
    },
};
const REVIEWED: [BandTable<TunerFile>; 2] = [TWO, FOUR];

/// A table is for the number of ranks that it names, and for no other.
#[test]
fn a_table_names_its_number_of_ranks() {
    let of = |bands| [1, 2, 3, 4, 20, 42].map(|world| banded(world, bands));
    assert_eq!(of(BANDS), [false, true, false, false, false, false]);
    assert_eq!(of(BANDS_FOUR), [false, false, false, true, false, false]);
}

/// Each entry of a table has its call, with the entry's bytes, algorithm and protocol. Controls:
/// text that is not a table gives no calls.
#[test]
fn each_line_of_the_table_has_its_first_call() {
    let said = |c: &FirstCall| {
        let to = c.to.map_or("max".to_string(), |b| b.to_string());
        format!(";{}:{}:{to}:{}:{}", c.op, c.from, c.algorithm, c.protocol)
    };
    for (world, table, lines) in [(2, BANDS, 4), (4, BANDS_FOUR, 2)] {
        let calls = first_calls(table).unwrap_or_default();
        assert_eq!(
            format!(
                "world={world}{}",
                calls.iter().map(said).collect::<String>()
            ),
            table
        );
        assert_eq!(calls.len(), lines);
    }
    for none in [
        "",
        "world=2",
        "world=2;",
        "world=2;ar:0:x:ring:ll",
        "world=2;ar:0:max:ring",
        "world=2;ar:0:max:ring:ll:1",
    ] {
        assert_eq!(first_calls(none), None, "{none:?}");
    }
}

/// The shared backend is given a call for each entry and each element type of its operation, in the
/// table's order and with the entry's bytes, and only types that NCCL's binding takes. Text that is
/// not a table has no calls.
#[test]
fn a_new_communicator_is_given_a_call_for_each_line() {
    let ops = |op: &str| match op {
        "ar" => (CollOp::AllReduceSum, vec![9]),
        "ag" => (CollOp::AllGather, vec![9, 2, 7]),
        _ => (CollOp::Broadcast { root: 0 }, vec![2]),
    };
    for (table, calls) in [(TWO, 6), (FOUR, 4)] {
        let given = plain_calls(&table).expect("a table");
        // The halves that the plug-in makes itself have the bytes that the table says, and no other
        // place.
        assert_eq!(
            given
                .own
                .iter()
                .map(|l| (l.op, l.dtype, [Some(l.from), l.to]))
                .collect::<Vec<_>>(),
            match table.with {
                TunerFile::Sums { own_halves } => {
                    vec![(CollOp::ReduceScatterSum, 9, own_halves.map(Some))]
                }
                TunerFile::Plain => vec![],
            }
        );
        let mut want = Vec::new();
        for c in first_calls(table.bands).unwrap_or_default() {
            let (op, types) = ops(c.op);
            want.extend(types.into_iter().map(|t| ((op, t), c.from, c.to)));
        }
        assert_eq!(
            given
                .lines
                .iter()
                .map(|l| ((l.op, l.dtype), l.from, l.to))
                .collect::<Vec<_>>(),
            want
        );
        assert_eq!(want.len(), calls);
        assert_eq!(given.widths.iter().map(|w| w.0).collect::<Vec<_>>(), TYPES);
    }
    let none = BandTable {
        bands: "world=2",
        ..TWO
    };
    assert_eq!(plain_calls(&none), None);
}

/// **NCCL's environment is one full list**, sorted, with every variable that NCCL's binding
/// requires. Controls: a variable left out, one changed and one more are each refused, and another
/// size has no list.
#[test]
fn the_environment_is_one_full_list_and_nothing_else_passes() {
    let list = nccl_env(2, BANDS, "/sealed/coral_tuner.so").expect("two ranks are tuned");
    let want = [
        ("CORAL_COLL_BANDS", BANDS),
        ("NCCL_CONF_FILE", "/proc/self/no-nccl-conf"),
        ("NCCL_ENV_PLUGIN", "none"),
        ("NCCL_GIN_PLUGIN", "none"),
        ("NCCL_GRAPH_MIXING_SUPPORT", "0"),
        ("NCCL_IB_DISABLE", "1"),
        ("NCCL_NET_DISABLE_INTRA", "1"),
        ("NCCL_NET_PLUGIN", "none"),
        ("NCCL_PROFILER_PLUGIN", "none"),
        ("NCCL_RMA_PLUGIN", "none"),
        ("NCCL_TUNER_PLUGIN", "/sealed/coral_tuner.so"),
    ];
    assert_eq!(words(&list), want);
    assert!(
        want.windows(2).all(|w| w[0].0 < w[1].0),
        "sorted by name, no name twice"
    );
    // None of the variables that the closure refuses is on the list.
    assert!(!want
        .iter()
        .any(|(n, _)| coral_driver_cuda::closure::name_refused(n)));
    // The binding accepts everything on the list except the tuner's path, which here names no
    // sealed file.
    let but_tuner =
        |tuner| nccl_environment(&words(&nccl_env(2, BANDS, tuner).expect("two"))).map(drop);
    assert!(but_tuner("none").is_ok());
    assert!(but_tuner("/sealed/coral_tuner.so")
        .is_err_and(|e| e.to_string().contains("NCCL_TUNER_PLUGIN")));
    let env = CollEnv::new(ENV_SCOPE, &want).expect("each name is in the scope, once");
    let vars = |v: &[(&str, &str)]| {
        v.iter()
            .map(|(n, x)| coral_driver_ffi::EnvVar::of(n.as_bytes(), x.as_bytes()))
            .collect::<Vec<_>>()
    };
    assert!(env.refused(&vars(&want), &[]).is_none());
    for i in 0..want.len() {
        let mut less = want.to_vec();
        less.remove(i);
        assert!(
            env.refused(&vars(&less), &[]).is_some(),
            "{} unset",
            want[i].0
        );
        let mut other = want;
        other[i].1 = "2";
        assert!(
            env.refused(&vars(&other), &[]).is_some(),
            "{} changed",
            want[i].0
        );
    }
    let more = [&want[..], &[("NCCL_NTHREADS", "2")]].concat();
    assert!(
        env.refused(&vars(&more), &[]).is_some(),
        "a variable that is not on the list"
    );
    for (world, table) in [(0, TWO), (1, TWO), (3, TWO), (4, TWO), (2, FOUR), (8, FOUR)] {
        let none =
            nccl_env(world, table.bands, "/x").is_none() && settings(world, &table).is_none();
        assert!(none, "{world} ranks under {}", table.bands);
    }
}

/// **A wrong variable is refused by its name**: another value of a listed variable, and one that is
/// not listed, in words without the zero byte that no terminal shows. Control: the list's own
/// values pass, and so does a process with none of them.
#[test]
fn a_wrong_variable_is_refused_by_its_name() {
    let list = nccl_env(2, BANDS, "/proc/self/fd/9").expect("two ranks are tuned");
    let env = CollEnv::new(ENV_SCOPE, &words(&list)).expect("each name is in the scope, once");
    let said = |name: &str, value: &str| {
        env.clash(
            &[coral_driver_ffi::EnvVar::of(
                name.as_bytes(),
                value.as_bytes(),
            )],
            &[],
        )
        .map(|e| e.to_string())
        .unwrap_or_default()
    };
    for (name, value) in &list {
        assert!(said(name, value).is_empty(), "{name}");
        let other = said(name, "another");
        assert!(other.contains(*name) && !other.contains('\0'), "{other:?}");
    }
    assert!(said("NCCL_ALGO", "tree").contains("NCCL_ALGO"));
    assert!(env.clash(&[], &[]).is_none() && said("HOME", "/root").is_empty());
}

/// **A collective's key holds exactly the list that a group is prepared with**, with the tuner's
/// pin in place of its path. Control: one changed value gives another key.
#[test]
fn a_collectives_key_names_the_list_and_the_tuners_pin() {
    let ours = settings(2, &TWO).expect("two ranks are tuned");
    let pin: String = tuner_sha256(TWO.with)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let list = nccl_env(2, BANDS, &pin).expect("two");
    assert_eq!(
        ours.env,
        list.into_iter()
            .map(|(n, v)| (n.to_string(), Some(v)))
            .collect::<Vec<_>>()
    );
    assert_eq!((ours.world, ours.types.as_slice()), (2, &[2, 7, 9][..]));
    let four = settings(4, &FOUR).expect("four ranks are tuned");
    assert_eq!(
        (
            four.world,
            four.env
                .iter()
                .filter(|line| !ours.env.contains(line))
                .count()
        ),
        (4, 2),
        "the table and the plug-in differ"
    );
    let code = coll_code(CollOp::AllReduceSum, 9, &ours).expect("bf16");
    assert_eq!(
        coll_code(CollOp::AllGather, 4, &ours),
        None,
        "a type that the binding does not take"
    );
    for i in 0..code.env.len() {
        let mut other = code.clone();
        other.env[i].1 = Some("x".into());
        assert_ne!(
            key::coll_code_key(&other),
            key::coll_code_key(&code),
            "{}",
            code.env[i].0
        );
    }
}

/// The set's digest names both files in their order.
#[test]
fn the_library_sets_digest_holds_both_files_in_order() {
    let of = |nccl, tuner| library_set_digest([nccl; 32], [tuner; 32]);
    assert_eq!(of(1, 2), of(1, 2));
    assert!(of(1, 2) != of(2, 1) && of(1, 2) != of(1, 3) && of(1, 2) != of(3, 2));
    assert_eq!(LIBRARY_SET, ["libnccl.so.2", "coral_tuner.so"]);
    assert_eq!(
        LIBRARY_SET,
        coral_driver_cuda::nccl::NCCL.files,
        "an open library says the same names"
    );
}

/// **A group is refused before its plug-in loads**: for a size that the target does not name, for a
/// table that names another size or is not on the list handed in, and for bytes that do not match
/// the pin of the plug-in that the table's row names. Planted: rows with their plug-ins exchanged
/// ask for the other pin.
#[test]
fn a_group_without_a_table_or_with_another_plug_in_is_refused() {
    let no_tuning = |r: Result<(), NcclRefused>, n| matches!(r, Err(NcclRefused::NoTuning { world }) if world == n);
    let sizes = [
        (2, &[][..], BANDS),
        (4, &[2], BANDS_FOUR),
        (3, &[3], BANDS),
        (1, &[1, 2], BANDS),
    ];
    // The table of two on four GPUs, and that of four on two.
    let tables = [(4, &[2, 4][..], BANDS), (2, &[2, 4], BANDS_FOUR)];
    for (world, tuned, bands) in sizes.into_iter().chain(tables) {
        let group = NcclGroup::for_world(world, tuned, &REVIEWED, bands, b"").map(drop);
        assert!(
            no_tuning(group, world),
            "{world} of {tuned:?} under {bands}"
        );
    }
    for other in ["", "world=2;", &BANDS[..BANDS.len() - 1]] {
        let no_table = |r| matches!(r, Err(NcclRefused::NoTable { bands }) if bands == other);
        assert!(
            no_table(NcclGroup::for_world(2, &[2], &REVIEWED, other, b"").map(drop)),
            "{other:?}"
        );
    }
    // A table that is well formed and reviewed, but not on this device's list.
    let r = NcclGroup::for_world(4, &[2, 4], &[TWO], BANDS_FOUR, b"").map(drop);
    assert!(
        matches!(r, Err(NcclRefused::NoTable { ref bands }) if bands == BANDS_FOUR),
        "{r:?}"
    );
    assert_ne!(
        tuner_sha256(TWO.with),
        tuner_sha256(FOUR.with),
        "each table has a plug-in of its own"
    );
    let asked = |world, reviewed: &[BandTable<TunerFile>], bands| {
        let r = NcclGroup::for_world(world, &[world], reviewed, bands, b"another plug-in");
        match r.map(drop) {
            Err(NcclRefused::Ffi(FfiErr::PinMismatch { expected, .. })) => expected,
            r => panic!("{world}: {r:?}"),
        }
    };
    let exchanged = [
        BandTable {
            with: FOUR.with,
            ..TWO
        },
        BandTable {
            with: TWO.with,
            ..FOUR
        },
    ];
    for (world, table, other) in [(2, TWO, FOUR), (4, FOUR, TWO)] {
        assert_eq!(
            asked(world, &REVIEWED, table.bands),
            tuner_sha256(table.with)
        );
        assert_eq!(
            asked(world, &exchanged, table.bands),
            tuner_sha256(other.with)
        );
    }
}

/// **A group's variables name the table that was found for it**, with that table's plug-in and the
/// path that the opened plug-in has. Both tables are looked for, so a fixed one in place of the
/// found one is seen.
#[test]
fn a_groups_variables_name_the_table_found_for_it() {
    for (world, table) in [(2, TWO), (4, FOUR)] {
        let open = |file| Ok(("/opened".to_owned(), file));
        let (found, file, list) =
            grouped(world, &[2, 4], &REVIEWED, table.bands, open).expect("a reviewed table");
        assert_eq!(
            (found.bands, tuner_sha256(file)),
            (table.bands, tuner_sha256(table.with))
        );
        assert_eq!(
            Some(&list),
            nccl_env(world, table.bands, "/opened").as_ref()
        );
    }
}

/// **The kernels of our sums wait longer for another card than a living server does.** So its own
/// watch speaks first and says what was late, and the kernels' bound is left for a server that was
/// killed or stands still. The watch finds a late call up to two looks of a second after its limit,
/// and gives the aborts their own. Both kernels wait by one function, and by no loop of their own.
#[test]
fn a_sum_waits_longer_than_the_watch() {
    let bound = include_str!("../../../../kernels/h100/kernels/nccl/tuner/sum_four/await.h");
    let own = include_str!("../../../../kernels/h100/kernels/nccl/tuner/sum_four/sum_own.cu");
    let large = include_str!("../../../../kernels/h100/kernels/nccl/tuner/sum_four/sum_large.cu");
    let all: Vec<_> = bound
        .lines()
        .filter_map(|l| l.strip_prefix("#define WAIT_SECONDS "))
        .collect();
    assert_eq!(all.len(), 1, "one bound");
    let seconds = Duration::from_secs(all[0].parse().expect("whole seconds"));
    let watch = STEP_LIMIT + ABORT_LIMIT + Duration::from_secs(2);
    assert!(seconds > watch, "{seconds:?}, and the watch has {watch:?}");
    for (name, text, waits) in [("sum_own.cu", own, 1), ("sum_large.cu", large, 4)] {
        assert_eq!(text.matches(" await(").count(), waits, "{name}");
        assert!(
            text.contains("#include \"await.h\"") && !text.contains("ld.acquire"),
            "{name}"
        );
    }
}
