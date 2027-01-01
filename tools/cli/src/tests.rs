use super::*;

fn args(s: &str) -> Vec<String> {
    s.split_whitespace().map(str::to_string).collect()
}

/// The usage error `s` is refused with.
fn usage(s: &str) -> String {
    match plan(&args(s)) {
        Err(e) => e.0,
        other => panic!("`{s}` planned {other:?}"),
    }
}

fn invocations(s: &str) -> Vec<Invocation> {
    match plan(&args(s)) {
        Ok(CargoAction::Run(v)) => v,
        other => panic!("`{s}` planned {other:?}"),
    }
}

#[test]
fn cargo_passes_the_subcommand_name_first() {
    assert_eq!(plan(&args("coral --version")), Ok(CargoAction::Version));
    assert_eq!(plan(&args("--version")), Ok(CargoAction::Version));
    assert_eq!(plan(&args("coral -h")), Ok(CargoAction::Help));
    assert_eq!(plan(&args("coral help")), Ok(CargoAction::Help));
}

#[test]
fn lint_runs_strata_then_verus_lint_on_the_workspace() {
    let v = invocations("coral --workspace coral lint");
    assert_eq!(v.len(), 2);
    assert_eq!(v[0].program, "cargo");
    assert_eq!(
        v[0].args,
        args("strata check --manifest-path coral/Cargo.toml --config coral/strata.toml")
    );
    assert_eq!(v[1].program, "verus-lint-ast");
    assert_eq!(
        v[1].args,
        args("--config coral/verus-lint.toml --workspace coral")
    );
}

#[test]
fn default_workspace_is_the_current_directory() {
    let v = invocations("coral lint");
    assert_eq!(
        v[0].args,
        args("strata check --manifest-path Cargo.toml --config strata.toml")
    );
}

#[test]
fn bad_command_lines_are_usage_errors() {
    assert!(plan(&args("coral")).is_err());
    assert!(usage("coral --workspace").contains("'--workspace <DIR>'"));
    assert!(usage("coral build").contains("unrecognized subcommand 'build'"));
    assert!(usage("coral lint extra").contains("unexpected argument 'extra'"));
}

#[test]
fn mutate_runs_verus_mutants_on_the_planted_controls() {
    let v = invocations("coral --workspace coral mutate");
    assert_eq!(
        v,
        vec![Invocation {
            program: "cargo".to_string(),
            args: args("verus-mutants run --manifest-path coral --planted-only"),
        }]
    );
    assert_eq!(
        invocations("coral mutate --all")[0].args,
        args("verus-mutants run --manifest-path . --planted-only")
    );
}

#[test]
fn mutate_renames_coral_options_and_passes_the_rest() {
    let v = invocations("coral mutate --changed origin/main -p coral-reader --jobs 4");
    assert_eq!(
        v[0].args,
        args("verus-mutants run --manifest-path . --planted-only --in-diff origin/main -p coral-reader --jobs 4")
    );
    assert_eq!(
        invocations("coral mutate --list -p coral-reader")[0].args,
        args("verus-mutants list --manifest-path . --planted-only -p coral-reader")
    );
    assert_eq!(
        invocations("coral mutate --automatic --changed origin/main")[0].args,
        args("verus-mutants run --manifest-path . --automatic-only --in-diff origin/main")
    );
    assert_eq!(
        invocations("coral mutate --automatic --list")[0].args,
        args("verus-mutants list --manifest-path .")
    );
}

#[test]
fn mutate_shard_lists_then_runs_its_share() {
    let CargoAction::MutateShard {
        list,
        run,
        shard,
        of,
        ..
    } = plan(&args(
        "coral --workspace coral mutate --changed origin/main --shard 1/3 -p coral-spec",
    ))
    .unwrap()
    else {
        panic!("--shard plans a sharded run")
    };
    assert_eq!((shard, of), (1, 3));
    assert_eq!(
        list.args,
        args("verus-mutants list --manifest-path coral --planted-only --json -p coral-spec")
    );
    assert_eq!(
        run.args,
        args("verus-mutants run --manifest-path coral --planted-only --in-diff origin/main -p coral-spec")
    );
}

/// A cost table: budget 100 s, setup 10 s, 5 s a later piece, unknown packages 20 s baseline + 5 s
/// a control, `slow` 50 + 20.
fn costs() -> ControlCosts {
    ControlCosts::parse("# test\nbudget 100\nsetup\t10\npiece 5\ndefault 20 5\nslow 50 20\n")
        .unwrap()
}

/// Package pieces by measured cost, heaviest first into the shard with the least predicted time;
/// every control in exactly one shard, and each shard's prediction is its setup plus its pieces.
#[test]
fn shard_ids_split_every_control_once() {
    let listed = r#"[{"id":"PF-a.mut-1","package":"a"},{"id":"PF-a.mut-2","package":"a"},{"id":"PF-a.mut-3","package":"a"},
        {"id":"PF-b.mut-1","package":"b"},{"id":"PF-b.mut-2","package":"b"},{"id":"PF-c.mut-1"},{"id":"PF-d.mut-1"}]"#;
    let c = costs();
    // Weights (20 + 5 a control): a 35, b 30, c 25, d 25. a -> 0 (45); b -> 1 (40); c -> 1 (65); d
    // -> 0 (70).
    let shards: Vec<Vec<String>> = (0..2)
        .map(|k| shard_ids(listed, k, 2, &c).unwrap())
        .collect();
    let ids = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        shards[0],
        ids(&["PF-a.mut-1", "PF-a.mut-2", "PF-a.mut-3", "PF-d.mut-1"])
    );
    assert_eq!(shards[1], ids(&["PF-b.mut-1", "PF-b.mut-2", "PF-c.mut-1"]));
    assert_eq!(shard_plan(listed, 2, &c).unwrap().load, vec![70.0, 65.0]);
    assert_eq!(
        shards.concat().len(),
        7,
        "every control in exactly one shard"
    );
    assert_eq!(shard_ids("[]", 0, 2, &c).unwrap(), Vec::<String>::new());
    assert!(shard_ids(listed, 2, 2, &c).is_err(), "no shard 2 of 2");
    assert!(shard_ids("{}", 0, 2, &c).is_err());
    assert!(shard_ids(r#"[{"name":"x"}]"#, 0, 2, &c).is_err());
    assert!(
        shard_ids(r#"[{"id":"a","id":"b"}]"#, 0, 2, &c).is_err(),
        "a repeated key is refused"
    );
}

/// A package whose controls would overrun the budget in one shard is cut into pieces that each fit
/// alone: `slow` (50 s baseline, 20 s a control, 10 s setup, 100 s budget) holds 2 controls beside
/// its baseline in its first piece (90 s); the other 3 go to one later piece that pays 5 s instead
/// of the baseline (65 s); with `fast` (25 s) the pieces fill two shards exactly (10 + 90, 10 +
/// 65 + 25).
#[test]
fn shard_plan_cuts_a_package_bigger_than_the_budget() {
    let mut items: Vec<String> = (0..5)
        .map(|i| format!(r#"{{"id":"PF-slow.mut-{i}"}}"#))
        .collect();
    items.push(r#"{"id":"PF-fast.mut-0"}"#.into());
    let listed = format!("[{}]", items.join(","));
    let c = costs();
    let of = shard_count(&listed, &c).unwrap();
    let shards = shard_plan(&listed, of, &c).unwrap();
    let (plan, load) = (&shards.shard_of, &shards.load);
    assert_eq!(of, 2, "{load:?}");
    assert_eq!(*load, vec![100.0, 100.0]);
    let pieces: std::collections::BTreeSet<usize> = plan
        .iter()
        .filter(|(id, _)| id.starts_with("PF-slow"))
        .map(|(_, k)| *k)
        .collect();
    assert_eq!(pieces.len(), 2, "slow is split across two shards: {plan:?}");
    assert_eq!(
        plan["PF-slow.mut-0"], plan["PF-slow.mut-1"],
        "the first piece holds the first two ids"
    );
    let base = shards.baselines(plan["PF-slow.mut-0"]);
    assert!(
        base.contains("slow"),
        "the shard with slow's first piece runs its baseline: {base:?}"
    );
    let later = shards.baselines(plan["PF-slow.mut-4"]);
    assert!(
        !later.contains("slow"),
        "the later piece's shard does not: {later:?}"
    );
    assert_eq!(plan.len(), 6, "every control in exactly one shard");
}

/// A `control` row prices one control on its own: `slow`'s first piece holds `mut-0` (85 s with the
/// 50 s baseline overruns the 90 s room only with a second control) alone, and the rest fit one
/// later piece.
#[test]
fn a_control_row_prices_that_control() {
    let c = ControlCosts::parse(
        "budget 100\nsetup 10\npiece 5\ndefault 20 5\nslow 50 20\ncontrol PF-slow.mut-0 40\n",
    )
    .unwrap();
    let ids: Vec<String> = (0..4).map(|i| format!("PF-slow.mut-{i}")).collect();
    assert_eq!(c.pieces("slow", &ids), vec![(90.0, 0, 1), (65.0, 1, 4)]);
    assert!(ControlCosts::parse(
        "budget 100\nsetup 10\npiece 5\ndefault 20 5\ncontrol x 1\ncontrol x 2\n"
    )
    .unwrap_err()
    .contains("listed twice"));
}

/// The controls that share a Verus run are one piece, in one shard: `huge` has a baseline that
/// fills a shard alone, two runs of two controls (5 s and 1.3 * 40 s each) and one control asked
/// alone (45 s). A package whose controls all share still has its baseline, in a shard of its own
/// piece.
#[test]
fn controls_that_share_a_run_stay_in_one_shard() {
    let c =
        ControlCosts::parse("budget 100\nsetup 10\npiece 5\ndefault 20 5\nhuge 200 40\n").unwrap();
    let item = |id: &str, turn: &str| format!(r#"{{"id":"PF-{id}"{turn}}}"#);
    let one = r#","turn":1"#;
    let two = r#","turn":2"#;
    let items = [
        ("huge.mut-1", one),
        ("huge.mut-2", two),
        ("huge.mut-3", ""),
        ("huge.mut-4", one),
        ("huge.mut-5", two),
    ];
    let listed = |items: &[(&str, &str)]| {
        format!(
            "[{}]",
            items
                .iter()
                .map(|(id, turn)| item(id, turn))
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    let list = listed(&items);
    let of = shard_count(&list, &c).unwrap();
    let plan = shard_plan(&list, of, &c).unwrap();
    assert_eq!((of, &plan.load), (4, &vec![210.0, 67.0, 67.0, 55.0]));
    let shard = |n: usize| plan.shard_of[&format!("PF-huge.mut-{n}")];
    assert_eq!(
        (shard(1), shard(2)),
        (shard(4), shard(5)),
        "a run is not torn apart"
    );
    assert!(shard(1) != shard(2) && shard(3) != shard(1) && shard(3) != shard(2));
    assert!(shard_cover(&list, of, &[0, 1, 2, 3], &c).is_ok());
    // The shard of a run asks with `--together`; the one that holds none does not.
    for (n, wanted) in [(1, true), (3, false)] {
        let ids = shard_ids(&list, shard(n), of, &c).unwrap();
        assert_eq!(shares(&list, &ids).unwrap(), wanted, "{ids:?}");
    }
    let all_share = listed(&[("b.mut-1", one), ("b.mut-2", one)]);
    let plan = shard_plan(&all_share, 2, &c).unwrap();
    assert_eq!(
        (plan.baselines(0).len(), &plan.load),
        (1, &vec![30.0, 21.5]),
        "{plan:?}"
    );
    assert_eq!(plan.shard_of.values().collect::<Vec<_>>(), [&1, &1]);
}

/// A control that the table asks `apart` is no part of the run that it could share: the plan prices
/// it as one asked alone, and its shard asks it in a command without `--together`, behind the clean
/// verification of another command where there is one.
#[test]
fn a_control_asked_apart_leaves_its_shared_run() {
    let table = "budget 100\nsetup 10\npiece 5\ndefault 20 5\nhuge 200 40\n";
    let list = r#"[{"id":"PF-huge.mut-1","turn":1},{"id":"PF-huge.mut-2","turn":1},{"id":"PF-huge.mut-3","turn":1}]"#;
    let plan = |table: &str| {
        let c = ControlCosts::parse(table).unwrap();
        let of = shard_count(list, &c).unwrap();
        (shard_plan(list, of, &c).unwrap(), c)
    };
    let (all, _) = plan(table);
    assert_eq!(
        all.shard_of
            .values()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        1,
        "without the row: {all:?}"
    );
    let (one, c) = plan(&format!("{table}apart PF-huge.mut-2\n"));
    let shard = |n: usize| one.shard_of[&format!("PF-huge.mut-{n}")];
    assert_eq!(shard(1), shard(3));
    assert_ne!(shard(1), shard(2), "{one:?}");
    // Two of them never share a piece, though they would fit one.
    let own = "build:huge 9\ncontrol PF-huge.mut-1 30\ncontrol PF-huge.mut-2 30\n";
    assert_eq!(
        plan(&format!(
            "{table}{own}apart PF-huge.mut-1\napart PF-huge.mut-2\n"
        ))
        .0
        .load
        .len(),
        4
    );
    // Where no control shares a run the row changes nothing.
    let each_alone = list.replace(",\"turn\":1", "");
    let of_alone =
        |table: &str| shard_count(&each_alone, &ControlCosts::parse(table).unwrap()).unwrap();
    assert_eq!(
        of_alone(&format!("{table}{own}apart PF-huge.mut-1\n")),
        of_alone(&format!("{table}{own}"))
    );
    // In one shard with the others, whether that shard verifies the package clean or not.
    let ids: Vec<String> = (1..=3).map(|n| format!("PF-huge.mut-{n}")).collect();
    let package_of = control_packages(list).unwrap();
    let command = |ids: &[&str], first, apart| ShardCommand {
        ids: ids.iter().map(|id| format!("PF-huge.{id}")).collect(),
        first,
        apart,
    };
    let (clean, unclean) = (
        std::collections::BTreeSet::from(["huge".to_string()]),
        std::collections::BTreeSet::new(),
    );
    let of = |ids: &[String], clean, c| shard_commands(ids, &package_of, clean, c);
    let (rest, two) = (["mut-1", "mut-3"], ["mut-2"]);
    assert_eq!(
        of(&ids, &clean, &c),
        [command(&rest, true, false), command(&two, false, true)],
        "clean once"
    );
    assert_eq!(
        of(&ids, &unclean, &c),
        [command(&rest, false, false), command(&two, false, true)]
    );
    assert_eq!(
        of(&ids[1..2], &clean, &c),
        [command(&two, true, true)],
        "alone in its shard it verifies the package"
    );
    let none = ControlCosts::parse(table).unwrap();
    assert_eq!(
        of(&ids, &clean, &none),
        [command(&["mut-1", "mut-2", "mut-3"], true, false)]
    );
    assert!(ControlCosts::parse(&format!("{table}apart x\napart x\n"))
        .unwrap_err()
        .contains("listed twice"));
}

/// The shard count is the fewest shards within the budget: one shard for a light list, more as the
/// work grows (the 15th control of `a` is a later piece: 5 s more, over the budget).
#[test]
fn shard_count_follows_the_measured_cost() {
    let c = costs();
    let list = |n: usize, p: &str| {
        format!(
            "[{}]",
            (0..n)
                .map(|i| format!(r#"{{"id":"PF-{p}.mut-{i}"}}"#))
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    assert_eq!(shard_count(&list(1, "a"), &c).unwrap(), 1);
    assert_eq!(
        shard_count(&list(14, "a"), &c).unwrap(),
        1,
        "10 + 20 + 14 * 5 = 100"
    );
    assert_eq!(shard_count(&list(15, "a"), &c).unwrap(), 2);
}

/// A baseline that leaves no room for a control is a piece of its own: its shard holds no control
/// and is over the budget alone, and the other shards keep to the budget. The list of shards run
/// must hold it.
#[test]
fn a_baseline_that_fills_a_shard_runs_alone() {
    let c =
        ControlCosts::parse("budget 100\nsetup 10\npiece 5\ndefault 20 5\nhuge 200 40\n").unwrap();
    let ids: Vec<String> = (0..4).map(|i| format!("PF-huge.mut-{i}")).collect();
    assert_eq!(
        c.pieces("huge", &ids),
        vec![(200.0, 0, 0), (85.0, 0, 2), (85.0, 2, 4)]
    );
    let listed = format!(
        "[{}]",
        ids.iter()
            .map(|i| format!(r#"{{"id":"{i}"}}"#))
            .collect::<Vec<_>>()
            .join(",")
    );
    let of = shard_count(&listed, &c).unwrap();
    let plan = shard_plan(&listed, of, &c).unwrap();
    assert_eq!(
        (of, &plan.load),
        (3, &vec![210.0, 95.0, 95.0]),
        "no shard of two pieces up to the 210 s of the longest"
    );
    assert_eq!(shard_ids(&listed, 0, of, &c).unwrap(), Vec::<String>::new());
    let baselines: Vec<usize> = (0..of).map(|k| plan.baselines(k).len()).collect();
    assert_eq!(baselines, [1, 0, 0]);
    assert!(shard_cover(&listed, of, &[0, 1, 2], &c).is_ok());
    let dropped = shard_cover(&listed, of, &[1, 2], &c).unwrap_err();
    assert!(
        dropped.contains("no shard run verifies these packages clean: [\"huge\"]"),
        "{dropped}"
    );
    // The shard's command: the run's own, without its packages and controls.
    let CargoAction::MutateShard { run, .. } = super::plan(&args(
        "coral mutate --all --planted-profile premerge --shard 0/3 -p huge -p other",
    ))
    .unwrap() else {
        panic!("--shard plans a sharded run")
    };
    assert_eq!(
        baseline_only(&run, &[&"huge".to_string()]).args,
        args("verus-mutants run --manifest-path . --planted-only --planted-profile premerge --baseline-only -p huge")
    );
}

/// Each run's folder has its option: one without it would be dropped without a word, and the table
/// would come from the other runs alone.
#[test]
fn a_folder_of_logs_without_its_option_is_refused() {
    let two = super::plan(&args("coral mutate --measure-costs a --measure-costs b")).unwrap();
    assert!(matches!(&two, CargoAction::MutateMeasureCosts { dirs, .. } if dirs[..] == ["a", "b"]));
    let e = usage("coral mutate --measure-costs a b");
    assert!(e.contains("--measure-costs <DIR>"), "{e}");
}

/// A list that needs more shards than there are jobs is planned at the least larger budget that
/// needs no more, never past [`MOST_BUDGET`]; a list that fits keeps the table's margin.
#[test]
fn a_list_too_long_for_the_jobs_gives_up_margin() {
    let c = ControlCosts::parse("budget 420\nsetup 20\npiece 100\ndefault 10 170\n").unwrap();
    let list = |n: usize| {
        format!(
            "[{}]",
            (0..n)
                .map(|i| format!(r#"{{"id":"PF-a.mut-{i:04}"}}"#))
                .collect::<Vec<_>>()
                .join(",")
        )
    };
    assert_eq!(fitted(&list(400), &c).unwrap(), c);
    // 900 controls, one a shard at 420 s: too many. Two a shard take 20 + 100 + 2 * 170 = 460 s.
    assert!(shard_count(&list(900), &c)
        .unwrap_err()
        .contains("more than the 768 jobs"));
    let wider = fitted(&list(900), &c).unwrap();
    assert_eq!(
        wider,
        ControlCosts {
            budget: 460.0,
            ..c.clone()
        }
    );
    assert!(shard_count(&list(900), &wider).unwrap() <= MAX_SHARDS);
    let e = fitted(&list(1600), &c).unwrap_err();
    assert!(
        e.contains("within the 480 s budget"),
        "refused at the largest budget, not planned past it: {e}"
    );
}

/// A later piece begins with its own package's build, not with one number for all packages: a large
/// package's build takes several times that number, and controls planned beside it are cut at the
/// job limit. A first control always has its piece, and the baseline's piece builds nothing more.
#[test]
fn a_long_build_leaves_a_shard_fewer_controls() {
    let ids: Vec<String> = (1..=6).map(|i| format!("PF-late.mut-{i}")).collect();
    let costs = |rows: &str| {
        ControlCosts::parse(&format!(
            "budget 300\nsetup 27\npiece 44\ndefault 400 119\nlate 300 66\n{rows}"
        ))
        .unwrap()
    };
    let row = |rows: &str| costs(rows).pieces("late", &ids);
    assert_eq!(
        row(""),
        vec![(300.0, 0, 0), (242.0, 0, 3), (242.0, 3, 6)],
        "no build measured: `piece`"
    );
    assert_eq!(
        row("build:late 75\n").len(),
        3,
        "27 + 75 + 3 * 66 = 300 is the budget"
    );
    assert_eq!(
        row("build:late 76\n"),
        vec![(300.0, 0, 0), (208.0, 0, 2), (208.0, 2, 4), (208.0, 4, 6)]
    );
    assert_eq!(
        row("build:late 250\n").len(),
        7,
        "one control a piece, and each has one"
    );
    assert_eq!(
        row("build:other 250\n"),
        row(""),
        "another package's build is not this one's"
    );
    let warm = "budget 300\nsetup 27\npiece 44\ndefault 400 119\nlate 10 66\nbuild:late 250\n";
    assert_eq!(
        ControlCosts::parse(warm).unwrap().pieces("late", &ids)[0],
        (208.0, 0, 3),
        "the baseline's own piece"
    );
    // The run that several controls share, and a control asked apart from it, begin with that build
    // too.
    let list = r#"[{"id":"PF-late.mut-1","turn":1},{"id":"PF-late.mut-2","turn":1},{"id":"PF-late.mut-3","turn":1}]"#;
    let load = |rows: &str| shard_plan(list, 1, &costs(rows)).unwrap().load[0];
    assert_eq!(load("build:late 76\n") - load(""), 32.0);
    assert_eq!(
        load("build:late 76\napart PF-late.mut-2\n") - load("apart PF-late.mut-2\n"),
        64.0
    );
}

/// The cost table refuses a malformed row, a repeated package, a non-positive number and a missing
/// required row.
#[test]
fn control_costs_parse_refuses_bad_tables() {
    let base = "budget 100\nsetup 10\npiece 5\ndefault 20 5\n";
    assert_eq!(ControlCosts::parse(base).unwrap().packages.len(), 0);
    for (bad, why) in [
        ("setup 10\npiece 5\ndefault 20 5\n", "no `budget` row"),
        ("budget 100\npiece 5\ndefault 20 5\n", "no `setup` row"),
        ("budget 100\nsetup 10\ndefault 20 5\n", "no `piece` row"),
        ("budget 100\nsetup 10\npiece 5\n", "no `default` row"),
        (
            "budget 100\nsetup 10\npiece 5\ndefault 20 5\np 1 2\np 1 2\n",
            "listed twice",
        ),
        (
            "budget 100\nsetup 10\npiece 5\ndefault 20 5\nbuild:p 9\nbuild:p 9\n",
            "listed twice",
        ),
        (
            "budget 100\nsetup 10\npiece 5\ndefault 20 5\nbuild:p 0\n",
            "not positive",
        ),
        (
            "budget 100\nsetup 10\npiece 5\ndefault 20 5\np 1\n",
            "expected `<package>",
        ),
        (
            "budget 100\nsetup 10\npiece 5\ndefault 20 5\np 1 -2\n",
            "not positive",
        ),
        (
            "budget 100\nsetup 10\npiece 5\ndefault 20 5\np 1 x\n",
            "line 5",
        ),
    ] {
        let e = ControlCosts::parse(bad).unwrap_err();
        assert!(e.contains(why), "{bad:?}: {e}");
    }
}

/// The committed cost table parses and its budget leaves room under the 10-minute job limit. That
/// every package row names a workspace crate is checked by ci/test_main_verus_plan.py, which reads
/// the whole workspace.
#[test]
fn the_committed_cost_table_parses() {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/mutants-costs.tsv")).unwrap();
    let c = ControlCosts::parse(&text).unwrap();
    assert!(
        COSTS_FILE.ends_with("cli/mutants-costs.tsv"),
        "the workspace path is this crate's table: {COSTS_FILE}"
    );
    assert!(
        c.budget <= 480.0,
        "a shard's predicted time leaves at least 2 minutes of the 10: {}",
        c.budget
    );
    assert!(
        !c.packages.is_empty(),
        "the measured packages: {}",
        c.packages.len()
    );
}

/// **Every planted control of the workspace is in exactly one shard** of the plan the committed
/// cost table gives, and every shard's prediction is within the budget, or for a piece that alone
/// overruns it, within 9 minutes. Each planted control has a file of its own, one a `mut-*` feature
/// (`tools/lint.sh`'s sites step refuses a feature without its file). The default row is at least
/// every measured row, so a package not yet measured is planned as the costliest one, never as a
/// cheap one.
///
/// **The day it deals for is the Sunday**, when coral-mutants.yml asks each control in a Verus run
/// of its own: the dearest day. On the others those that may share a run do (`list --together`),
/// which needs fewer jobs; this test reads no such list, and its red says nothing of them.
#[test]
fn every_planted_control_of_the_workspace_is_in_one_shard() {
    let text =
        std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/mutants-costs.tsv")).unwrap();
    let c = ControlCosts::parse(&text).unwrap();
    for (p, (b, per)) in &c.packages {
        assert!(
            *b <= c.default.0 && *per <= c.default.1,
            "{p} ({b}, {per}) costs more than the default {:?}",
            c.default
        );
    }
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../config/planted-faults");
    let mut ids: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter_map(|f| f.strip_suffix(".toml").map(str::to_string))
        .collect();
    ids.sort();
    assert!(!ids.is_empty(), "the planted controls: {}", ids.len());
    let listed = serde_json::to_string(
        &ids.iter()
            .map(|id| serde_json::json!({ "id": id }))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    // Too few jobs for the list is one red of several: the plan with as many shards as it needs
    // still says where each control is.
    let mut red: Vec<String> = Vec::new();
    let c = fitted(&listed, &c).unwrap_or_else(|few| {
        red.push(format!("on a Sunday, each control asked alone: {few}"));
        ControlCosts {
            budget: super::MOST_BUDGET,
            ..c
        }
    });
    // As many shards as the list needs, be there jobs for them or not.
    let of = shard_count(&listed, &c).unwrap_or_else(|_| {
        let fits = |of: &usize| shard_plan(&listed, *of, &c).unwrap().fits(&c);
        (MAX_SHARDS..=ids.len()).find(fits).unwrap()
    });
    let shards = shard_plan(&listed, of, &c).unwrap();
    let (plan, load) = (&shards.shard_of, &shards.load);
    let missing: Vec<&String> = ids.iter().filter(|id| !plan.contains_key(*id)).collect();
    if !missing.is_empty() {
        red.push(format!("planted controls in no shard: {missing:?}"));
    }
    let mut dealt: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for piece in super::cut_pieces(&listed, &c).unwrap() {
        for id in piece.ids {
            *dealt.entry(id).or_default() += 1;
        }
    }
    let once = ids.iter().filter(|id| dealt.get(*id) == Some(&1)).count();
    println!(
        "{} planted controls, {once} in exactly one of {of} shards, {MAX_SHARDS} jobs",
        ids.len()
    );
    if (once, dealt.len()) != (ids.len(), ids.len()) {
        dealt.retain(|_, n| *n != 1);
        red.push(format!("planted controls in several shards: {dealt:?}"));
    }
    if !shards.fits(&c) {
        red.push(format!(
            "a shard of several pieces over the {} s budget: {load:?}",
            c.budget
        ));
    }
    let longest = load.iter().copied().fold(0.0, f64::max);
    if longest > 540.0 {
        red.push(format!(
            "a piece alone is predicted over 9 of the job's 10 minutes: {longest} s"
        ));
    }
    let all: Vec<usize> = (0..of).collect();
    if let Err(e) = shard_cover(&listed, of, &all, &c) {
        red.push(format!("the jobs do not cover the controls: {e}"));
    }
    // Each package's baseline has its shard.
    let packages: std::collections::BTreeSet<String> =
        control_packages(&listed).unwrap().into_values().collect();
    let baselines: std::collections::BTreeSet<String> =
        shards.baseline_of.keys().cloned().collect();
    if baselines != packages {
        red.push(format!(
            "packages with a clean verification in no shard, or none of their own: {:?}",
            baselines.symmetric_difference(&packages)
        ));
    }
    assert!(red.is_empty(), "{}", red.join("\n"));
}

/// The cost table measured from job logs: a package's slowest baseline (to its first control's
/// start) and its run's mean seconds per control, the median setup, `piece` from a later piece's
/// first control, `default` the largest of each, `budget` kept; a package whose baseline was not
/// measured keeps its current row's baseline.
#[test]
fn measured_cost_table_reads_planted_job_logs() {
    let log = "\u{feff}2026-12-21T10:22:00.0000000Z Complete job name: planted (4)
2026-12-21T10:22:30.0000000Z cargo coral mutate: shard 4/89: 3 planted controls in 2 packages
2026-12-21T10:22:40.0000000Z planted baseline: cargo verus focus -p coral-a --features mutant
2026-12-21T10:25:00.5000000Z planted coral-a: mut-x
2026-12-21T10:25:30.0000000Z planted   refused at its site within module m
2026-12-21T10:25:30.0000000Z planted   KilledByProof (29.50s)
2026-12-21T10:25:30.0000000Z planted coral-a: mut-y
2026-12-21T10:26:00.0000000Z planted   KilledByProof (30.50s)
2026-12-21T10:26:00.0000000Z planted baseline: echo baseline of coral-b: verified by the shard holding its first piece
2026-12-21T10:26:01.0000000Z planted coral-b: mut-z
2026-12-21T10:26:21.0000000Z planted   KilledByProof (20.00s)
2026-12-21T10:26:21.0000000Z planted coral-b: mut-w
2026-12-21T10:26:23.0000000Z planted   KilledByProof (2.00s)
";
    // A later piece in the current form: its `--no-verify` build, 25 s, is the run's slowest.
    let later = "2026-12-22T10:00:00.0000000Z Complete job name: planted (5)
2026-12-22T10:00:10.0000000Z planted baseline: cargo verus focus -p coral-b --features mutant -- --no-verify
2026-12-22T10:00:35.0000000Z planted coral-b: mut-v
2026-12-22T10:00:37.0000000Z planted   KilledByProof (2.00s)
";
    // A shard that is a baseline alone: 150 s, to its own end.
    let alone = "2026-12-22T11:00:00.0000000Z Complete job name: planted (6)
2026-12-22T11:00:40.0000000Z planted baseline: cargo verus focus -p coral-c --features mutant
2026-12-22T11:03:10.0000000Z planted coral-c: baseline passed (149.90s)
";
    let mut run = mutants_costs::RunCosts::default();
    run.add_log(log);
    run.add_log(later);
    run.add_log(alone);
    let current =
        ControlCosts::parse("budget 420\nsetup 45\npiece 15\ndefault 120 20\ncoral-b 77 3\n")
            .unwrap();
    let ids = [
        "coral-a.mut-x",
        "coral-a.mut-y",
        "coral-b.mut-z",
        "coral-b.mut-w",
        "coral-b.mut-v",
        "coral-c.mut-u",
    ]
    .map(|id| format!("PF-{id}"))
    .into();
    let t = mutants_costs::table(&[run], &["50778785226".to_string()], &current, &ids);
    let c = ControlCosts::parse(&t).unwrap();
    assert_eq!(
        (c.budget, c.setup),
        (420.0, 40.0),
        "setup: the median job's start to its first baseline line: {t}"
    );
    assert_eq!(
        c.piece, 25.0,
        "p90 of the --no-verify build (25 s) and the echo piece's 20 s first control less 2 s: {t}"
    );
    assert_eq!(c.packages["coral-a"], (141.0, 30.0), "{t}");
    assert_eq!(
        c.packages["coral-b"],
        (77.0, 2.0),
        "the echo baseline is not measured: {t}"
    );
    assert_eq!(
        c.packages["coral-c"],
        (150.0, 30.0),
        "a baseline alone is measured to its end: {t}"
    );
    assert_eq!(c.default, (150.0, 30.0), "{t}");
    assert!(
        t.contains("Measured from: 50778785226") && t.contains("GENERATED"),
        "{t}"
    );
}

/// A run in which controls shared a Verus run says how long the clean code and the builds took, and
/// what the controls asked alone took, for these alone: not the share that each shared one is
/// printed with, and no mean of the package, for those asked alone are the quick ones here. The
/// default is the largest of all packages, the numbers kept included (without them it comes out far
/// too small).
#[test]
fn a_run_with_shared_runs_measures_what_it_asked_alone() {
    let shared = "2026-12-22T12:00:00.0000000Z Complete job name: planted (7)
2026-12-22T12:00:40.0000000Z planted baseline: cargo verus focus -p dear --features mutant
2026-12-22T12:03:10.0000000Z together dear, run 1: 2 controls, one a module
2026-12-22T12:06:30.0000000Z together dear, run 1: 2 refused, each at its site (200.00s); 0 to be asked alone
2026-12-22T12:06:30.0000000Z planted dear: mut-1
2026-12-22T12:06:30.0000000Z planted   refused at its site, with 1 others in one run
2026-12-22T12:06:30.0000000Z planted   KilledByProof (4.00s)
2026-12-22T12:06:30.0000000Z planted dear: mut-2
2026-12-22T12:06:30.0000000Z planted   refused at its site, with 1 others in one run
2026-12-22T12:06:30.0000000Z planted   KilledByProof (4.00s)
2026-12-22T12:06:30.0000000Z planted dear: mut-quick
2026-12-22T12:06:35.0000000Z planted   KilledByCompiler (5.00s)
2026-12-22T12:06:35.0000000Z planted baseline: cargo verus focus -p new --features mutant
2026-12-22T12:08:15.0000000Z together new, run 1: 2 controls, one a module
";
    let current =
        "budget 420\nsetup 45\npiece 15\ndefault 120 20\ndear 140 110.5\nsmall 11 3.2\ncontrol PF-dear.mut-1 180\ncontrol PF-dear.mut-gone 190\n";
    let current = ControlCosts::parse(current).unwrap();
    let ids = [
        "dear.mut-1",
        "dear.mut-2",
        "dear.mut-quick",
        "new.mut-1",
        "small.mut-1",
    ];
    let ids: std::collections::BTreeSet<String> = ids.map(|id| format!("PF-{id}")).into();
    let measured = |logs: &[&[&str]]| {
        let runs: Vec<mutants_costs::RunCosts> = logs
            .iter()
            .map(|logs| {
                let mut run = mutants_costs::RunCosts::default();
                logs.iter().for_each(|log| run.add_log(log));
                run
            })
            .collect();
        let t = mutants_costs::table(&runs, &["1".to_string()], &current, &ids);
        ControlCosts::parse(&t).unwrap()
    };
    let c = measured(&[&[shared]]);
    assert_eq!(
        c.packages["dear"],
        (150.0, 110.5),
        "its clean code was measured, and one control alone moves no package"
    );
    assert_eq!(
        c.packages["new"],
        (100.0, 110.5),
        "a package without a number has the largest"
    );
    assert_eq!(c.default, (150.0, 110.5));
    let row: Vec<_> = c.controls.iter().map(|(id, s)| (id.as_str(), *s)).collect();
    let want = [("PF-dear.mut-1", 180.0), ("PF-dear.mut-quick", 5.0)];
    assert_eq!(
        row, want,
        "a control that shared its run keeps its row, one asked alone has its time, one that is gone has none"
    );
    // Beside a run that asked each alone, that one alone measures the controls.
    let alone = "2026-12-20T10:00:00.0000000Z Complete job name: planted (1)
2026-12-20T10:00:40.0000000Z planted baseline: cargo verus focus -p small --features mutant
2026-12-20T10:00:50.0000000Z planted small: mut-1
2026-12-20T10:00:57.0000000Z planted   KilledByProof (7.00s)
2026-12-20T10:00:57.0000000Z planted dear: mut-1
2026-12-20T10:02:37.0000000Z planted   KilledByProof (100.00s)
";
    let c = measured(&[&[shared], &[alone]]);
    assert_eq!(
        (c.packages["dear"], c.packages["small"]),
        ((150.0, 100.0), (10.0, 7.0))
    );
    let row = |id: &str| c.controls[&format!("PF-{id}")];
    assert_eq!(
        (row("dear.mut-1"), row("small.mut-1")),
        (100.0, 7.0),
        "measured anew, lower than its row too: {:?}",
        c.controls
    );
}

/// Where a package's controls became dearer, those that no run asked alone move with those that one
/// did, and so does the package's own number. Otherwise only the rows of jobs that were already cut
/// get raised, and the next plan cuts other jobs. Two measured ones move nothing. Two runs that
/// asked one control alone give the mean of its times.
#[test]
fn a_package_moves_with_its_measured_controls() {
    let asked = |id: &str, s: u32| {
        format!(
            "2026-12-28T12:00:00.0000000Z planted dear: {id}\n2026-12-28T12:00:00.0000000Z planted   KilledByProof ({s}.00s)\n"
        )
    };
    let shared =
        "2026-12-28T12:00:00.0000000Z planted baseline: cargo verus focus -p dear --features mutant
2026-12-28T12:00:10.0000000Z together dear, run 1: 2 controls, one a module
2026-12-28T12:00:10.0000000Z planted dear: mut-shared
2026-12-28T12:00:10.0000000Z planted   refused at its site, with 1 others in one run
2026-12-28T12:00:10.0000000Z planted   KilledByProof (4.00s)
";
    let current = "budget 420\nsetup 45\npiece 15\ndefault 120 20\ndear 10 60\nother 10 7\ncontrol PF-dear.mut-1 100\ncontrol PF-dear.mut-shared 80\ncontrol PF-other.mut-1 7\n";
    let current = ControlCosts::parse(current).unwrap();
    let ids = [
        "dear.mut-1",
        "dear.mut-2",
        "dear.mut-3",
        "dear.mut-shared",
        "dear.mut-new",
        "other.mut-1",
    ];
    let ids: std::collections::BTreeSet<String> = ids.map(|id| format!("PF-{id}")).into();
    let measured = |runs: &[&[(&str, u32)]]| {
        let runs: Vec<mutants_costs::RunCosts> = runs
            .iter()
            .map(|asks| {
                let mut run = mutants_costs::RunCosts::default();
                run.add_log(
                    &(shared.to_string()
                        + &asks.iter().map(|(id, s)| asked(id, *s)).collect::<String>()),
                );
                run
            })
            .collect();
        ControlCosts::parse(&mutants_costs::table(
            &runs,
            &["1".to_string()],
            &current,
            &ids,
        ))
        .unwrap()
    };
    let row = |c: &ControlCosts, id: &str| c.controls[&format!("PF-{id}")];
    // Their prices were 100, 60 and 60: 1.5, 1.5 and 3 times that.
    let c = measured(&[&[("mut-1", 150), ("mut-2", 90), ("mut-3", 180)]]);
    assert_eq!(
        (
            row(&c, "dear.mut-1"),
            row(&c, "dear.mut-2"),
            row(&c, "dear.mut-3")
        ),
        (150.0, 90.0, 180.0)
    );
    assert_eq!(
        (row(&c, "dear.mut-shared"), c.packages["dear"].1),
        (120.0, 90.0),
        "80 and 60, by the median 1.5"
    );
    assert_eq!(
        (row(&c, "other.mut-1"), c.packages["other"]),
        (7.0, (10.0, 7.0)),
        "a package that no run reached stays"
    );
    assert!(
        !c.controls.contains_key("PF-dear.mut-new"),
        "one that nobody asked has its package's number"
    );
    let c = measured(&[&[("mut-1", 150), ("mut-2", 90)]]);
    assert_eq!(
        (row(&c, "dear.mut-shared"), c.packages["dear"].1),
        (80.0, 60.0),
        "two are too few"
    );
    let c = measured(&[&[("mut-1", 150)], &[("mut-1", 100)]]);
    assert_eq!(row(&c, "dear.mut-1"), 125.0);
}

/// The table names what spoiled a shared run or was missing from it, answered or cut, and nothing
/// else; it keeps the names that it had while they are planted. A package's `build:` is the median
/// of its later pieces' builds, where there are three.
#[test]
fn a_shared_run_names_the_controls_to_ask_apart() {
    let job = |start: usize| {
        format!(
            "2026-12-28T12:00:00.0000000Z Complete job name: planted (8)
2026-12-28T12:00:10.0000000Z planted baseline: cargo verus focus -p dear --features mutant -- --no-verify
2026-12-28T12:0{start}:00.0000000Z together dear, run 1: 4 controls, one a module
2026-12-28T12:04:00.0000000Z together dear, run 1: an error too many beside mut-spoils: asked alone, the other 3 together once more
2026-12-28T12:05:00.0000000Z together dear, run 1 once more: 2 refused, each at its site (60.00s); 1 to be asked alone
2026-12-28T12:05:00.0000000Z planted dear: mut-1
2026-12-28T12:05:00.0000000Z planted   refused at its site, with 1 others in one run
2026-12-28T12:05:00.0000000Z planted   KilledByProof (30.00s)
2026-12-28T12:05:00.0000000Z planted dear: mut-2
2026-12-28T12:05:00.0000000Z planted   refused at its site, with 1 others in one run
2026-12-28T12:05:00.0000000Z planted   KilledByProof (30.00s)
2026-12-28T12:05:00.0000000Z planted dear: mut-missing
2026-12-28T12:06:00.0000000Z planted   refused at its site within module m
2026-12-28T12:06:00.0000000Z planted   KilledByProof (60.00s)
2026-12-28T12:06:00.0000000Z planted dear: mut-spoils
2026-12-28T12:07:00.0000000Z ##[error]The operation was canceled.
"
        )
    };
    let other = "2026-12-28T12:00:00.0000000Z Complete job name: planted (9)
2026-12-28T12:00:10.0000000Z planted baseline: cargo verus focus -p quiet --features mutant -- --no-verify
2026-12-28T12:00:20.0000000Z planted quiet: mut-1
2026-12-28T12:00:30.0000000Z planted   KilledByProof (10.00s)
";
    let current = "budget 420\nsetup 45\npiece 15\ndefault 120 20\ndear 140 110\nquiet 10 5\nbuild:quiet 33\nbuild:gone 9\ncontrol PF-dear.mut-1 9\ncontrol PF-dear.mut-missing 41\ncontrol PF-quiet.mut-1 4\napart PF-quiet.mut-1\napart PF-dear.mut-gone\n";
    let ids = [
        "dear.mut-1",
        "dear.mut-2",
        "dear.mut-missing",
        "dear.mut-spoils",
        "quiet.mut-1",
    ];
    let ids: std::collections::BTreeSet<String> = ids.map(|id| format!("PF-{id}")).into();
    let measured = |starts: &[usize]| {
        let current = ControlCosts::parse(current).unwrap();
        let mut run = mutants_costs::RunCosts::default();
        starts.iter().for_each(|s| run.add_log(&job(*s)));
        run.add_log(other);
        ControlCosts::parse(&mutants_costs::table(
            &[run],
            &["1".to_string()],
            &current,
            &ids,
        ))
        .unwrap()
    };
    let c = measured(&[1, 2, 3]);
    // `mut-missing` was asked alone, 60 s; the 30 s of `mut-1` are its share of a run; `mut-1` of
    // `quiet` was asked alone.
    let row = |id: &str| c.controls[&format!("PF-{id}")];
    assert_eq!(
        (
            row("dear.mut-1"),
            row("dear.mut-missing"),
            row("quiet.mut-1")
        ),
        (9.0, 60.0, 10.0)
    );
    let apart: Vec<_> = c.apart.iter().map(String::as_str).collect();
    assert_eq!(
        apart,
        [
            "PF-dear.mut-missing",
            "PF-dear.mut-spoils",
            "PF-quiet.mut-1"
        ]
    );
    // The builds of `dear` began 10 s after their jobs did.
    let builds: Vec<_> = c.builds.iter().map(|(p, s)| (p.as_str(), *s)).collect();
    assert_eq!(
        builds,
        [("dear", 110.0), ("quiet", 33.0)],
        "one build is too few for a new `quiet`"
    );
    assert_eq!(measured(&[1, 2]).builds.len(), 1, "nor are two of `dear`");
}

/// The cover check passes only when the shards run hold every control once: a shard left out of the
/// matrix (its controls in no shard) or a shard run twice fails it.
#[test]
fn shard_cover_refuses_a_dropped_or_doubled_shard() {
    let listed =
        r#"[{"id":"PF-a.mut-1"},{"id":"PF-a.mut-2"},{"id":"PF-b.mut-1"},{"id":"PF-c.mut-1"}]"#;
    let c = costs();
    let ok = shard_cover(listed, 3, &[0, 1, 2], &c).unwrap();
    assert!(
        ok.last()
            .unwrap()
            .contains("hold all 4 planted controls, each once"),
        "{ok:?}"
    );
    assert!(ok[0].contains("predicted"), "{ok:?}");
    let dropped = shard_cover(listed, 3, &[0, 1], &c).unwrap_err();
    assert!(dropped.contains("in no shard"), "{dropped}");
    let doubled = shard_cover(listed, 3, &[0, 1, 2, 2], &c).unwrap_err();
    assert!(doubled.contains("in two or more"), "{doubled}");
    assert!(shard_cover(listed, 3, &[3], &c).is_err(), "no shard 3 of 3");
}

#[test]
fn mutate_usage_errors() {
    assert!(usage("coral mutate --shard").contains("'--shard <K/N>'"));
    assert!(
        usage("coral mutate --shard 3/3").contains("`--shard 3/3`: expected K/N with 0 <= K < N")
    );
    assert!(usage("coral mutate --shard x").contains("`--shard x`: expected K/N"));
    let excluded = |s: &str, a: &str, b: &str| {
        let e = usage(s);
        assert!(
            e.contains("cannot be used with") && e.contains(a) && e.contains(b),
            "{s}: {e}"
        );
    };
    excluded("coral mutate --shard 0/2 --list", "--shard", "--list");
    excluded(
        "coral mutate --shard 0/2 --automatic",
        "--shard",
        "--automatic",
    );
    assert!(usage("coral mutate --changed").contains("'--changed <REF>'"));
    excluded(
        "coral mutate --all --changed origin/main",
        "--all",
        "--changed",
    );
    excluded("coral mutate --list --changed x", "--list", "--changed");
}

/// Arguments `mutate` does not know pass to cargo verus-mutants unchanged, after the ones it
/// renames.
#[test]
fn mutate_passes_unknown_arguments_through() {
    assert_eq!(
        invocations("coral mutate -p a --timeout 30 --jobs 2")[0].args,
        args("verus-mutants run --manifest-path . --planted-only -p a --jobs 2 --timeout 30")
    );
    assert_eq!(
        invocations("coral mutate --jobs 2 -p a --timeout 30")[0].args,
        args("verus-mutants run --manifest-path . --planted-only -p a --jobs 2 --timeout 30")
    );
}

/// `-p`/`--package` is read wherever it stands (also as `--package=NAME`), so a sharded run lists
/// only its packages.
#[test]
fn mutate_shard_reads_packages_after_unknown_arguments() {
    let CargoAction::MutateShard { list, run, .. } = plan(&args(
        "coral mutate --shard 0/2 --timeout 30 -p coral-spec --package=coral-rules",
    ))
    .unwrap() else {
        panic!("--shard plans a sharded run")
    };
    assert_eq!(
        list.args,
        args("verus-mutants list --manifest-path . --planted-only --json -p coral-spec -p coral-rules")
    );
    assert_eq!(
        run.args,
        args("verus-mutants run --manifest-path . --planted-only -p coral-spec -p coral-rules --timeout 30")
    );
}

/// mutate's own options are read wherever they stand, also after an argument it passes through.
#[test]
fn mutate_reads_its_options_after_unknown_arguments() {
    assert_eq!(
        invocations("coral mutate --timeout 30 --changed origin/main")[0].args,
        args(
            "verus-mutants run --manifest-path . --planted-only --in-diff origin/main --timeout 30"
        )
    );
    assert_eq!(
        invocations("coral mutate -pcoral-spec")[0].args,
        args("verus-mutants run --manifest-path . --planted-only -p coral-spec")
    );
    assert_eq!(
        invocations("coral mutate --timeout 30 -pcoral-spec --jobs=4")[0].args,
        args("verus-mutants run --manifest-path . --planted-only -p coral-spec --jobs 4 --timeout 30")
    );
    let CargoAction::MutateShard { shard, of, .. } =
        plan(&args("coral mutate --timeout 30 --shard 1/2")).unwrap()
    else {
        panic!("--shard after an unknown argument still shards")
    };
    assert_eq!((shard, of), (1, 2));
    // The conflict checks see the options wherever they stand.
    assert!(usage("coral mutate --timeout 30 --all --changed x").contains("cannot be used with"));
    assert!(usage("coral mutate --timeout 30 --shard 0/2 --list").contains("cannot be used with"));
    assert!(usage("coral mutate --timeout 30 --shard 2/2").contains("expected K/N"));
    assert!(usage("coral mutate --timeout 30 --changed")
        .contains("a value is required for '--changed <REF>'"));
}

#[test]
fn functions_finds_bodies_methods_and_verus_items() {
    let src = r##"
// fn commented() {}
verus! {
impl<B: Backend> Device<B, Loaded> {
    pub fn issue<'a>(&'a mut self, s: &str) -> u8
        requires s@.len() > 0,
    {
        let _ = "fn in a string {";
        let _ = r#"raw } string"#;
        let _ = '{';
        0
    }
}
trait T {
    fn decl(&self);
    fn provided(&self) {}
}
impl<X> T for Wrap<X> where X: Copy {
    fn decl(&self) {}
}
fn free(f: impl Fn(u8)) -> impl Iterator<Item = u8> {
    std::iter::empty()
}
fn clauses(x: u8) -> (r: Result<u8, ()>)
    ensures
        r matches Ok(f) ==> { &&& f == x },
        x > 0 ==> { true }
{
    Ok(x)
}
} // verus!
"##;
    let got: Vec<(String, Option<String>, usize, usize)> = crate::functions::functions(src)
        .into_iter()
        .map(|f| (f.name, f.qualified, f.start, f.end))
        .collect();
    let q = |s: &str| Some(s.to_string());
    assert_eq!(
        got,
        [
            ("issue".to_string(), q("Device::issue"), 5, 12),
            ("provided".to_string(), q("T::provided"), 16, 16),
            ("decl".to_string(), q("Wrap::decl"), 19, 19),
            ("free".to_string(), None, 21, 23),
            ("clauses".to_string(), None, 24, 30),
        ]
    );
}

#[test]
fn cost_plans_one_package_at_the_given_seeds() {
    match plan(&args(
        "coral --workspace w cost -p my-crate --seeds 1,2 --top 5 -- --rlimit 50",
    )) {
        Ok(CargoAction::Cost(o)) => {
            assert_eq!(
                o,
                cost::CostOpts {
                    manifest: "w/Cargo.toml".to_string(),
                    package: "my-crate".to_string(),
                    seeds: vec![1, 2],
                    top: 5,
                    verus_args: vec!["--rlimit".to_string(), "50".to_string()],
                    target_dir: None,
                    base: None,
                    explained: None,
                }
            );
        }
        other => panic!("planned {other:?}"),
    }
    match plan(&args("coral cost -p x")) {
        Ok(CargoAction::Cost(o)) => {
            assert_eq!(
                (o.seeds, o.top, o.manifest),
                (vec![0, 1, 2, 3], 20, "Cargo.toml".into())
            )
        }
        other => panic!("planned {other:?}"),
    }
    assert!(usage("coral cost -p x -- --smt-option smt.random_seed=7").contains("use --seeds"));
    match plan(&args(
        "coral cost -p x --base origin/main --explained split",
    )) {
        Ok(CargoAction::Cost(o)) => {
            assert_eq!(
                (o.base.as_deref(), o.explained.as_deref()),
                (Some("origin/main"), Some("split"))
            )
        }
        other => panic!("planned {other:?}"),
    }
    assert!(
        !usage("coral cost -p x --explained why").is_empty(),
        "--explained needs --base"
    );
}

/// `--listed FILE` stands for the listing of a sharded run and of its plan (also after an unknown
/// option), never reaches verus-mutants, and goes with nothing that lists by itself.
#[test]
fn a_list_made_before_needs_a_shard_or_the_plan() {
    let line = "coral mutate --all --planted-profile premerge --shard 0/2 --listed /l.json";
    let CargoAction::MutateShard { run, listed, .. } = plan(&args(line)).unwrap() else {
        panic!("--shard plans a sharded run")
    };
    assert_eq!(listed.as_deref(), Some("/l.json"));
    assert!(
        !run.args
            .iter()
            .any(|a| a.contains("listed") || a.contains("l.json")),
        "{:?}",
        run.args
    );
    let CargoAction::MutateShardPlan { listed, .. } =
        plan(&args("coral mutate --shard-plan --listed /l.json")).unwrap()
    else {
        panic!("--shard-plan plans the shards")
    };
    assert_eq!(listed.as_deref(), Some("/l.json"));
    for refused in [
        "coral mutate --listed /l.json",
        "coral mutate --all --x --listed /l.json",
        "coral mutate --shard 0/2 -p coral-spec --listed /l.json",
        "coral mutate --shard 0/2 --listed",
    ] {
        assert!(plan(&args(refused)).is_err(), "{refused}");
    }
}

/// Thirty that could share one Verus run are three pieces of at most twelve, and a shard that holds
/// more than one of them asks each in a command of its own: the tool would join them again. A
/// package is verified clean by the first command alone, and the one asked alone goes with it.
#[test]
fn a_run_of_many_is_cut() {
    let c = ControlCosts::parse("budget 100\nsetup 10\npiece 5\ndefault 20 10\n").unwrap();
    let items: Vec<String> = (10..40)
        .map(|n| format!(r#"{{"id":"PF-a.mut-{n}","turn":1}}"#))
        .collect();
    let list = format!(r#"[{},{{"id":"PF-a.mut-alone"}}]"#, items.join(","));
    let plan = shard_plan(&list, 1, &c).unwrap();
    // The clean code beside the one asked alone 20 + 10; three runs of 5 + 13.
    assert_eq!((plan.pieces[0], plan.load[0]), (4, 94.0), "{plan:?}");
    let ids = shard_ids(&list, 0, 1, &c).unwrap();
    let package_of = control_packages(&list).unwrap();
    let commands = split_shared(
        &list,
        shard_commands(&ids, &package_of, &plan.baselines(0), &c),
    )
    .unwrap();
    assert_eq!(
        commands
            .iter()
            .map(|x| (x.ids.len(), x.first))
            .collect::<Vec<_>>(),
        [(13, true), (12, false), (6, false)]
    );
    let mut asked: Vec<String> = commands.iter().flat_map(|x| x.ids.clone()).collect();
    asked.sort();
    assert_eq!(asked, ids, "each once");
    // Few of them, and those that the table asks apart, stay as they are.
    let few = shard_commands(&ids[..12], &package_of, &Default::default(), &c);
    assert_eq!(split_shared(&list, few.clone()).unwrap(), few);
    let apart = vec![ShardCommand {
        ids,
        first: false,
        apart: true,
    }];
    assert_eq!(split_shared(&list, apart.clone()).unwrap(), apart);
}

/// `--only FILE` goes with `--listed` alone, reaches the plan and the shard, and never
/// verus-mutants.
#[test]
fn the_asked_ones_need_the_list_they_are_of() {
    let line =
        "coral mutate --all --planted-profile premerge --shard 0/2 --listed /l.json --only /o.json";
    let CargoAction::MutateShard { run, only, .. } = plan(&args(line)).unwrap() else {
        panic!("--shard plans a sharded run")
    };
    assert_eq!(only.as_deref(), Some("/o.json"));
    assert!(
        !run.args
            .iter()
            .any(|a| a.contains("only") && a != "--planted-only" || a.contains("o.json")),
        "{run:?}"
    );
    let CargoAction::MutateShardPlan { only, .. } = plan(&args(
        "coral mutate --shard-plan --listed /l.json --only /o.json",
    ))
    .unwrap() else {
        panic!("--shard-plan plans the shards")
    };
    assert_eq!(only.as_deref(), Some("/o.json"));
    for refused in [
        "coral mutate --shard-plan --only /o.json",
        "coral mutate --all --shard 0/2 --only /o.json",
    ] {
        assert!(plan(&args(refused)).is_err(), "{refused}");
    }
}

/// Of seven controls four are asked. `a` was verified clean before, so its pieces take the build
/// alone and no shard verifies it; `big` is owed that, and has it alone in a shard. With `alone`
/// each control has a shard of its own, those of a shared run too.
#[test]
fn only_the_asked_ones_are_planned_and_a_package_seen_clean_is_not_verified_again() {
    let list = r#"[{"id":"PF-a.mut-1","package":"a"},{"id":"PF-a.mut-2","package":"a","turn":1},{"id":"PF-a.mut-3","package":"a","turn":1},
        {"id":"PF-a.mut-4","package":"a","turn":1},{"id":"PF-big.mut-1","package":"big"},{"id":"PF-big.mut-2","package":"big"},{"id":"PF-c.mut-1","package":"c"}]"#;
    let c =
        ControlCosts::parse("budget 100\nsetup 10\npiece 5\ndefault 20 5\na 50 10\nbig 200 30\n")
            .unwrap();
    let asks = |alone: bool| {
        format!(
            r#"{{"head":"x","left":[{{"id":"PF-a.mut-1","s":1,"cut":true}},{{"id":"PF-a.mut-2"}},{{"id":"PF-a.mut-3"}},{{"id":"PF-big.mut-2"}}],"clean":{{"big":200}},"alone":{alone}}}"#
        )
    };
    let (kept, costs) = only(list, &asks(false), &c).unwrap();
    assert_eq!(control_count(&kept).unwrap(), 4);
    let of = shard_count(&kept, &costs).unwrap();
    let plan = shard_plan(&kept, of, &costs).unwrap();
    assert_eq!(
        plan.baseline_of.keys().collect::<Vec<_>>(),
        ["big"],
        "{plan:?}"
    );
    // big's clean code 200; big's control 5 + 30; a's run of two 5 + 13 beside a's own 5 + 10.
    assert_eq!((of, &plan.load), (3, &vec![210.0, 45.0, 43.0]), "{plan:?}");
    assert_eq!(plan.shard_of["PF-a.mut-2"], plan.shard_of["PF-a.mut-3"]);
    assert!(
        shares(&kept, &["PF-a.mut-2".to_string()]).unwrap(),
        "the list keeps what it says of a control"
    );

    // Asked apart, a's two that could share a run are two pieces, each beside others as the budget
    // has room, and their command shares none.
    let apart = asks(false).replace(r#""alone":false"#, r#""alone":false,"apart":true"#);
    let (kept, costs) = only(list, &apart, &c).unwrap();
    let plan = shard_plan(&kept, shard_count(&kept, &costs).unwrap(), &costs).unwrap();
    assert_eq!(
        (plan.pieces.iter().sum::<usize>(), plan.baseline_of.len()),
        (5, 1),
        "{plan:?}"
    );
    let two = ["PF-a.mut-2".to_string(), "PF-a.mut-3".to_string()];
    let commands = shard_commands(
        &two,
        &control_packages(&kept).unwrap(),
        &Default::default(),
        &costs,
    );
    assert!(commands.iter().all(|command| command.apart), "{commands:?}");

    let (kept, costs) = only(list, &asks(true), &c).unwrap();
    let of = shard_count(&kept, &costs).unwrap();
    let plan = shard_plan(&kept, of, &costs).unwrap();
    assert_eq!(of, 5, "four controls and big's clean code: {plan:?}");
    let ids = control_packages(&kept).unwrap();
    for k in 0..of {
        let mine = shard_ids(&kept, k, of, &costs).unwrap();
        assert_eq!(mine.len() + plan.baselines(k).len(), 1, "{plan:?}");
        for command in shard_commands(&mine, &ids, &plan.baselines(k), &costs) {
            assert!(command.apart && !command.first, "{command:?}");
        }
    }
    assert!(shard_cover(&kept, of, &(0..of).collect::<Vec<_>>(), &costs).is_ok());
}

/// The shards of the named controls come first and none is left out; a name that the list has not
/// changes nothing.
#[test]
fn the_shards_of_the_named_ones_begin_first() {
    let list = r#"[{"id":"PF-a.mut-1","package":"a"},{"id":"PF-b.mut-1","package":"b"},{"id":"PF-c.mut-1","package":"c"},{"id":"PF-d.mut-1","package":"d"}]"#;
    let c = ControlCosts::parse("budget 60\nsetup 10\npiece 5\ndefault 40 9\n").unwrap();
    let of = shard_count(list, &c).unwrap();
    let plan = shard_plan(list, of, &c).unwrap();
    assert_eq!(
        (of, plan.shard_of["PF-b.mut-1"], plan.shard_of["PF-d.mut-1"]),
        (4, 1, 3),
        "{plan:?}"
    );
    let asked = |ids: &str| format!(r#"{{"left":[{ids}],"clean":{{}},"alone":false}}"#);
    let order = |ids: &str| first(list, of, &asked(ids), &c).unwrap();
    assert_eq!(
        order(r#"{"id":"PF-d.mut-1"},{"id":"PF-b.mut-1"},{"id":"PF-z.mut-9"}"#),
        [1, 3, 0, 2]
    );
    assert_eq!(order(""), [0, 1, 2, 3]);
    assert!(shard_cover(list, of, &order(r#"{"id":"PF-c.mut-1"}"#), &c).is_ok());
    assert!(first(list, of, "{}", &c).is_err());
    for refused in [
        "coral mutate --shard-plan --first /f.json",
        "coral mutate --shard 0/2 --listed /l.json --first /f.json",
    ] {
        assert!(super::plan(&args(refused)).is_err(), "{refused}");
    }
    let CargoAction::MutateShardPlan { first, .. } = super::plan(&args(
        "coral mutate --shard-plan --listed /l.json --first /f.json",
    ))
    .unwrap() else {
        panic!("--shard-plan plans the shards")
    };
    assert_eq!(first.as_deref(), Some("/f.json"));
}

#[test]
fn an_asked_one_that_the_list_has_not_is_refused() {
    let list = r#"[{"id":"PF-a.mut-1","package":"a"},{"id":"PF-b.mut-1","package":"b"}]"#;
    let c = costs();
    for (asked, why) in [
        (r#"{"left":[],"clean":{},"alone":false}"#, "0 controls"),
        (
            r#"{"left":[{"id":"PF-a.mut-1"},{"id":"PF-a.mut-9"}],"clean":{},"alone":false}"#,
            "PF-a.mut-9",
        ),
        (
            r#"{"left":[{"id":"PF-a.mut-1"}],"clean":{"b":3},"alone":false}"#,
            "b is owed its clean verification",
        ),
        (r#"{"left":[{"id":"PF-a.mut-1"}]}"#, "missing field"),
    ] {
        let e = only(list, asked, &c).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
    assert!(only(
        list,
        r#"{"left":[{"id":"PF-a.mut-1"}],"clean":{"a":3},"alone":false}"#,
        &c
    )
    .is_ok());
}

/// A list of another commit is refused by the control's name: one that is not in it would be in no
/// shard.
#[test]
fn a_list_made_before_is_this_commits() {
    let list = r#"[{"id":"PF-a.mut-one","package":"a"},{"id":"PF-a.mut-two","package":"a"}]"#;
    let here = |names: &[&str]| -> Vec<String> {
        names.iter().map(|n| format!("PF-a.mut-{n}.toml")).collect()
    };
    assert_eq!(listed_here(list, &here(&["two", "one"])), Ok(()));
    let new = listed_here(list, &here(&["one", "two", "three"])).unwrap_err();
    assert!(
        new.contains("not in it: [PF-a.mut-three]; in it alone: []"),
        "{new}"
    );
    let gone = listed_here(list, &here(&["one"])).unwrap_err();
    assert!(
        gone.contains("not in it: []; in it alone: [PF-a.mut-two]"),
        "{gone}"
    );
    let twice = r#"[{"id":"PF-a.mut-one"},{"id":"PF-a.mut-one"}]"#;
    assert!(listed_here(twice, &here(&["one"])).is_err());
    assert!(listed_here("[]", &[]).is_err(), "an empty list is no list");
    assert!(listed_here("", &here(&["one"])).is_err());
}
