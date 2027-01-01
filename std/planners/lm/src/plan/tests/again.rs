//! A value that a unit computed only for itself is computed again by a later unit of the same
//! device that reads it.
use super::*;

const BOTH: &str = "t/both";

/// Two devices: a lookup `a`; a lookup `b` of it; `b` through a product and a rotation by halves,
/// and a product over the halves to a sum `o`; and `e`, which reads `a` and `o`.
fn reads_a_twice() -> (ModelGraph, [NodeIxWire; 3]) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let weights = [0, 1].map(|i| {
        let row = g
            .op_index(ops::WEIGHT, &[i, 64], Kind::Weight)
            .expect("row");
        g.node(row, &[], 64).expect("leaf")
    });
    let mut node = |op: &str, words: &[u64], inputs: &[NodeIxWire]| {
        let row = g.op_index(op, words, Kind::Continuous).expect("row");
        g.node(
            row,
            &inputs.iter().map(|n| (*n, Reach::Now)).collect::<Vec<_>>(),
            8,
        )
        .expect("node")
    };
    let square = [1, 8, 8, 0];
    let a = node(ANGLES, &[8], &[x]);
    let b = node(ANGLES, &[8], &[a]);
    let q = node(ops::MATMUL, &square, &[b, weights[0]]);
    let t = node(TURN, &[2, 4], &[q, b]);
    let o = node(ops::MATMUL, &square, &[t, weights[1]]);
    let e = node(BOTH, &[8], &[a, o]);
    (g, [a, b, e])
}

/// A kernel for the operators `ops`, for a step of one row.
fn entry(id: &str, ops: &[&str], part: PartPatternWire, build: Build) -> KernelEntryWire {
    let words = |op: &str| match op {
        ops::MATMUL => 4,
        ops::ADD => 3,
        TURN => 2,
        _ => 1,
    };
    let covered = |op: &&str| OpPatternWire {
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        op: (*op).into(),
        words: vec![WordRuleWire::Any; words(op)],
        len: WordRuleWire::Any,
    };
    KernelEntryWire {
        id: id.into(),
        covers: CoversWire {
            target: "toy:1".into(),
            ops: ops.iter().map(covered).collect(),
            buckets: vec![BatchBucketWire {
                requests: 1,
                tokens: 1,
            }],
            items: vec![ItemFormWire::Row],
            parts: vec![part],
            followed_by: None,
        },
        build: coral_plan_schema::kernel::KernelBuild::Whole(build),
    }
}

/// The plans of `g` for `t`, which has two devices, with the operators divided as `how` says.
fn on_two(
    mut g: ModelGraph,
    how: &[DeviceOpSplit],
    entries: Vec<KernelEntryWire>,
    t: &Target,
) -> Result<Plans, BuildError> {
    let split = halves::split(&mut g, how, 2).expect("a split");
    let catalog = KernelCatalogWire {
        entries,
        ..Default::default()
    };
    let g1 = GraphWire {
        nodes: vec![],
        kinds: g.kinds(),
        laws: vec![],
        parts: split.parts.clone(),
        stages: vec![],
        lens: vec![],
        hist: HistoryWire {
            pad: None,
            padded: vec![],
        },
    };
    let policy = PolicyWire {
        ops: g.registered_specs(),
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let steps = split.steps(&g).expect("steps");
    let cert = split.cert(g.nodes.len());
    build(
        PlanLayout {
            own_rows: crate::plan::OwnRows::default(),
            whole_arrays: false,
            order: vec![],
            graph: &g,
            reference_graph: g1,
            policy,
            leaves: vec![],
            steps,
            cert,
            layer_of: &|_| None,
            weight_file_formats: std::collections::BTreeMap::new(),
            laid: vec![],
        },
        &catalog,
        t,
    )
}

/// The plans of [`reads_a_twice`] from the kernels of its products and the kernels `more`, each
/// given with the operators that it covers.
fn plans_with(more: &[(&str, &[&str], Build)]) -> (Result<Plans, BuildError>, [NodeIxWire; 3]) {
    let (g, named) = reads_a_twice();
    let how = [
        DeviceOpSplit::unsplit(ANGLES),
        DeviceOpSplit::dense(TURN, &[0], &[0]),
        DeviceOpSplit::unsplit(BOTH),
    ];
    let half = |axis| PartPatternWire::Split { axis, count: 2 };
    let mut entries = vec![
        entry(
            "t/half",
            &[ops::MATMUL],
            half(AxisWire::Output),
            made_up::<1>,
        ),
        entry("t/turn", &[TURN], half(AxisWire::Output), made_up::<1>),
        entry(
            "t/product",
            &[ops::MATMUL],
            half(AxisWire::Reduction),
            made_up::<1>,
        ),
        entry("t/join", &[ops::ADD], PartPatternWire::Whole, made_up::<1>),
    ];
    entries.extend(
        more.iter()
            .map(|(id, ops, build)| entry(id, ops, PartPatternWire::Copy { count: 2 }, *build)),
    );
    (on_two(g, &how, entries, &toy(vec![1, 2])), named)
}

/// The nodes that the units of plan 0 compute, for only those units that compute `a`, `b` or `e`.
fn made(d: &DeploymentWire, of: [NodeIxWire; 3]) -> Vec<Vec<(u64, u64)>> {
    let bodies = d.plans[0].units.iter().map(|u| &u.binding.body_nodes);
    let ours = bodies.filter(|b| b.iter().any(|n| of.contains(&n.base)));
    ours.map(|b| b.iter().map(|n| (n.base.0, n.sub)).collect())
        .collect()
}

const FIRST: (&str, &[&str], Build) = ("t/first", &[ANGLES, ANGLES], made_up::<2>);

/// The first kernel stores `b` alone. The last one covers `a` and `e`, so it computes `a` once
/// more: copy 2 on the first device and 4 on the second. The certificate says that `b` reads the
/// first copy of its device and `e` the second.
#[test]
fn a_later_unit_computes_again_what_none_stored() {
    let (plans, of) = plans_with(&[FIRST, ("t/last", &[ANGLES, BOTH], made_up::<2>)]);
    let d = plans.expect("plans").deployment;
    let [a, b, e] = of.map(|n| n.0);
    let want = [
        vec![(a, 1), (b, 1)],
        vec![(a, 3), (b, 2)],
        vec![(a, 2), (e, 1)],
        vec![(a, 4), (e, 2)],
    ];
    assert_eq!(made(&d, of), want);
    let RewriteWire::Replicate { copies: 4, uses } = &d.cert[a as usize] else {
        panic!("{:?}", d.cert[a as usize])
    };
    let read = |by: u64, sub: u64| {
        uses.iter()
            .find(|u| (u.consumer.base.0, u.consumer.sub, u.input) == (by, sub, 0))
            .map(|u| u.copy)
    };
    assert_eq!(
        [read(b, 1), read(b, 2), read(e, 1), read(e, 2)],
        [Some(0), Some(2), Some(1), Some(3)]
    );
}

/// Where no kernel covers both, the value is computed again by a unit of its own, which stores it.
/// Control: without a kernel for that, the refusal names the value.
#[test]
fn a_value_that_none_stored_needs_a_kernel_again() {
    let alone: (&str, &[&str], Build) = ("t/both", &[BOTH], made_up::<1>);
    let (plans, of) = plans_with(&[FIRST, ("t/lookup", &[ANGLES], made_up::<1>), alone]);
    let d = plans.expect("plans").deployment;
    let [a, b, e] = of.map(|n| n.0);
    let want = [
        vec![(a, 1), (b, 1)],
        vec![(a, 3), (b, 2)],
        vec![(a, 2)],
        vec![(e, 1)],
        vec![(a, 4)],
        vec![(e, 2)],
    ];
    assert_eq!(made(&d, of), want);
    let (plans, _) = plans_with(&[FIRST, alone]);
    let Some(BuildError::Select {
        error: SelectError::Uncovered(what),
        ..
    }) = plans.err()
    else {
        panic!("a plan, or another refusal")
    };
    assert_eq!((what.node.0, what.op.as_str()), (a, ANGLES));
}

/// A made-up kernel that passes on its device's copy of a value and computes nothing.
fn hands_on(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = made_up::<1>(need)?;
    b.contract.body.clear();
    b.binding.inputs[0].node = b.binding.body_nodes.remove(0);
    for o in &mut b.contract.outputs {
        o.source = OperandWire::Input(0);
    }
    Ok(b)
}

/// **No name in a plan stands for a copy that no unit of its device makes**, in a class for prompts
/// that has a unit which only gathers a value: that unit names the value as its output without
/// computing it, and the copy keeps its number. All classes share one table of copies, so a wrong
/// number in one class makes the plans of every class wrong.
#[test]
fn a_gathered_value_keeps_the_number_of_its_copy() {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let [lookup, both] =
        [ANGLES, BOTH].map(|op| g.op_index(op, &[8], Kind::Continuous).expect("row"));
    let x = g.node(leaf, &[], 8).expect("leaf");
    let a = g.node(lookup, &[(x, Reach::Now)], 8).expect("node");
    let e = g.node(both, &[(a, Reach::Now)], 8).expect("node");
    g.emitting.push(e);
    // One class of one request with one row, which emits; and one of one request with two rows, one
    // of which emits.
    let classes = [1, 2].map(|steps| BatchBucketWire {
        requests: 1,
        tokens: steps,
    });
    let on = |mut k: KernelEntryWire, mode, steps, bucket: &[BatchBucketWire]| {
        (
            k.covers.ops[0].mode,
            k.covers.ops[0].steps,
            k.covers.buckets,
        ) = (mode, steps, bucket.to_vec());
        k
    };
    let copy =
        |id: &str, op: &str, build| entry(id, &[op], PartPatternWire::Copy { count: 2 }, build);
    let entries = vec![
        on(
            copy("t/lookup", ANGLES, made_up::<1>),
            OpModeWire::Compute,
            StepsWire::All,
            &classes,
        ),
        on(
            copy("t/gather", ANGLES, hands_on),
            OpModeWire::Gather,
            StepsWire::All,
            &classes[1..],
        ),
        on(
            copy("t/both", BOTH, made_up::<1>),
            OpModeWire::Compute,
            StepsWire::All,
            &classes[..1],
        ),
        on(
            copy("t/picked", BOTH, made_up::<1>),
            OpModeWire::Compute,
            StepsWire::Emitting,
            &classes[1..],
        ),
    ];
    let t = Target {
        classes: classes.to_vec(),
        ..toy(vec![1, 2])
    };
    let how = [ANGLES, BOTH].map(DeviceOpSplit::unsplit);
    let plans = on_two(g, &how, entries, &t).expect("plans");
    // The units of one device, then those of the other.
    let chosen: Vec<_> = plans.plans[..2].iter().map(|p| p.kernels.clone()).collect();
    assert_eq!(
        chosen,
        [
            ["t/lookup", "t/both"].repeat(2),
            ["t/lookup", "t/gather", "t/picked"].repeat(2)
        ]
    );

    let d = plans.deployment;
    for (q, plan) in d.plans[..2].iter().enumerate() {
        for card in [0, 1] {
            let units = || {
                plan.units
                    .iter()
                    .filter(|u| u.stream.0 == card)
                    .map(|u| &u.binding)
            };
            let of_a = |n: &&NodeIdWire| n.base == a;
            let made: Vec<u64> = units()
                .flat_map(|b| &b.body_nodes)
                .filter(of_a)
                .map(|n| n.sub)
                .collect();
            let named = units()
                .flat_map(|b| b.inputs.iter().chain(&b.outputs))
                .map(|t| &t.node)
                .filter(of_a);
            let nobodys: Vec<u64> = named
                .map(|n| n.sub)
                .filter(|sub| !made.contains(sub))
                .collect();
            assert!(
                nobodys.is_empty(),
                "plan {q}, card {card}: copies {made:?} are made, and {nobodys:?} are named"
            );
        }
    }
    let RewriteWire::Replicate { copies: 2, uses } = &d.cert[a.0 as usize] else {
        panic!("{:?}", d.cert[a.0 as usize])
    };
    let read = |sub| {
        uses.iter()
            .find(|u| (u.consumer.base, u.consumer.sub) == (e, sub))
            .map(|u| u.copy)
    };
    assert_eq!([read(1), read(2)], [Some(0), Some(1)]);
}
