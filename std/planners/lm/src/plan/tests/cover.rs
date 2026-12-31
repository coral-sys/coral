//! The catalog decides how many steps a need lists, and what a kernel computes stays within what
//! its entry says.
use super::*;
use coral_plan_schema::data::RegisteredSpecWire;
use coral_plan_schema::select::ClosestEntry;

/// [`made_up`] for `N` operations on the one device of a plan.
fn of<const N: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    made_up::<N>(&NeedWire {
        part: PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 0,
            count: 1,
        },
        ..need.clone()
    })
}

/// A kernel of two lookups whose contract also computes the node after them.
fn one_more(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = of::<2>(need)?;
    let next = NodeIdWire {
        base: NodeIxWire(need.ops[1].node.base.0 + 1),
        sub: 0,
    };
    b.binding.body_nodes.push(next);
    b.contract.body.push(b.contract.body[1].clone());
    Ok(b)
}

/// The plans on one device for `len` lookups in a row, from kernels given with the number of steps
/// that they cover; and the lookups.
fn chain(
    len: usize,
    kernels: &[(&str, usize, Build)],
) -> (Result<Plans, BuildError>, Vec<NodeIxWire>) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let row = g.op_index(ANGLES, &[8], Kind::Continuous).expect("row");
    let mut last = g.node(leaf, &[], 8).expect("leaf");
    let mut lookups = vec![];
    for _ in 0..len {
        last = g.node(row, &[(last, Reach::Now)], 8).expect("node");
        lookups.push(last);
    }
    let entries = kernels
        .iter()
        .map(|(id, covers, build)| kernel(id, ANGLES, 1, *covers, *build))
        .collect();
    (on_one_from(&g, entries), lookups)
}

const ONE: (&str, usize, Build) = ("t/one", 1, of::<1>);
const LONG: (&str, usize, Build) = ("t/seventeen", 17, of::<17>);
const LONGER: (&str, usize, Build) = ("t/sixty-four", 64, of::<64>);

/// A kernel of many steps is found, however many there are, and the steps after it get their own.
#[test]
fn a_kernel_of_any_number_of_steps_is_found() {
    for (id, covers, build) in [LONG, LONGER] {
        let (plans, _) = chain(covers + 1, &[ONE, (id, covers, build)]);
        assert_eq!(plans.expect("plans").plans[0].kernels, [id, "t/one"]);
    }
}

/// Control: a contract that computes a third step though its entry says two. The refusal names the
/// entry, whether or not another entry covers more.
#[test]
fn a_kernel_that_computes_more_than_its_entry_says_is_refused() {
    let more: (&str, usize, Build) = ("t/two", 2, one_more);
    for kernels in [vec![ONE, more], vec![ONE, more, LONG]] {
        let (plans, lookups) = chain(3, &kernels);
        let refused = BuildError::BeyondCover {
            entry: "t/two".into(),
            node: lookups[2].0,
            covers: 2,
        };
        assert_eq!(plans.err(), Some(refused));
    }
}

/// Where no entry covers a step, the refusal names the step's node and the entry that comes
/// closest, with the number of steps that it takes and why it takes no more: here three of its
/// seventeen. With an empty catalog the need lists only the first step, and there is no closest
/// entry.
#[test]
fn a_step_that_no_kernel_covers_is_named_with_the_closest_entry() {
    let differs = vec![format!(
        "op: the entry goes on with {ANGLES:?}, and no such node follows"
    )];
    let three = ClosestEntry {
        entry: "t/seventeen".into(),
        matched_ops: 3,
        total_ops: 17,
        differs,
    };
    for (kernels, want) in [(vec![], None), (vec![LONG], Some(three))] {
        let (plans, lookups) = chain(3, &kernels);
        let Some(BuildError::Select {
            class: 0,
            at: 0,
            error: SelectError::Uncovered(what),
            closest,
        }) = plans.err()
        else {
            panic!("a plan, or another refusal")
        };
        assert_eq!(
            (what.node, what.op.as_str(), closest),
            ((lookups[0].0, 0), ANGLES, want)
        );
    }
}

/// **An entry over all ranks that fails after its first step is named with the steps that it takes
/// and what differs there.** It comes before an entry that differs from the first step on and after
/// one that takes more, wherever they stand in the catalog.
#[test]
fn an_entry_over_all_ranks_is_named_with_the_step_at_which_it_fails() {
    let spec = RegisteredSpecWire {
        id: ANGLES.into(),
        attributes: vec![8],
    };
    let policy = PolicyWire {
        ops: vec![spec],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let step = |i| NeedOpWire {
        node: NodeIdWire {
            base: NodeIxWire(i),
            sub: 0,
        },
        mode: OpModeWire::Compute,
        steps: StepsWire::All,
        inputs: vec![],
        op: 0,
        len: 8,
    };
    let need = NeedWire {
        policy: &policy,
        leaves: &[],
        target: "toy:1".into(),
        ops: (0..3).map(step).collect(),
        bucket: BatchBucketWire {
            requests: 1,
            tokens: 1,
        },
        max_picked_tokens: 1,
        item: ItemFormWire::Row,
        part: PartNeedWire::AllRanks { count: 2 },
        second_state_layout: None,
        state_layout: None,
        params: vec![],
        rank: 0,
        device: 1,
        ranks: vec![1, 2],
    };
    // An entry of the need's three steps over both ranks that gathers at step `k` and at every
    // later one.
    let fails_at = |id: &str, k: usize| {
        let mut e = kernel(id, ANGLES, 1, 3, of::<3>);
        e.covers.parts = vec![PartPatternWire::AllRanks { count: 2 }];
        e.covers.ops[k..]
            .iter_mut()
            .for_each(|op| op.mode = OpModeWire::Gather);
        e
    };
    let mut far = fails_at("t/far", 0);
    far.covers.ops[0].steps = StepsWire::Emitting;
    let named = |entries: &[&KernelEntryWire]| {
        let entries = entries.iter().map(|e| (*e).clone()).collect();
        closest(
            &KernelCatalogWire {
                entries,
                ..Default::default()
            },
            &need,
        )
        .expect("each begins with the operator")
    };
    let differs = vec!["mode: Compute is asked for, and the entry has Gather".to_string()];
    let (one, two) = (fails_at("t/one", 1), fails_at("t/two", 2));
    let want = |id: &str, takes| ClosestEntry {
        entry: id.into(),
        matched_ops: takes,
        total_ops: 3,
        differs: differs.clone(),
    };
    for entries in [[&one, &far], [&far, &one]] {
        assert_eq!(named(&entries), want("t/one", 1));
    }
    for entries in [[&one, &two], [&two, &one]] {
        assert_eq!(named(&entries), want("t/two", 2));
    }
    assert_eq!(named(&[&far]).differs.len(), 2);
}

/// **A kernel for every step does not cover a node that is wanted only for the output steps, and
/// the message that a user reads says so.** Here a prompt goes in token by token, so its tokens
/// before the last give no output. Everything else is as the node needs it. A kernel for another
/// operator is not named.
#[test]
fn a_kernel_for_every_step_is_named_where_the_output_steps_are_asked_for() {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let row = g.op_index(ANGLES, &[8], Kind::Continuous).expect("row");
    let word = g.node(leaf, &[], 8).expect("leaf");
    let logits = g.node(row, &[(word, Reach::Now)], 8).expect("node");
    g.emitting = vec![logits];
    let word_by_word = Target {
        silent_steps: true,
        ..toy(vec![1])
    };
    let refused = |entries| {
        on_card(&g, entries, &|_| None, &word_by_word)
            .err()
            .expect("no kernel covers it")
    };
    let other = kernel("t/other", ops::MATMUL, 1, 1, of::<1>);
    let said = format!(
        "{:?}",
        refused(vec![other.clone(), kernel("t/one", ANGLES, 1, 1, of::<1>)])
    );
    println!("{said}");
    for part in [
        "mode: Compute, steps: Emitting }",
        r#"closest: Some(ClosestEntry { entry: "t/one", matched_ops: 0, total_ops: 1, "#,
        r#"differs: ["steps: Emitting is asked for, and the entry has All"] })"#,
    ] {
        assert!(said.contains(part), "no {part}: {said}");
    }
    assert!(format!("{:?}", refused(vec![other])).contains("closest: None"));
}
