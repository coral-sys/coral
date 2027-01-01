//! Kernels that compute a value and store it in the same launch, and kernels whose nodes touch two
//! stores.
use super::*;
use crate::plan::frame::{Home, PoolRegion, PoolUnits};

const MAKE: &str = "t/make";
const OTHER: &str = "t/other";
const READER: &str = "t/reader";
const LAST_OF_ALL: &str = "t/last";

/// The parameters that count the pages of the first, the second and the third store.
const PAGES_OF: [ParamIxWire; 3] = [ParamIxWire(0), ParamIxWire(5), ParamIxWire(6)];

/// A node made from the client's input for each of `kept`, a node `o` that is not kept, a reader of
/// all of these, and a last node that reads `o` and the reader. So `o` is computed after the kept
/// values, and these are stored after `o`, right before the reader.
fn graph(kept: &[&str]) -> (ModelGraph, Vec<NodeIxWire>) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let mut node = |op: &str, inputs: &[(NodeIxWire, Reach)]| {
        let op_ix = g.op_index(op, &[8], Kind::Continuous).expect("row");
        g.node(op_ix, inputs, 8).expect("node")
    };
    let made: Vec<_> = kept.iter().map(|op| node(op, &[(x, Reach::Now)])).collect();
    let o = node(ANGLES, &[(x, Reach::Now)]);
    let mut reads = vec![(o, Reach::Now)];
    reads.extend(made.iter().map(|n| (*n, Reach::Prefix)));
    let reader = node(READER, &reads);
    node(LAST_OF_ALL, &[(o, Reach::Now), (reader, Reach::Now)]);
    (g, [made, vec![o, reader]].concat())
}

/// A kernel for the first `N` steps of a need. It computes the nodes, and stores what a step says
/// to store, whether it computed the value or a kernel before it did. If it stores nothing, it
/// leaves the last value.
fn made<const N: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let steps = &need.ops[..N];
    let num = |c: i64| AffineWire {
        linear: lin(c),
        words: vec![],
    };
    let view = |buffer: usize| {
        let linear = LinearWire {
            constant: 0,
            terms: vec![(4, VarWire::Dim(2))],
            stride_terms: vec![],
        };
        let offset = AffineWire {
            linear,
            words: vec![],
        };
        let cells = vec![CellWire {
            buffer: BufferIxWire(buffer as u64),
            offset,
            width: 4,
        }];
        let bounds = vec![lin(1), lin(1), lin(8)];
        ViewWire {
            rank: 3,
            bounds,
            guards: vec![],
            write_units: cells.clone(),
            cells,
            codec: 0,
            lane: lin(0),
        }
    };
    let made: Vec<&NeedOpWire> = steps
        .iter()
        .filter(|o| o.mode == OpModeWire::Compute)
        .collect();
    let mut ports: Vec<NodeIdWire> = vec![];
    let mut source = |node: &NodeIdWire| match made.iter().position(|o| o.node == *node) {
        Some(at) => OperandWire::Body(at as u64),
        None => {
            let at = ports.iter().position(|n| n == node).unwrap_or_else(|| {
                ports.push(node.clone());
                ports.len() - 1
            });
            OperandWire::Input(at as u64)
        }
    };
    let body: Vec<BodyNodeWire> = made
        .iter()
        .map(|o| BodyNodeWire {
            op: o.op,
            args: o.inputs.iter().map(&mut source).collect(),
            len: num(8),
        })
        .collect();
    let mut leaves: Vec<_> = steps
        .iter()
        .filter(|o| matches!(o.mode, OpModeWire::Store(_)))
        .map(|o| o.node.clone())
        .collect();
    if leaves.is_empty() {
        leaves.extend(made.last().map(|o| o.node.clone()));
    }
    let from: Vec<OperandWire> = leaves.iter().map(source).collect();
    let element = LinearWire {
        constant: 0,
        terms: vec![(1, VarWire::Dim(2))],
        stride_terms: vec![],
    };
    let key = |node: &NodeIdWire| TargetWire {
        node: node.clone(),
        group: num(0),
        index: num(0),
        element: AffineWire {
            linear: element.clone(),
            words: vec![],
        },
        pin: None,
    };
    let role = |buffer: usize| BufferRoleWire {
        buffer: BufferIxWire(buffer as u64),
        role: format!("b{buffer}"),
        bytes: Some(32),
        scratch: false,
        rank: Some(need.rank),
        persistent: false,
    };
    let launch = LaunchWire {
        kernel: 0,
        rank: need.rank,
        device: need.device,
        digest: vec![N as u8; 32],
        grid: vec![],
        block: vec![],
        peer: None,
        args: vec![],
        comm: None,
    };
    let read = |i: usize| ViewWire {
        write_units: vec![],
        ..view(i)
    };
    let port = |i: usize| PortWire {
        view: read(i),
        members: num(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let output = |(i, source): (usize, OperandWire)| OutputWire {
        view: read(ports.len() + i),
        source,
        live: vec![],
        pin: None,
    };
    Ok(BuiltWire {
        origin: None,
        run_first: None,
        contract: ContractWire {
            inputs: (0..ports.len()).map(port).collect(),
            outputs: from.into_iter().enumerate().map(output).collect(),
            events: vec![EventWire {
                launches: vec![launch],
                preds: vec![],
                reads: (0..ports.len()).map(read).collect(),
                writes: (0..leaves.len()).map(|i| view(ports.len() + i)).collect(),
                int_pre: vec![],
                int_post: vec![],
            }],
            items: num(1),
            body,
        },
        binding: BindingWire {
            body_nodes: made.iter().map(|o| o.node.clone()).collect(),
            item_group: num(0),
            item_index: num(0),
            inputs: ports.iter().map(key).collect(),
            outputs: leaves.iter().map(key).collect(),
        },
        buffers: (0..ports.len() + leaves.len()).map(role).collect(),
    })
}

const COMPUTE: OpModeWire = OpModeWire::Compute;
const KEEP: OpModeWire = OpModeWire::Store(1);

/// The entry `id` that covers these steps in a row.
fn entry(id: &str, steps: &[(&str, OpModeWire)], build: Build) -> KernelEntryWire {
    let one = kernel(id, "", 1, 1, build);
    let pattern = |(op, mode): &(&str, OpModeWire)| OpPatternWire {
        mode: *mode,
        op: (*op).into(),
        ..one.covers.ops[0].clone()
    };
    KernelEntryWire {
        covers: CoversWire {
            ops: steps.iter().map(pattern).collect(),
            ..one.covers.clone()
        },
        ..one
    }
}

/// A kernel for each step of [`graph`] alone, named after the step's operator, with "keep" in front
/// for one that stores the value.
fn each_alone() -> Vec<KernelEntryWire> {
    let mut all: Vec<_> = [MAKE, OTHER, ANGLES, READER, LAST_OF_ALL]
        .map(|op| entry(op, &[(op, COMPUTE)], made::<1>))
        .into();
    all.extend([MAKE, OTHER].map(|op| entry(&format!("keep {op}"), &[(op, KEEP)], made::<1>)));
    all
}

/// [`toy`] with a store of pages for each of `pages`, each store with one region. The pages of the
/// first have 64 bytes, those of the second 128, and so on.
fn paged(pages: &[i64]) -> Target {
    let region = |(store, units): (u64, &ParamIxWire)| PoolRegion {
        store,
        cells_per_unit: 2,
        unit_bytes: 64 * (store + 1),
        units: PoolUnits::Pages(*units),
        steps_read: None,
        stated: true,
    };
    Target {
        pool: Pool {
            regions: (0..).zip(&PAGES_OF[..pages.len()]).map(region).collect(),
            once: false,
        },
        pages: pages.iter().map(|n| (*n, *n)).collect(),
        ..toy(vec![1])
    }
}

/// The kernels chosen for the plan of [`graph`] over one store, from [`each_alone`] and `more`.
fn chosen(kept: &[&str], more: Vec<KernelEntryWire>) -> Result<Vec<String>, BuildError> {
    let (g, _) = graph(kept);
    let plans = on_card(
        &g,
        [each_alone(), more].concat(),
        &|_| Some(0),
        &paged(&[8]),
    )?;
    Ok(plans.plans[0].kernels.clone())
}

/// **If a kernel computes and stores a value, the store moves up to it.** Without such a kernel the
/// walk stays as it is: the value is stored right before its reader.
#[test]
fn a_store_goes_up_to_its_node_for_a_kernel_that_keeps() {
    let both = entry("both", &[(MAKE, COMPUTE), (MAKE, KEEP)], made::<2>);
    assert_eq!(
        chosen(&[MAKE], vec![both]),
        Ok(["both", ANGLES, READER, LAST_OF_ALL]
            .map(String::from)
            .to_vec())
    );
    let stays = [MAKE, ANGLES, "keep t/make", READER, LAST_OF_ALL]
        .map(String::from)
        .to_vec();
    assert_eq!(chosen(&[MAKE], vec![]), Ok(stays));
}

/// A value that is stored where it is made lies in its store alone, and no buffer of the frame
/// holds it a second time. Control: without such a kernel one does.
#[test]
fn a_value_kept_at_once_has_no_second_place() {
    let (g, named) = graph(&[MAKE]);
    let places = |more: Vec<KernelEntryWire>| {
        let p = on_card(
            &g,
            [each_alone(), more].concat(),
            &|_| Some(0),
            &paged(&[8]),
        )
        .expect("plans");
        let homes = &p.plans[0].homes;
        let value = homes
            .iter()
            .filter(|(_, h, _)| matches!(h, Home::Value(n, _) if *n == named[0].0))
            .count();
        (value, homes.iter().any(|(_, h, _)| *h == Home::Pool(0)))
    };
    assert_eq!(
        places(vec![entry(
            "both",
            &[(MAKE, COMPUTE), (MAKE, KEEP)],
            made::<2>
        )]),
        (0, true)
    );
    assert_eq!(places(vec![]), (1, true));
}

/// Control: a kernel that covers as many steps in the walk as it stands is preferred, and nothing
/// moves.
#[test]
fn a_kernel_of_as_many_steps_as_they_stand_comes_first() {
    let both = entry("both", &[(MAKE, COMPUTE), (MAKE, KEEP)], made::<2>);
    let side = entry(
        "side by side",
        &[(MAKE, COMPUTE), (OTHER, COMPUTE)],
        made::<2>,
    );
    let kept = [MAKE, OTHER];
    let got = chosen(&kept, vec![both, side.clone()]);
    // This only asks which kernel is chosen: `made` leaves the last of the two values and not the
    // other.
    assert_eq!(got.map(|k| k[0].clone()), Ok("side by side".to_string()));
    let pair = entry("pair", &[(MAKE, KEEP), (OTHER, KEEP)], made::<2>);
    let want = [MAKE, OTHER, ANGLES, "pair", READER, LAST_OF_ALL]
        .map(String::from)
        .to_vec();
    assert_eq!(
        chosen(&kept, vec![pair]),
        Ok(want),
        "two values that one kernel keeps stay side by side"
    );
}

/// Of two kept values, the one whose kernel stores it moves up, and the other stays right before
/// the reader.
#[test]
fn the_store_of_another_node_stays() {
    let both = entry("both", &[(MAKE, COMPUTE), (MAKE, KEEP)], made::<2>);
    let want = ["both", OTHER, ANGLES, "keep t/other", READER, LAST_OF_ALL]
        .map(String::from)
        .to_vec();
    assert_eq!(chosen(&[MAKE, OTHER], vec![both]), Ok(want));
    // A kernel that makes and stores both takes both, in the order of the walk.
    let all = [
        (MAKE, COMPUTE),
        (OTHER, COMPUTE),
        (MAKE, KEEP),
        (OTHER, KEEP),
    ];
    let want = ["all", ANGLES, READER, LAST_OF_ALL]
        .map(String::from)
        .to_vec();
    assert_eq!(
        chosen(&[MAKE, OTHER], vec![entry("all", &all, made::<4>)]),
        Ok(want)
    );
    // The kernel takes the second of the two alone: the store of the first stays where it was.
    let second = entry("both", &[(OTHER, COMPUTE), (OTHER, KEEP)], made::<2>);
    let want = [MAKE, "both", ANGLES, "keep t/make", READER, LAST_OF_ALL]
        .map(String::from)
        .to_vec();
    assert_eq!(chosen(&[MAKE, OTHER], vec![second]), Ok(want));
}

/// Two kernels that would take equally many steps in this way are refused by name, as they are
/// anywhere else.
#[test]
fn two_kernels_that_make_and_keep_the_same_are_refused() {
    let both = |id| entry(id, &[(MAKE, COMPUTE), (MAKE, KEEP)], made::<2>);
    let error = SelectError::Ambiguous {
        ops: 2,
        entries: vec!["a".into(), "b".into()],
    };
    let want = BuildError::Select {
        class: 0,
        at: 0,
        error,
        closest: None,
    };
    assert_eq!(chosen(&[MAKE], vec![both("b"), both("a")]), Err(want));
}

/// [`made`] for one step, by a kernel that expects to be told of the two stores of [`two_stores`].
fn built_with_two_stores(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let of = |s: Option<StateShapeWire>| s.map(|s| (s.store, s.unit_stride_bytes, s.layer));
    if (of(need.state_layout), of(need.second_state_layout))
        != (Some((0, 64, 0)), Some((1, 128, 0)))
    {
        return Err("told of other layouts");
    }
    if [need.param("pages"), need.param("pages_2")] != [Some(PAGES_OF[0]), Some(PAGES_OF[1])] {
        return Err("told of other pages");
    }
    made::<1>(need)
}

/// `built` with one more table, of this role, and a fact about the pages that parameter `counts`
/// counts.
fn speaks_of(
    built: Result<BuiltWire, &'static str>,
    role: &str,
    counts: ParamIxWire,
) -> Result<BuiltWire, &'static str> {
    let mut b = built?;
    let buffer = BufferIxWire(b.buffers.len() as u64);
    b.buffers.push(BufferRoleWire {
        buffer,
        role: role.into(),
        persistent: true,
        ..b.buffers[0].clone()
    });
    let word = WordWire {
        buffer,
        index: lin(0),
        kind: WordKindWire::I32,
    };
    let linear = LinearWire {
        constant: -1,
        terms: vec![(1, VarWire::Param(counts))],
        stride_terms: vec![],
    };
    let conclusion = AffineWire {
        linear,
        words: vec![(-1, word)],
    };
    b.contract.events[0].int_pre.push(AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    });
    Ok(b)
}

/// Why there is no plan of [`graph`] over a store for each of `kept`, where the reader and the last
/// node use the first store and `change` replaces the kernel of its name. None of these kernels
/// finds its pages by a table, so a plan for which every kernel was accepted ends at [`TAKEN`].
fn two_stores(kept: &[&str], change: KernelEntryWire) -> Option<BuildError> {
    let (g, named) = graph(kept);
    let mut entries = each_alone();
    entries.retain(|e| e.id != change.id);
    entries.push(change);
    // A need lists as many steps as the longest kernel covers. This one covers two steps that never
    // follow each other, so each need lists the next step as well.
    entries.push(entry(
        "not here",
        &[(LAST_OF_ALL, COMPUTE), (MAKE, COMPUTE)],
        made::<2>,
    ));
    let region = |n: NodeIxWire| {
        named[..kept.len()]
            .iter()
            .zip(0..)
            .find(|(k, _)| **k == n)
            .map_or(0, |(_, r)| r)
    };
    on_card(
        &g,
        entries,
        &|n| Some(region(n)),
        &paged(&vec![8; kept.len()]),
    )
    .err()
}

/// The refusal that comes after every kernel was accepted, for a model with two stores and no
/// table.
const TAKEN: Option<BuildError> = Some(BuildError::StoreWithoutTable { store: 0 });

/// **A kernel that reads two stores is told of both**: their layouts and the parameters of their
/// pages. It may name both parameters and a table of each.
#[test]
fn a_kernel_of_two_stores_is_told_of_both() {
    let kept = [MAKE, OTHER];
    assert_eq!(
        two_stores(
            &kept,
            entry(READER, &[(READER, COMPUTE)], built_with_two_stores)
        ),
        TAKEN
    );
    let second: Build = |need| speaks_of(built_with_two_stores(need), "table_2", PAGES_OF[1]);
    assert_eq!(
        two_stores(&kept, entry(READER, &[(READER, COMPUTE)], second)),
        TAKEN
    );
    // Control: a kernel of the last node is told of neither.
    let why = two_stores(
        &kept,
        entry(
            LAST_OF_ALL,
            &[(LAST_OF_ALL, COMPUTE)],
            built_with_two_stores,
        ),
    );
    assert!(
        matches!(&why, Some(BuildError::Select { error: SelectError::NotBuilt(id, _), .. }) if id == LAST_OF_ALL),
        "{why:?}"
    );
}

/// Planted: a table of a second store in the kernel of a node that touches only one, although the
/// need also lists the next step, which touches the other; and a fact on the pages of the store
/// that is not its own.
#[test]
fn a_second_store_that_is_not_there_is_refused() {
    let kept = [MAKE, OTHER];
    let id = "keep t/make";
    let table: Build = |need| speaks_of(made::<1>(need), "table_2", PAGES_OF[0]);
    let refused = BuildError::NoSecondStore {
        entry: id.into(),
        role: "table_2".into(),
    };
    assert_eq!(
        two_stores(&kept, entry(id, &[(MAKE, KEEP)], table)),
        Some(refused)
    );
    let counts: Build = |need| match need.param("pages_2") {
        None if need.ops.len() == 2 => speaks_of(made::<1>(need), "table", PAGES_OF[1]),
        _ => Err("told of what follows, or that is not listed"),
    };
    let refused = BuildError::OtherPages {
        entry: id.into(),
        param: PAGES_OF[1].0,
    };
    assert_eq!(
        two_stores(&kept, entry(id, &[(MAKE, KEEP)], counts)),
        Some(refused)
    );
    // Control: its own table and its own pages.
    let own: Build = |need| speaks_of(made::<1>(need), "table", PAGES_OF[0]);
    assert_eq!(two_stores(&kept, entry(id, &[(MAKE, KEEP)], own)), TAKEN);
}

/// **A step without a region counts as one of store 0, whose names have no suffix**, so another
/// store that it reads is told as the second. A kernel whose own store holds states is told of no
/// second one, and gets the parameter of the pages as every other kernel does. Control: the same
/// reader with its own region in the pages of store 0 is told of both.
#[test]
fn what_a_kernel_is_told_goes_by_its_first_steps_store() {
    /// What [`READER`]'s kernel expects.
    fn told<const STATE: bool, const SECOND: bool>(
        need: &NeedWire<'_>,
    ) -> Result<BuiltWire, &'static str> {
        let second = need
            .second_state_layout
            .map(|s| (s.store, s.unit_stride_bytes));
        if need.state_layout.is_some() != STATE || second != SECOND.then_some((1, 128)) {
            return Err("told of other layouts");
        }
        let pages = [need.param("pages"), need.param("pages_2")];
        if pages != [Some(PAGES_OF[0]), SECOND.then_some(PAGES_OF[1])] {
            return Err("told of other pages");
        }
        made::<1>(need)
    }
    let (g, named) = graph(&[MAKE, OTHER]);
    let recurrent_states = {
        let mut t = paged(&[8, 8]);
        t.pool.regions[0].units = PoolUnits::Fixed(4);
        t
    };
    // Whether the reader's kernel refuses what it is told.
    let refused = |build: Build, own: Option<u64>, t: &Target| {
        let region = |n: NodeIxWire| match named.iter().position(|m| *m == n) {
            Some(at @ (0 | 1)) => Some(at as u64),
            Some(3) => own,
            _ => None,
        };
        let mut entries = each_alone();
        entries.retain(|e| e.id != READER);
        entries.push(entry(READER, &[(READER, COMPUTE)], build));
        let why = on_card(&g, entries, &region, t).err();
        matches!(why, Some(BuildError::Select { error: SelectError::NotBuilt(id, _), .. }) if id == READER)
    };
    let two = paged(&[8, 8]);
    assert!(
        !refused(told::<true, true>, Some(0), &two) && !refused(told::<false, true>, None, &two)
    );
    assert!(!refused(told::<true, false>, Some(0), &recurrent_states));
    assert!(
        refused(told::<true, true>, Some(0), &recurrent_states)
            && refused(told::<false, false>, None, &two)
    );
}

/// **A kernel whose first step has no region is told of the store of its next step that has one**,
/// and names its tables by that. Here it computes the reader, which has no region, and then the
/// last node, which has one. Control: if neither has a region, its first store is number 0, whose
/// name its table has, and the store that the reader reads its value from is the second.
#[test]
fn a_kernel_is_told_of_the_first_store_among_its_steps() {
    fn told<const STATE: bool>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        let of = |s: Option<StateShapeWire>| s.map(|s| (s.store, s.unit_stride_bytes));
        let one = Some((1, 64));
        if [of(need.state_layout), of(need.second_state_layout)]
            != if STATE { [one, None] } else { [None, one] }
        {
            return Err("told of another store");
        }
        let mut b = made::<2>(need)?;
        let buffer = BufferIxWire(b.buffers.len() as u64);
        b.buffers.push(BufferRoleWire {
            buffer,
            role: "table".into(),
            persistent: true,
            ..b.buffers[0].clone()
        });
        Ok(b)
    }
    let (g, named) = graph(&[MAKE]);
    // The only region belongs to store 1.
    let mut one = paged(&[8]);
    one.pool.regions[0].store = 1;
    let tables = |last_has_one: bool, build: Build| {
        let last = NodeIxWire(named[2].0 + 1);
        let region = |n: NodeIxWire| (n == named[0] || last_has_one && n == last).then_some(0);
        let kernel = entry(
            "reader and last",
            &[(READER, COMPUTE), (LAST_OF_ALL, COMPUTE)],
            build,
        );
        let plans = on_card(&g, [each_alone(), vec![kernel]].concat(), &region, &one)?;
        let homes = plans.plans[0].homes.iter();
        let shared = homes.filter_map(|(_, h, _)| {
            if let Home::Shared(s) = h {
                Some(s.clone())
            } else {
                None
            }
        });
        Ok(shared
            .filter(|s| s.starts_with("table"))
            .collect::<Vec<_>>())
    };
    assert_eq!(tables(true, told::<true>), Ok(vec!["table.1".to_string()]));
    assert_eq!(tables(false, told::<false>), Ok(vec!["table".to_string()]));
    for (has, build) in [
        (true, told::<false> as Build),
        (false, told::<true> as Build),
    ] {
        let why = tables(has, build);
        assert!(
            matches!(
                &why,
                Err(BuildError::Select {
                    error: SelectError::NotBuilt(..),
                    ..
                })
            ),
            "{why:?}"
        );
    }
}

/// **A kernel is told of the stores of what it covers, and not of the store of a later step** that
/// the need lists too. A node without a region that reads nothing kept stands right before the
/// store of another node, whose region belongs to a store of its own.
#[test]
fn a_kernel_is_not_told_of_the_store_of_what_follows() {
    fn built_with_no_store(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        if need.ops.len() != 2 {
            return Err("what follows is not listed");
        }
        if need.state_layout.is_some()
            || need.second_state_layout.is_some()
            || need.param("pages") != Some(PAGES_OF[0])
        {
            return Err("told of the store of what follows");
        }
        made::<1>(need)
    }
    let (g, named) = graph(&[MAKE]);
    // The only region belongs to store 1, and that store's parameter counts its pages.
    let mut one = paged(&[8]);
    one.pool.regions[0].store = 1;
    one.pool.regions[0].units = PoolUnits::Pages(PAGES_OF[1]);
    let refused = |own: Option<u64>| {
        let region = |n: NodeIxWire| {
            if n == named[0] {
                Some(0)
            } else {
                own.filter(|_| n == named[1])
            }
        };
        let mut entries = each_alone();
        entries.retain(|e| e.id != ANGLES);
        entries.push(entry(ANGLES, &[(ANGLES, COMPUTE)], built_with_no_store));
        // The longest kernel covers two steps, so a need lists two.
        entries.push(entry(
            "not here",
            &[(LAST_OF_ALL, COMPUTE), (MAKE, COMPUTE)],
            made::<2>,
        ));
        let why = on_card(&g, entries, &region, &one).err();
        matches!(why, Some(BuildError::Select { error: SelectError::NotBuilt(id, _), .. }) if id == ANGLES)
    };
    assert!(!refused(None));
    // Control: with a region of its own, the same node is told of it.
    assert!(refused(Some(0)));
}

/// A kernel whose nodes touch three stores is refused with their numbers.
#[test]
fn a_third_store_is_refused() {
    let refused = BuildError::ManyStores {
        entry: READER.into(),
        stores: vec![0, 1, 2],
    };
    let mut kept = vec![MAKE, OTHER];
    let reader = || entry(READER, &[(READER, COMPUTE)], made::<1>);
    assert_eq!(two_stores(&kept, reader()), TAKEN);
    kept.push(OTHER);
    assert_eq!(two_stores(&kept, reader()), Some(refused));
}
