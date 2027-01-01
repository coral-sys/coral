//! What [`split`] makes of small graphs, and what it and [`plans_on_gpus`] refuse. What it makes of
//! a served model is tested with the kernels, in `tests/plans`.
use super::*;
use crate::plan::one_card::tests::{on, two_layers};
use crate::plan::one_card::{target, StepsKept};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::halves::{
    AddedProduct, ExpertWords, ExpertWeightLayout, ExpertMatrixLayout, LaidOperator, RowSections,
};
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};

const NOW: Reach = Reach::Now;

/// A graph over one input of 8 numbers and three weights of 64, and its nodes.
fn small() -> (ModelGraph, NodeIxWire, [NodeIxWire; 3]) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let weights = [0, 1, 2].map(|i| {
        let op_ix = g
            .op_index(ops::WEIGHT, &[i, 64], Kind::Weight)
            .expect("row");
        g.node(op_ix, &[], 64).expect("leaf")
    });
    (g, x, weights)
}

/// A node of `op` with these words over `inputs`, 8 numbers wide.
fn add(g: &mut ModelGraph, op: &str, words: &[u64], inputs: &[(NodeIxWire, Reach)]) -> NodeIxWire {
    let op_ix = g.op_index(op, words, Kind::Continuous).expect("row");
    g.node(op_ix, inputs, 8).expect("node")
}

/// Lines for the operators of these graphs that are not products: rotation and attention are cut by
/// heads, the gate by columns.
const HALVES: [DeviceOpSplit; 5] = [
    DeviceOpSplit::unsplit(ops::LOOKUP),
    DeviceOpSplit::unsplit(ops::ADD),
    DeviceOpSplit::dense(ops::ROTATE, &[0], &[1]),
    DeviceOpSplit::dense(ops::ATTENTION, &[0, 1, 2], &[1, 2]),
    DeviceOpSplit::dense(ops::GATED_SILU, &[0, 1], &[0]),
];

const SQUARE: [u64; 4] = [1, 8, 8, 0];
const NORM: &str = "t/norm-by-heads";
const LINES: [DeviceOpSplit; 2] = [
    DeviceOpSplit::dense(NORM, &[0], &[0]),
    DeviceOpSplit::dense(ops::ADD, &[], &[]),
];

/// An operator is halved after a product and whole after a sum over both GPUs. Its second input is
/// read whole.
#[test]
fn an_operator_is_halved_only_where_its_input_arrives_in_halves() {
    let (mut g, x, [a, b, w]) = small();
    let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    let by_heads = add(&mut g, NORM, &[2, 4], &[(q, NOW), (w, NOW)]);
    let o = add(&mut g, ops::MATMUL, &SQUARE, &[(by_heads, NOW), (b, NOW)]);
    let behind = add(&mut g, NORM, &[2, 4], &[(o, NOW), (w, NOW)]);
    let s = split(&mut g, &LINES, 2).expect("a split");
    assert_eq!(
        s.nodes,
        [
            (q, AxisWire::Output),
            (by_heads, AxisWire::Output),
            (o, AxisWire::Reduction)
        ]
    );
    let part = s.row(&g, by_heads).expect("a row");
    assert_eq!(g.ops[part.ops[0] as usize].attributes, [1, 4]);
    assert!(
        part.in_slices[0].is_some() && part.in_slices[1].is_none(),
        "the weight is read whole"
    );
    let steps = s.steps(&g).expect("steps");
    let of = |n| {
        steps
            .iter()
            .filter(move |x| x.item == Item::Compute(n))
            .collect::<Vec<_>>()
    };
    // A half reads the half of the product on its own GPU, and the whole weight.
    let halves = of(by_heads);
    assert_eq!(
        halves.iter().map(|x| x.inputs[0]).collect::<Vec<_>>(),
        [Src::Node(q, 1), Src::Node(q, 2)]
    );
    assert!(halves
        .iter()
        .all(|x| x.inputs[1] == Src::Node(w, 0) && x.len == 4));
    // The product cut by reduction is added over both GPUs, and each GPU computes all of what reads
    // the sum.
    assert_eq!(of(o).iter().filter(|x| x.joint).count(), 1);
    let copies = of(behind);
    assert!(copies
        .iter()
        .all(|x| matches!(x.part, PartNeedWire::Copy { .. }) && x.inputs[0] == Src::Node(o, 0)));
    assert_eq!(copies.len(), 2);
}

/// **A table that is also a product's matrix lies in halves**: each GPU looks the token up in the
/// part that its half of the product reads, and the two rows are added. By the same line, a table
/// that no product reads stays whole on each GPU. If the line names no input to cut, the first
/// look-up reads the whole table too.
#[test]
fn a_look_up_reads_the_part_of_the_table_that_the_product_reads() {
    let made = |line: DeviceOpSplit, words: &[u64], product: &[u64]| {
        let (mut g, x, [table, angles, _]) = small();
        let row = add(&mut g, ops::LOOKUP, words, &[(x, NOW), (table, NOW)]);
        let turned = add(&mut g, ops::LOOKUP, words, &[(x, NOW), (angles, NOW)]);
        // A look-up that nobody reads stays as it is.
        let unread = add(&mut g, ops::LOOKUP, words, &[(x, NOW), (table, NOW)]);
        let sum = add(&mut g, ops::ADD, &[8, 2, 0], &[(row, NOW), (turned, NOW)]);
        let head = add(&mut g, ops::MATMUL, product, &[(sum, NOW), (table, NOW)]);
        let s = split(&mut g, &[line, LINES[1]], 2)?;
        Ok::<_, String>((g, s, [row, turned, sum, head, table, unread]))
    };
    let by_rows = DeviceOpSplit::dense(ops::LOOKUP, &[1], &[]);
    let (g, s, [row, turned, sum, head, table, unread]) =
        made(by_rows, &[1, 8, 8], &SQUARE).expect("a split");
    assert_eq!(
        s.nodes,
        [(row, AxisWire::Reduction), (head, AxisWire::Output)]
    );
    let part = s.row(&g, row).expect("a row");
    let words = |op: u64| {
        (
            &g.ops[op as usize].id[..],
            &g.ops[op as usize].attributes[..],
        )
    };
    let parts: Vec<_> = part.ops.iter().map(|op| words(*op)).collect();
    assert_eq!(
        parts,
        [
            (ops::LOOKUP_ROWS, &[1, 4, 8, 0][..]),
            (ops::LOOKUP_ROWS, &[1, 4, 8, 4][..])
        ]
    );
    assert_eq!(words(part.combine), (ops::ADD, &[8, 2, 0][..]));
    assert_eq!(
        part.in_slices,
        [None, s.row(&g, head).expect("a row").in_slices[1].clone()],
        "one cut for both"
    );
    let steps = s.steps(&g).expect("steps");
    let whole =
        |x: &&WalkStep| x.item != Item::Compute(unread) && x.inputs.contains(&Src::Node(table, 0));
    assert_eq!(
        steps.iter().find(whole),
        None,
        "nobody else reads the whole table"
    );
    let of = |n| {
        steps
            .iter()
            .filter(move |x| x.item == Item::Compute(n))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        of(row).iter().map(|x| x.joint).collect::<Vec<_>>(),
        [false, false, true]
    );
    assert!([turned, sum].iter().all(|n| of(*n)
        .iter()
        .all(|x| matches!(x.part, PartNeedWire::Copy { .. }))));

    let (_, s, [_, _, _, head, ..]) =
        made(DeviceOpSplit::unsplit(ops::LOOKUP), &[1, 8, 8], &SQUARE).expect("a split");
    assert_eq!(s.nodes, [(head, AxisWire::Output)]);
    let other = made(by_rows, &[1, 16, 4], &SQUARE).err();
    assert_eq!(
        other.as_deref(),
        Some("node 4 (coral/lookup): the product reads 8 rows of 8 numbers, and the table has 16 of 4")
    );
}

/// A line may name another law, for its own operator alone. It may do so for the product too, whose
/// splits need no line. What the first GPU alone computes is neither a split nor a copy: it is one
/// step, whole.
#[test]
fn a_line_names_its_law_and_what_the_first_card_computes() {
    let (g, x, [a, b, w]) = small();
    let made = |lines: &[DeviceOpSplit]| {
        let mut g = g.clone();
        let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
        let n = add(&mut g, NORM, &[2, 4], &[(q, NOW), (w, NOW)]);
        let o = add(&mut g, ops::MATMUL, &SQUARE, &[(n, NOW), (b, NOW)]);
        let s = split(&mut g, lines, 2).expect("a split");
        let steps = s.steps(&g).expect("steps");
        (
            s,
            steps
                .into_iter()
                .filter(|x| x.item.node() == n)
                .collect::<Vec<_>>(),
            [q, n, o],
        )
    };
    let (s, steps, [q, n, o]) = made(&[DeviceOpSplit {
        law: "t/law",
        ..LINES[0]
    }]);
    let laws = |s: &Split| s.laws.iter().map(|l| l.id.clone()).collect::<Vec<_>>();
    assert_eq!(laws(&s), [PARTITION, "t/law", PARTITION]);
    let product = DeviceOpSplit {
        law: "t/product",
        ..DeviceOpSplit::unsplit(ops::MATMUL)
    };
    assert_eq!(
        laws(&made(&[LINES[0], product]).0),
        ["t/product", PARTITION, "t/product"]
    );
    assert_eq!((steps.len(), s.first), (2, vec![]));
    let (s, steps, _) = made(&[DeviceOpSplit::first(NORM)]);
    // The product that only this operator reads is computed by the first GPU too, and not joined.
    assert_eq!(
        (s.first, s.nodes),
        (vec![q, n], vec![(o, AxisWire::Output)])
    );
    let of = |x: &WalkStep| (x.item, x.rank, x.joint, x.part, x.inputs[0]);
    let whole = PartNeedWire::Whole;
    let want = [(Item::Compute(n), 0, false, whole, Src::Copy(q, 0))];
    assert_eq!(steps.iter().map(of).collect::<Vec<_>>(), want);
}

/// Each refusal names the node, the operator and the reason. Control: without the fault the same
/// graph has a split.
#[test]
fn what_has_no_split_is_refused_by_its_node() {
    let refused = |fault: &dyn Fn(&mut ModelGraph, NodeIxWire, NodeIxWire)| {
        let (mut g, x, [a, _, _]) = small();
        let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
        fault(&mut g, q, x);
        split(&mut g, &LINES, 2).err()
    };
    assert_eq!(refused(&|_, _, _| ()), None);
    let says = |why: &str| Some(why.to_string());
    let unknown = refused(&|g, q, _| {
        add(g, "coral/expert-choice", &[8, 2], &[(q, NOW)]);
    });
    assert_eq!(
        unknown,
        says("node 5 (coral/expert-choice): the model does not say how several cards compute it")
    );
    let odd = refused(&|g, q, a| {
        add(g, NORM, &[1, 8], &[(q, NOW), (a, NOW)]);
    });
    assert_eq!(
        odd,
        says("node 5 (t/norm-by-heads): heads or columns: 1 has no 2 equal parts")
    );
    let state = refused(&|g, _, x| {
        add(
            g,
            NORM,
            &[2, 4],
            &[(NodeIxWire(5), Reach::Before), (x, NOW)],
        );
    });
    assert_eq!(
        state,
        says("node 5: a card holds its share of each state, and this one is not cut")
    );
    // A node may read the first GPU's choice, that of its own step and that of the step before.
    // Bringing the choice to the second GPU is not what this test is about.
    for reach in [NOW, Reach::Fed] {
        let read = refused(&|g, q, _| {
            let op_ix = g.op_index("t/choice", &[], Kind::Discrete).expect("row");
            let c = g.node(op_ix, &[(q, NOW)], 8).expect("node");
            let sum = add(g, ops::ADD, &[8, 2, 0], &[(c, NOW), (c, NOW)]);
            if reach == Reach::Fed {
                g.read_fed(sum, c).expect("an edge");
            }
        });
        assert_eq!(read, None, "{reach:?}");
    }
    let kept = refused(&|g, _, x| {
        let whole = add(g, ops::ADD, &[8, 2, 0], &[(x, NOW), (x, NOW)]);
        add(g, ops::ADD, &[8, 2, 0], &[(whole, Reach::Prefix), (x, NOW)]);
    });
    assert_eq!(
        kept,
        says("node 5: a card's page holds its share of each kept value, and this one is not cut")
    );
}

/// A choice that the next step reads is made by the first GPU and then gathered to both by one
/// joint step, after every other step. Control: if the next step does not read it, nothing is
/// gathered.
#[test]
fn a_choice_for_the_next_step_is_gathered_to_both_cards() {
    let steps = |fed: bool| {
        let (mut g, x, [a, _, _]) = small();
        let join = add(&mut g, ops::ADD, &[8, 2, 0], &[(x, NOW)]);
        let q = add(&mut g, ops::MATMUL, &SQUARE, &[(join, NOW), (a, NOW)]);
        let op_ix = g.op_index("t/choice", &[], Kind::Discrete).expect("row");
        let choice = g.node(op_ix, &[(q, NOW)], 8).expect("node");
        if fed {
            g.read_fed(join, choice).expect("a feed edge");
        }
        let steps = split(&mut g, &LINES, 2)
            .expect("a split")
            .steps(&g)
            .expect("steps");
        (choice, steps)
    };
    let (choice, with) = steps(true);
    let last = with.last().expect("a step");
    assert!(
        last.joint && last.item == Item::Gather(choice) && last.inputs == [Src::Node(choice, 0)]
    );
    let (_, without) = steps(false);
    assert_eq!(with.len(), without.len() + 1);
    assert!(without.iter().all(|s| !matches!(s.item, Item::Gather(_))));
}

/// **A choice that several GPUs share**: each GPU makes the partial choice that names it, from its
/// own copies of everything that only such choices read, even a product. What reads the partial
/// choices is one joint step, whose value each GPU reads. Controls: on one GPU nothing is copied
/// and nothing gathered; without the line the first GPU makes them all; a GPU that does not exist
/// is refused.
#[test]
fn each_card_makes_the_choice_that_names_it() {
    const PART: &str = "t/part-choice";
    const SHARED: [DeviceOpSplit; 2] = [
        DeviceOpSplit::unsplit(ops::ADD),
        DeviceOpSplit::on_card(PART, 1),
    ];
    let graph = |cards: [u64; 2]| {
        let (mut g, x, [a, ..]) = small();
        let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
        let query = add(&mut g, ops::ADD, &[8, 1, 0], &[(q, NOW)]);
        let mut choice = |id: &str, words: &[u64], inputs: &[(NodeIxWire, Reach)]| {
            let op_ix = g.op_index(id, words, Kind::Discrete).expect("row");
            g.node(op_ix, inputs, 8).expect("node")
        };
        let parts = cards.map(|card| choice(PART, &[8, card], &[(query, NOW)]));
        let last = choice("t/choice", &[8], &parts.map(|p| (p, NOW)));
        let read = add(&mut g, ops::ADD, &[8, 1, 0], &[(last, NOW)]);
        (g, [q, query], parts, last, read)
    };
    let (mut g, made_of, parts, last, read) = graph([0, 1]);
    let s = split(&mut g, &SHARED, 2).expect("a split");
    assert_eq!(
        (s.shared.as_slice(), s.first.len()),
        (&[(parts[0], 0), (parts[1], 1)][..], 0)
    );
    let steps = s.steps(&g).expect("steps");
    let said: Vec<_> = steps.iter().map(|x| (x.item, x.rank, x.joint)).collect();
    let on = |card: u64| {
        made_of
            .into_iter()
            .chain([parts[card as usize]])
            .map(move |n| (Item::Compute(n), card, false))
    };
    let wanted = on(0).chain(on(1)).chain([(Item::Compute(last), 0, true)]);
    assert_eq!(
        said,
        wanted
            .chain([0, 1].map(|card| (Item::Compute(read), card, false)))
            .collect::<Vec<_>>()
    );
    let of = |n: NodeIxWire| steps.iter().filter(move |x| x.item == Item::Compute(n));
    assert!(parts
        .iter()
        .all(|p| of(*p)
            .all(|x| x.part == PartNeedWire::Whole && x.inputs == [Src::Copy(made_of[1], 0)])));
    assert!(of(last).all(|x| x.inputs == parts.map(|p| Src::Node(p, 0))));
    assert!(of(read).all(|x| x.inputs == [Src::Copy(last, 0)]));
    assert!(of(made_of[0]).all(|x| matches!(x.part, PartNeedWire::Copy { count: 2, .. })));

    let (mut one, ..) = graph([0, 1]);
    let alone = split(&mut one, &SHARED, 1)
        .expect("one card")
        .steps(&one)
        .expect("steps");
    assert!(alone.iter().all(|x| x.rank == 0 && !x.joint), "{alone:?}");
    let (mut first, ..) = graph([0, 1]);
    let first = split(&mut first, &SHARED[..1], 2).expect("without the line");
    assert!(
        first.shared.is_empty() && first.first.len() == 5,
        "{:?}",
        first.first
    );
    let why = split(&mut graph([0, 2]).0, &SHARED, 2).err();
    assert_eq!(
        why.as_deref(),
        Some("node 7 (t/part-choice): word 1 names none of the 2 cards")
    );
    let (mut mixed, [_, query], [part, _], ..) = graph([0, 1]);
    let both = add(
        &mut mixed,
        ops::ADD,
        &[8, 2, 0],
        &[(part, NOW), (query, NOW)],
    );
    let why = split(&mut mixed, &SHARED, 2).err();
    let said = format!(
        "node {} (coral/add): it reads choices of single cards and another value",
        both.0
    );
    assert_eq!(why, Some(said));
}

/// A row that puts together several values of one GPU is made by that GPU, which reads its own
/// values and no copy. Of values of two GPUs all make the row together, and so they do of a single
/// value.
#[test]
fn values_of_one_card_are_joined_on_that_card() {
    const PART: &str = "t/part-scores";
    const LINES: [DeviceOpSplit; 2] = [
        DeviceOpSplit::unsplit(ops::ADD),
        DeviceOpSplit::on_card(PART, 1),
    ];
    let said = |owners: &[u64]| {
        let (mut g, x, _) = small();
        let parts: Vec<_> = (owners.iter().copied().zip(0..))
            .map(|(card, k)| (add(&mut g, PART, &[8, card, k], &[(x, NOW)]), NOW))
            .collect();
        let row = add(&mut g, ops::ADD, &[8, owners.len() as u64, 0], &parts);
        let steps = split(&mut g, &LINES, 2).expect("a split").steps(&g);
        let steps = steps.expect("steps");
        let mut of = steps.iter().filter(|s| s.item == Item::Compute(row));
        let (made, more) = (of.next().expect("made"), of.next());
        let own = parts.iter().map(|(p, _)| Src::Node(*p, 0));
        assert!(more.is_none() && made.inputs == own.collect::<Vec<_>>());
        (made.rank, made.joint)
    };
    assert_eq!(
        [&[1, 1][..], &[0, 0], &[0, 1], &[1, 1, 0], &[1]].map(said),
        [(1, false), (0, false), (0, true), (0, true), (0, true)]
    );
    // Two values of one GPU beside one that every GPU has a copy of.
    let (mut g, x, _) = small();
    let of_one = [0, 1].map(|k| (add(&mut g, PART, &[8, 1, k], &[(x, NOW)]), NOW));
    let all = add(&mut g, ops::ADD, &[8, 1, 0], &[(x, NOW)]);
    let inputs = [of_one[0], of_one[1], (all, NOW)];
    let row = add(&mut g, ops::ADD, &[8, 3, 0], &inputs);
    let why = format!(
        "node {} (coral/add): it reads choices of single cards and another value",
        row.0
    );
    assert_eq!(split(&mut g, &LINES, 2).err(), Some(why));
}

/// A gate with one input halved and the other not is refused, since a GPU would multiply parts that
/// do not match.
#[test]
fn an_operator_with_one_of_its_inputs_halved_is_refused() {
    let (mut g, x, [a, _, _]) = small();
    let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    add(&mut g, ops::GATED_SILU, &[8, 0], &[(q, NOW), (x, NOW)]);
    let why =
        "node 5 (coral/gated-silu): only some of the inputs that it takes in halves arrive so";
    assert_eq!(split(&mut g, &HALVES, 2).err().as_deref(), Some(why));
}

/// A line that leaves out an input that arrives in halves is refused, and the refusal names the
/// input: otherwise both GPUs would join it and compute the whole. Controls: with the complete line
/// the gate is split; and a line that says that the gate is never cut is followed, so its products
/// are whole on each GPU and nothing is joined.
#[test]
fn a_halved_input_that_the_line_leaves_out_is_refused() {
    let gate = |sliced: &'static [usize]| {
        let (mut g, x, [a, b, _]) = small();
        let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
        let up = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (b, NOW)]);
        add(&mut g, ops::GATED_SILU, &[8, 0], &[(q, NOW), (up, NOW)]);
        split(
            &mut g,
            &[DeviceOpSplit::dense(ops::GATED_SILU, sliced, &[0])],
            2,
        )
        .map(|s| s.nodes.len())
    };
    assert_eq!(gate(&[0, 1]), Ok(3));
    let left_out = |i| {
        let why = "arrives in halves, and the model's line does not say that a card reads its half";
        Err(format!("node 6 (coral/gated-silu): input {i} {why}"))
    };
    assert_eq!(gate(&[0]), left_out(1));
    assert_eq!(gate(&[]), Ok(0));
}

/// **A kept value is whole on each GPU if the lines say so**: here the keys and values of a small
/// model whose rotation and attention each GPU computes whole. Such a region is as large as on one
/// GPU; without whole values it has half the size. Refused: whole values that no line asks to keep,
/// and a region with one value whole and another cut.
#[test]
fn a_kept_value_stands_whole_where_the_lines_say_so() {
    // The model has one key head, so it can be split only if rotation and attention stay whole.
    let mut m = two_layers();
    let apart = |ids: &[&str], kept: bool| -> Vec<DeviceOpSplit> {
        let whole = |op| {
            if kept {
                DeviceOpSplit::unsplit(op).replicating_state()
            } else {
                DeviceOpSplit::unsplit(op)
            }
        };
        HALVES
            .iter()
            .map(|h| if ids.contains(&h.op) { whole(h.op) } else { *h })
            .chain([whole(ops::MATMUL)])
            .collect()
    };
    let both = [ops::ROTATE, ops::ATTENTION];
    let why = "a card's page holds its share of each kept value, and this one is not cut";
    let unasked = split(&mut m.graph.clone(), &apart(&both, false), 2).err();
    assert_eq!(
        unasked,
        Some(format!(
            "node {}: {why}",
            m.graph.nodes_read_over_steps()[0].0
        ))
    );
    let s = split(&mut m.graph.clone(), &apart(&both, true), 2).expect("a split");
    assert_eq!(s.whole, m.graph.nodes_read_over_steps());
    assert!(
        s.whole
            .iter()
            .all(|n| s.nodes.iter().all(|(cut, _)| cut != n)),
        "no card keeps a part"
    );
    // Each GPU keeps its own copy.
    let steps = s.steps(&m.graph).expect("steps");
    let stored: Vec<_> = steps
        .iter()
        .filter(|x| matches!(x.item, Item::Store(_)))
        .collect();
    assert_eq!(stored.len(), 2 * s.whole.len());
    assert!(stored
        .iter()
        .all(|x| matches!(x.node, Src::Copy(n, 0) if s.whole.contains(&n))));
    let lists = KernelCatalogWire {
        batch_buckets: vec![BatchBucketListWire {
            devices: 2,
            buckets: vec![BatchBucketWire {
                requests: 1,
                tokens: 1,
            }],
        }],
        ..Default::default()
    };
    let sizes = |m: &TokenModel, whole: &[NodeIxWire]| {
        let t = target(m, &lists, &on(vec![1, 2]), StepsKept::ONE_STEP, None, whole)?;
        Ok(t.pool
            .regions
            .iter()
            .map(|r| r.unit_bytes)
            .collect::<Vec<_>>())
    };
    assert_eq!(
        (sizes(&m, &s.whole), sizes(&m, &[])),
        (Ok(vec![1024; 2]), Ok(vec![512; 2]))
    );
    let mixed = "region 0: each card keeps one of its values whole, and a share of another";
    assert_eq!(
        sizes(&m, &s.whole[..1]),
        Err(BuildError::NoSplit(mixed.to_string()))
    );
    // A region of whole values needs no equal shares.
    m.regions.iter_mut().for_each(|r| r.cell_bytes += 1);
    assert!(sizes(&m, &s.whole).is_ok() && sizes(&m, &[]).is_err());
}

/// **A product whose readers are never cut is computed whole by every GPU**, such as the low-rank
/// query of a model whose second product is cut: nothing is joined, and the second product reads
/// the copies. The same holds for the operator that cuts the product's matrix out of a weight that
/// it shares with another matrix. Control: if the reader may be cut, the first product is cut.
#[test]
fn a_product_whose_readers_are_never_cut_is_not_cut() {
    let made = |norm: DeviceOpSplit, added: bool| {
        let (mut g, x, [a, b, w]) = small();
        let two = g
            .op_index(ops::WEIGHT, &[9, 128], Kind::Weight)
            .expect("row");
        let two = g.node(two, &[], 128).expect("leaf");
        let first = wide(&mut g, SLICE, &[1, 128, 64, 64], &[two], 64);
        let low = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (first, NOW)]);
        let other = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
        let normed = add(&mut g, NORM, &[4, 2], &[(low, NOW), (w, NOW)]);
        let beside = add(&mut g, NORM, &[4, 2], &[(other, NOW), (w, NOW)]);
        let high = add(&mut g, ops::MATMUL, &SQUARE, &[(normed, NOW), (b, NOW)]);
        if added {
            add(
                &mut g,
                ops::ADD,
                &[8, 3, 0],
                &[(high, NOW), (x, NOW), (beside, NOW)],
            );
        }
        let s = split(&mut g, &[norm, DeviceOpSplit::unsplit(ops::ADD)], 4).expect("a split");
        let steps = s.steps(&g).expect("steps");
        let joined: Vec<_> = steps
            .iter()
            .filter(|x| x.joint)
            .map(|x| x.item.node())
            .collect();
        let copy = |n: NodeIxWire| {
            steps
                .iter()
                .filter(|x| {
                    x.item == Item::Compute(n) && matches!(x.part, PartNeedWire::Copy { .. })
                })
                .count()
        };
        let cut = |n: NodeIxWire| s.nodes.iter().find(|(m, _)| *m == n).map(|(_, axis)| *axis);
        (
            [first, low, normed, high].map(cut),
            joined.contains(&high),
            [first, low].map(copy),
        )
    };
    let output = Some(AxisWire::Output);
    assert_eq!(
        made(DeviceOpSplit::unsplit(NORM), false),
        ([None, None, None, output], false, [4, 4])
    );
    // A product whose input arrives cut is a sum over the GPUs, even if its reader takes it whole.
    let cut = [output, output, output, Some(AxisWire::Reduction)];
    assert_eq!(
        made(DeviceOpSplit::dense(NORM, &[0], &[0]), false),
        (cut, false, [0, 0])
    );
}

/// **What only a choice needs is computed by the first GPU alone**, whole and not joined, however
/// many steps it takes: here the query of an index, a product that is rotated and rounded. Control:
/// every GPU computes what a later step reads.
#[test]
fn what_only_a_choice_needs_is_the_first_cards() {
    let of = |later: bool| {
        let (mut g, x, [a, b, w]) = small();
        let query = wide(&mut g, ops::MATMUL, &SQUARE, &[x, a], 8);
        let turned = wide(&mut g, NORM, &[4, 2], &[query, w], 8);
        let share = wide(&mut g, ops::MATMUL, &SQUARE, &[x, b], 8);
        let op_ix = g.op_index("t/choice", &[8], Kind::Discrete).expect("row");
        let entry = wide(&mut g, ops::ADD, &[8, 2, 1], &[x, x], 8);
        let reads = [
            (turned, NOW),
            (share, NOW),
            (entry, if later { Reach::Prefix } else { NOW }),
        ];
        let choice = g.node(op_ix, &reads, 8).expect("node");
        wide(&mut g, ops::ADD, &[8, 2, 0], &[choice, x], 8);
        let s = split(
            &mut g,
            &[
                DeviceOpSplit::dense(NORM, &[0], &[0]),
                DeviceOpSplit::unsplit(ops::ADD).replicating_state(),
            ],
            2,
        )
        .expect("a split");
        let joined = s
            .steps(&g)
            .expect("steps")
            .iter()
            .filter(|x| x.joint)
            .map(|x| x.item)
            .collect::<Vec<_>>();
        assert_eq!((joined, s.nodes.len()), (vec![Item::Gather(choice)], 0));
        [query, turned, share, entry].map(|n| s.first.contains(&n))
    };
    assert_eq!(of(false), [true; 4]);
    assert_eq!(of(true), [true, true, true, false]);
}

/// **A target's own number of GPUs is checked first**: zero to four GPUs, against plans for two and
/// against plans for one. The number that is served goes on to the catalog, which has no list here.
/// A model with one key head has no halves, and a split over zero GPUs is refused.
#[test]
fn another_number_of_cards_is_refused_by_name() {
    let (m, none) = (two_layers(), KernelCatalogWire::default());
    let why = |on_these: Parallelism<'_>, n: u64| {
        plans_on_gpus(&m, &on_these, &none, &on((1..=n).collect())).err()
    };
    for (serves, how) in [(2, &HALVES[..]), (1, &HALVES[..0])] {
        for n in 0..=4 {
            let given = n as usize;
            let other = BuildError::OtherCards {
                given,
                serves: vec![serves],
            };
            let no_list = BuildError::NoClasses {
                device_kind: "toy:1".to_string(),
                devices: n,
            };
            let expected = if given == serves { no_list } else { other };
            assert_eq!(
                why(Parallelism::of(&[serves], how), n),
                Some(expected),
                "{n} cards, plans for {serves}"
            );
        }
    }
    let no_card = BuildError::OtherCards {
        given: 0,
        serves: vec![0],
    };
    assert_eq!(
        why(Parallelism::of(&[0], &HALVES), 0),
        Some(no_card),
        "a target that says 0"
    );
    assert_eq!(
        split(&mut m.graph.clone(), &HALVES, 0).err().as_deref(),
        Some("no card is none to split over")
    );
    let mut odd = m.clone();
    odd.regions[1].cell_bytes += 1;
    let lists = |devices| KernelCatalogWire {
        batch_buckets: vec![BatchBucketListWire {
            devices,
            buckets: vec![BatchBucketWire {
                requests: 1,
                tokens: 1,
            }],
        }],
        ..Default::default()
    };
    assert_eq!(
        plans_on_gpus(
            &odd,
            &Parallelism::of(&[2], &HALVES),
            &lists(2),
            &on(vec![1, 2])
        )
        .err(),
        // The split's own refusal, and not that of a row that it says nothing of.
        split(&mut m.graph.clone(), &HALVES, 2)
            .err()
            .map(BuildError::NoSplit)
    );
    let one_key_head = split(&mut m.graph.clone(), &HALVES, 2)
        .err()
        .expect("one key head");
    assert!(
        one_key_head.ends_with("(coral/rotate): heads or columns: 1 has no 2 equal parts"),
        "{one_key_head}"
    );
}

/// A node of `op` over `inputs`, `len` numbers wide.
fn wide(
    g: &mut ModelGraph,
    op: &str,
    words: &[u64],
    inputs: &[NodeIxWire],
    len: u64,
) -> NodeIxWire {
    let kind = if op == "t/choice" {
        Kind::Discrete
    } else {
        Kind::Continuous
    };
    let op_ix = g.op_index(op, words, kind).expect("row");
    g.node(
        op_ix,
        &inputs.iter().map(|n| (*n, NOW)).collect::<Vec<_>>(),
        len,
    )
    .expect("node")
}

/// A product that only a choice inside the graph reads is computed by the first GPU alone, whole
/// and not joined. Controls: the same product is halved if nothing reads the choice's value, as for
/// a sampler; and if another node reads the product whole too, each GPU computes it. A product of
/// one number has no halves, so each GPU has all of it.
#[test]
fn a_router_is_the_first_cards_and_a_head_is_halved() {
    let of = |read_on: bool, also: bool| -> Result<(bool, bool, usize), String> {
        let (mut g, x, [a, b, _]) = small();
        let scores = wide(&mut g, ops::MATMUL, &SQUARE, &[x, a], 8);
        let choice = wide(&mut g, "t/choice", &[8], &[scores], 8);
        let number = wide(&mut g, ops::MATMUL, &[1, 1, 8, 0], &[x, b], 1);
        if read_on {
            wide(&mut g, ops::ADD, &[8, 2, 0], &[choice, x], 8);
        }
        if also {
            wide(&mut g, ops::ADD, &[8, 2, 0], &[scores, x], 8);
        }
        let s = split(&mut g, &[DeviceOpSplit::unsplit(ops::ADD)], 2)?;
        let steps = s.steps(&g)?;
        let copies = steps
            .iter()
            .filter(|s| s.item == Item::Compute(number))
            .count();
        Ok((
            s.first.contains(&scores),
            s.nodes.iter().any(|(n, _)| *n == scores),
            copies,
        ))
    };
    assert_eq!(of(true, false), Ok((true, false, 2)));
    assert_eq!(of(false, false), Ok((false, true, 2)));
    // Every GPU has a reader besides the choice: no GPU has a part, and each has the whole.
    assert_eq!(of(true, true), Ok((false, false, 2)));
}

/// A product whose choice is read only by another choice is halved, as a sampler's is, and so is
/// what is made for it. So is one whose choice is looked up in a table and nobody reads what stands
/// there: a network that names its largest row by a table of tokens ends so, and the first GPU
/// names it. Control: a node that reads the last one makes the product a router's.
#[test]
fn a_head_whose_choice_is_looked_up_is_halved() {
    let of = |by_table: bool, read_on: bool| {
        let (mut g, x, [a, b, w]) = small();
        let row = wide(&mut g, ops::MATMUL, &SQUARE, &[x, b], 8);
        let turned = wide(&mut g, NORM, &[4, 2], &[row, w], 8);
        let scores = wide(&mut g, ops::MATMUL, &SQUARE, &[turned, a], 8);
        let largest = wide(&mut g, "t/choice", &[8], &[scores], 8);
        let named = if by_table {
            wide(&mut g, ops::LOOKUP, &[1, 8, 8], &[largest, w], 8)
        } else {
            wide(&mut g, "t/choice", &[8], &[largest], 8)
        };
        if read_on {
            wide(&mut g, ops::ADD, &[8, 2, 0], &[named, x], 8);
        }
        let lines = [
            DeviceOpSplit::dense(NORM, &[0], &[0]),
            DeviceOpSplit::unsplit(ops::ADD),
            DeviceOpSplit::unsplit(ops::LOOKUP),
        ];
        let s = split(&mut g, &lines, 2).expect("a split");
        let halved = |n: &NodeIxWire| s.nodes.iter().any(|(m, _)| m == n);
        let made = [row, turned, scores];
        assert!(s.first.contains(&largest));
        // What every GPU reads each GPU looks up.
        assert_eq!(s.first.contains(&named), !(by_table && read_on));
        (
            made.iter().filter(|n| halved(n)).count(),
            made.iter().filter(|n| s.first.contains(n)).count(),
        )
    };
    for by_table in [false, true] {
        assert_eq!(of(by_table, false), (3, 0));
        assert_eq!(of(by_table, true), (0, 3));
    }
}

/// Two of five experts, `inner` numbers wide inside, over a row of 6. One weight has each expert's
/// gate and then its up matrix, another has the down matrices.
fn experts(inner: u64) -> Result<(ModelGraph, Split, [NodeIxWire; 6]), String> {
    use coral_plan_schema::experts::{EXPERT_CHOICE, GATED_SILU};
    let mut g = ModelGraph::default();
    let leaf = g.op_index(ops::INPUT, &[0], Kind::ClientInput)?;
    let x = g.node(leaf, &[], 6)?;
    let [gate_up, down] = [(0, 5 * 2 * inner * 6), (1, 5 * 6 * inner)].map(|(i, n)| {
        let op_ix = g.op_index(ops::WEIGHT, &[i, n], Kind::Weight).expect("row");
        g.node(op_ix, &[], n).expect("leaf")
    });
    let op_ix = g.op_index(EXPERT_CHOICE, &[5, 2, 0, 1, 1], Kind::Discrete)?;
    let ids = g.node(op_ix, &[(x, NOW)], 2)?;
    let sizes = coral_plan_schema::experts::RoutedExperts {
        count: 5,
        experts_per_token: 2,
        hidden: 6,
        expert_width: inner,
        format_word: 1,
    };
    let made = sizes.gated(&mut g, x, ids, gate_up)?;
    let last = sizes.down(&mut g, made.act, ids, down)?;
    wide(&mut g, ops::ADD, &[12, 2, 1], &[last, last], 12);
    let how = [
        DeviceOpSplit::unsplit(ops::ADD),
        DeviceOpSplit::dense(GATED_SILU, &[0, 1], &[0]),
    ];
    let s = split(&mut g, &how, 2)?;
    Ok((
        g,
        s,
        [
            made.weights[0],
            made.weights[1],
            made.gate,
            made.up,
            made.act,
            last,
        ],
    ))
}

/// **Half of every expert on each GPU**: both cuts read the same half of the weight, which is half
/// of each gate followed by half of each up matrix. The products and the activation pass their
/// halves on, row by row of the chosen experts, and the down products are added.
#[test]
fn every_expert_is_halved() {
    let (g, s, [gates, ups, gate, up, act, down]) = experts(4).expect("a split");
    let words = |op: &u64| g.ops[*op as usize].attributes.clone();
    let list = |l: &Option<OpListWire>| {
        l.as_ref()
            .map(|l| l.ops.iter().map(words).collect::<Vec<_>>())
    };
    let of = |n: NodeIxWire| {
        let p = s.row(&g, n).expect("a row");
        assert_eq!(p.ops[0], p.ops[1]);
        (
            p.axis,
            words(&p.ops[0]),
            p.in_slices.iter().map(list).collect::<Vec<_>>(),
            list(&p.out_slices),
            words(&p.combine),
        )
    };
    let two = |rows: u64, columns: u64| {
        Some(vec![
            vec![rows, columns, 0, columns / 2],
            vec![rows, columns, columns / 2, columns / 2],
        ])
    };
    let (output, matrix) = (AxisWire::Output, 4 * 6);
    // The weight is ten matrices, a gate and an up of each expert, and a GPU has half the rows of
    // each.
    let cut = |first| {
        (
            output,
            vec![5, matrix, first, 12],
            vec![two(10, matrix)],
            two(5, matrix),
            vec![5, 12, 12],
        )
    };
    assert_eq!([gates, ups].map(of), [cut(0), cut(12)]);
    let product = (
        output,
        vec![5, 2, 6, 2, 0, 0, 5, 1, 1],
        vec![None, None, two(5, matrix)],
        two(2, 4),
        vec![2, 2, 2],
    );
    assert_eq!([gate, up].map(of), [product.clone(), product]);
    assert_eq!(
        of(act),
        (
            output,
            vec![4, 1],
            vec![two(2, 4), two(2, 4)],
            two(2, 4),
            vec![2, 2, 2]
        )
    );
    let sum = (
        AxisWire::Reduction,
        vec![5, 2, 2, 6, 1, 0, 5, 1, 1],
        vec![two(2, 4), None, two(30, 4)],
        None,
        vec![12, 2, 1],
    );
    assert_eq!(of(down), sum);
    // Only the down products are joined, and a GPU reads its own half of everything else. Before
    // that, both GPUs are given the first one's choice, before the first step of either: the cuts
    // of the weight, which read no choice.
    let steps = s.steps(&g).expect("steps");
    let ids = s.first[0];
    let at = |want: Item| steps.iter().position(|x| x.item == want).expect("a step");
    let joint: Vec<Item> = steps.iter().filter(|x| x.joint).map(|x| x.item).collect();
    assert_eq!(joint, [Item::Gather(ids), Item::Compute(down)]);
    assert_eq!(
        (
            at(Item::Compute(ids)),
            at(Item::Gather(ids)),
            at(Item::Compute(gates))
        ),
        (0, 1, 2)
    );
    let reads = |x: &WalkStep| x.inputs.contains(&Src::Copy(ids, 0));
    assert_eq!(
        steps
            .iter()
            .filter(|x| reads(x))
            .map(|x| x.rank)
            .collect::<Vec<_>>(),
        [0, 0, 0, 1, 1, 1]
    );
}

/// An expert that is three numbers wide inside has no two halves, and the refusal names the
/// product.
#[test]
fn an_expert_of_an_odd_width_is_refused() {
    let why = experts(3).err().expect("a refusal");
    assert!(
        why.ends_with("(coral/expert-product): an expert's rows: 3 has no 2 equal parts"),
        "{why}"
    );
}

const STATE: &str = "t/state";
const SHIFT: &str = "t/shift";
const STEP: &str = "t/step";
/// The state's operator has the words `[heads, numbers of q and of k for each head, numbers of v
/// for each head]`, and its second input is the row `[q | k | v]`. The shift keeps two such rows
/// and the step makes one more from them. Their lines do not say what a row holds.
const ROW: [DeviceOpSplit; 4] = [
    DeviceOpSplit::sections(
        STATE,
        &[0, 1, 2],
        &[0],
        Some(RowSections {
            inputs: &[1],
            width_words: &[&[0, 1], &[0, 1], &[0, 2]],
            more_word: None,
        }),
    ),
    DeviceOpSplit::sections(SHIFT, &[0, 1], &[0], None),
    DeviceOpSplit::sections(STEP, &[0, 1], &[0], None),
    DeviceOpSplit::dense(NORM, &[0], &[0]),
];

/// A graph with a row of `heads` heads, 32 numbers wide: a product makes it, a shift keeps it, a
/// step makes a new one from the kept rows, and a state reads that. Beside it is a product with the
/// same words whose 32 numbers are one value. The nodes are the first product, the shift, the step,
/// the state and the second product.
fn with_a_row(heads: u64) -> (ModelGraph, [NodeIxWire; 5]) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let [a, b, rates] = [(0, 256), (1, 256), (2, heads)].map(|(i, n)| {
        let op_ix = g.op_index(ops::WEIGHT, &[i, n], Kind::Weight).expect("row");
        g.node(op_ix, &[], n).expect("leaf")
    });
    let made = wide(&mut g, ops::MATMUL, &[1, 32, 8, 0], &[x, a], 32);
    let own = |g: &mut ModelGraph, op: &str, words: &[u64], more: &[NodeIxWire], len: u64| {
        let itself = NodeIxWire(g.nodes.len() as u64);
        let op_ix = g.op_index(op, words, Kind::Continuous).expect("row");
        let now = more.iter().map(|n| (*n, NOW));
        g.node(
            op_ix,
            &std::iter::once((itself, Reach::Before))
                .chain(now)
                .collect::<Vec<_>>(),
            len,
        )
        .expect("node")
    };
    let kept = own(&mut g, SHIFT, &[32, 2], &[made], 64);
    let op_ix = g.op_index(STEP, &[32, 2], Kind::Continuous).expect("row");
    let step = g
        .node(op_ix, &[(kept, Reach::Before), (made, NOW)], 32)
        .expect("node");
    let state = own(
        &mut g,
        STATE,
        &[heads, 8 / heads, 16 / heads],
        &[step, rates],
        16,
    );
    let other = wide(&mut g, ops::MATMUL, &[1, 32, 8, 0], &[x, b], 32);
    wide(&mut g, NORM, &[2, 16], &[other, x], 32);
    (g, [made, kept, step, state, other])
}

/// **A row of several values is cut inside each of them, wherever it is made**, as its reader says:
/// by the product and its weight, by the state that keeps it and by the one that reads it. They all
/// name one pair of slices. Another product with the same words is cut in halves, with a partition
/// row and a law of its own.
#[test]
fn a_row_of_several_values_is_cut_inside_each() {
    let (mut g, [made, kept, step, state, other]) = with_a_row(4);
    let s = split(&mut g, &ROW, 2).expect("a split");
    let part_use = |n| s.row(&g, n).expect("a row");
    let words = |l: &Option<OpListWire>| {
        l.as_ref()
            .expect("slices")
            .ops
            .iter()
            .map(|o| g.ops[*o as usize].attributes.clone())
            .collect::<Vec<_>>()
    };
    let first = |rows: u64, n: u64| {
        vec![
            rows,
            32 * n,
            8 * n,
            0,
            4 * n,
            8 * n,
            0,
            4 * n,
            16 * n,
            0,
            8 * n,
        ]
    };
    let second = |rows: u64, n: u64| {
        vec![
            rows,
            32 * n,
            8 * n,
            4 * n,
            4 * n,
            8 * n,
            4 * n,
            4 * n,
            16 * n,
            8 * n,
            8 * n,
        ]
    };
    let both = |rows, n| vec![first(rows, n), second(rows, n)];
    assert_eq!(words(&part_use(made).out_slices), both(1, 1));
    assert_eq!(
        words(&part_use(made).in_slices[1]),
        both(1, 8),
        "the weight's rows"
    );
    assert_eq!(
        words(&part_use(kept).out_slices),
        both(2, 1),
        "two rows are kept"
    );
    let one = &part_use(made).out_slices;
    let places = [
        &part_use(kept).in_slices[1],
        &part_use(step).in_slices[1],
        &part_use(step).out_slices,
        &part_use(state).in_slices[1],
    ];
    assert_eq!(places, [one; 4], "by number");
    assert_eq!(
        part_use(step).in_slices[0],
        part_use(kept).out_slices,
        "the rows that the step before kept"
    );
    assert_eq!(
        part_use(kept).in_slices[0],
        part_use(kept).out_slices,
        "its own value of the step before"
    );
    assert_eq!(
        (
            part_use(state).in_slices[0].clone(),
            words(&part_use(state).in_slices[2])
        ),
        (
            part_use(state).out_slices.clone(),
            vec![vec![1, 4, 0, 2], vec![1, 4, 2, 2]]
        )
    );
    assert_eq!(
        words(&part_use(other).out_slices),
        [[1, 32, 0, 16], [1, 32, 16, 16]]
    );
    assert_eq!(
        (
            part_use(made).extent,
            part_use(other).extent,
            part_use(made).op
        ),
        (2, 4, part_use(other).op)
    );
    let law = |n| {
        &s.laws[s
            .parts
            .iter()
            .position(|p| p == part_use(n))
            .expect("a row")]
        .id
    };
    assert_eq!(
        [law(made), law(state), law(other)],
        [PARTITION_SECTIONS, PARTITION_SECTIONS, PARTITION]
    );
    // Each GPU reads its own half of the row and of the state, and nothing is joined.
    let steps = s.steps(&g).expect("steps");
    let read = |k| {
        steps
            .iter()
            .find(|x| x.item == Item::Compute(state) && x.rank == k)
            .expect("a step")
            .inputs
            .clone()
    };
    assert_eq!(read(1)[..2], [Src::Node(state, 2), Src::Node(step, 2)]);
    assert!(steps.iter().all(|x| !x.joint));
}

/// **An operator that is cut in different places has a partition row for each**, whose axis counts
/// smaller and smaller units: here 8 numbers as one row, as two and as four. An equal cut shares
/// the row that exists. Refused: one more cut, since 8 numbers cannot be 16 units.
#[test]
fn a_second_cut_of_an_operator_counts_smaller_units() {
    let (mut g, ..) = small();
    let mut r = Rows {
        g: &mut g,
        shares: 2,
        parts: vec![],
        rows: vec![],
        laws: vec![],
    };
    let mut by = |rows: u64, combine: u64, law| {
        let out = r.slices(rows, 8 / rows).expect("slices");
        let row = r.split_use(
            (7, AxisWire::Output),
            9,
            combine,
            vec![Some(out.clone())],
            Some(out),
        );
        r.push(row, &[8], rows, law)
            .map(|at| (at, r.parts[at].extent, r.parts[at].parts.clone()))
    };
    // The same cut under another law would be a second row that says the same. It is refused, also
    // if it is the second cut.
    let twice = "the same cut stands there under the law coral/partition";
    assert!(by(1, 0, PARTITION).is_ok() && by(2, 0, PARTITION).is_ok());
    assert_eq!(
        [by(1, 0, "t/law"), by(2, 0, "t/law")],
        [Err(twice.into()), Err(twice.into())]
    );
    let mut cut = |rows, combine| by(rows, combine, PARTITION);
    let of = |at: usize, units: u64| Ok((at, units, parts(units, 2)));
    assert_eq!(
        [cut(1, 0), cut(2, 0), cut(4, 0)],
        [of(0, 2), of(1, 4), of(2, 8)]
    );
    assert_eq!([cut(1, 0), cut(4, 0)], [of(0, 2), of(2, 8)]);
    let why = cut(1, 1).expect_err("a refusal");
    assert!(
        why.ends_with("cut in other places, and its axis has no smaller units"),
        "{why}"
    );
}

/// A row that two readers divide into different values is refused, and the refusal names the node
/// that makes it.
#[test]
fn a_row_that_two_readers_divide_differently_is_refused() {
    let (mut g, [made, ..]) = with_a_row(4);
    let itself = NodeIxWire(g.nodes.len() as u64);
    let op_ix = g
        .op_index(STATE, &[4, 4, 0], Kind::Continuous)
        .expect("row");
    g.node(op_ix, &[(itself, Reach::Before), (made, NOW)], 16)
        .expect("node");
    let why = split(&mut g, &ROW, 2).err();
    assert_eq!(
        why,
        Some(format!(
            "node {}: its readers divide its row into different values",
            made.0
        ))
    );
}

/// A row of several values may not go into an operator whose result no line calls such a row: its
/// half would lie across the values.
#[test]
fn a_row_of_several_values_that_is_lost_is_refused() {
    let (mut g, [made, ..]) = with_a_row(4);
    let op_ix = g.op_index(NORM, &[2, 16], Kind::Continuous).expect("row");
    let lost = g.node(op_ix, &[(made, NOW)], 32).expect("node");
    let why = "input 0 is a row of several values, and nothing says that the result is one";
    assert_eq!(
        split(&mut g, &ROW, 2).err(),
        Some(format!("node {} (t/norm-by-heads): {why}", lost.0))
    );
}

/// Two matrices in one weight, each cut out of it and multiplied by. A GPU has half the rows of the
/// first and then half of the second's, both cuts read that one piece, and the products take their
/// halves of the matrices without a join. A product whose input is halved too is refused.
#[test]
fn two_matrices_of_one_weight_are_halved_each() {
    let made = |over_a_half: bool| {
        let mut g = ModelGraph::default();
        let leaf = g
            .op_index(ops::INPUT, &[0], Kind::ClientInput)
            .expect("row");
        let x = g.node(leaf, &[], 8).expect("leaf");
        let [w, a] = [(0, 128), (1, 64)].map(|(i, n)| {
            let op_ix = g.op_index(ops::WEIGHT, &[i, n], Kind::Weight).expect("row");
            g.node(op_ix, &[], n).expect("leaf")
        });
        let cuts = [0, 64].map(|first| wide(&mut g, SLICE, &[1, 128, first, 64], &[w], 64));
        let input = if over_a_half {
            wide(&mut g, ops::MATMUL, &SQUARE, &[x, a], 8)
        } else {
            x
        };
        let products = cuts.map(|c| wide(&mut g, ops::MATMUL, &SQUARE, &[input, c], 8));
        let act = wide(&mut g, ops::GATED_SILU, &[8, 0], &products, 8);
        split(
            &mut g,
            &[DeviceOpSplit::dense(ops::GATED_SILU, &[0, 1], &[0])],
            2,
        )
        .map(|s| (g, s, cuts, products, act))
    };
    let (g, s, cuts, products, act) = made(false).expect("a split");
    let words = |l: &OpListWire| {
        l.ops
            .iter()
            .map(|op| g.ops[*op as usize].attributes.clone())
            .collect::<Vec<_>>()
    };
    for (cut, first) in cuts.into_iter().zip([0, 32]) {
        let p = s.row(&g, cut).expect("a row");
        assert_eq!(g.ops[p.ops[0] as usize].attributes, [1, 64, first, 32]);
        assert_eq!(
            p.in_slices[0].as_ref().map(words),
            Some(vec![vec![2, 64, 0, 32], vec![2, 64, 32, 32]])
        );
    }
    for (product, cut) in products.into_iter().zip(cuts) {
        assert_eq!(s.row(&g, product).expect("a row").axis, AxisWire::Output);
        assert!(
            s.chained(&g, product, 1, cut),
            "a card's product reads that card's half of the cut"
        );
    }
    let steps = s.steps(&g).expect("steps");
    let joined: Vec<_> = steps
        .iter()
        .filter(|x| x.joint)
        .map(|x| x.item.node())
        .collect();
    assert!(
        !joined
            .iter()
            .any(|n| cuts.contains(n) || products.contains(n)),
        "{joined:?} but for {act:?}"
    );
    let why = made(true).err().expect("a refusal");
    assert!(
        why.ends_with("(coral/matmul): its input and its weight both arrive in halves"),
        "{why}"
    );
}

/// **Four GPUs**: a product cut by its output, an operator cut by heads after it and a product cut
/// by what it sums over. Each GPU has a quarter, in the order of the GPUs, and the sum has four
/// inputs. Between two joins the steps of GPU 0 come first, then those of GPUs 1, 2 and 3.
#[test]
fn four_cards_have_a_quarter_each() {
    let (mut g, x, [a, b, w]) = small();
    let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    let by_heads = add(&mut g, NORM, &[4, 2], &[(q, NOW), (w, NOW)]);
    let o = add(&mut g, ops::MATMUL, &SQUARE, &[(by_heads, NOW), (b, NOW)]);
    let behind = add(&mut g, ops::ADD, &[8, 2, 0], &[(o, NOW), (x, NOW)]);
    let s = split(&mut g, &LINES, 4).expect("a split");
    let words = |op: &u64| g.ops[*op as usize].attributes.clone();
    let quarters = |rows: u64, n: u64| {
        (0..4)
            .map(|k| vec![rows, n, k * n / 4, n / 4])
            .collect::<Vec<_>>()
    };
    let list = |l: &Option<OpListWire>| {
        l.as_ref()
            .expect("slices")
            .ops
            .iter()
            .map(words)
            .collect::<Vec<_>>()
    };
    let part_use = |n| s.row(&g, n).expect("a row");
    assert_eq!(
        (part_use(q).extent, part_use(q).parts.clone()),
        (4, parts(4, 4))
    );
    assert_eq!(
        parts(8, 4).iter().map(|p| p.ranges[0]).collect::<Vec<_>>(),
        [(0, 2), (2, 4), (4, 6), (6, 8)]
    );
    assert_eq!(
        part_use(q).ops.iter().map(words).collect::<Vec<_>>(),
        vec![vec![1, 2, 8, 0]; 4]
    );
    assert_eq!(
        (
            list(&part_use(q).out_slices),
            list(&part_use(q).in_slices[1])
        ),
        (quarters(1, 8), quarters(1, 64))
    );
    assert_eq!(words(&part_use(q).combine), [1, 2, 2, 2, 2]);
    assert_eq!(words(&part_use(by_heads).ops[3]), [1, 2]);
    assert_eq!(
        (words(&part_use(o).ops[3]), words(&part_use(o).combine)),
        (vec![1, 8, 2, 0], vec![8, 4, 0])
    );
    let steps = s.steps(&g).expect("steps");
    assert_eq!(
        steps
            .iter()
            .map(|x| (x.item.node(), x.rank, x.joint))
            .collect::<Vec<_>>(),
        {
            let mut want: Vec<_> = (0..4)
                .flat_map(|k| [q, by_heads, o].map(|n| (n, k, false)))
                .collect();
            want.push((o, 0, true));
            want.extend((0..4).map(|k| (behind, k, false)));
            want
        }
    );
    let sum = steps.iter().find(|x| x.joint).expect("a sum");
    assert_eq!(sum.inputs, [1, 2, 3, 4].map(|sub| Src::Node(o, sub)));
    // A GPU reads its own quarter, and is one of four.
    let of = |n, k| {
        steps
            .iter()
            .find(|x| x.item == Item::Compute(n) && x.rank == k)
            .expect("a step")
    };
    assert_eq!(of(by_heads, 3).inputs[0], Src::Node(q, 4));
    assert_eq!((of(q, 2).len, of(o, 2).len), (2, 8));
    assert!(matches!(
        of(q, 2).part,
        PartNeedWire::Split {
            axis: AxisWire::Output,
            index: 2,
            count: 4
        }
    ));
    let cert = s.cert(g.nodes.len());
    let split = |n: NodeIxWire| matches!(&cert[n.0 as usize], RewriteWire::Partition { extent: 4, parts, .. } if parts.len() == 4);
    assert!([q, by_heads, o].into_iter().all(split));
}

/// Heads that two GPUs can share evenly and four cannot are refused for four, with the node and the
/// number.
#[test]
fn what_four_cards_cannot_share_is_refused() {
    let of = |cards| {
        let (mut g, x, [a, _, w]) = small();
        let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
        add(&mut g, NORM, &[2, 4], &[(q, NOW), (w, NOW)]);
        split(&mut g, &LINES, cards).map(|s| s.nodes.len())
    };
    assert_eq!(of(2), Ok(2));
    assert_eq!(
        of(4),
        Err("node 5 (t/norm-by-heads): heads or columns: 2 has no 4 equal parts".to_string())
    );
}

/// **A product that a choice reads in its step and another node in a later step** would be computed
/// by the first GPU alone, and the other GPU's page would have no share of it. It is refused as a
/// kept value that is not cut. Control: without the later reader it is computed by the first GPU.
#[test]
fn a_choices_product_that_a_later_step_reads_is_refused() {
    let of = |later: bool| {
        let (mut g, x, [a, _, _]) = small();
        let scores = wide(&mut g, ops::MATMUL, &SQUARE, &[x, a], 8);
        let choice = wide(&mut g, "t/choice", &[8], &[scores], 8);
        wide(&mut g, ops::ADD, &[8, 2, 0], &[choice, x], 8);
        if later {
            add(
                &mut g,
                ops::ADD,
                &[8, 2, 0],
                &[(scores, Reach::Prefix), (x, NOW)],
            );
        }
        split(&mut g, &[DeviceOpSplit::unsplit(ops::ADD)], 2).map(|s| s.first.contains(&scores))
    };
    assert_eq!(of(false), Ok(true));
    let not_cut =
        "node 4: a card's page holds its share of each kept value, and this one is not cut";
    assert_eq!(of(true), Err(not_cut.to_string()));
}

/// Both halves on one GPU: a gated block with a product before it that stays whole. Each half runs
/// from the row to its part of the sum before the other begins, every step is that GPU's own and
/// whole, and the next node reads the sum of the two.
#[test]
fn one_card_computes_both_halves_one_after_the_other() {
    let (mut g, x, [a, b, w]) = small();
    let before = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (w, NOW)]);
    let gate = add(&mut g, ops::MATMUL, &SQUARE, &[(before, NOW), (a, NOW)]);
    let act = add(&mut g, NORM, &[2, 4], &[(gate, NOW)]);
    let down = add(&mut g, ops::MATMUL, &SQUARE, &[(act, NOW), (b, NOW)]);
    let out = add(&mut g, ops::ADD, &[8, 2, 0], &[(before, NOW), (down, NOW)]);
    let s = split_on_one(&mut g, &LINES, &[gate, act, down]).expect("a split");
    let steps = s.steps(&g).expect("steps");
    assert!(steps
        .iter()
        .all(|x| (x.rank, x.joint, x.part) == (0, false, PartNeedWire::Whole)));
    let half = |k| [gate, act, down].map(|n| Src::Node(n, k));
    let want: Vec<Src> = [
        &[Src::Node(before, 0)][..],
        &half(1),
        &half(2),
        &[Src::Node(down, 0), Src::Node(out, 0)],
    ]
    .concat();
    assert_eq!(steps.iter().map(|x| x.node).collect::<Vec<_>>(), want);
    let sum = steps
        .iter()
        .find(|x| x.node == Src::Node(down, 0))
        .expect("a sum");
    assert_eq!(
        (g.ops[sum.op as usize].id.as_str(), &sum.inputs),
        (ops::ADD, &vec![Src::Node(down, 1), Src::Node(down, 2)])
    );
    // The product that was not named keeps the identity rewrite, though its operator is that of the
    // gate.
    let cert = s.cert(g.nodes.len());
    assert_eq!(
        (&cert[before.0 as usize], &cert[out.0 as usize]),
        (&RewriteWire::Identity, &RewriteWire::Identity)
    );
    assert!(matches!(
        cert[down.0 as usize],
        RewriteWire::Partition {
            axis: AxisWire::Reduction,
            extent: 2,
            ..
        }
    ));
}

/// A node that is asked for in halves gets them, or is refused by its number. That a graph keeps
/// values for later steps, which two GPUs would have to share, does not matter on one GPU.
#[test]
fn one_card_refuses_a_node_that_has_no_halves() {
    let (mut g, x, [a, _, w]) = small();
    let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    let n = add(&mut g, NORM, &[2, 4], &[(q, NOW), (w, NOW)]);
    let kept = add(
        &mut g,
        NORM,
        &[2, 4],
        &[(NodeIxWire(6), Reach::Before), (x, NOW)],
    );
    let of =
        |which: &[NodeIxWire]| split_on_one(&mut g.clone(), &LINES, which).map(|s| s.nodes.len());
    assert_eq!(
        of(&[n]),
        Err(format!(
            "node {}: it was asked for in halves and has none",
            n.0
        ))
    );
    assert_eq!((of(&[q, n]), of(&[q])), (Ok(2), Ok(1)));
    assert!(of(&[kept]).is_err());
    assert_eq!(
        of(&[]),
        Err("no node is named to be computed in halves".to_string())
    );
}

const EXPERTS: &str = "t/whole-experts";
/// Its words are `[experts, chosen, from, count, format]`. Its inputs are the row, the numbers of
/// the chosen experts, a weight of three numbers for each expert and one of two.
const BY_EXPERTS: [DeviceOpSplit; 2] = [
    DeviceOpSplit::experts(
        EXPERTS,
        &[2, 3],
        ExpertWords {
            first_expert_word: 2,
            count_word: 3,
            format_word: 4,
            weight_layout: None,
            added_product: None,
        },
        "t/partition-experts",
    ),
    DeviceOpSplit::unsplit(ops::ADD),
];

/// `count` experts over a row that every GPU has whole, and a reader of the result.
fn whole_experts(count: u64) -> (ModelGraph, NodeIxWire, [NodeIxWire; 2]) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let x = g.node(leaf, &[], 8).expect("leaf");
    let taken = g.node(leaf, &[], 2).expect("leaf");
    let weights = [(0, 3 * count), (1, 2 * count)].map(|(i, n)| {
        let op_ix = g.op_index(ops::WEIGHT, &[i, n], Kind::Weight).expect("row");
        g.node(op_ix, &[], n).expect("leaf")
    });
    let n = wide(
        &mut g,
        EXPERTS,
        &[count, 2, 0, count, 1],
        &[x, taken, weights[0], weights[1]],
        8,
    );
    wide(&mut g, ops::ADD, &[8, 2, 1], &[n, x], 8);
    (g, n, weights)
}

/// **Whole experts, some on each GPU**, in one partition row: each part is the operator with its
/// own run of the experts, reads their share of each weight and reads everything else whole. One
/// step over all GPUs adds the parts. One GPU has all the experts, and a step of its own adds up
/// its one part.
#[test]
fn each_card_has_a_run_of_whole_experts() {
    for (cards, count) in [(1, 8), (2, 8), (4, 8), (4, 256)] {
        let (mut g, n, weights) = whole_experts(count);
        let s = split(&mut g, &BY_EXPERTS, cards).expect("a split");
        assert_eq!(
            (s.nodes.clone(), s.shares, s.cards),
            (vec![(n, AxisWire::Expert)], cards, cards)
        );
        let words = |op: &u64| g.ops[*op as usize].attributes.clone();
        let (p, each) = (s.row(&g, n).expect("a row"), count / cards);
        let own: Vec<_> = (0..cards)
            .map(|k| vec![count, 2, k * each, each, 1])
            .collect();
        assert_eq!(p.ops.iter().map(words).collect::<Vec<_>>(), own);
        let runs = |one: u64| {
            (0..cards)
                .map(|k| vec![1, one * count, k * one * each, one * each])
                .collect::<Vec<_>>()
        };
        let list = |i: usize| {
            p.in_slices[i]
                .as_ref()
                .map(|l| l.ops.iter().map(words).collect::<Vec<_>>())
        };
        assert_eq!(
            [0, 1, 2, 3].map(list),
            [None, None, Some(runs(3)), Some(runs(2))]
        );
        assert_eq!(
            (p.out_slices.is_none(), words(&p.combine)),
            (true, vec![8, cards, 1])
        );
        assert_eq!(s.laws[0].id, "t/partition-experts");
        let steps = s.steps(&g).expect("steps");
        let of: Vec<_> = steps.iter().filter(|x| x.item.node() == n).collect();
        assert_eq!(
            (of.len() as u64, of[cards as usize].op),
            (cards + 1, p.combine)
        );
        assert_eq!(
            of.iter().filter(|x| x.joint).count(),
            usize::from(cards > 1),
            "one sum over the cards"
        );
        let last = of[cards as usize - 1];
        match last.part {
            PartNeedWire::Whole => assert_eq!(cards, 1),
            PartNeedWire::Split {
                axis: AxisWire::Expert,
                index,
                count,
            } => {
                assert_eq!((index + 1, count), (cards, cards));
            }
            _ => panic!("{:?}", last.part),
        }
        assert_eq!(
            (last.len, last.op),
            (8, p.ops[cards as usize - 1]),
            "a whole partial sum"
        );
        let slice = |i: usize| {
            Src::Node(
                weights[i],
                1 + p.in_slices[2 + i].as_ref().expect("slices").ops[cards as usize - 1],
            )
        };
        assert_eq!(last.inputs[2..], [slice(0), slice(1)]);
    }
}

/// Refused, with the node: experts that the GPUs cannot share evenly, a weight without an equal
/// part for each expert, and a row that arrives cut.
#[test]
fn experts_that_the_cards_cannot_share_are_refused() {
    let why = |count| split(&mut whole_experts(count).0, &BY_EXPERTS, 4).err();
    assert_eq!(why(8), None);
    assert_eq!(
        why(6),
        Some("node 4 (t/whole-experts): experts: 6 has no 4 equal parts".to_string())
    );
    let (mut g, n, weights) = whole_experts(8);
    g.nodes[weights[1].0 as usize].len = 15;
    let why = split(&mut g, &BY_EXPERTS, 4).err();
    assert_eq!(
        why,
        Some(format!(
            "node {} ({EXPERTS}): input 3 is no weight with an equal share for each of 8 experts",
            n.0
        ))
    );
    let (mut g, x, [a, w, v]) = small();
    let q = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    wide(&mut g, EXPERTS, &[8, 2, 0, 8, 1], &[q, x, w, v], 8);
    let why = split(&mut g, &BY_EXPERTS, 2).err();
    assert_eq!(
        why,
        Some(format!(
            "node 5 ({EXPERTS}): input 0 arrives cut, and an expert reads it whole"
        ))
    );
}

/// **The parts read codes in tiles and scales in the GPU's order if the line says so**, on one GPU
/// and on four, with the words of DeepSeek-V4-Flash's experts: each part names form 1 and the
/// shift, and the whole operator keeps the file's form. Whether the words, the operators and the
/// numbers fit together is for the law to check (`tests/plans/tests/laid_experts.rs`).
#[test]
fn whole_experts_are_laid_as_the_cards_kernel_reads_them() {
    const MATRICES: &[ExpertMatrixLayout] = &[
        ExpertMatrixLayout {
            codes_input: 3,
            scales_input: 4,
            stacked_matrices: 2,
            rows_word: 3,
            columns_word: 2,
        },
        ExpertMatrixLayout {
            codes_input: 5,
            scales_input: 6,
            stacked_matrices: 1,
            rows_word: 2,
            columns_word: 3,
        },
    ];
    const fn laid_by(id: &'static str, form: u64) -> LaidOperator {
        LaidOperator {
            id,
            form,
            block: [1, 1],
            in_a_byte: 1,
            more: 0,
        }
    }
    const LAID: ExpertWeightLayout = ExpertWeightLayout {
        form_word: 12,
        shift_word: 14,
        scale_shift: 117,
        block_word: 8,
        codes_by: laid_by("t/tiles", 0),
        scales_by: laid_by("t/scales", 1),
        matrices: MATRICES,
    };
    let lines = |laid| {
        let words = ExpertWords {
            first_expert_word: 9,
            count_word: 10,
            format_word: 11,
            weight_layout: Some(laid),
            added_product: None,
        };
        [
            DeviceOpSplit::experts(EXPERTS, &[3, 4, 5, 6], words, "t/partition-experts"),
            DeviceOpSplit::unsplit(ops::ADD),
        ]
    };
    let mut whole = ModelGraph::default();
    let leaf = whole
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let mut inputs = [4096, 6, 6]
        .map(|n| whole.node(leaf, &[], n).expect("leaf"))
        .to_vec();
    // The codes of the gate and up matrices, two a byte, and one scale for 32 of them; then those
    // of the down matrices.
    for (i, n) in (0..).zip([
        256 * 8_388_608,
        256 * 524_288,
        256 * 4_194_304,
        256 * 262_144,
    ]) {
        let row = whole
            .op_index(ops::WEIGHT, &[i, n], Kind::Weight)
            .expect("row");
        inputs.push(whole.node(row, &[], n).expect("leaf"));
    }
    let words = [256, 6, 4096, 2048, 10, 1, 128, 22, 32, 0, 256, 0, 0, 1, 0];
    let n = wide(&mut whole, EXPERTS, &words, &inputs, 4096);
    wide(&mut whole, ops::ADD, &[4096, 2, 0], &[n, inputs[0]], 4096);
    for (cards, k, from, each) in [(1, 0, 0, 256), (4, 2, 128, 64)] {
        let mut g = whole.clone();
        let s = split(&mut g, &lines(LAID), cards).expect("a split");
        let p = s.row(&g, n).expect("a row");
        let said = |op: &u64| {
            (
                g.ops[*op as usize].id.as_str(),
                g.ops[*op as usize].attributes.clone(),
            )
        };
        assert_eq!(
            said(&p.ops[k]).1,
            [256, 6, 4096, 2048, 10, 1, 128, 22, 32, from, each, 0, 1, 1, 117]
        );
        assert_eq!(g.ops[p.op as usize].attributes, words);
        let run = |i: usize| {
            p.in_slices[i]
                .as_ref()
                .map(|l| said(&l.ops[k]))
                .expect("a run")
        };
        assert_eq!(run(3), ("t/tiles", vec![4096, 4096, 256, from, each]));
        assert_eq!(run(4), ("t/scales", vec![4096, 128, 256, from, each, 117]));
        assert_eq!(run(5), ("t/tiles", vec![4096, 2048, 256, from, each]));
        assert_eq!(run(6), ("t/scales", vec![4096, 64, 256, from, each, 117]));
    }
    let why = |laid| split(&mut whole.clone(), &lines(laid), 4).err();
    assert_eq!(
        why(ExpertWeightLayout {
            shift_word: 15,
            ..LAID
        }),
        Some(format!("node {} ({EXPERTS}): it has no word 15", n.0))
    );
    let one = ExpertWeightLayout {
        matrices: &MATRICES[..1],
        ..LAID
    };
    assert_eq!(
        why(one),
        Some(format!(
            "node {} ({EXPERTS}): the model's line does not say which matrix input 5 holds",
            n.0
        ))
    );
    let blocks = ExpertWeightLayout {
        block_word: 4,
        ..LAID
    };
    assert_eq!(
        why(blocks),
        Some(format!(
            "node {} ({EXPERTS}): a row of 4096 codes has no whole blocks of 10",
            n.0
        ))
    );
}

/// **A product added to the experts' sum is cut with them**: each of four GPUs has its run of the
/// experts and its quarter of the numbers that the product sums over, and one sum joins both. One
/// GPU has the whole product. On four GPUs, a row of the product that arrives whole is refused.
#[test]
fn a_product_beside_the_experts_is_cut_by_its_columns() {
    const BOTH: [DeviceOpSplit; 2] = [
        DeviceOpSplit::experts(
            EXPERTS,
            &[2],
            ExpertWords {
                first_expert_word: 2,
                count_word: 3,
                format_word: 4,
                weight_layout: None,
                added_product: Some(AddedProduct {
                    row_input: 3,
                    weight_input: 4,
                    rows_word: 6,
                    columns_word: 5,
                }),
            },
            "t/partition-both",
        ),
        DeviceOpSplit::unsplit(ops::ADD),
    ];
    // The row of the product is either made by a matrix of 16 rows of 8 or is an input of the step.
    let graph = |made: bool| {
        let mut g = ModelGraph::default();
        let leaf = g
            .op_index(ops::INPUT, &[0], Kind::ClientInput)
            .expect("row");
        let [x, taken, given] = [8, 2, 16].map(|n| g.node(leaf, &[], n).expect("leaf"));
        let [own, first, last] = [(0, 24), (1, 128), (2, 128)].map(|(i, n)| {
            let op_ix = g.op_index(ops::WEIGHT, &[i, n], Kind::Weight).expect("row");
            g.node(op_ix, &[], n).expect("leaf")
        });
        let inner = if made {
            wide(&mut g, ops::MATMUL, &[1, 16, 8, 1], &[x, first], 16)
        } else {
            given
        };
        let n = wide(
            &mut g,
            EXPERTS,
            &[8, 2, 0, 8, 1, 16, 8],
            &[x, taken, own, inner, last],
            8,
        );
        wide(&mut g, ops::ADD, &[8, 2, 1], &[n, x], 8);
        (g, n, inner, last)
    };
    let (mut g, n, inner, last) = graph(true);
    let s = split(&mut g, &BOTH, 4).expect("a split");
    let words = |op: &u64| g.ops[*op as usize].attributes.clone();
    let p = s.row(&g, n).expect("a row");
    assert_eq!(words(&p.ops[2]), [8, 2, 4, 2, 1, 4, 8]);
    let third = |i: usize| p.in_slices[i].as_ref().map(|l| words(&l.ops[2]));
    assert_eq!([0, 1].map(third), [None, None]);
    assert_eq!(
        [2, 3, 4].map(third),
        [vec![1, 24, 12, 6], vec![1, 16, 8, 4], vec![8, 16, 8, 4]].map(Some)
    );
    assert_eq!(words(&p.combine), [8, 4, 1]);
    let steps = s.steps(&g).expect("steps");
    assert_eq!(
        steps.iter().filter(|x| x.joint).count(),
        1,
        "one sum, and the row of the product is never joined"
    );
    let part = steps
        .iter()
        .find(|x| x.item == Item::Compute(n) && x.rank == 2)
        .expect("the third card's part");
    let quarter = 1 + p.in_slices[4].as_ref().expect("slices").ops[2];
    assert_eq!(
        part.inputs[3..],
        [Src::Node(inner, 3), Src::Node(last, quarter)]
    );

    let (mut g, n, ..) = graph(true);
    let s = split(&mut g, &BOTH, 1).expect("a split");
    let p = s.row(&g, n).expect("a row");
    assert_eq!(g.ops[p.ops[0] as usize].attributes, [8, 2, 0, 8, 1, 16, 8]);
    assert_eq!(
        (p.in_slices[3].is_none(), p.in_slices[4].is_none()),
        (true, true)
    );

    let (mut g, n, ..) = graph(false);
    let why = "input 3 arrives whole, and a card's part of the product reads its own numbers";
    assert_eq!(
        split(&mut g, &BOTH, 4).err(),
        Some(format!("node {} ({EXPERTS}): {why}", n.0))
    );
}

/// **Ranks that share one device**: the first rank makes the choice and the weights that a line
/// gives it, and every rank gets both. The product that they read is cut and joined, and a node
/// that is named each rank computes whole and keeps whole. Control: without the word the first rank
/// makes the product and the weights, whole, and the kept value is cut.
#[test]
fn ranks_on_one_device_get_what_the_first_one_chooses() {
    const WEIGHTS: &str = "t/weights";
    const READS: &str = "t/reads";
    const LINES: [DeviceOpSplit; 3] = [
        DeviceOpSplit::dense(READS, &[0, 1], &[0]),
        DeviceOpSplit::first(WEIGHTS),
        DeviceOpSplit::dense(ops::ROTATE, &[0], &[1]),
    ];
    let (mut g, x, [a, b, _]) = small();
    let scores = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    let op_ix = g.op_index("t/choice", &[], Kind::Discrete).expect("row");
    let choice = g.node(op_ix, &[(scores, NOW)], 8).expect("node");
    let weights = add(&mut g, WEIGHTS, &[], &[(scores, NOW), (choice, NOW)]);
    let kept = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (b, NOW)]);
    let other = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    let turned = [kept, other].map(|n| add(&mut g, ops::ROTATE, &[1, 2, 4], &[(n, NOW)]));
    let read = [
        (turned[0], Reach::Prefix),
        (turned[1], Reach::Prefix),
        (weights, NOW),
        (choice, NOW),
    ];
    let sum = add(&mut g, READS, &[8], &read);

    let whole = BTreeSet::from([kept, other, turned[0], turned[1]]);
    let mut own = g.clone();
    let s = split_nodes(
        &mut own,
        &LINES,
        2,
        Which::OnOneDevice {
            whole: &whole,
            placed: &[],
            once: false,
        },
        &[],
    )
    .expect("a split");
    assert_eq!(
        (&s.first[..], &s.handed[..]),
        (&[choice, weights][..], &[weights][..])
    );
    assert_eq!(s.whole, turned);
    let cut: Vec<_> = s.nodes.iter().map(|n| n.0).collect();
    assert_eq!(cut, [scores]);
    let steps = s.steps(&own).expect("steps");
    let ranks = |item: Item| -> Vec<(u64, bool)> {
        let of = steps.iter().filter(|s| s.item == item);
        of.map(|s| (s.rank, s.joint)).collect()
    };
    assert_eq!(
        ranks(Item::Compute(scores)),
        [(0, false), (1, false), (0, true)]
    );
    assert_eq!(ranks(Item::Compute(choice)), [(0, false)]);
    assert_eq!(ranks(Item::Compute(weights)), [(0, false)]);
    // No step gives them out: the program that makes them stores them on every rank.
    assert!(steps.iter().all(|s| !matches!(s.item, Item::Gather(_))));
    // What is kept is stored in one stretch behind the last of it, on each rank.
    let of_first: Vec<Item> = steps
        .iter()
        .filter(|s| s.rank == 0 && !s.joint)
        .map(|s| s.item)
        .collect();
    let end = of_first
        .iter()
        .position(|i| *i == Item::Compute(turned[1]))
        .expect("it is made");
    assert_eq!(
        of_first[end + 1..],
        [
            Item::Store(turned[0]),
            Item::Store(turned[1]),
            Item::Compute(sum)
        ]
    );

    let s = split(&mut g, &LINES, 2).expect("a split");
    assert_eq!(s.first, [scores, choice, weights]);
    assert_eq!(s.whole, []);
    assert!(turned.iter().all(|n| s.by_output(*n)));
}

/// **A node that one rank computes for all, and copies on the ranks where something reads them.**
/// Two values that each rank would keep whole are read by one placed node each; what those make is
/// put together on every rank. So each value, its store and what it is made of come to one rank,
/// and the row is one step of all. A value that a node of all ranks reads as well is on all.
/// Refused: a rank that is not there, a node given twice, and one that is also named whole.
#[test]
fn a_named_value_is_on_the_ranks_that_read_it() {
    const JOINS: &str = "t/joins";
    let made = |also: bool| {
        let (mut g, x, [a, b, _]) = small();
        let of = [a, b].map(|w| add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (w, NOW)]));
        let kept = of.map(|n| add(&mut g, ops::ROTATE, &[1, 2, 4], &[(n, NOW)]));
        let own = kept.map(|n| add(&mut g, "t/attends", &[8], &[(n, Reach::Prefix)]));
        let row = add(&mut g, JOINS, &[8], &[(own[0], NOW), (own[1], NOW)]);
        let mut reads = vec![(row, NOW)];
        reads.extend(also.then_some((kept[0], NOW)));
        let last = add(&mut g, "t/reads", &[8], &reads);
        (g, of, kept, own, row, last)
    };
    let (g, of, kept, own, row, last) = made(false);
    let whole = BTreeSet::from([of[0], of[1], kept[0], kept[1], row, last]);
    let placed = [(own[0], 0), (own[1], 1)];
    let split = |g: &ModelGraph, whole: &BTreeSet<_>, placed: &[(NodeIxWire, u64)]| {
        let mut own = g.clone();
        let which = Which::OnOneDevice {
            whole,
            placed,
            once: false,
        };
        split_nodes(&mut own, &[], 2, which, &[]).map(|s| (s, own))
    };
    let (s, graph) = split(&g, &whole, &placed).expect("a split");
    let steps = s.steps(&graph).expect("steps");
    let ranks = |steps: &[WalkStep], item: Item| -> Vec<(u64, bool)> {
        let of = steps.iter().filter(|s| s.item == item);
        of.map(|s| (s.rank, s.joint)).collect()
    };
    for r in 0..2 {
        let alone = [(r as u64, false)];
        for item in [
            Item::Compute(of[r]),
            Item::Compute(kept[r]),
            Item::Store(kept[r]),
            Item::Compute(own[r]),
        ] {
            assert_eq!(ranks(&steps, item), alone, "{item:?}");
        }
    }
    assert_eq!(ranks(&steps, Item::Compute(row)), [(0, true)]);
    assert_eq!(ranks(&steps, Item::Compute(last)), [(0, false), (1, false)]);

    // Read by a node of all ranks too, the first value is on both, and so is what it is made of.
    let (g, of, kept, own, row, last) = made(true);
    let whole = BTreeSet::from([of[0], of[1], kept[0], kept[1], row, last]);
    let placed = [(own[0], 0), (own[1], 1)];
    let (s, graph) = split(&g, &whole, &placed).expect("a split");
    let steps = s.steps(&graph).expect("steps");
    let both = [(0, false), (1, false)];
    for item in [Item::Compute(of[0]), Item::Store(kept[0])] {
        assert_eq!(ranks(&steps, item), both, "{item:?}");
    }
    assert_eq!(ranks(&steps, Item::Store(kept[1])), [(1, false)]);

    let refused = |whole: &BTreeSet<_>, placed: &[(NodeIxWire, u64)]| {
        let said = split(&g, whole, placed).err().expect("a refusal");
        assert!(said.contains("it can be one rank's alone, once"), "{said}");
    };
    refused(&whole, &[(own[0], 2)]);
    refused(&whole, &[(own[0], 0), (own[0], 1)]);
    refused(&BTreeSet::from([own[0]]), &[(own[0], 0)]);
}

/// **What is not cut is made once**, where the plan says so: by the first rank's steps, as one
/// value that all ranks get, and what later steps read of it is kept once. What a line cuts stays
/// cut. Control: without the word each rank has a copy of the same nodes.
#[test]
fn ranks_on_one_device_make_once_what_is_not_cut() {
    const READS: &str = "t/reads";
    const LINES: [DeviceOpSplit; 2] = [
        DeviceOpSplit::unsplit(READS),
        DeviceOpSplit::dense(ops::ROTATE, &[0], &[1]),
    ];
    let (mut g, x, [a, b, c]) = small();
    let made = add(&mut g, ops::MATMUL, &SQUARE, &[(x, NOW), (a, NOW)]);
    let kept = add(&mut g, ops::ROTATE, &[1, 2, 4], &[(made, NOW)]);
    let reads = add(&mut g, READS, &[8], &[(kept, Reach::Prefix)]);
    let cut = add(&mut g, ops::MATMUL, &SQUARE, &[(reads, NOW), (b, NOW)]);
    let last = add(&mut g, ops::ROTATE, &[1, 2, 4], &[(cut, NOW)]);
    // A product with whole readers alone is whole only by the list.
    let joined = add(&mut g, ops::MATMUL, &SQUARE, &[(reads, NOW), (c, NOW)]);
    add(&mut g, READS, &[8], &[(joined, NOW)]);
    let whole = BTreeSet::from([made, kept]);
    let split = |once: bool| {
        let mut own = g.clone();
        let which = Which::OnOneDevice {
            whole: &whole,
            placed: &[],
            once,
        };
        let s = split_nodes(&mut own, &LINES, 2, which, &[]).expect("a split");
        let steps = s.steps(&own).expect("steps");
        (s, steps)
    };
    let ranks = |steps: &[WalkStep], item: Item| -> Vec<(u64, PartNeedWire)> {
        let of = steps.iter().filter(|s| s.item == item && !s.joint);
        of.map(|s| (s.rank, s.part)).collect()
    };
    let (s, steps) = split(true);
    assert_eq!(
        s.nodes.iter().map(|n| n.0).collect::<Vec<_>>(),
        [cut, last, joined]
    );
    assert_eq!(ranks(&steps, Item::Compute(joined)).len(), 2);
    assert!([made, kept, reads].iter().all(|n| s.handed.contains(n)));
    assert_eq!(s.whole, [kept]);
    for item in [
        Item::Compute(made),
        Item::Compute(kept),
        Item::Store(kept),
        Item::Compute(reads),
    ] {
        assert_eq!(ranks(&steps, item), [(0, PartNeedWire::Whole)], "{item:?}");
    }
    assert_eq!(ranks(&steps, Item::Compute(cut)).len(), 2);
    // Each part reads the one value, and no copy of a rank.
    let of_copies = |s: &WalkStep| s.inputs.iter().any(|x| matches!(x, Src::Copy(..)));
    assert!(!steps.iter().any(of_copies));
    let (_, copied) = split(false);
    assert_eq!(ranks(&copied, Item::Store(kept)).len(), 2);
    assert!(copied.iter().any(of_copies));
}
