//! Values made of codes and scales. A kernel takes the two in separate buffers, a plan keeps them
//! as one value in one buffer with the scales right after the codes, and the load plan copies a
//! whole weight of this kind as one block of bytes.
use super::super::load::coded::coded;
use super::*;
use coral_plan_schema::data::ArgWire;

/// The weight of the small model: 8 rows of 8 codes in blocks of 4 by 4, so 64 codes and then 4
/// scales.
const WEIGHT: ([i64; 2], [i64; 2]) = ([8, 8], [4, 4]);
const CODES: i64 = 64;
const ALL: i64 = 80;

/// A product whose weight, port 1, is what `view` says of buffer 1 (64 bytes) and of buffer 3 (16
/// bytes), which follows the others.
fn weighed(need: &NeedWire<'_>, view: &ViewWire) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    b.contract.inputs[1].view = view.clone();
    b.contract.events[0].reads[1] = view.clone();
    b.buffers[1].bytes = Some(CODES as u64);
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(3),
        role: "scales".into(),
        bytes: Some(16),
        ..b.buffers[1].clone()
    });
    Ok(b)
}

fn in_two_buffers(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    weighed(need, &coded(WEIGHT.0, WEIGHT.1, (1, 0), (3, 0)))
}

/// An input times a weight, and the weight's node.
fn product() -> (ModelGraph, NodeIxWire) {
    let mut g = ModelGraph::default();
    let leaf = g
        .op_index(ops::INPUT, &[0], Kind::ClientInput)
        .expect("row");
    let weight = g
        .op_index(ops::WEIGHT, &[0, 64], Kind::Weight)
        .expect("row");
    let (x, w) = (
        g.node(leaf, &[], 8).expect("leaf"),
        g.node(weight, &[], 64).expect("leaf"),
    );
    let op_ix = g
        .op_index(ops::MATMUL, &[1, 8, 8, 0], Kind::Continuous)
        .expect("row");
    g.node(op_ix, &[(x, Reach::Now), (w, Reach::Now)], 8)
        .expect("node");
    (g, w)
}

/// The bytes of buffer `b` of a plan, which may share its storage with others: the sum of its own
/// tiles.
fn bytes(p: &PlanWire, b: BufferIxWire) -> i64 {
    let of = &p.frame.buffers[b.0 as usize];
    let tiles = &p.frame.allocs[of.alloc as usize].tiles;
    tiles
        .iter()
        .skip(of.first as usize)
        .take(of.count as usize)
        .map(|t| t.constant)
        .sum()
}

/// The only fact in `facts` about the whole of `node`.
fn stored(facts: &[AssertWire], node: NodeIxWire) -> (&ViewWire, &TargetWire) {
    let of = facts.iter().filter_map(|f| match f {
        AssertWire::Stores { view, target } if (target.node.base, target.node.sub) == (node, 0) => {
            Some((view, target))
        }
        _ => None,
    });
    let of: Vec<_> = of.collect();
    assert_eq!(of.len(), 1, "one fact of {node:?}");
    of[0]
}

/// **A weight of codes and scales, from the host's buffer to the kernel.** Wherever it lies whole,
/// it is one buffer of 80 bytes with the first scale at byte 64, and both copies move all 80.
#[test]
fn a_whole_weight_of_codes_and_scales_is_one_block_of_bytes() {
    let (g, w) = product();
    let d = on_one(&g, &[(ops::MATMUL, 4, in_two_buffers)]);
    let (serving, load) = (&d.plans[0], &d.plans[d.plans.len() - 1]);
    let whole = |b: BufferIxWire| coded(WEIGHT.0, WEIGHT.1, (b.0, 0), (b.0, CODES));
    for (plan, facts) in [
        (serving, &serving.entry),
        (serving, &serving.exit),
        (load, &load.entry),
        (load, &load.exit),
    ] {
        let (view, target) = stored(facts, w);
        let b = view.cells[0].buffer;
        assert_eq!((view, bytes(plan, b)), (&whole(b), ALL));
        assert_eq!(
            [&target.group, &target.index].map(|t| t.linear.constant),
            [-1, 0]
        );
    }
    // The kernel's two pointers for the one weight point into that buffer too.
    let unit = serving
        .units
        .iter()
        .find(|u| u.binding.inputs.iter().any(|t| t.node.base == w))
        .expect("a unit");
    let of = &d.contracts[unit.contract.0 as usize];
    let b = stored(&serving.entry, w).0.cells[0].buffer;
    assert_eq!(
        (&of.inputs[1].view, &of.events[0].reads[1]),
        (&whole(b), &whole(b))
    );
    // Host to slot and slot to GPU: each copies all the bytes, and the second reads what the first
    // wrote.
    let copies: Vec<&ContractWire> = load
        .units
        .iter()
        .map(|u| &d.contracts[u.contract.0 as usize])
        .collect();
    let copies: Vec<_> = copies
        .into_iter()
        .filter(|c| c.inputs.iter().any(|p| p.view.cells.len() == 2))
        .collect();
    assert_eq!(copies.len(), 2);
    for c in &copies {
        let [from, to] = [&c.inputs[0].view, &c.outputs[0].view].map(|v| (v, v.cells[0].buffer));
        assert_eq!((from.0, to.0), (&whole(from.1), &whole(to.1)));
        let sizes = c.events[0].launches[0].args.iter().filter_map(|a| match a {
            ArgWire::Scalar { value, .. } => Some(value.linear.constant),
            _ => None,
        });
        assert_eq!(
            (sizes.collect::<Vec<_>>(), &c.body[..]),
            (vec![ALL], &[][..])
        );
    }
    assert_eq!(copies[0].outputs[0].view, copies[1].inputs[0].view);
}

/// The row of eight codes that one kernel writes and the next reads: two blocks of 4, so 8 codes
/// and 2 scales.
fn row(codes: u64, scales: u64) -> ViewWire {
    coded([1, 8], [1, 4], (codes, 0), (scales, 0))
}

/// A kernel that writes codes to buffer 2 and scales to buffer 3.
fn writes_codes(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    let view = ViewWire {
        write_units: row(2, 3).cells,
        ..row(2, 3)
    };
    b.contract.outputs[0].view = view.clone();
    b.contract.events[0].writes = vec![view];
    b.buffers[2].bytes = Some(8);
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(3),
        role: "scales".into(),
        bytes: Some(8),
        ..b.buffers[2].clone()
    });
    Ok(b)
}

/// A kernel that reads the scales from buffer 0 and the codes, `size` bytes of them, from buffer 2,
/// so it lists the buffer that comes later in the plan first.
fn reads_codes_of(need: &NeedWire<'_>, size: Option<u64>) -> Result<BuiltWire, &'static str> {
    let mut b = alone(need)?;
    b.contract.inputs[0].view = row(2, 0);
    b.contract.events[0].reads = vec![row(2, 0)];
    b.buffers[0].bytes = Some(8);
    b.buffers.push(BufferRoleWire {
        buffer: BufferIxWire(2),
        role: "codes".into(),
        bytes: size,
        ..b.buffers[0].clone()
    });
    Ok(b)
}

fn reads_codes(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    reads_codes_of(need, Some(8))
}

fn reads_codes_without_a_size(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    reads_codes_of(need, None)
}

/// [`product`] and an operator that reads its row, with the product's node.
fn read_after() -> (ModelGraph, NodeIxWire) {
    let (mut g, w) = product();
    let made = NodeIxWire(w.0 + 1);
    let read = g.op_index(READ, &[4], Kind::Continuous).expect("row");
    g.node(read, &[(made, Reach::Now)], 8).expect("node");
    (g, made)
}

/// **A row of codes and scales within a step.** Writer and reader have the scales after the codes,
/// whichever buffer a kernel lists first. If the two buffers lay over each other, the kernel that
/// writes both would overwrite one with the other.
#[test]
fn a_rows_scales_are_written_and_read_behind_its_codes() {
    let (g, made) = read_after();
    let d = on_one(
        &g,
        &[(ops::MATMUL, 4, writes_codes), (READ, 1, reads_codes)],
    );
    let unit = |f: fn(&BindingWire) -> &[TargetWire]| {
        let unit = d.plans[0]
            .units
            .iter()
            .find(|u| f(&u.binding).iter().any(|t| t.node.base == made))
            .expect("a unit");
        &d.contracts[unit.contract.0 as usize]
    };
    let (writer, reader) = (unit(|b| &b.outputs), unit(|b| &b.inputs));
    let b = writer.outputs[0].view.cells[0].buffer;
    let cells = coded([1, 8], [1, 4], (b.0, 0), (b.0, 8)).cells;
    assert_eq!(
        [
            &writer.outputs[0].view,
            &writer.events[0].writes[0],
            &reader.inputs[0].view
        ]
        .map(|v| &v.cells),
        [&cells; 3]
    );
    assert_eq!(
        (&writer.outputs[0].view.write_units, bytes(&d.plans[0], b)),
        (&cells, 16)
    );
}

/// Planted: the size of the codes is unknown, so the scales have no place after them.
#[test]
fn scales_behind_codes_of_an_unknown_size_are_refused() {
    let (g, _) = read_after();
    let got = try_on_one(
        &g,
        &[
            (ops::MATMUL, 4, writes_codes),
            (READ, 1, reads_codes_without_a_size),
        ],
    )
    .err();
    assert_eq!(
        got,
        Some(BuildError::Split {
            entry: READ.into(),
            buffer: 0
        })
    );
}

/// A kernel that has the whole weight in buffer 1, its codes from byte `codes` and its scales from
/// byte `scales`.
fn itself(need: &NeedWire<'_>, codes: i64, scales: i64) -> Result<BuiltWire, &'static str> {
    let mut b = weighed(need, &coded(WEIGHT.0, WEIGHT.1, (1, codes), (1, scales)))?;
    b.buffers.pop();
    b.buffers[1].bytes = Some(ALL as u64 + 8);
    Ok(b)
}

fn a_third_cell(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut b = itself(need, 0, CODES)?;
    let third = CellWire {
        buffer: BufferIxWire(1),
        offset: AffineWire {
            linear: lin(ALL),
            words: vec![],
        },
        width: 4,
    };
    b.contract.inputs[1].view.cells.push(third.clone());
    b.contract.events[0].reads[1].cells.push(third);
    Ok(b)
}

/// Planted: a whole weight whose scales do not come right after its codes, or that has a third
/// cell, is refused by its node. Control: the right layout, from a kernel that takes both in one
/// buffer.
#[test]
fn a_weight_whose_scales_lie_elsewhere_is_refused() {
    let (g, w) = product();
    let of = |build: Build| try_on_one(&g, &[(ops::MATMUL, 4, build)]).err();
    assert_eq!(of(|n| itself(n, 0, CODES)), None);
    let elsewhere = "its scales do not lie right behind its codes";
    let wrong: [(&str, Build, &str); 5] = [
        ("scales in front", |n| itself(n, 16, 0), elsewhere),
        ("scales on the codes", |n| itself(n, 0, 0), elsewhere),
        (
            "scales one scale early",
            |n| itself(n, 0, CODES - 4),
            elsewhere,
        ),
        ("a gap", |n| itself(n, 0, CODES + 4), elsewhere),
        (
            "a third cell",
            a_third_cell,
            "it does not read one cell a number",
        ),
    ];
    for (what, build, why) in wrong {
        assert_eq!(
            of(build),
            Some(BuildError::WeightPart {
                node: w.0,
                sub: 0,
                why
            }),
            "{what}"
        );
    }
}
