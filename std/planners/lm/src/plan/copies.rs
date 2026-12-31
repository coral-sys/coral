//! The units that move bytes and compute nothing: the host's copy of an execution's inbox into the
//! staging slot, the upload to a device, the read-back of an output, and the host's read of it.
//! Each is one contract with one launch, and a binding that names what it moves.
use super::{visit, BuildError, Target};
use coral_plan_schema::data::{
    AffineWire, AssertWire, BindingWire, CellWire, ContractWire, EventWire, VarWire, LinearWire,
    TargetWire, ViewWire, OperandWire, OutputWire, PortWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::copy::{copy_launch, host_read_launch, words_equal, CodeOfRank, Copier};

/// A client leaf that a unit reads on a device: its rank and node, whether the unit reads the
/// gathered copy at the picks, and the view and target of the reading port.
pub(super) struct Leaf {
    pub(super) rank: u64,
    pub(super) node: NodeIxWire,
    pub(super) gathered: bool,
    pub(super) view: ViewWire,
    pub(super) target: TargetWire,
}

/// The inputs in one block: its leaves, all with one item count, the facts that the upload states
/// about its tables, and the block itself.
pub(super) struct Upload<'a> {
    pub(super) leaves: Vec<&'a Leaf>,
    pub(super) items: ParamIxWire,
    pub(super) facts: Vec<AssertWire>,
    /// The block on each side (device, slot, inbox), one buffer each.
    pub(super) whole: [BufferIxWire; 3],
    pub(super) bytes: u64,
}

/// The `bytes` bytes of buffer `b` from byte `at` on, in order, as one flat block. The units of a
/// write are its cells.
pub(super) fn block_bytes(b: BufferIxWire, at: i64, bytes: u64, write: bool) -> ViewWire {
    let lin = |c: i64, terms: Vec<(i64, VarWire)>| LinearWire {
        constant: c,
        terms,
        stride_terms: vec![],
    };
    let cell = || CellWire {
        buffer: b,
        offset: AffineWire {
            linear: lin(at, vec![(1, VarWire::Dim(0))]),
            words: vec![],
        },
        width: 1,
    };
    ViewWire {
        rank: 1,
        bounds: vec![lin(bytes as i64, vec![])],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0, vec![]),
    }
}

/// The 32-bit words in the first `bytes` bytes of buffer `b`, in order. The units of a write are
/// its cells.
pub(super) fn block_words(b: BufferIxWire, bytes: u64, write: bool) -> ViewWire {
    let lin = |c: i64| LinearWire {
        constant: c,
        terms: vec![],
        stride_terms: vec![],
    };
    let offset = || AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(4, VarWire::Dim(0))],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let cell = || CellWire {
        buffer: b,
        offset: offset(),
        width: 4,
    };
    ViewWire {
        rank: 1,
        bounds: vec![lin((bytes / 4) as i64)],
        guards: vec![],
        cells: vec![cell()],
        write_units: if write { vec![cell()] } else { vec![] },
        codec: 0,
        lane: lin(0),
    }
}

impl Upload<'_> {
    /// The view of leaf `l` in the block of `side` (0 device, 1 slot, 2 inbox): the same cells on
    /// each side, since the three blocks are laid out alike.
    pub(super) fn in_block(&self, side: usize, l: &Leaf) -> ViewWire {
        moved(&l.view, self.whole[side])
    }
}

/// The view `v` as a write. If it has no write units, its cells become its write units.
pub(super) fn writing(v: ViewWire) -> ViewWire {
    let mut v = v;
    if v.write_units.is_empty() {
        v.write_units = v
            .cells
            .iter()
            .map(|c| CellWire {
                buffer: c.buffer,
                offset: c.offset.clone(),
                width: c.width,
            })
            .collect();
    }
    v
}

/// The view `v` on buffer `b`, with the same cells.
pub(super) fn moved(v: &ViewWire, b: BufferIxWire) -> ViewWire {
    let mut m = v.clone();
    for c in m.cells.iter_mut().chain(m.write_units.iter_mut()) {
        c.buffer = b;
    }
    m
}

/// The host unit before an upload: one event with one launch of the host's copy, which has no peer,
/// and no body. It copies the execution's inbox block into the staging slot, byte for byte, so each
/// leaf lies in the slot at the cells from which the upload reads it. The entry facts that it needs
/// are returned too: the inbox stores the leaves.
pub(super) fn fill_contract(
    g: &Upload<'_>,
    kernel: u64,
    t: &Target,
) -> Result<(ContractWire, BindingWire, Vec<AssertWire>), BuildError> {
    let leaves = &g.leaves;
    let konst = |c: i64| AffineWire {
        linear: LinearWire {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let port = |l: &Leaf| PortWire {
        view: g.in_block(2, l),
        members: konst(1),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    let inputs: Vec<PortWire> = leaves.iter().map(|l| port(l)).collect();
    let outputs = leaves
        .iter()
        .enumerate()
        .map(|(i, l)| OutputWire {
            view: g.in_block(1, l),
            source: OperandWire::Input(i as u64),
            live: vec![],
            pin: None,
        })
        .collect();
    let [_, slot, inbox] = g.whole;
    let by = Copier {
        device: HOST,
        peer: None,
        digest: &t.host_copy_digest,
    };
    let launch = copy_launch(
        CodeOfRank { kernel, rank: 0 },
        by,
        (inbox, konst(0)),
        (slot, konst(0)),
        konst(g.bytes as i64),
    );
    let (group, index) = match leaves.first() {
        Some(l) => (l.target.group.clone(), l.target.index.clone()),
        None => (konst(0), konst(0)),
    };
    let rows = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Param(g.items))],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let contract = ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads: vec![block_words(inbox, g.bytes, false)],
            writes: vec![block_words(slot, g.bytes, true)],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: if leaves.is_empty() { konst(0) } else { rows },
        inputs,
        body: vec![],
        outputs,
    };
    let mut binding = empty_binding();
    binding.item_group = group;
    binding.item_index = index;
    binding.inputs = leaves.iter().map(|l| l.target.clone()).collect();
    binding.outputs = leaves.iter().map(|l| l.target.clone()).collect();
    let entry = leaves
        .iter()
        .map(|l| AssertWire::Stores {
            view: g.in_block(2, l),
            target: l.target.clone(),
        })
        .collect();
    Ok((contract, binding, entry))
}

/// Adds to `contract`, after its other facts, that the first `bytes` bytes of buffer `to` have the
/// words of buffer `from`. Refused: a block that is not a whole number of words.
pub(super) fn state_copy(
    contract: &mut ContractWire,
    to: BufferIxWire,
    from: BufferIxWire,
    bytes: u64,
) -> Result<(), BuildError> {
    if !bytes.is_multiple_of(4) {
        return Err(BuildError::BlockWords { bytes });
    }
    if let Some(e) = contract.events.last_mut() {
        e.int_post.extend(words_equal(to, from, (bytes / 4) as i64));
    }
    Ok(())
}

/// The unit that uploads a step's inputs: one event with one launch of the backend's copy from the
/// host to the device, and no body. It writes the whole block, that is every table, whose facts its
/// `int_post` states, and every client leaf, from the slot to the device cells where the reading
/// units find it. Its input ports read the leaves in the slot, where the unit of `fill_contract`
/// stored them.
pub(super) fn upload_contract(
    g: &Upload<'_>,
    kernel: u64,
    t: &Target,
    rank: u64,
) -> Result<(ContractWire, BindingWire), BuildError> {
    let leaves = &g.leaves;
    let facts = g.facts.iter().map(AssertWire::clone).collect();
    let konst = |c: i64| AffineWire {
        linear: LinearWire {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let [device, slot, _] = g.whole;
    let writes = vec![block_words(device, g.bytes, true)];
    let reads = vec![block_words(slot, g.bytes, false)];
    let inputs: Vec<PortWire> = leaves
        .iter()
        .map(|l| PortWire {
            view: g.in_block(1, l),
            members: konst(1),
            zero: vec![],
            mirror: None,
            pin: None,
        })
        .collect();
    // Item i copies row i of every leaf. The targets of all leaves have the same key for an item,
    // and the binding takes that key.
    let (group, index) = match leaves.first() {
        Some(l) => (l.target.group.clone(), l.target.index.clone()),
        None => (konst(0), konst(0)),
    };
    let key = |t: &TargetWire| (visit::affine_text(&t.group), visit::affine_text(&t.index));
    if let Some(l) = leaves
        .iter()
        .find(|l| key(&l.target) != key(&leaves[0].target))
    {
        return Err(BuildError::UploadKeys { node: l.node.0 });
    }
    let outputs = leaves
        .iter()
        .enumerate()
        .map(|(i, l)| OutputWire {
            view: g.in_block(0, l),
            source: OperandWire::Input(i as u64),
            live: vec![],
            pin: None,
        })
        .collect();
    let by = Copier {
        device: t.device(rank),
        peer: Some(HOST),
        digest: &t.copy_digest,
    };
    let launch = copy_launch(
        CodeOfRank { kernel, rank },
        by,
        (slot, konst(0)),
        (device, konst(0)),
        konst(g.bytes as i64),
    );
    let rows = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![(1, VarWire::Param(g.items))],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let contract = ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads,
            writes,
            int_pre: vec![],
            int_post: facts,
        }],
        items: if leaves.is_empty() { konst(0) } else { rows },
        inputs,
        body: vec![],
        outputs,
    };
    let mut binding = empty_binding();
    binding.item_group = group;
    binding.item_index = index;
    binding.inputs = leaves.iter().map(|l| l.target.clone()).collect();
    binding.outputs = leaves.iter().map(|l| l.target.clone()).collect();
    Ok((contract, binding))
}

/// Without a coordinate or a guard: the sum of `words`, signed 32-bit words at fixed places, is at
/// least 0.
fn flat_fact(words: &[(i64, BufferIxWire, i64)]) -> AssertWire {
    let number = |constant| LinearWire {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    let word = |&(by, buffer, at): &_| {
        (
            by,
            WordWire {
                buffer,
                index: number(at),
                kind: WordKindWire::I32,
            },
        )
    };
    let conclusion = AffineWire {
        linear: number(0),
        words: words.iter().map(word).collect(),
    };
    AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion,
    }
}

/// Word `at` of buffer `b` is there: it is at least 0.
pub(super) fn word_is_there(b: BufferIxWire, at: i64) -> AssertWire {
    flat_fact(&[(1, b, at)])
}

/// Word `at` of `dst` is word `at` of `src`: two facts, one each way.
fn word_arrives(dst: BufferIxWire, src: BufferIxWire, at: i64) -> [AssertWire; 2] {
    [
        flat_fact(&[(1, dst, at), (-1, src, at)]),
        flat_fact(&[(1, src, at), (-1, dst, at)]),
    ]
}

/// The unit that reads a graph output back: one event with one launch of the backend's copy from
/// the device to the host, and no body. It reads the output where the unit that made it wrote it
/// (`view`, `target`, over `items`) and writes the same cells of the host buffer `outbox`.
///
/// `counts` are the indexes of 32-bit words after the output. Each is a count that an earlier unit
/// left there and said to be at least 0. The copy says of each that it arrives.
pub(super) fn readback_contract(
    view: &ViewWire,
    target: &TargetWire,
    items: AffineWire,
    outbox: BufferIxWire,
    (kernel, bytes): (u64, u64),
    counts: &[i64],
    t: &Target,
) -> (ContractWire, BindingWire) {
    let konst = |c: i64| AffineWire {
        linear: LinearWire {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let src = visit::view_cells(view)
        .first()
        .copied()
        .unwrap_or(BufferIxWire(0));
    // The peer is the row of the reading host, where the output goes.
    let by = Copier {
        device: t.device(0),
        peer: Some(t.ranks.len() as u64 + 1),
        digest: &t.copy_digest,
    };
    let launch = copy_launch(
        CodeOfRank { kernel, rank: 0 },
        by,
        (src, konst(0)),
        (outbox, konst(0)),
        konst(bytes as i64),
    );
    let inputs = vec![PortWire {
        view: view.clone(),
        members: konst(1),
        zero: vec![],
        mirror: None,
        pin: None,
    }];
    let contract = ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            // One block on each side: the first `bytes` bytes of `src`, written to the start of
            // `outbox`. The output is a leaf inside the block.
            reads: vec![block_words(src, bytes, false)],
            writes: vec![block_words(outbox, bytes, true)],
            int_pre: counts.iter().map(|at| word_is_there(src, *at)).collect(),
            int_post: counts
                .iter()
                .flat_map(|at| word_arrives(outbox, src, *at))
                .collect(),
        }],
        items,
        inputs,
        body: vec![],
        outputs: vec![OutputWire {
            view: moved(view, outbox),
            source: OperandWire::Input(0),
            live: vec![],
            pin: None,
        }],
    };
    let mut binding = empty_binding();
    binding.item_group = target.group.clone();
    binding.item_index = target.index.clone();
    binding.inputs = vec![target.clone()];
    binding.outputs = vec![target.clone()];
    (contract, binding)
}

/// The unit of the reading host: one event with one launch on host row `reader`, without a peer. It
/// reads `block`, all that the read-back wrote, and has no writes, inputs or outputs.
pub(super) fn host_read_contract(block: ViewWire, reader: u64, t: &Target) -> ContractWire {
    let konst = |c: i64| AffineWire {
        linear: LinearWire {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    let launch = host_read_launch(reader, &t.host_read_digest);
    ContractWire {
        events: vec![EventWire {
            launches: vec![launch],
            preds: vec![],
            reads: vec![block],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        }],
        items: konst(1),
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    }
}

/// A binding that names no node, for a unit that computes nothing.
pub(super) fn empty_binding() -> BindingWire {
    let zero = || AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    };
    BindingWire {
        body_nodes: vec![],
        item_group: zero(),
        item_index: zero(),
        inputs: vec![],
        outputs: vec![],
    }
}

/// The host's row of the device table.
pub(super) const HOST: u64 = 0;
