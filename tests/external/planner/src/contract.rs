//! What each piece of work reads and writes, as Coral's plan data says it: the kernel of a node, a
//! copy, and the host's read of the token.
//!
//! The kernels are made up. Kernel `3 + i` computes operator `i` of the model for one row, and its
//! code digest is that number repeated. A record has one row: the frame's parameter 0 counts it. A
//! row of the record has the key `(-2, row)`, a weight `(-1, 0)`, the step that loaded it.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::model::ReferenceModelWire;
use std::collections::BTreeMap;

/// The host whose code fills what the device copies.
pub const HOST: u64 = 0;
/// The device.
pub const DEVICE: u64 = 1;
/// The host whose code reads the token.
pub const READER: u64 = 2;

/// A contract, and which values of the graph it is about.
pub type Work = (ContractWire, BindingWire);

const ROW: VarWire = VarWire::Dim(0);
const NUMBER: VarWire = VarWire::Dim(2);

fn linear(constant: u64, terms: Vec<(i64, VarWire)>) -> LinearWire {
    LinearWire {
        constant: constant as i64,
        terms,
        stride_terms: vec![],
    }
}

/// The number `n`.
pub fn number(n: u64) -> LinearWire {
    linear(n, vec![])
}

/// The rows of the record.
pub fn rows() -> LinearWire {
    linear(0, vec![(1, VarWire::Param(ParamIxWire(0)))])
}

fn plain(linear: LinearWire) -> AffineWire {
    AffineWire {
        linear,
        words: vec![],
    }
}

fn key(group: i64) -> AffineWire {
    plain(LinearWire {
        constant: group,
        terms: vec![],
        stride_terms: vec![],
    })
}

/// A value in memory: where its numbers lie, and its name.
#[derive(Clone)]
pub struct Stored {
    view: ViewWire,
    target: TargetWire,
}

impl Stored {
    /// The same value in the same form in buffer `b`.
    pub fn at(&self, b: BufferIxWire) -> Stored {
        let mut moved = self.clone();
        moved
            .view
            .cells
            .iter_mut()
            .chain(&mut moved.view.write_units)
            .for_each(|c| c.buffer = b);
        moved
    }

    /// The same as what a launch writes.
    pub fn written(mut self) -> Stored {
        self.view.write_units = self.view.cells.clone();
        self
    }

    /// The fact that it is there.
    pub fn fact(self) -> AssertWire {
        AssertWire::Stores {
            view: self.view,
            target: self.target,
        }
    }
}

/// One launch of the made-up code `kernel`.
fn launch(
    kernel: u64,
    device: u64,
    peer: Option<u64>,
    args: Vec<ArgWire>,
) -> Result<LaunchWire, String> {
    let byte = u8::try_from(kernel)
        .map_err(|_| "the model has more operators than there are made-up kernels")?;
    // A copy and the host's code have no grid.
    let grid = || {
        if kernel < 3 {
            vec![]
        } else {
            vec![plain(number(1)); 3]
        }
    };
    let (grid, block) = (grid(), grid());
    Ok(LaunchWire {
        kernel,
        rank: 0,
        device,
        digest: vec![byte; 32],
        grid,
        block,
        peer,
        args,
        comm: None,
    })
}

fn pointer(buffer: BufferIxWire) -> ArgWire {
    ArgWire::Ptr {
        buffer,
        offset: plain(number(0)),
    }
}

fn scalar(value: u64) -> ArgWire {
    ArgWire::Scalar {
        value: plain(number(value)),
        width: 8,
    }
}

fn event(launch: LaunchWire, reads: Vec<ViewWire>, writes: Vec<ViewWire>) -> EventWire {
    EventWire {
        launches: vec![launch],
        preds: vec![],
        reads,
        writes,
        int_pre: vec![],
        int_post: vec![],
    }
}

fn port(view: ViewWire) -> PortWire {
    PortWire {
        view,
        members: plain(number(1)),
        zero: vec![],
        mirror: None,
        pin: None,
    }
}

/// The values of a model: how each lies in memory, and what computes it.
pub struct Values<'a>(pub &'a ReferenceModelWire);

impl Values<'_> {
    fn node(&self, n: u64) -> Result<&NodeWire, String> {
        self.0
            .data
            .graph
            .nodes
            .get(n as usize)
            .ok_or_else(|| format!("the graph has no node {n}"))
    }

    /// The node is of that kind.
    pub fn is(&self, n: u64, kind: &OpKindWire) -> bool {
        self.node(n)
            .is_ok_and(|node| self.0.data.graph.kinds.get(node.op as usize) == Some(kind))
    }

    fn len(&self, n: u64) -> Result<u64, String> {
        self.0
            .data
            .graph
            .lens
            .get(n as usize)
            .copied()
            .ok_or_else(|| format!("node {n} has no length"))
    }

    /// The number of the value's format in the model's list, and the bytes of one of its numbers.
    fn format(&self, n: u64) -> Result<(u64, u64), String> {
        let leaf = self.0.data.leaves.iter().find(|l| l.node.0 == n);
        let id = leaf.map_or("coral/f32", |l| l.codec.id.as_str());
        let at = self
            .0
            .codecs
            .iter()
            .position(|c| c.id == id)
            .ok_or_else(|| format!("the model lists no {id}"))?;
        Ok((at as u64, if id == "coral/i64" { 8 } else { 4 }))
    }

    /// The bytes of the value of one row.
    pub fn bytes(&self, n: u64) -> Result<u64, String> {
        Ok(self.format(n)?.1 * self.len(n)?)
    }

    /// The value of node `n` in buffer `b`, for each of `count` rows. A weight is the same for
    /// every row.
    pub fn stored(&self, n: u64, b: BufferIxWire, count: LinearWire) -> Result<Stored, String> {
        let ((codec, width), len) = (self.format(n)?, self.len(n)?);
        let every = self.is(n, &OpKindWire::Weight);
        let row = if every {
            None
        } else {
            Some(((width * len) as i64, ROW))
        };
        let offset = plain(linear(
            0,
            row.into_iter().chain([(width as i64, NUMBER)]).collect(),
        ));
        let view = ViewWire {
            rank: 3,
            bounds: vec![count, number(1), number(len)],
            guards: vec![],
            cells: vec![CellWire {
                buffer: b,
                offset,
                width,
            }],
            write_units: vec![],
            codec,
            lane: number(0),
        };
        let (group, index) = if every {
            (-1, number(0))
        } else {
            (-2, linear(0, vec![(1, ROW)]))
        };
        let target = TargetWire {
            node: self.node_id(n),
            group: key(group),
            index: plain(index),
            element: plain(linear(0, vec![(1, NUMBER)])),
            pin: None,
        };
        Ok(Stored { view, target })
    }

    fn node_id(&self, n: u64) -> NodeIdWire {
        NodeIdWire {
            base: NodeIxWire(n),
            sub: 0,
        }
    }

    /// The kernel of node `n`: it reads the node's inputs and stores its value, each where `place`
    /// says.
    pub fn kernel(&self, n: u64, place: &BTreeMap<u64, BufferIxWire>) -> Result<Work, String> {
        let node = self.node(n)?;
        let at = |n: u64| {
            place
                .get(&n)
                .copied()
                .ok_or_else(|| format!("node {n} has no place"))
        };
        let mut sources: Vec<u64> = vec![];
        let mut operands = vec![];
        for input in &node.inputs {
            let source = input.source.base.0;
            let port = sources
                .iter()
                .position(|s| *s == source)
                .unwrap_or(sources.len());
            if port == sources.len() {
                sources.push(source);
            }
            operands.push(OperandWire::Input(port as u64));
        }
        let (mut ports, mut found, mut reads, mut args) = (vec![], vec![], vec![], vec![]);
        for s in sources {
            let Stored { view, target } = self.stored(s, at(s)?, rows())?;
            ports.push(port(view));
            found.push(target);
            reads.push(self.stored(s, at(s)?, number(1))?.view);
            args.push(pointer(at(s)?));
        }
        let Stored { view, target } = self.stored(n, at(n)?, rows())?.written();
        let writes = vec![self.stored(n, at(n)?, number(1))?.written().view];
        args.push(pointer(at(n)?));
        let words = &self
            .0
            .data
            .ops
            .get(node.op as usize)
            .ok_or("a node has no operator")?
            .attributes;
        args.extend(words.iter().map(|w| scalar(*w)));
        let contract = ContractWire {
            events: vec![event(
                launch(3 + node.op, DEVICE, None, args)?,
                reads,
                writes,
            )],
            items: plain(rows()),
            inputs: ports,
            body: vec![BodyNodeWire {
                op: node.op,
                args: operands,
                len: plain(number(self.len(n)?)),
            }],
            outputs: vec![OutputWire {
                view,
                source: OperandWire::Body(0),
                live: vec![],
                pin: None,
            }],
        };
        let binding = BindingWire {
            body_nodes: vec![self.node_id(n)],
            item_group: key(-2),
            item_index: plain(linear(0, vec![(1, ROW)])),
            inputs: found,
            outputs: vec![target],
        };
        Ok((contract, binding))
    }
}

/// Who copies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mover {
    /// The host's code, from one of its buffers to another.
    Fill,
    /// The device, from the host.
    Upload,
    /// The device, to the host that reads.
    ReadBack,
}

/// The first `bytes` bytes of a buffer, as one block.
fn block(buffer: BufferIxWire, bytes: u64, write: bool) -> ViewWire {
    let cells = vec![CellWire {
        buffer,
        offset: plain(linear(0, vec![(1, ROW)])),
        width: 1,
    }];
    let write_units = if write { cells.clone() } else { vec![] };
    ViewWire {
        rank: 1,
        bounds: vec![number(bytes)],
        guards: vec![],
        cells,
        write_units,
        codec: 0,
        lane: number(0),
    }
}

/// The copy of `value`, all `bytes` of it, from the start of buffer `from` to that of `to`.
pub fn copy(
    value: &Stored,
    from: BufferIxWire,
    to: BufferIxWire,
    bytes: u64,
    by: Mover,
) -> Result<Work, String> {
    let (kernel, device, peer) = match by {
        Mover::Fill => (1, HOST, None),
        Mover::Upload => (0, DEVICE, Some(HOST)),
        Mover::ReadBack => (0, DEVICE, Some(READER)),
    };
    let launch = launch(
        kernel,
        device,
        peer,
        vec![pointer(from), pointer(to), scalar(bytes)],
    )?;
    let contract = ContractWire {
        events: vec![event(
            launch,
            vec![block(from, bytes, false)],
            vec![block(to, bytes, true)],
        )],
        items: plain(value.view.bounds[0].clone()),
        inputs: vec![port(value.at(from).view)],
        body: vec![],
        outputs: vec![OutputWire {
            view: value.at(to).view,
            source: OperandWire::Input(0),
            live: vec![],
            pin: None,
        }],
    };
    let target = &value.target;
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: target.group.clone(),
        item_index: target.index.clone(),
        inputs: vec![target.clone()],
        outputs: vec![target.clone()],
    };
    Ok((contract, binding))
}

/// The host's read of the first `bytes` bytes of `buffer`. It stores nothing.
pub fn host_read(buffer: BufferIxWire, bytes: u64) -> Result<Work, String> {
    let event = event(
        launch(2, READER, None, vec![])?,
        vec![block(buffer, bytes, false)],
        vec![],
    );
    let none = || key(0);
    let items = plain(number(1));
    let contract = ContractWire {
        events: vec![event],
        items,
        inputs: vec![],
        body: vec![],
        outputs: vec![],
    };
    let binding = BindingWire {
        body_nodes: vec![],
        item_group: none(),
        item_index: none(),
        inputs: vec![],
        outputs: vec![],
    };
    Ok((contract, binding))
}
