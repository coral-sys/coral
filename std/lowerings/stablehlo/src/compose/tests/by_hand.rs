//! Small contracts written out as the entries' texts give them: one launch, whose pointers are the
//! buffers in the order in which they are named.
use super::super::view::{linear, sum, word};
use crate::calls::{plain_on, Generation, PinnedCall, PinnedCalls};
use crate::ir::{Element, Module};
use crate::checked::unit::{refusals, Unchecked, WhoHasWhat};
use crate::layout::{ArrayAt, BufferArrays, MeshShape};
use crate::why::EmitError;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, NodeIxWire, ParamIxWire, StreamIxWire};
use coral_plan_schema::program::{ProgramArrayWire, ProgramPlaceWire};

/// Which of [`CODECS`] is FP8 codes without their scales.
pub(super) const PLAIN_CODES: u64 = 9;
/// The formats, by the numbers that a view has for them.
const CODECS: [(&str, Element, &[u64]); 15] = [
    ("coral/bf16", Element::Bf16, &[]),
    ("coral/f32", Element::F32, &[]),
    ("coral/i32", Element::I32, &[]),
    ("coral/u32", Element::U32, &[]),
    ("coral/i64", Element::I64, &[]),
    ("coral/ue8m0", Element::U8, &[]),
    ("coral/fp8-e4m3-blk", Element::F8E4M3Fn, &[0]),
    ("coral/fp8-e4m3-blk", Element::F8E4M3Fn, &[1]),
    ("coral/fp8-e4m3-blk", Element::F8E4M3Fn, &[2]),
    ("coral/fp8-e4m3", Element::F8E4M3Fn, &[]),
    ("coral/u8", Element::U8, &[]),
    ("coral/u8-within", Element::U8, &[118, 129]),
    ("coral/i64-within", Element::I64, &[0, 255]),
    // One more than an i32 has: no table in 32-bit words has such numbers.
    ("coral/i64-within", Element::I64, &[0, 1 << 31]),
    // One word is no bounds.
    ("coral/i64-within", Element::I64, &[255]),
];

/// How many rows are live, a parameter of the plan.
pub(super) const LIVE: VarWire = VarWire::Param(ParamIxWire(0));
/// How many requests are.
pub(super) const REQUESTS: VarWire = VarWire::Param(ParamIxWire(1));
/// How many pages.
pub(super) const PAGES: VarWire = VarWire::Param(ParamIxWire(2));

pub(super) fn dim(d: u64) -> VarWire {
    VarWire::Dim(d)
}

/// A sum without a word.
pub(super) fn plain(constant: i64, terms: &[(i64, VarWire)]) -> AffineWire {
    sum(constant, terms, &[])
}

/// A unit in the making.
#[derive(Clone, Debug)]
pub(super) struct Hand {
    /// The contract.
    pub contract: ContractWire,
    /// Its operators.
    pub ops: Vec<RegisteredSpecWire>,
    /// Of each whether the model computes or chooses by it.
    pub kinds: Vec<OpKindWire>,
    /// The arrays of its buffers.
    pub arrays: BufferArrays,
    /// The ranges of the launch's parameters, which the contract asks for as facts: the rows, the
    /// requests, the pages.
    pub params: Vec<(i64, i64)>,
    /// The number of the first buffer.
    pub first: u64,
    /// The rows that the program is made for.
    pub rows: i64,
}

impl Hand {
    /// The number of the format of codes with f32 scales. Behind it stand those with a power of two
    /// in a byte and with bf16 scales.
    pub(super) const SCALED: u64 = 6;

    /// No port, no output, for steps of up to `rows` rows. Its buffers count from `first`.
    pub(super) fn new(rows: i64, first: u64) -> Self {
        let launch = LaunchWire {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid: vec![],
            block: vec![],
            peer: None,
            args: vec![],
            comm: None,
        };
        let event = EventWire {
            launches: vec![launch],
            preds: vec![],
            reads: vec![],
            writes: vec![],
            int_pre: vec![],
            int_post: vec![],
        };
        let contract = ContractWire {
            events: vec![event],
            items: plain(0, &[(1, LIVE)]),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        };
        Hand {
            contract,
            ops: vec![],
            kinds: vec![],
            arrays: BufferArrays::default(),
            params: vec![(0, rows), (0, 2), (1, 4)],
            first,
            rows,
        }
    }

    /// A buffer that holds this array, whole on every chip, and a pointer to it.
    pub(super) fn array(&mut self, element: Element, shape: &[u64]) -> BufferIxWire {
        let buffer = BufferIxWire(self.first + self.arrays.arrays.len() as u64);
        let array = ProgramArrayWire {
            element,
            shape: shape.to_vec(),
            place: ProgramPlaceWire::Whole,
        };
        self.arrays.arrays.push(ArrayAt {
            buffer,
            offset: 0,
            array,
        });
        self.launch().args.push(ArgWire::Ptr {
            buffer,
            offset: plain(0, &[]),
        });
        buffer
    }

    /// The array of the `at`-th buffer in `parts` parts along `axis`.
    pub(super) fn cut(&mut self, at: usize, axis: u32, parts: u32) {
        self.arrays.arrays[at].array.place = ProgramPlaceWire::Cut { axis, parts };
    }

    /// The array of the `at`-th buffer on chip `chip` alone.
    pub(super) fn on_chip(&mut self, at: usize, chip: usize) {
        self.arrays.arrays[at].array.place = ProgramPlaceWire::OnChip(chip as u32);
    }

    pub(super) fn event(&mut self) -> &mut EventWire {
        &mut self.contract.events[0]
    }

    pub(super) fn launch(&mut self) -> &mut LaunchWire {
        &mut self.event().launches[0]
    }

    /// A view of numbers in `format`.
    pub(super) fn view(
        buffer: BufferIxWire,
        format: Element,
        bounds: Vec<LinearWire>,
        guards: Vec<AffineWire>,
        offset: AffineWire,
    ) -> ViewWire {
        let codec = CODECS.iter().position(|c| c.1 == format).expect("a codec");
        ViewWire {
            rank: bounds.len() as u64,
            bounds,
            guards,
            cells: vec![CellWire {
                buffer,
                offset,
                width: format.bytes(),
            }],
            write_units: vec![],
            codec: codec as u64,
            lane: linear(0, &[]),
        }
    }

    /// `count` columns from column `first` on, of rows of `width` numbers, for `items` items.
    pub(super) fn rows_view(
        buffer: BufferIxWire,
        format: Element,
        items: LinearWire,
        (width, first, count): (i64, i64, i64),
    ) -> ViewWire {
        let size = format.bytes() as i64;
        let bounds = vec![items, linear(1, &[]), linear(count, &[])];
        // As the builders write it: a row of one number has no term for its element.
        let mut terms = vec![(size * width, dim(0)), (size, dim(2))];
        if count == 1 {
            terms.pop();
        }
        Hand::view(buffer, format, bounds, vec![], plain(size * first, &terms))
    }

    /// An ordinary port over `view`.
    pub(super) fn port(&mut self, view: ViewWire) -> OperandWire {
        self.contract.inputs.push(PortWire {
            view,
            members: plain(1, &[]),
            zero: vec![],
            mirror: None,
            pin: None,
        });
        OperandWire::Input(self.contract.inputs.len() as u64 - 1)
    }

    /// Each item's columns.
    pub(super) fn columns(
        &mut self,
        buffer: BufferIxWire,
        format: Element,
        at: (i64, i64, i64),
    ) -> OperandWire {
        let items = self.contract.items.linear.clone();
        self.port(Hand::rows_view(buffer, format, items, at))
    }

    /// Each item's whole row.
    pub(super) fn row(&mut self, buffer: BufferIxWire, format: Element, width: i64) -> OperandWire {
        self.columns(buffer, format, (width, 0, width))
    }

    /// `count` numbers from number `first` on, for all items.
    pub(super) fn shared(
        &mut self,
        buffer: BufferIxWire,
        format: Element,
        first: i64,
        count: i64,
    ) -> OperandWire {
        let size = format.bytes() as i64;
        let bounds = vec![
            self.contract.items.linear.clone(),
            linear(1, &[]),
            linear(count, &[]),
        ];
        let offset = plain(size * first, &[(size, dim(2))]);
        self.port(Hand::view(buffer, format, bounds, vec![], offset))
    }

    /// The same of bytes that are their own numbers.
    pub(super) fn bytes(&mut self, buffer: BufferIxWire, first: i64, count: i64) -> OperandWire {
        let port = self.shared(buffer, Element::U8, first, count);
        self.read_last_as("coral/u8");
        port
    }

    /// The last port reads its numbers by the codec of this name.
    pub(super) fn read_last_as(&mut self, id: &str) {
        let codec = CODECS.iter().position(|c| c.0 == id);
        let view = &mut self.contract.inputs.last_mut().expect("a port").view;
        view.codec = codec.expect("a codec") as u64;
    }

    /// The row of `x` that item `t`'s i32 word of `table` names, one of the first `below`.
    pub(super) fn picked(
        &mut self,
        x: BufferIxWire,
        format: Element,
        width: i64,
        table: BufferIxWire,
        below: i64,
    ) -> OperandWire {
        let size = format.bytes() as i64;
        let own = word(table, WordKindWire::I32, 0, &[(1, dim(0))]);
        let mut view = Hand::rows_view(
            x,
            format,
            self.contract.items.linear.clone(),
            (width, 0, width),
        );
        view.cells[0].offset = sum(0, &[(size, dim(2))], &[(size * width, own.clone())]);
        view.guards = vec![
            sum(0, &[], &[(1, own.clone())]),
            sum(below - 1, &[], &[(-1, own)]),
        ];
        self.port(view)
    }

    /// The number of an operator in the plan.
    pub(super) fn op(&mut self, id: &str, words: &[u64]) -> u64 {
        self.ops.push(RegisteredSpecWire {
            id: id.into(),
            attributes: words.to_vec(),
        });
        self.kinds.push(OpKindWire::Continuous);
        self.ops.len() as u64 - 1
    }

    /// A node of the body, whose value has `len` numbers.
    pub(super) fn node(
        &mut self,
        id: &str,
        words: &[u64],
        args: &[OperandWire],
        len: i64,
    ) -> OperandWire {
        let op = self.op(id, words);
        self.contract.body.push(BodyNodeWire {
            op,
            args: args.to_vec(),
            len: plain(len, &[]),
        });
        OperandWire::Body(self.contract.body.len() as u64 - 1)
    }

    /// `source` stored in each item's columns; the launch writes them in every row that it is made
    /// for.
    pub(super) fn store_columns(
        &mut self,
        buffer: BufferIxWire,
        format: Element,
        at: (i64, i64, i64),
        source: OperandWire,
    ) {
        let items = self.contract.items.linear.clone();
        let stored = |items| {
            let mut view = Hand::rows_view(buffer, format, items, at);
            view.write_units.clone_from(&view.cells);
            view
        };
        let rows = linear(self.rows, &[]);
        self.event().writes.push(stored(rows));
        self.contract.outputs.push(OutputWire {
            view: stored(items),
            source,
            live: vec![],
            pin: None,
        });
    }

    /// `source` stored as each item's row of `width` numbers.
    pub(super) fn store(
        &mut self,
        buffer: BufferIxWire,
        format: Element,
        width: i64,
        source: OperandWire,
    ) {
        self.store_columns(buffer, format, (width, 0, width), source);
    }

    /// The unit's module on one chip.
    pub(super) fn module(&self) -> Result<Module, EmitError> {
        self.on(1)
    }

    /// The unit's module on so many chips, in plain operations and the form for v6e: a store that
    /// the launch asks enough of makes its promise there.
    pub(super) fn on(&self, chips: u64) -> Result<Module, EmitError> {
        let mesh = MeshShape { chips };
        let calls = plain_on(Generation::V6e);
        crate::emit(&self.deployment(), 0, 0, &self.arrays, mesh, &calls)
    }

    /// The same with these kernels in the list.
    pub(super) fn with_kernels(
        &self,
        chips: u64,
        kernels: Vec<PinnedCall>,
    ) -> Result<Module, EmitError> {
        let mesh = MeshShape { chips };
        let calls = PinnedCalls::of(Generation::V6e, kernels);
        crate::emit(&self.deployment(), 0, 0, &self.arrays, mesh, &calls)
    }

    /// What the check of a unit has against the text of this unit, held against the contract of
    /// `asked`, which is another where a fault is planted.
    pub(super) fn checked(&self, asked: &Hand, chips: u64) -> Vec<Unchecked> {
        self.checked_as_told(asked, chips, |_| {})
    }

    /// The same where the walk says something else of a node than it does.
    pub(super) fn checked_as_told(
        &self,
        asked: &Hand,
        chips: u64,
        lie: impl FnOnce(&mut WhoHasWhat),
    ) -> Vec<Unchecked> {
        self.checked_with(asked, chips, &crate::calls::plain(), lie)
    }

    /// The same of a text that calls the kernels of `calls`.
    pub(super) fn checked_with(
        &self,
        asked: &Hand,
        chips: u64,
        calls: &PinnedCalls,
        lie: impl FnOnce(&mut WhoHasWhat),
    ) -> Vec<Unchecked> {
        let mesh = MeshShape { chips };
        let made = crate::emit_with_notes(&self.deployment(), 0, 0, &self.arrays, mesh, calls);
        let (done, mut who) = made.expect("a unit that is emitted");
        lie(&mut who);
        let of = asked.deployment();
        refusals(
            &done,
            &of.contracts[0],
            &of.policy.ops,
            &of.policy.codecs,
            &who,
        )
    }

    /// The contract, which asks for both sides of each parameter's range.
    fn with_ranges(&self) -> ContractWire {
        let mut contract = self.contract.clone();
        for (p, (lo, hi)) in (0..).zip(&self.params) {
            let number = VarWire::Param(ParamIxWire(p));
            let sides = [
                plain(-lo, &[(1, number.clone())]),
                plain(*hi, &[(-1, number)]),
            ];
            let facts = sides.map(|conclusion| AssertWire::AllHold {
                rank: 0,
                bounds: vec![],
                guards: vec![],
                conclusion,
            });
            contract.events[0].int_pre.extend(facts);
        }
        contract
    }

    /// A deployment whose one plan is this unit.
    pub(super) fn deployment(&self) -> DeploymentWire {
        let binding = BindingWire {
            body_nodes: (self.contract.body.iter())
                .map(|_| NodeIdWire {
                    base: NodeIxWire(0),
                    sub: 0,
                })
                .collect(),
            item_group: plain(0, &[]),
            item_index: plain(0, &[]),
            inputs: vec![],
            outputs: vec![],
        };
        let unit = UnitWire {
            contract: ContractIxWire(0),
            binding,
            stream: StreamIxWire(0),
            waits: vec![],
            int_srcs: vec![],
        };
        let plan = PlanWire {
            units: vec![unit],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            frame: FrameWire {
                params: self.params.clone(),
                allocs: vec![],
                buffers: vec![],
            },
            captured: None,
            hints: vec![],
        };
        let codecs = CODECS.iter().map(|c| RegisteredSpecWire {
            id: c.0.into(),
            attributes: c.2.to_vec(),
        });
        DeploymentWire {
            policy: PolicyWire {
                ops: self.ops.clone(),
                codecs: codecs.collect(),
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: GraphWire {
                nodes: vec![],
                kinds: self.kinds.clone(),
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                hist: HistoryWire {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![self.with_ranges()],
            plans: vec![plan],
        }
    }
}
