//! Small models with work that nothing orders, written with Coral's builder of graphs. Each looks
//! up the token's row in a table, computes on it, and chooses the next token.
use coral_plan_schema::data::{GraphWire, HistoryWire, RegisteredSpecWire, StageWire};
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::load::with_load_step;
use coral_plan_schema::model::{
    LeafCodecWire, ModelWire, ReferenceModelWire, CheckpointTensorWire, WeightSourceWire,
};
use coral_plan_schema::token_step::{ops, slot, TokenStep, SETTINGS_WORDS};

/// The tokens.
const VOCAB: u64 = 16;
/// The numbers of the row that the branches start from and end in.
const WIDTH: u64 = 64;
/// The numbers of a branch in its middle.
const WIDE: u64 = 256;
/// The word that names 32-bit floats as an operator's result format.
const F32: u64 = 1;

/// A computed value: its node and how many numbers it has.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Value {
    node: NodeIxWire,
    len: u64,
}

/// A graph with branches, and its nodes by their part in it.
pub struct Branches {
    /// The model.
    pub model: ReferenceModelWire,
    /// What every branch reads.
    pub start: u64,
    /// The first product of each branch, wide.
    pub wide: Vec<u64>,
    /// The second product of each branch, narrow again.
    pub narrow: Vec<u64>,
    /// The sum of the branches.
    pub sum: u64,
}

/// `count` branches on one value, each of two products, and their sum. Nothing orders one branch
/// against another.
///
/// # Errors
/// Coral's builder refuses the graph.
pub fn branches(count: usize) -> Result<Branches, String> {
    let mut b = Builder::new()?;
    let start = b.start()?;
    let (mut wide, mut narrow) = (vec![], vec![]);
    for _ in 0..count {
        let middle = b.product(start, WIDE)?;
        wide.push(middle);
        narrow.push(b.product(middle, WIDTH)?);
    }
    let sum = b.sum(&narrow)?;
    let nodes = |values: Vec<Value>| -> Vec<u64> { values.into_iter().map(|v| v.node.0).collect() };
    let (wide, narrow) = (nodes(wide), nodes(narrow));
    Ok(Branches {
        model: b.finish(sum)?,
        start: start.node.0,
        wide,
        narrow,
        sum: sum.node.0,
    })
}

/// A graph that `seed` draws: `steps` products and sums, each of values drawn from those before it,
/// and a sum of all that nothing read. It starts with two products on one value, so it has
/// independent work whatever is drawn.
///
/// # Errors
/// Coral's builder refuses the graph.
pub fn grown(seed: u64, steps: usize) -> Result<ReferenceModelWire, String> {
    let mut b = Builder::new()?;
    let start = b.start()?;
    let mut values = vec![b.product(start, WIDE)?, b.product(start, WIDTH)?];
    let mut unread = values.clone();
    let mut state = seed;
    let mut draw = |below: usize| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize % below
    };
    for _ in 0..steps {
        let (one, other) = (values[draw(values.len())], values[draw(values.len())]);
        let made = if one != other && one.len == other.len {
            unread.retain(|v| *v != one && *v != other);
            b.sum(&[one, other])?
        } else {
            unread.retain(|v| *v != one);
            b.product(one, [WIDTH, 2 * WIDTH, WIDE][draw(3)])?
        };
        values.push(made);
        unread.push(made);
    }
    let mut ends = vec![];
    for v in unread {
        ends.push(if v.len == WIDTH {
            v
        } else {
            b.product(v, WIDTH)?
        });
    }
    let joined = if ends.len() == 1 {
        ends[0]
    } else {
        b.sum(&ends)?
    };
    b.finish(joined)
}

/// A model that is being written.
struct Builder {
    graph: ModelGraph,
    weights: Vec<WeightSourceWire>,
    token: NodeIxWire,
    position: NodeIxWire,
    settings: NodeIxWire,
}

fn row(id: &str) -> RegisteredSpecWire {
    RegisteredSpecWire {
        id: id.to_string(),
        attributes: vec![],
    }
}

impl Builder {
    /// What the client gives each step: the token, its position, and the settings of the choice.
    fn new() -> Result<Builder, String> {
        let mut graph = ModelGraph::default();
        let mut input = |slot, len| {
            let op = graph.op_index(ops::INPUT, &[slot], Kind::ClientInput)?;
            graph.node(op, &[], len)
        };
        let (token, position) = (input(slot::TOKEN, 1)?, input(slot::POSITION, 1)?);
        let settings = input(slot::SETTINGS, SETTINGS_WORDS)?;
        Ok(Builder {
            graph,
            weights: vec![],
            token,
            position,
            settings,
        })
    }

    /// A weight of `rows` rows of `cols` numbers.
    fn weight(&mut self, rows: u64, cols: u64) -> Result<NodeIxWire, String> {
        let index = self.weights.len() as u64;
        let op = self
            .graph
            .op_index(ops::WEIGHT, &[index, rows * cols], Kind::Weight)?;
        let node = self.graph.node(op, &[], rows * cols)?;
        self.weights.push(WeightSourceWire {
            node,
            tensors: vec![CheckpointTensorWire {
                name: format!("weight.{index}"),
                shape: vec![rows, cols],
            }],
            dtype: "F32".to_string(),
            codec: row("coral/f32"),
            scales: None,
        });
        Ok(node)
    }

    fn computed(
        &mut self,
        id: &str,
        words: &[u64],
        reads: &[NodeIxWire],
        len: u64,
    ) -> Result<Value, String> {
        let op = self.graph.op_index(id, words, Kind::Continuous)?;
        let reads: Vec<_> = reads.iter().map(|n| (*n, Reach::Now)).collect();
        Ok(Value {
            node: self.graph.node(op, &reads, len)?,
            len,
        })
    }

    /// The token's row of a table.
    fn start(&mut self) -> Result<Value, String> {
        let table = self.weight(VOCAB, WIDTH)?;
        self.computed(ops::LOOKUP, &[1, VOCAB, WIDTH], &[self.token, table], WIDTH)
    }

    /// `x` times a weight of its own.
    fn product(&mut self, x: Value, out: u64) -> Result<Value, String> {
        let weight = self.weight(out, x.len)?;
        self.computed(ops::MATMUL, &[1, out, x.len, F32], &[x.node, weight], out)
    }

    /// The sum of values of one length.
    fn sum(&mut self, of: &[Value]) -> Result<Value, String> {
        let len = of.first().ok_or("a sum of nothing")?.len;
        let reads: Vec<_> = of.iter().map(|v| v.node).collect();
        self.computed(ops::ADD, &[len, of.len() as u64, F32], &reads, len)
    }

    /// The model whose logits are a product of `x`.
    fn finish(mut self, x: Value) -> Result<ReferenceModelWire, String> {
        let logits = self.product(x, VOCAB)?.node;
        let op = self.graph.op_index(ops::SAMPLE, &[VOCAB], Kind::Discrete)?;
        let reads = [logits, self.settings, self.position].map(|n| (n, Reach::Now));
        let sample = self.graph.node(op, &reads, 1)?;
        let Builder {
            graph,
            weights,
            token,
            position,
            settings,
        } = self;
        let drawn = GraphWire {
            nodes: graph.node_data(),
            kinds: graph.kinds(),
            laws: vec![],
            parts: vec![],
            // A step that gives a token computes every node; an earlier step of a prompt computes
            // nothing.
            stages: vec![
                StageWire {
                    nodes: (0..graph.nodes.len() as u64).collect(),
                    outputs: vec![sample.0],
                },
                StageWire {
                    nodes: vec![token.0, position.0],
                    outputs: vec![],
                },
            ],
            lens: graph.lens(),
            hist: HistoryWire {
                pad: None,
                padded: vec![],
            },
        };
        let (drawn, _) = with_load_step(drawn).map_err(|e| format!("{e:?}"))?;
        let step = TokenStep {
            token,
            position,
            settings,
            logits,
            sample,
            vocab: VOCAB,
        };
        let leaf = |(node, id): (NodeIxWire, &str)| LeafCodecWire {
            node,
            codec: row(id),
        };
        let leaves = [
            (token, "coral/i32"),
            (position, "coral/i64"),
            (settings, "coral/u32"),
            (sample, "coral/i64"),
        ];
        let data = ModelWire {
            graph: drawn,
            ops: graph.registered_specs(),
            decode: vec![RegisteredSpecWire {
                id: ops::SAMPLE_ONE.to_string(),
                attributes: step.rule_words(),
            }],
            weights,
            leaves: leaves.map(leaf).into(),
        };
        let codecs = ["coral/f32", "coral/i32", "coral/i64", "coral/u32"]
            .map(row)
            .into();
        Ok(ReferenceModelWire { data, codecs })
    }
}
