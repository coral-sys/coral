//! The reference model: [`ModelWire`], its rows, and [`ReferenceModelWire`], which adds the number
//! formats. It is what the server's claim is about, so its conversion in the checked crates is
//! proved, field by field.
use crate::data::*;
use crate::ids::NodeIxWire;

/// Copy of `CheckpointTensorData`: one tensor of the checkpoint, its name and its own shape.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CheckpointTensorWire {
    /// The tensor's name, as the checkpoint's index stores it.
    pub name: String,
    /// The tensor's shape as stored (outermost dimension first); a transposed tensor has the same
    /// element count but a different shape.
    pub shape: Vec<u64>,
}

impl CheckpointTensorWire {
    /// Tensors of these names, each of this shape.
    pub fn alike(names: Vec<String>, shape: &[u64]) -> Vec<Self> {
        names
            .into_iter()
            .map(|name| CheckpointTensorWire {
                name,
                shape: shape.to_vec(),
            })
            .collect()
    }
}

/// Copy of `WeightScalesData`: the checkpoint tensors that hold the scales of a weight stored as
/// codes.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WeightScalesWire {
    /// The scales' tensors, one for each tensor of codes, in the same order. The shape of each is
    /// rows of blocks, then blocks of a row.
    pub tensors: Vec<CheckpointTensorWire>,
    /// The checkpoint's dtype text for each of them (for example `F32`).
    pub dtype: String,
    /// The rows of codes that one scale covers.
    pub block_rows: u64,
    /// The columns of codes that one scale covers.
    pub block_cols: u64,
}

/// Copy of `WeightSourceData`: one weight leaf of the model's graph and the checkpoint tensors that
/// hold it, one after another.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WeightSourceWire {
    /// The weight-kind node of the graph.
    pub node: NodeIxWire,
    /// The checkpoint's tensors, in the order in which the leaf has their elements. Their shapes
    /// differ at most in the outermost dimension.
    pub tensors: Vec<CheckpointTensorWire>,
    /// The checkpoint's dtype text for each of the tensors (for example `BF16`).
    pub dtype: String,
    /// The codec the weight is read with, by its registered id and words (a core `DType` gives only
    /// the width, so bf16 and fp16 differ only here). Not an index into the plan's codec table: the
    /// builder writes that table, so an index would let it change what the model's row means.
    pub codec: RegisteredSpecWire,
    /// The scales of a weight whose tensor holds codes; `None` where one tensor holds the whole
    /// weight.
    pub scales: Option<WeightScalesWire>,
}

/// Copy of `LeafCodecData`: how the bytes of one node are read where the client or the decoding
/// meets the model: a client input, or an output node.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct LeafCodecWire {
    /// The node of the graph.
    pub node: NodeIxWire,
    /// The codec of its bytes, by registered id and words (as for a weight, not an index into the
    /// plan's table).
    pub codec: RegisteredSpecWire,
}

/// Copy of `ModelData`: the model argument: the reference graph, what its operations mean, its
/// decoding, and its weight sources, from the target's `ModelSpec`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ModelWire {
    /// The model's graph, the reference graph. Its law and split tables are empty: those rows are
    /// the plan's to choose.
    pub graph: GraphWire,
    /// What each operation of the graph means: operation `i` of `graph.kinds` is the library's
    /// operation of this id and words. The plan lists the same rows first and may append its own
    /// (slices, combines).
    pub ops: Vec<RegisteredSpecWire>,
    /// The step rules the model is decoded with. A row names the graph's output node, so the plan's
    /// are the same.
    pub decode: Vec<RegisteredSpecWire>,
    /// One row per weight leaf, at most one per node.
    pub weights: Vec<WeightSourceWire>,
    /// One row for each client input and each output node of a stage, at most one per node.
    pub leaves: Vec<LeafCodecWire>,
}

/// A reference model with the rows that give its numbers a meaning. The model fixes all of it: a
/// plan builder may append rows for the ops its rewrites add, and never edits or moves these.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReferenceModelWire {
    /// The model argument of `verify_plan`: the graph, its op and decode rows, and the codec specs
    /// of its weights and leaves.
    pub data: ModelWire,
    /// The number formats of the checkpoint and the graph's inputs.
    pub codecs: Vec<RegisteredSpecWire>,
}
