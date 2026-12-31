//! A toy checkpoint for tests: the loader's own, and the session's checks at open
//! (`session/opened/tests.rs` takes this file in with `#[path]`). `super` has the `CheckpointFile`
//! under test.
#![allow(clippy::unwrap_used, reason = "test helpers fail the test loudly")]
use coral_runtime_plugin::plugin::checkpoint::file::CheckpointFile;
use coral_graph_ir::data::{GraphData, PaddingSpecData, RegisteredSpec};
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::list;
use coral_plan_ir::model::{ModelData, CheckpointTensorData, WeightSourceData};
use coral_plan_ir::plugin::codec::{CodecSpec, Finite, NumberFormat};
use coral_graph_ir::plugin::list::Named;
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_runtime_plugin::plugin::checkpoint::pieces::file_digest;

/// A toy format: an 8-byte length word, then two bytes a tensor (its one-letter name, its size);
/// every element is one byte. It lists the tensors by name, whatever their order in the file.
pub(crate) struct Letters;

impl CheckpointFormat for Letters {
    fn prefix_len() -> usize {
        8
    }

    fn header_len(prefix: &[u8]) -> Option<u64> {
        Some(u64::from_le_bytes(prefix.try_into().ok()?).saturating_add(8))
    }

    fn open(header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
        let mut entries = stored(header, file_len)?;
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }
}

/// The tensors of such a file, in the order it stores them.
pub(crate) fn stored(header: &[u8], file_len: u64) -> Result<Vec<TensorEntry>, FormatError> {
    let mut lo = 0u64;
    let mut entries = Vec::new();
    for t in header[8..].chunks(2) {
        let hi = lo + u64::from(t[1]);
        entries.push(TensorEntry {
            name: vec![t[0]],
            dtype: b"B".to_vec(),
            elem_bytes: 1,
            shape: vec![u64::from(t[1])],
            lo,
            hi,
        });
        lo = hi;
    }
    if lo == file_len - header.len() as u64 {
        Ok(entries)
    } else {
        Err(FormatError::Layout)
    }
}

/// A codec of `WIDTH` bytes an element whose code 0xff is no number; `CHECKS`: it can tell.
pub(crate) struct Toy<const WIDTH: u64, const CHECKS: bool>;

impl<const WIDTH: u64, const CHECKS: bool> Named for Toy<WIDTH, CHECKS> {
    fn id_exec() -> &'static str {
        match (WIDTH, CHECKS) {
            (1, true) => "toy/byte",
            (1, false) => "toy/scaled",
            _ => "toy/wide",
        }
    }
}

impl<const WIDTH: u64, const CHECKS: bool> CodecSpec for Toy<WIDTH, CHECKS> {
    fn meaning_exec() -> [u8; 32] {
        [0; 32]
    }
    fn format_exec(_w: &[u64]) -> NumberFormat {
        unreachable!("the loader does not ask")
    }
    fn cells_exec(_w: &[u64]) -> Vec<u64> {
        vec![WIDTH]
    }
    fn loaded_exec(w: &[u64]) -> Vec<u64> {
        w.to_vec()
    }
    fn loaded_scales(_w: &[u64], _bytes: &[u8]) -> Option<Vec<u8>> {
        None
    }
    fn check(w: &[u64]) -> bool {
        w.is_empty()
    }
    fn all_finite(_w: &[u64], bytes: &[u8]) -> Finite {
        match CHECKS {
            false => Finite::Unsupported,
            true if bytes.contains(&0xff) => Finite::No,
            true => Finite::Yes,
        }
    }
}

pub(crate) type Codecs = list![Toy<1, true>, Toy<1, false>, Toy<2, true>];

/// A checked file of `tensors`, and its digest.
pub(crate) fn file(tensors: &[(u8, &[u8])]) -> (CheckpointFile<Letters>, [u8; 32]) {
    file_as(tensors)
}

/// The same file, read by a format of its own over [`stored`].
pub(crate) fn file_as<F: CheckpointFormat>(
    tensors: &[(u8, &[u8])],
) -> (CheckpointFile<F>, [u8; 32]) {
    let listing: Vec<u8> = tensors
        .iter()
        .flat_map(|(name, data)| [*name, data.len() as u8])
        .collect();
    let header = [&(listing.len() as u64).to_le_bytes(), listing.as_slice()].concat();
    let data: Vec<u8> = tensors.iter().flat_map(|(_, data)| data.to_vec()).collect();
    let digest = file_digest(&[header.as_slice(), data.as_slice()].concat());
    (
        CheckpointFile::check(header, data, &digest).unwrap(),
        digest,
    )
}

/// A model of these weight sources: the names of the tensors with a space between them, the size of
/// each, codec id.
pub(crate) fn model(given: &[(&str, u64, &str)]) -> ModelData {
    let weights = given
        .iter()
        .enumerate()
        .map(|(i, (name, size, codec))| WeightSourceData {
            node: NodeIx(i as u64),
            tensors: name
                .split(' ')
                .map(|n| CheckpointTensorData {
                    name: n.to_string(),
                    shape: vec![*size],
                })
                .collect(),
            dtype: "B".to_string(),
            codec: RegisteredSpec {
                id: codec.to_string(),
                attributes: vec![],
            },
            scales: None,
        })
        .collect();
    let graph = GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    };
    ModelData {
        graph,
        ops: vec![],
        decode: vec![],
        weights,
        leaves: vec![],
    }
}
