//! DeepSeek-V4's language model, in the form of DeepSeek-V4-Flash. Plain Rust: the reference graph
//! is the model's specification, read against the authors' code and tested against what that code
//! gives, not proved.
#![forbid(unsafe_code)]

pub mod cards;
pub mod config;
pub mod graph;
pub mod speculative;

pub use config::{DeepSeek4Config, WindowReads};
pub use graph::{DeepSeek4, DeepSeek4Model};

use coral_plan_schema::config::{reference_of, ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::graph::Reach;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::rope::{check_yarn_frequencies, yarn_frequencies, RopeTable};
use coral_plan_schema::token_step::{
    MadeTable, PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel,
};
use config::EntrySight;
use graph::{KeptParts, ENTRY_ANGLES, WINDOW_ANGLES};

impl DeepSeek4Model {
    /// The model as a server's plans are built from it: its graph, and what each token keeps in
    /// pages.
    ///
    /// # Errors
    /// What [`DeepSeek4Model::reference`] refuses.
    pub fn token_model(self) -> Result<TokenModel, String> {
        let reference = self.reference()?;
        let (mut region_of, mut regions) = (vec![None; self.graph.nodes.len()], vec![]);
        let len = |n: NodeIxWire| self.graph.nodes[n.0 as usize].len;
        // One buffer for the rows that one node reads together: what each token keeps of `rows` is
        // stored there side by side, and `reader` has the same region. A node that reads two
        // buffers has the region of the rows that it names first.
        let mut together =
            |store: u64, rows: &[NodeIxWire], reader: Option<NodeIxWire>, cell_bytes: u64| {
                for n in rows.iter().chain(&reader) {
                    region_of[n.0 as usize] = Some(regions.len() as u64);
                }
                regions.push(RegionWire {
                    store,
                    cell_bytes,
                    has_stated_values: true,
                });
            };
        let bytes = |parts: KeptParts| kept_bytes(self.config.format, parts.map(len));
        let chips = self.config.chips.is_some();
        let apart = self.config.reads == WindowReads::LastSteps;
        // The stores that give old pages back, by how far back a step reads. `far` is read as far
        // back as the window, or as one entry of many tokens. `near` is read as far back as an
        // entry's block and the block before it.
        let far = window_store(self.config.reads);
        let near = if apart { INDEXED_STORE } else { WHOLE };
        for (a, sight) in self
            .layers
            .iter()
            .map(|layer| &layer.attention)
            .zip(&self.config.layers)
        {
            let raw_store = if matches!(sight, EntrySight::Chosen(_)) {
                near
            } else {
                far
            };
            let block = if let EntrySight::Every(n) | EntrySight::Chosen(n) = *sight {
                n
            } else {
                1
            };
            // On chips that share a program the codes lie in one array and the turned numbers in
            // another. The reader has the region of the codes.
            let mut two_arrays = |store, parts: &KeptParts, reader, block: u64| {
                let [codes, scales, turned] = parts.map(len);
                let coded = coded_row_bytes(codes, scales);
                together(store, &parts[2..], None, (2 * turned).div_ceil(block));
                together(store, &parts[..2], reader, coded.div_ceil(block));
            };
            match &a.entry {
                _ if chips => {
                    two_arrays(far, &a.kept, Some(a.attention), 1);
                    if let Some(e) = &a.entry {
                        two_arrays(WHOLE, &e.entry, None, block);
                    }
                }
                Some(e) if apart => {
                    together(far, &a.kept, Some(a.attention), bytes(a.kept));
                    // There is one entry for each block of tokens, so the cells of a block share
                    // the bytes of one, and a page has room for an entry of each of its blocks. If
                    // the model has only 32-bit floats, there is also room in front of the entries
                    // for one row per token, as in the index's region.
                    let each = if self.config.format == 0 {
                        bytes(e.entry).div_ceil(block)
                    } else {
                        2 * bytes(e.entry)
                    };
                    together(WHOLE, &e.entry, None, each);
                }
                Some(e) => {
                    let rows = [a.kept, e.entry];
                    together(
                        WHOLE,
                        &rows.concat(),
                        Some(a.attention),
                        rows.iter().map(|parts| bytes(*parts)).sum(),
                    );
                }
                None => together(far, &a.kept, Some(a.attention), bytes(a.kept)),
            }
            // The raw rows are 32-bit floats whatever the model's format is.
            let raw_bytes = |raw: &[NodeIxWire; 2]| 4 * raw.iter().map(|n| len(*n)).sum::<u64>();
            // Of chips that share a program each has its share of a raw row, and keeps whole lines
            // of numbers: what fills its last one is no value.
            let lines = |bytes: u64| match self.config.chips {
                Some(chips) => bytes.next_multiple_of(4 * LINE * chips as u64),
                None => bytes,
            };
            match (&a.entry, &a.index) {
                // One array for the raw rows of both compressors of a layer.
                (Some(e), Some(i)) if chips => {
                    let rows = [&e.raw[..], &i.raw[..], &[i.made]].concat();
                    let bytes = lines(raw_bytes(&e.raw) + raw_bytes(&i.raw));
                    together(raw_store, &rows, Some(e.made), bytes);
                }
                (e, i) => {
                    if let Some(e) = e {
                        let bytes = lines(raw_bytes(&e.raw));
                        together(raw_store, &e.raw, Some(e.made), bytes);
                    }
                    if let Some(i) = i {
                        together(near, &i.raw, Some(i.made), raw_bytes(&i.raw));
                    }
                }
            }
            if let Some(i) = &a.index {
                // One entry per block: a byte for each code, and its scales as 32-bit floats. If
                // the model has only 32-bit floats, a page also has room in front of the entries
                // for one row per token, since the CPU's kernels lay out the parts of any kept row
                // in that way.
                let [codes, scales] = i.entry.map(len);
                let bytes = match self.config.format {
                    0 => (codes + 4 * scales).div_ceil(INDEX_BLOCK),
                    _ => 2 * 4 * (codes + scales),
                };
                // The choices in all parts of the entries read them, and the counts of the parts'
                // entries read the scales alone.
                let kept: Vec<_> = i.entry.into_iter().chain(i.parts()).collect();
                if chips {
                    // The codes of all entries of a page in one array, their scales in another.
                    let scales_bytes = (4 * scales).div_ceil(INDEX_BLOCK);
                    let of_scales: Vec<_> = i.entry.into_iter().skip(1).chain(i.counts()).collect();
                    together(WHOLE, &of_scales, None, scales_bytes);
                    let of_codes = [&kept[..1], &kept[2..]].concat();
                    together(WHOLE, &of_codes, None, codes.div_ceil(INDEX_BLOCK));
                } else {
                    together(WHOLE, &kept, None, bytes);
                }
            }
        }
        // An execution record gives one number of released pages for all stores that give pages
        // back. So these stores have one number: the farthest that a step reads back in any of
        // them.
        let read = |(_, reach): &(NodeIxWire, Reach)| {
            if let Reach::Last(n) = reach {
                Some(*n)
            } else {
                None
            }
        };
        let back = self
            .graph
            .nodes
            .iter()
            .flat_map(|n| &n.inputs)
            .filter_map(read)
            .max();
        let count = regions
            .iter()
            .map(|r| r.store)
            .max()
            .map_or(1, |last| last + 1);
        let stores = (0..count).map(|s| StoreWire {
            cells: None,
            steps_read: back.filter(|_| s != WHOLE),
            in_place: false,
        });
        let stores = stores.collect();
        Ok(TokenModel {
            stores,
            regions,
            max_context_tokens: self.config.max_request_tokens,
            prompt: PromptForm::Pieces,
            region_of,
            graph: self.graph,
            reference,
        })
    }
}

/// The bytes of a row of codes on chips that share a program: a byte for each code and scale and
/// one for the row's mark, filled up so that a page of rows lies in one piece.
pub fn coded_row_bytes(codes: u64, scales: u64) -> u64 {
    (codes + scales + 1).next_power_of_two()
}

/// The bytes of a kept row whose parts have these numbers of elements. In 16-bit format: a byte for
/// each code and scale, one byte that vLLM's kernels write after the scales, and 16-bit floats.
/// Otherwise 32-bit floats alone.
pub(crate) fn kept_bytes(format: u64, [codes, scales, turned]: [u64; 3]) -> u64 {
    match format {
        0 => codes + scales + 1 + 2 * turned,
        _ => 4 * (codes + scales + turned),
    }
}

/// The store that keeps every page of a request: the entries, and all rows where the graph reads
/// every step.
const WHOLE: u64 = 0;
/// The store of the rows that are read as far back as the window, and of the raw rows of entries
/// that are made without the block before them.
const WINDOW_STORE: u64 = 1;
/// The store of the rows that are read as far back as the window, in a model that reads by `reads`:
/// its layers' and its drafter's.
pub(crate) fn window_store(reads: WindowReads) -> u64 {
    match reads {
        WindowReads::AllSteps => WHOLE,
        WindowReads::LastSteps => WINDOW_STORE,
    }
}

/// The store of the raw rows of the entries that an index chooses among, and of the index's own raw
/// rows: a step reads two of their blocks.
const INDEXED_STORE: u64 = 2;

/// The number of tokens in a block that the index has an entry for.
const INDEX_BLOCK: u64 = 4;

/// The numbers of 32 bits that lie side by side in the memory of a chip, by which it stores a row.
const LINE: u64 = 128;

/// A row for each of `positions`: the cosines of the position times each of the frequencies, 32-bit
/// floats as the authors take them, then the sines.
fn angles(frequencies: &RopeTable, positions: usize) -> RopeTable {
    let all: Vec<f64> = frequencies
        .entries
        .iter()
        .map(|bits| f64::from(f32::from_bits(*bits)))
        .collect();
    let row = |p: usize| {
        [f64::cos, f64::sin]
            .map(|f| all.iter().map(|w| f(p as f64 * w)).collect::<Vec<_>>())
            .concat()
    };
    let entries = (0..positions)
        .flat_map(row)
        .map(|x| (x as f32).to_bits())
        .collect();
    RopeTable {
        positions,
        dim: 2 * frequencies.dim,
        format: frequencies.format,
        entries,
    }
}

/// **DeepSeek-V4 as a server takes it.** Every row that later tokens read is kept in pages, one
/// cell per token: a layer's row for the window, the raw rows that entries are made of, and the
/// entries. No step computes a value from the same value of the step before, so a prompt can be
/// processed in pieces that end anywhere, and requests with a common prefix share its pages.
///
/// With [`WindowReads::AllSteps`] everything is in one store, whose pages keep more than is read
/// again: the rows that have left the window, and room for an entry of each token, although only
/// the tokens that complete a block make one, and the entries are packed. That form is for short
/// sequences. With [`WindowReads::LastSteps`] the store that keeps every page has the entries
/// alone, and the rows are in stores that give old pages back: a second store, and a third if some
/// layer chooses among its entries, even where the sequences are too short for an index.
impl TokenFamily for DeepSeek4 {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        // This refuses a key that no part of the model reads.
        reference_of(self, &mut source.clone())?;
        let made =
            DeepSeek4Model::new(self.config(&mut source)?).and_then(DeepSeek4Model::token_model);
        made.map_err(|e| ModelError::Unsupported(e, ConfigValue::Null))
    }

    /// The angles of the two kinds of layers, 32-bit floats: a row for each position up to the
    /// longest context that the target asks for ([`DeepSeek4::longest`]).
    fn tables(&self, mut source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        let config = self
            .config(&mut source)
            .and_then(|c| source.finish().map(|()| c));
        let config = config.map_err(|e| format!("config.json: {e:?}"))?;
        let table = |name: &'static str, plain| -> Result<MadeTable, String> {
            let words = config.yarn_words(plain);
            let bad = |e| format!("the angles {name}: {e:?}");
            let row = yarn_frequencies(&words).map_err(bad)?;
            check_yarn_frequencies(&words, &row).map_err(bad)?;
            let table = angles(&row, config.max_context_tokens as usize);
            let shape = vec![table.positions as u64, table.dim as u64];
            Ok(MadeTable {
                name,
                dtype: "F32",
                shape,
                bytes: table.to_bytes().map_err(bad)?,
            })
        };
        Ok(vec![
            table(WINDOW_ANGLES, true)?,
            table(ENTRY_ANGLES, false)?,
        ])
    }
}

#[cfg(test)]
mod tests;
