//! What a checkpoint format promises: [`CheckpointFormat`], its listing ([`TensorEntry`]) and the
//! partition of the file's data section every listing is (`entries_partition`).
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;

pub mod file;
pub mod name_order;
pub mod pieces;
pub mod served;

verus! {

/// One stored tensor.
pub ghost struct GhostTensorEntry {
    /// Its name.
    pub name: Seq<u8>,
    /// Its number format, as the file's own text.
    pub dtype: Seq<u8>,
    /// Bytes per element in that format.
    pub elem_bytes: nat,
    /// Its dimensions.
    pub shape: Seq<nat>,
    /// Its first byte, counted from the end of the header.
    pub lo: nat,
    /// One past its last byte, counted from the end of the header.
    pub hi: nat,
}

/// One stored tensor, as [`CheckpointFormat::open`] lists it.
pub struct TensorEntry {
    /// Its name.
    pub name: Vec<u8>,
    /// Its number format, as the file's own text.
    pub dtype: Vec<u8>,
    /// Bytes per element in that format.
    pub elem_bytes: u64,
    /// Its dimensions.
    pub shape: Vec<u64>,
    /// Its first byte, counted from the end of the header.
    pub lo: u64,
    /// One past its last byte, counted from the end of the header.
    pub hi: u64,
}

/// Machine integers as naturals.
// verus-lint: allow(no-new-open-spec): a one-line view of machine integers
pub open spec fn nats(s: Seq<u64>) -> Seq<nat> {
    s.map_values(|v: u64| v as nat)
}

impl View for TensorEntry {
    type V = GhostTensorEntry;

    open spec fn view(&self) -> GhostTensorEntry {
        GhostTensorEntry {
            name: self.name@,
            dtype: self.dtype@,
            elem_bytes: self.elem_bytes as nat,
            shape: nats(self.shape@),
            lo: self.lo as nat,
            hi: self.hi as nat,
        }
    }
}

/// The entries' views.
// verus-lint: allow(no-new-open-spec): a one-line view of a list
pub open spec fn entry_views(v: Seq<TensorEntry>) -> Seq<GhostTensorEntry> {
    v.map_values(|t: TensorEntry| t@)
}

/// **The entries cut a data section of `data_len` bytes into tensors**: names are distinct, each
/// range is its shape's bytes, two ranges never overlap, and every byte belongs to a tensor.
#[verifier::opaque]
pub open spec fn entries_partition(v: Seq<GhostTensorEntry>, data_len: nat) -> bool {
    &&& forall|i: int|
        0 <= i < v.len() ==> {
            &&& (#[trigger] v[i]).lo <= v[i].hi <= data_len
            &&& v[i].hi - v[i].lo == numel(v[i].shape) * v[i].elem_bytes
            &&& v[i].elem_bytes > 0
        }
    &&& forall|i: int, j: int|
        0 <= i < j < v.len() ==> {
            &&& (#[trigger] v[i]).name != (#[trigger] v[j]).name
            &&& v[i].hi <= v[j].lo || v[j].hi <= v[i].lo
        }
    &&& forall|b: nat| b < data_len ==> #[trigger] held(v, b)
}

/// Byte `b` of the data belongs to a tensor of `v`.
#[verifier::opaque]
pub open spec fn held(v: Seq<GhostTensorEntry>, b: nat) -> bool {
    exists|i: int| 0 <= i < v.len() && (#[trigger] v[i]).lo <= b < v[i].hi
}

/// Why a file's header was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatError {
    /// The header is not in the format's grammar.
    Header,
    /// Two tensors have one name.
    DuplicateName,
    /// The tensors' ranges do not cover the file's data exactly once.
    Layout,
}

/// A checkpoint file format, read from header bytes in memory the caller owns. It takes no file
/// handle and no mapping: a mapped file can change after its digest was checked.
pub trait CheckpointFormat: Send + Sync + 'static {
    /// The file's own grammar: the tensors a file of `file_len` bytes starting with `header`
    /// stores, if it is one.
    spec fn index_of(header: Seq<u8>, file_len: nat) -> Option<Seq<GhostTensorEntry>>;

    /// How many bytes at the start of a file say how long its header is.
    fn prefix_len() -> usize;

    /// The header's length, those first bytes included, read from them; `None` if they do not begin
    /// a header. It only says how much to read, so it promises nothing: with a wrong length
    /// [`CheckpointFormat::open`] refuses the file.
    fn header_len(prefix: &[u8]) -> Option<u64>;

    /// Reads the header. It refuses exactly the files that the grammar refuses. The loader takes a
    /// file only if this lists its tensors in rising order of their names
    /// (`name_order::bytes_before`).
    fn open(header: &[u8], file_len: u64) -> (r: Result<Vec<TensorEntry>, FormatError>)
        ensures
            match r {
                Ok(v) => Self::index_of(header@, file_len as nat) == Some(entry_views(v@))
                    && header@.len() <= file_len && entries_partition(
                    entry_views(v@),
                    (file_len - header@.len()) as nat,
                ),
                Err(_) => Self::index_of(header@, file_len as nat) is None,
            },
    ;
}

} // verus!
