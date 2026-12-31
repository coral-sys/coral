//! One checkpoint file in memory: its bytes hash to the pinned digest, and its tensors are the
//! ranges that its format lists. Also the bytes of a weight ([`StoredWeight`]): one tensor of such
//! a file, several of them one after another, or codes followed by the scales made from the scales
//! in the files.
pub use error::FileError;

use coral_collections::same::same_bytes;
use crate::plugin::checkpoint::pieces::{add_bytes, digest_of};
use crate::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use coral_collections::pieces::{ends_of, BytePieces};
use core::marker::PhantomData;
use std::sync::Arc;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::plugin::checkpoint::{entries_partition, entry_views, GhostTensorEntry},
    coral_collections::pieces::{
        bytes_of, ends_right, joined, lemma_joined_one, lemma_joined_same,
    },
    coral_tcb::digest::spec_file_digest,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;

/// Why a file was refused, in a module of its own: Verus generates undocumented accessors for a
/// variant that carries data, so the module allows that and holds nothing else.
mod error {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::plugin::checkpoint::FormatError;
    use vstd::prelude::*;

    verus! {

/// Why a file was refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FileError {
    /// Its bytes do not hash to the pinned digest.
    Digest,
    /// Its header is not one of its format.
    Format(FormatError),
}

} // verus!
}

verus! {

/// **A checkpoint file of format `F` whose bytes are the pinned ones.** Only
/// [`CheckpointFile::check`] and [`CheckpointFile::check_digest`] make one, and nothing changes its
/// bytes afterwards. They are shared, never copied: [`CheckpointFile::share`] gives the same file
/// to another owner.
pub struct CheckpointFile<F: CheckpointFormat> {
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: the header's bytes, for the file's bytes"))]
    header: Ghost<Seq<u8>>,
    data: Arc<Vec<u8>>,
    entries: Arc<Vec<TensorEntry>>,
    digest: [u8; 32],
    format: PhantomData<F>,
}

impl<F: CheckpointFormat> CheckpointFile<F> {
    /// The file's bytes.
    pub closed spec fn bytes(&self) -> Seq<u8> {
        self.header@ + self.data@
    }

    /// The header's length.
    pub closed spec fn header_len(&self) -> nat {
        self.header@.len()
    }

    /// The tensors the format lists.
    pub closed spec fn listing(&self) -> Seq<GhostTensorEntry> {
        entry_views(self.entries@)
    }

    /// Tensor `i`'s bytes in the file.
    pub closed spec fn tensor_bytes(&self, i: int) -> Seq<u8> {
        self.bytes().subrange(
            (self.header_len() + self.listing()[i].lo) as int,
            (self.header_len() + self.listing()[i].hi) as int,
        )
    }

    /// The listing is the format's reading of these bytes, and cuts them into tensors.
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        &&& F::index_of(self.header@, self.bytes().len()) == Some(self.listing())
        &&& entries_partition(self.listing(), self.data@.len())
        &&& spec_file_digest(self.bytes()) == self.digest@
    }

    /// Checks a file read as its header (the length word included) and its data. The pinned digest
    /// is checked first: no byte of a wrong file reaches the header's reader.
    pub fn check(header: Vec<u8>, data: Vec<u8>, digest: &[u8; 32]) -> (r: Result<Self, FileError>)
        ensures
            r matches Ok(f) ==> {
                &&& f.bytes() == header@ + data@
                &&& f.header_len() == header@.len()
                &&& spec_file_digest(f.bytes()) == digest@
                &&& F::index_of(header@, f.bytes().len()) == Some(f.listing())
            },
    {
        let Some(found) = digest_of(header.as_slice(), data.as_slice()) else {
            return Err(FileError::Format(FormatError::Layout));
        };
        Self::check_digest(header.as_slice(), Arc::new(data), found, digest)
    }

    /// The same of a file whose digest `found` was computed before, as several threads do of many
    /// files (`digests_of_files`).
    pub fn check_digest(
        header: &[u8],
        data: Arc<Vec<u8>>,
        found: [u8; 32],
        digest: &[u8; 32],
    ) -> (r: Result<Self, FileError>)
        requires
            found@ == spec_file_digest(header@ + data@),
        ensures
            r matches Ok(f) ==> {
                &&& f.bytes() == header@ + data@
                &&& f.header_len() == header@.len()
                &&& spec_file_digest(f.bytes()) == digest@
                &&& F::index_of(header@, f.bytes().len()) == Some(f.listing())
            },
    {
        if !same_bytes(found.as_slice(), digest.as_slice()) {
            return Err(FileError::Digest);
        }
        let Some(len) = (header.len() as u64).checked_add(data.len() as u64) else {
            return Err(FileError::Format(FormatError::Layout));
        };
        match F::open(header, len) {
            Ok(entries) => Ok(
                CheckpointFile {
                    header: Ghost(header@),
                    data,
                    entries: Arc::new(entries),
                    digest: found,
                    format: PhantomData,
                },
            ),
            Err(e) => Err(FileError::Format(e)),
        }
    }

    /// The same file, for another owner. No byte is copied.
    pub fn share(&self) -> (r: Self)
        ensures
            r == *self,
    {
        proof {
            use_type_invariant(self);
        }
        CheckpointFile {
            header: self.header,
            data: Arc::clone(&self.data),
            entries: Arc::clone(&self.entries),
            digest: self.digest,
            format: PhantomData,
        }
    }

    /// The memory that holds the file's data, shared: whoever has the last share gives it back.
    pub fn memory(&self) -> (r: Arc<Vec<u8>>) {
        Arc::clone(&self.data)
    }

    /// The digest of the file's bytes, as computed from them.
    pub fn digest(&self) -> (d: [u8; 32])
        ensures
            spec_file_digest(self.bytes()) == d@,
    {
        proof {
            use_type_invariant(self);
        }
        self.digest
    }

    /// The file's bytes hash to `pin`.
    pub fn is_pinned(&self, pin: &[u8; 32]) -> (r: bool)
        ensures
            r ==> spec_file_digest(self.bytes()) == pin@,
    {
        proof {
            use_type_invariant(self);
        }
        same_bytes(self.digest.as_slice(), pin.as_slice())
    }

    /// How many tensors the file holds.
    pub fn count(&self) -> (n: usize)
        ensures
            n == self.listing().len(),
    {
        self.entries.len()
    }

    /// Tensor `i` as the format lists it.
    pub fn entry(&self, i: usize) -> (t: &TensorEntry)
        requires
            i < self.listing().len(),
        ensures
            t@ == self.listing()[i as int],
    {
        &self.entries[i]
    }

    /// Tensor `i`'s bytes.
    pub fn tensor(&self, i: usize) -> (r: &[u8])
        requires
            i < self.listing().len(),
        ensures
            r@ == self.tensor_bytes(i as int),
            r@.len() == self.listing()[i as int].hi - self.listing()[i as int].lo,
            r@.len() == numel(self.listing()[i as int].shape) * self.listing()[i as int].elem_bytes,
    {
        proof {
            use_type_invariant(self);
            lemma_in_data(self.listing(), self.data@.len(), i as int);
            assert(self.listing()[i as int] == self.entries@[i as int]@);
        }
        assert(self.data@.len() == self.data.len());
        let (lo, hi) = (self.entries[i].lo as usize, self.entries[i].hi as usize);
        let r = vstd::slice::slice_subrange(self.data.as_slice(), lo, hi);
        assert(r@ =~= self.tensor_bytes(i as int));
        r
    }

    /// Tensor `i`'s bytes and their range of the file, whose digest is `pin`. `None`: the file has
    /// another digest, or no tensor `i`.
    fn piece(&self, i: usize, pin: &[u8; 32]) -> (r: Option<(&[u8], Ghost<FileRange>)>)
        ensures
            r is Some <==> i < self.listing().len() && spec_file_digest(self.bytes()) == pin@,
            r matches Some((b, p)) ==> b@ == p@.bytes() && p@.right() && piece_is(
                p@,
                *self,
                i as int,
                pin@,
            ),
    {
        proof {
            use_type_invariant(self);
        }
        if i >= self.entries.len() || !same_bytes(self.digest.as_slice(), pin.as_slice()) {
            return None;
        }
        let bytes = self.tensor(i);
        let ghost first = (self.header_len() + self.listing()[i as int].lo) as nat;
        let ghost piece = FileRange { file: self.bytes(), first, len: bytes@.len(), pin: pin@ };
        proof {
            lemma_in_data(self.listing(), self.data@.len(), i as int);
            assert(piece.bytes() =~= bytes@);
        }
        Some((bytes, Ghost(piece)))
    }

    /// **Tensor `i` as bytes of the file whose digest is `pin`**, borrowed. `None`: the file has
    /// another digest, or no tensor `i`.
    pub fn pinned(&self, i: usize, pin: &[u8; 32]) -> (r: Option<PinnedTensor<'_>>)
        ensures
            r is Some <==> i < self.listing().len() && spec_file_digest(self.bytes()) == pin@,
            r matches Some(t) ==> t@ == self.tensor_bytes(i as int) && t.pieces().len() == 1
                && piece_is(t.pieces()[0], *self, i as int, pin@) && t.made() == Seq::<u8>::empty(),
    {
        let (bytes, piece) = self.piece(i, pin)?;
        let ghost pieces = seq![piece@];
        proof {
            lemma_joined_one(piece_bytes(pieces));
            assert(pieces[0] == piece@);
            reveal(joins);
            assert(bytes@ =~= joined(pieces.len(), piece_bytes(pieces)) + Seq::<u8>::empty());
        }
        Some(
            PinnedTensor {
                bytes: BytePieces::one(bytes),
                pieces: Ghost(pieces),
                made: Ghost(Seq::empty()),
            },
        )
    }
}

/// One tensor's range of a file, with the digest the file has.
pub ghost struct FileRange {
    /// The bytes of the file.
    // verus-lint: allow(bytes): a file's bytes, which its digest is of
    pub file: Seq<u8>,
    /// The first byte of the range.
    pub first: nat,
    /// The bytes in the range.
    pub len: nat,
    /// The digest that the file has.
    pub pin: Seq<u8>,
}

impl FileRange {
    /// The range's bytes.
    // verus-lint: allow(bytes, no-new-open-spec): one range of the file
    pub open spec fn bytes(self) -> Seq<u8> {
        self.file.subrange(self.first as int, (self.first + self.len) as int)
    }

    /// The range lies in the file, whose digest is the pin.
    // verus-lint: allow(no-new-open-spec): two facts of one range
    pub open spec fn right(self) -> bool {
        self.first + self.len <= self.file.len() && spec_file_digest(self.file) == self.pin
    }
}

/// The bytes of each piece.
// verus-lint: allow(bytes): a weight's bytes, a tensor at a time
pub closed spec fn piece_bytes(pieces: Seq<FileRange>) -> spec_fn(int) -> Seq<u8> {
    |p: int| pieces[p].bytes()
}

/// **`bytes` is these ranges, one after another**, each of a file that has its digest, and then the
/// bytes `made`.
#[verifier::opaque]
pub open spec fn joins(bytes: Seq<u8>, pieces: Seq<FileRange>, made: Seq<u8>) -> bool {
    &&& forall|p: int| 0 <= p < pieces.len() ==> (#[trigger] pieces[p]).right()
    &&& bytes == joined(pieces.len(), piece_bytes(pieces)) + made
}

/// Piece `p` is tensor `t` of `file`, which has the digest `pin`.
// verus-lint: allow(no-new-open-spec): three equations of one piece
pub open spec fn piece_is<F: CheckpointFormat>(
    p: FileRange,
    file: CheckpointFile<F>,
    t: int,
    pin: Seq<u8>,
) -> bool {
    &&& p.file == file.bytes()
    &&& p.pin == pin
    &&& p.bytes() == file.tensor_bytes(t)
}

/// The tensors at the places `at`, one after another: `at[p]` is a file's number and the tensor's
/// number in it.
// verus-lint: allow(bytes, no-new-open-spec): a weight's bytes as its files hold them, one application of `joined`
pub open spec fn stored<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    at: Seq<(usize, usize)>,
) -> Seq<u8> {
    joined(at.len(), stored_piece(files, at))
}

/// The bytes of the tensor at place `p` of `at`.
// verus-lint: allow(bytes, no-new-open-spec): a tensor's bytes in its file, one lookup
pub open spec fn stored_piece<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    at: Seq<(usize, usize)>,
) -> spec_fn(int) -> Seq<u8> {
    |p: int| files[at[p].0 as int].tensor_bytes(at[p].1 as int)
}

/// Each place is a tensor of a file.
#[verifier::opaque]
pub open spec fn places_in<F: CheckpointFormat>(
    files: Seq<CheckpointFile<F>>,
    at: Seq<(usize, usize)>,
) -> bool {
    forall|p: int|
        0 <= p < at.len() ==> (#[trigger] at[p]).0 < files.len() && at[p].1
            < files[at[p].0 as int].listing().len()
}

/// The pieces are the tensors at `at`, each of a file that has its digest in `pins`.
#[verifier::opaque]
pub open spec fn pieces_are<F: CheckpointFormat>(
    pieces: Seq<FileRange>,
    files: Seq<CheckpointFile<F>>,
    pins: Seq<[u8; 32]>,
    at: Seq<(usize, usize)>,
) -> bool {
    pieces.len() == at.len() && forall|p: int|
        0 <= p < pieces.len() ==> piece_is(
            #[trigger] pieces[p],
            files[at[p].0 as int],
            at[p].1 as int,
            pins[at[p].0 as int]@,
        )
}

/// The bytes of the tensors at `at` together. `None`: a place is not in the files, or the sum does
/// not fit.
pub fn stored_len<F: CheckpointFormat>(files: &[CheckpointFile<F>], at: &[(usize, usize)]) -> (r:
    Option<usize>)
    ensures
        r matches Some(n) ==> places_in(files@, at@) && n == stored(files@, at@).len(),
{
    let mut n: usize = 0;
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len(),
            n == joined(i as nat, stored_piece(files@, at@)).len(),
            forall|p: int|
                0 <= p < i ==> (#[trigger] at@[p]).0 < files@.len() && at@[p].1
                    < files@[at@[p].0 as int].listing().len(),
        decreases at@.len() - i,
    {
        let (f, t) = at[i];
        if f >= files.len() || t >= files[f].count() {
            return None;
        }
        n = n.checked_add(files[f].tensor(t).len())?;
        i += 1;
    }
    proof {
        reveal(places_in);
    }
    Some(n)
}

/// The bytes of the tensors at `at`, one after another. `None` as in [`stored_len`].
pub fn stored_bytes<F: CheckpointFormat>(files: &[CheckpointFile<F>], at: &[(usize, usize)]) -> (r:
    Option<Vec<u8>>)
    ensures
        r matches Some(v) ==> v@ == stored(files@, at@),
{
    let mut v: Vec<u8> = Vec::with_capacity(stored_len(files, at)?);
    let mut i: usize = 0;
    while i < at.len()
        invariant
            i <= at@.len(),
            places_in(files@, at@),
            v@ == joined(i as nat, stored_piece(files@, at@)),
        decreases at@.len() - i,
    {
        let (f, t) = at[i];
        proof {
            reveal(places_in);
            assert(at@[i as int] == (f, t));
        }
        add_bytes(&mut v, files[f].tensor(t));
        i += 1;
    }
    Some(v)
}

/// **The bytes of one weight.** They lie where the files have them, a tensor in a place, and the
/// made bytes, which this value owns, stand behind them. Only `of` and `with_made` make one, and it
/// cannot be copied.
pub struct StoredWeight<'f> {
    /// The bytes of each tensor, in its file.
    list: Vec<&'f [u8]>,
    /// Where each of them ends in the weight.
    ends: Vec<usize>,
    made: Vec<u8>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    pieces: Ghost<Seq<FileRange>>,
}

impl View for StoredWeight<'_> {
    type V = Seq<u8>;

    closed spec fn view(&self) -> Seq<u8> {
        joined(self.list@.len(), bytes_of(self.list@)) + self.made@
    }
}

impl<'f> StoredWeight<'f> {
    /// The bytes are the pieces, one after another, and then the made ones.
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        ends_right(self.list@, self.ends@, self.made@.len()) && joins(
            self@,
            self.pieces@,
            self.made@,
        )
    }

    /// The ranges that the bytes are, in order.
    pub closed spec fn pieces(&self) -> Seq<FileRange> {
        self.pieces@
    }

    /// The bytes after them, which no file has.
    pub closed spec fn made(&self) -> Seq<u8> {
        self.made@
    }

    /// **The tensors at `at`, one after another.** `None`: `at` is empty, a place is not in the
    /// files, a file does not have its digest in `pins`, or the total length does not fit.
    pub fn of<F: CheckpointFormat>(
        files: &'f [CheckpointFile<F>],
        pins: &[[u8; 32]],
        at: &[(usize, usize)],
    ) -> (r: Option<Self>)
        ensures
            r matches Some(w) ==> w@ == stored(files@, at@) && pieces_are(
                w.pieces(),
                files@,
                pins@,
                at@,
            ) && w.made() == Seq::<u8>::empty(),
    {
        let w = Self::with_made::<F>(files, pins, at, Vec::new())?;
        assert(w.made() =~= Seq::<u8>::empty() && w@ =~= stored(files@, at@));
        Some(w)
    }

    /// **The tensors at `at`, one after another, and then the bytes `made`.** `None` as in `of`.
    pub fn with_made<F: CheckpointFormat>(
        files: &'f [CheckpointFile<F>],
        pins: &[[u8; 32]],
        at: &[(usize, usize)],
        made: Vec<u8>,
    ) -> (r: Option<Self>)
        ensures
            r matches Some(w) ==> w@ == stored(files@, at@) + made@ && pieces_are(
                w.pieces(),
                files@,
                pins@,
                at@,
            ) && w.made() == made@,
    {
        if at.is_empty() {
            return None;
        }
        let mut list: Vec<&'f [u8]> = Vec::with_capacity(at.len());
        let ghost mut pieces: Seq<FileRange> = Seq::empty();
        let mut i: usize = 0;
        while i < at.len()
            invariant
                i <= at@.len(),
                list@.len() == i,
                forall|p: int|
                    0 <= p < i ==> (#[trigger] list@[p])@ == stored_piece(files@, at@)(p),
                pieces.len() == i,
                forall|p: int|
                    0 <= p < i ==> (#[trigger] pieces[p]).right() && piece_is(
                        pieces[p],
                        files@[at@[p].0 as int],
                        at@[p].1 as int,
                        pins@[at@[p].0 as int]@,
                    ),
            decreases at@.len() - i,
        {
            let (f, t) = at[i];
            if f >= files.len() || f >= pins.len() {
                return None;
            }
            let (bytes, piece) = files[f].piece(t, &pins[f])?;
            list.push(bytes);
            proof {
                pieces = pieces.push(piece@);
            }
            i += 1;
        }
        let ends = ends_of(list.as_slice(), made.len())?;
        proof {
            reveal(joins);
            reveal(pieces_are);
            let (a, b) = (stored_piece(files@, at@), piece_bytes(pieces));
            assert forall|p: int| 0 <= p < at@.len() implies #[trigger] a(p) == b(p) by {
                assert(b(p) == pieces[p].bytes());
            }
            lemma_joined_same(at@.len(), a, b);
            assert forall|p: int| 0 <= p < at@.len() implies #[trigger] a(p) == bytes_of(list@)(
                p,
            ) by {
                assert(list@[p]@ == a(p));
            }
            lemma_joined_same(at@.len(), a, bytes_of(list@));
        }
        Some(StoredWeight { list, ends, made, pieces: Ghost(pieces) })
    }

    /// **The view that everything after it uses.**
    pub fn pinned(&self) -> (t: PinnedTensor<'_>)
        ensures
            t@ == self@,
            t.pieces() == self.pieces() && t.made() == self.made(),
    {
        proof {
            use_type_invariant(self);
        }
        let bytes = BytePieces::of_list(
            self.list.as_slice(),
            self.ends.as_slice(),
            self.made.as_slice(),
        );
        PinnedTensor { bytes, pieces: self.pieces, made: Ghost(self.made@) }
    }
}

/// **Borrowed bytes of tensors of files whose digests are the pins that the caller passed** to
/// [`CheckpointFile::pinned`], [`StoredWeight::of`] or [`StoredWeight::with_made`], followed by the
/// bytes that the caller of `with_made` made (the scales of a weight, in the form that a kernel
/// reads). No byte of a file is copied. Only those three functions make a value of
/// this type. "Pinned" here means the digest, not page-locked memory.
///
/// What the type does not say: the pin is a free argument, so nothing here says that the file is
/// the deployment's, that the tensor is a weight of the model, or what the made bytes are.
/// `Opened::checked` in `coral-runtime-execution` checks that the files have the pins startup was
/// given and that the tensors are those that the model's weight source names. That those pins are
/// the deployment's is up to startup's caller. `Opened::image` passes as made bytes those that the
/// check of the weight's entry fact made and compared.
/// ```compile_fail,E0451
/// use coral_runtime_plugin::plugin::checkpoint::file::PinnedTensor;
/// use vstd::prelude::Ghost;
/// let t = PinnedTensor { bytes: coral_collections::pieces::BytePieces::one(&[1, 2]), pieces: Ghost::assume_new(), made: Ghost::assume_new() };
/// ```
#[derive(Clone, Copy)]
pub struct PinnedTensor<'a> {
    bytes: BytePieces<'a>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    pieces: Ghost<Seq<FileRange>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "a ghost field, which only proofs read"))]
    made: Ghost<Seq<u8>>,
}

impl View for PinnedTensor<'_> {
    type V = Seq<u8>;

    closed spec fn view(&self) -> Seq<u8> {
        self.bytes@
    }
}

impl<'a> PinnedTensor<'a> {
    /// The bytes are the pieces, one after another, and then the made ones; that each piece is one
    /// tensor's, `pinned` and `of` promise.
    #[verifier::type_invariant]
    closed spec fn inv(&self) -> bool {
        joins(self.bytes@, self.pieces@, self.made@)
    }

    /// The ranges that the bytes are, in order.
    pub closed spec fn pieces(&self) -> Seq<FileRange> {
        self.pieces@
    }

    /// The bytes after them, which no file has.
    pub closed spec fn made(&self) -> Seq<u8> {
        self.made@
    }

    /// Its bytes, where they lie.
    pub fn bytes(&self) -> (b: BytePieces<'a>)
        ensures
            b@ == self@,
            joins(b@, self.pieces(), self.made()),
    {
        proof {
            use_type_invariant(self);
        }
        self.bytes
    }
}

/// A listed tensor lies in the data.
proof fn lemma_in_data(listing: Seq<GhostTensorEntry>, data_len: nat, i: int)
    requires
        entries_partition(listing, data_len),
        0 <= i < listing.len(),
    ensures
        listing[i].lo <= listing[i].hi <= data_len,
        listing[i].hi - listing[i].lo == numel(listing[i].shape) * listing[i].elem_bytes,
{
    reveal(entries_partition);
}

} // verus!
