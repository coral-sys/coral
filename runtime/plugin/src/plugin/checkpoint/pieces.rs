//! **The digest that pins a checkpoint's file, computed**: `coral_tcb::digest::spec_file_digest`
//! says what it is, the SHA-256 of the list of its pieces' SHA-256s. SHA-256 reads a text from its
//! first byte to its last, so a file summed whole takes one thread as long as it is; here as many
//! threads as there are share the pieces of all files, and each takes eight at a time.
use coral_plan_ir::each_part::{CheckExecutor, PerPartCheck};
use coral_tcb::digest::{sha256, sha256_of_eight, Sha256, PIECE};
use std::sync::Arc;
use vstd::prelude::*;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::each_part::all_answered,
    coral_tcb::digest::{piece, piece_count, piece_digests, spec_file_digest, spec_sha256},
};

verus! {

/// `piece_count`, computed.
fn count_pieces(len: usize) -> (n: usize)
    ensures
        n == piece_count(len as nat),
        n <= len,
{
    let whole = len / PIECE;
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    if len % PIECE == 0 {
        whole
    } else {
        whole + 1
    }
}

/// Where piece `k` of the file that is `header` and then `data` lies: its range of the header, and
/// its range of the data.
fn place_of(header: &[u8], data: &[u8], k: usize) -> (r: (usize, usize, usize, usize))
    requires
        header@.len() + data@.len() <= usize::MAX,
        k < piece_count((header@ + data@).len()),
    ensures
        r.0 <= r.1 <= header@.len(),
        r.2 <= r.3 <= data@.len(),
        r.1 - r.0 + r.3 - r.2 <= PIECE,
        piece(header@ + data@, k as int) == header@.subrange(r.0 as int, r.1 as int)
            + data@.subrange(r.2 as int, r.3 as int),
{
    let first = header.len();
    let len = first + data.len();
    assert(k * PIECE < len);
    let lo = k * PIECE;
    let hi = if len - lo > PIECE {
        lo + PIECE
    } else {
        len
    };
    let (a, b) = (
        if lo < first {
            lo
        } else {
            first
        },
        if hi < first {
            hi
        } else {
            first
        },
    );
    assert(piece(header@ + data@, k as int) =~= header@.subrange(a as int, b as int)
        + data@.subrange(lo - a, hi - b));
    (a, b, lo - a, hi - b)
}

/// The digest of piece `k` of the file that is `header` and then `data`.
fn digest_piece(header: &[u8], data: &[u8], k: usize) -> (d: [u8; 32])
    requires
        header@.len() + data@.len() <= usize::MAX,
        k < piece_count((header@ + data@).len()),
    ensures
        d@ == spec_sha256(piece(header@ + data@, k as int)),
{
    let (a, b, c, d) = place_of(header, data, k);
    let r = Sha256::start().update(slice_subrange(header, a, b)).update(slice_subrange(data, c, d));
    assert(r.message() =~= piece(header@ + data@, k as int));
    r.finish()
}

/// The digest of the file `m` out of its pieces' digests.
fn digest_list(digests: &[[u8; 32]], m: Ghost<Seq<u8>>) -> (d: [u8; 32])
    requires
        digests@.len() == piece_count(m@.len()),
        forall|k: int|
            0 <= k < digests@.len() ==> (#[trigger] digests@[k])@ == spec_sha256(piece(m@, k)),
    ensures
        d@ == spec_file_digest(m@),
{
    proof {
        reveal(spec_file_digest);
    }
    let mut list = Sha256::start();
    let mut k: usize = 0;
    while k < digests.len()
        invariant
            k <= digests@.len(),
            list.message() == piece_digests(m@, k as nat),
            forall|k: int|
                0 <= k < digests@.len() ==> (#[trigger] digests@[k])@ == spec_sha256(piece(m@, k)),
        decreases digests@.len() - k,
    {
        list = list.update(digests[k].as_slice());
        k += 1;
    }
    list.finish()
}

/// The digest of the file that is `header` and then `data`, one piece behind the other. `None`: it
/// is longer than a machine word counts.
pub fn digest_of(header: &[u8], data: &[u8]) -> (r: Option<[u8; 32]>)
    ensures
        r matches Some(d) ==> d@ == spec_file_digest(header@ + data@),
        header@.len() == 0 ==> r is Some,
{
    let len = header.len().checked_add(data.len())?;
    let ghost m = header@ + data@;
    let n = count_pieces(len);
    let mut digests: Vec<[u8; 32]> = Vec::new();
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n == piece_count(m.len()),
            m == header@ + data@,
            m.len() <= usize::MAX,
            digests@.len() == k,
            forall|k: int|
                0 <= k < digests@.len() ==> (#[trigger] digests@[k])@ == spec_sha256(piece(m, k)),
        decreases n - k,
    {
        digests.push(digest_piece(header, data, k));
        k += 1;
    }
    Some(digest_list(digests.as_slice(), Ghost(m)))
}

/// **The digest of the file `bytes`**, one piece behind the other.
pub fn file_digest(bytes: &[u8]) -> (d: [u8; 32])
    ensures
        d@ == spec_file_digest(bytes@),
{
    let none: Vec<u8> = Vec::new();
    assert(none@ + bytes@ =~= bytes@);
    match digest_of(none.as_slice(), bytes) {
        Some(d) => d,
        None => {
            assert(false);
            [0;32]
        },
    }
}

/// A file's bytes, as several threads read them: its header, the length word included, and what
/// follows.
pub struct FileBytes {
    /// The header.
    pub header: Arc<Vec<u8>>,
    /// The data behind it.
    pub data: Arc<Vec<u8>>,
}

impl FileBytes {
    /// The whole file.
    // verus-lint: allow(bytes, no-new-open-spec): the two parts of a file, one behind the other
    pub open spec fn bytes(&self) -> Seq<u8> {
        self.header@ + self.data@
    }
}

/// How many pieces a thread hashes side by side.
const ABREAST: usize = 8;

/// The bytes of a piece: in the buffer that they were read to, or, where a piece has the end of the
/// header and the data behind it, in one of their own.
enum PieceBytes<'a> {
    /// In a buffer of the file's.
    Lent(&'a [u8]),
    /// In one of their own.
    Joined(Vec<u8>),
}

impl PieceBytes<'_> {
    spec fn bytes(&self) -> Seq<u8> {
        match self {
            PieceBytes::Lent(b) => b@,
            PieceBytes::Joined(v) => v@,
        }
    }

    fn as_slice(&self) -> (r: &[u8])
        ensures
            r@ == self.bytes(),
    {
        match self {
            PieceBytes::Lent(b) => b,
            PieceBytes::Joined(v) => v.as_slice(),
        }
    }
}

/// `more` after `v`.
pub(super) fn add_bytes(v: &mut Vec<u8>, more: &[u8])
    ensures
        final(v)@ == old(v)@ + more@,
{
    let ghost was = v@;
    v.extend_from_slice(more);
    proof {
        assert forall|b: int| was.len() <= b < v@.len() implies v@[b] == more@[b - was.len()] by {
            assert(cloned::<u8>(more@[b - was.len()], v@[b]));
        }
        assert(v@ =~= was + more@);
    }
}

/// Piece `k` of the file that is `header` and then `data`, as one range of bytes.
fn cut_piece<'a>(header: &'a [u8], data: &'a [u8], k: usize) -> (r: PieceBytes<'a>)
    requires
        header@.len() + data@.len() <= usize::MAX,
        k < piece_count((header@ + data@).len()),
    ensures
        r.bytes() == piece(header@ + data@, k as int),
{
    let (a, b, c, d) = place_of(header, data, k);
    let (front, back) = (slice_subrange(header, a, b), slice_subrange(data, c, d));
    let ghost whole = piece(header@ + data@, k as int);
    assert(front@ + back@ =~= whole);
    if b == a {
        assert(back@ =~= whole);
        return PieceBytes::Lent(back);
    }
    let mut v: Vec<u8> = Vec::with_capacity(b - a + (d - c));
    add_bytes(&mut v, front);
    add_bytes(&mut v, back);
    assert(v@ =~= whole);
    PieceBytes::Joined(v)
}

/// The digests of the pieces that one thread hashed side by side, in their order.
struct Abreast {
    each: Vec<[u8; 32]>,
}

/// The digest of each piece of several files, a question for each eight of them, which one thread
/// hashes side by side: `at` names the file and the piece in it.
struct PiecesToSum {
    files: Vec<FileBytes>,
    at: Vec<(usize, usize)>,
}

impl PiecesToSum {
    /// `x` is a piece of a file that a machine word can count.
    spec fn has(&self, x: (usize, usize)) -> bool {
        x.0 < self.files@.len() && self.files@[x.0 as int].bytes().len() <= usize::MAX && x.1
            < piece_count(self.files@[x.0 as int].bytes().len())
    }

    /// The bytes that `at` names at place `p`.
    spec fn named(&self, p: int) -> Seq<u8> {
        piece(self.files@[self.at@[p].0 as int].bytes(), self.at@[p].1 as int)
    }

    /// `d` is the digest of the piece at place `p`.
    spec fn right(&self, p: int, d: [u8; 32]) -> bool {
        d@ == spec_sha256(self.named(p))
    }

    /// The bytes of the piece at place `p`.
    fn cut(&self, p: usize) -> (r: PieceBytes<'_>)
        requires
            self.askable(),
            p < self.at@.len(),
        ensures
            r.bytes() == self.named(p as int),
    {
        assert(self.has(self.at@[p as int]));
        let (f, k) = self.at[p];
        let file = &self.files[f];
        cut_piece(file.header.as_slice(), file.data.as_slice(), k)
    }

    /// The digests of the eight pieces from place `from` on.
    fn sum_eight(&self, from: usize) -> (r: Vec<[u8; 32]>)
        requires
            self.askable(),
            from + ABREAST <= self.at@.len(),
        ensures
            r@.len() == ABREAST,
            forall|j: int| 0 <= j < r@.len() ==> self.right(from + j, #[trigger] r@[j]),
    {
        let at = self.at.len();
        let (a, b, c, d) = (
            self.cut(from),
            self.cut(from + 1),
            self.cut(from + 2),
            self.cut(from + 3),
        );
        let (e, f, g, h) = (
            self.cut(from + 4),
            self.cut(from + 5),
            self.cut(from + 6),
            self.cut(from + 7),
        );
        let eight = [
            a.as_slice(),
            b.as_slice(),
            c.as_slice(),
            d.as_slice(),
            e.as_slice(),
            f.as_slice(),
            g.as_slice(),
            h.as_slice(),
        ];
        let sums = sha256_of_eight(&eight);
        let mut r: Vec<[u8; 32]> = Vec::with_capacity(ABREAST);
        let mut j: usize = 0;
        while j < ABREAST
            invariant
                j <= ABREAST,
                r@.len() == j,
                forall|l: int| 0 <= l < 8 ==> (#[trigger] sums[l])@ == spec_sha256(eight[l]@),
                forall|l: int| 0 <= l < 8 ==> (#[trigger] eight[l])@ == self.named(from + l),
                forall|l: int| 0 <= l < j ==> self.right(from + l, #[trigger] r@[l]),
            decreases ABREAST - j,
        {
            assert(eight[j as int]@ == self.named(from + j));
            r.push(sums[j]);
            j += 1;
        }
        r
    }

    /// The digests of the pieces from place `from` on, one behind the other.
    fn sum_rest(&self, from: usize) -> (r: Vec<[u8; 32]>)
        requires
            self.askable(),
            from <= self.at@.len(),
        ensures
            r@.len() == self.at@.len() - from,
            forall|j: int| 0 <= j < r@.len() ==> self.right(from + j, #[trigger] r@[j]),
    {
        let mut r: Vec<[u8; 32]> = Vec::new();
        let mut p: usize = from;
        while p < self.at.len()
            invariant
                self.askable(),
                from <= p <= self.at@.len(),
                r@.len() == p - from,
                forall|j: int| 0 <= j < r@.len() ==> self.right(from + j, #[trigger] r@[j]),
            decreases self.at@.len() - p,
        {
            r.push(sha256(self.cut(p).as_slice()));
            p += 1;
        }
        r
    }
}

impl PerPartCheck for PiecesToSum {
    type Output = Abreast;

    type Error = ();

    closed spec fn askable(&self) -> bool {
        forall|p: int| 0 <= p < self.at@.len() ==> self.has(#[trigger] self.at@[p])
    }

    closed spec fn parts(&self) -> int {
        (self.at@.len() + ABREAST - 1) / ABREAST as int
    }

    closed spec fn answered(&self, p: int, yes: Abreast) -> bool {
        &&& yes.each@.len() == if ABREAST * p + ABREAST <= self.at@.len() {
            ABREAST as int
        } else {
            self.at@.len() - ABREAST * p
        }
        &&& forall|j: int|
            0 <= j < yes.each@.len() ==> self.right(ABREAST * p + j, #[trigger] yes.each@[j])
    }

    fn ask(&self, p: usize, steps: &mut u64) -> (r: Result<Abreast, ()>) {
        *steps = steps.saturating_add(1);
        let len = self.at.len();
        assert(ABREAST * p < len);
        let from = ABREAST * p;
        let each = if len - from >= ABREAST {
            self.sum_eight(from)
        } else {
            self.sum_rest(from)
        };
        Ok(Abreast { each })
    }
}

/// How many pieces the first `n` files have.
spec fn pieces_before(files: Seq<FileBytes>, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        pieces_before(files, n - 1) + piece_count(files[n - 1].bytes().len())
    }
}

/// The pieces of the files before `n` stand before those of file `n`.
proof fn lemma_before(files: Seq<FileBytes>, f: int, n: int)
    requires
        0 <= f < n,
    ensures
        0 <= pieces_before(files, f),
        pieces_before(files, f) + piece_count(files[f].bytes().len()) <= pieces_before(files, n),
    decreases n,
{
    if f > 0 {
        lemma_before(files, f - 1, f);
    }
    if f < n - 1 {
        lemma_before(files, f, n - 1);
    }
}

/// Piece `k` of file `f` stands in `at` behind the pieces of the files before it.
spec fn named(files: Seq<FileBytes>, at: Seq<(usize, usize)>, f: int, k: int) -> bool {
    at[pieces_before(files, f) + k] == (f as usize, k as usize)
}

/// `at` names every piece of the first `n` files, in order.
spec fn names_all(files: Seq<FileBytes>, at: Seq<(usize, usize)>, n: int) -> bool {
    forall|f: int, k: int|
        0 <= f < n && 0 <= k < piece_count(files[f].bytes().len()) ==> #[trigger] named(
            files,
            at,
            f,
            k,
        )
}

/// The question of every piece of `files`. `None`: a file is longer than a machine word counts.
fn pieces_of(files: &[FileBytes]) -> (r: Option<PiecesToSum>)
    ensures
        r matches Some(q) ==> q.askable() && q.files@ =~= files@ && q.at@.len() == pieces_before(
            files@,
            files@.len() as int,
        ) && names_all(files@, q.at@, files@.len() as int),
{
    let mut q = PiecesToSum { files: Vec::new(), at: Vec::new() };
    let mut f: usize = 0;
    while f < files.len()
        invariant
            f <= files@.len(),
            q.files@ =~= files@.take(f as int),
            q.at@.len() == pieces_before(files@, f as int),
            forall|p: int| 0 <= p < q.at@.len() ==> q.has(#[trigger] q.at@[p]),
            names_all(files@, q.at@, f as int),
        decreases files@.len() - f,
    {
        let file = &files[f];
        let len = file.header.len().checked_add(file.data.len())?;
        let n = count_pieces(len);
        let ghost was = q;
        q.files.push(FileBytes { header: file.header.clone(), data: file.data.clone() });
        assert(q.files@ =~= files@.take(f + 1));
        assert forall|p: int| 0 <= p < q.at@.len() implies q.has(#[trigger] q.at@[p]) by {
            assert(was.has(was.at@[p]));
        }
        let mut k: usize = 0;
        while k < n
            invariant
                f < files@.len(),
                k <= n == piece_count(files@[f as int].bytes().len()),
                files@[f as int].bytes().len() <= usize::MAX,
                q.files@ =~= files@.take(f + 1),
                q.at@.len() == pieces_before(files@, f as int) + k,
                forall|p: int| 0 <= p < q.at@.len() ==> q.has(#[trigger] q.at@[p]),
                was.at@.len() == pieces_before(files@, f as int),
                forall|p: int| 0 <= p < was.at@.len() ==> #[trigger] q.at@[p] == was.at@[p],
                forall|j: int| 0 <= j < k ==> #[trigger] named(files@, q.at@, f as int, j),
            decreases n - k,
        {
            let ghost before = q;
            q.at.push((f, k));
            assert forall|p: int| 0 <= p < q.at@.len() implies q.has(#[trigger] q.at@[p]) by {
                if p < before.at@.len() {
                    assert(before.has(before.at@[p]));
                }
            }
            assert forall|j: int| 0 <= j < k + 1 implies #[trigger] named(
                files@,
                q.at@,
                f as int,
                j,
            ) by {
                if j < k {
                    assert(named(files@, before.at@, f as int, j));
                }
            }
            k += 1;
        }
        proof {
            assert forall|g: int, j: int|
                0 <= g < f + 1 && 0 <= j < piece_count(
                    files@[g].bytes().len(),
                ) implies #[trigger] named(files@, q.at@, g, j) by {
                if g < f {
                    lemma_before(files@, g, f as int);
                    assert(named(files@, was.at@, g, j));
                    let p = pieces_before(files@, g) + j;
                    assert(q.at@[p] == was.at@[p]);
                }
            }
        }
        f += 1;
    }
    Some(q)
}

/// The digests of all pieces in one list, out of those of each eight.
fn one_list(eights: &[Abreast], q: Ghost<PiecesToSum>) -> (r: Vec<[u8; 32]>)
    requires
        all_answered(q@, eights@),
    ensures
        r@.len() == q@.at@.len(),
        forall|p: int| 0 <= p < r@.len() ==> q@.right(p, #[trigger] r@[p]),
{
    proof {
        reveal(all_answered);
    }
    let mut r: Vec<[u8; 32]> = Vec::new();
    let mut g: usize = 0;
    while g < eights.len()
        invariant
            g <= eights@.len() == q@.parts(),
            forall|x: int| 0 <= x < eights@.len() ==> #[trigger] q@.answered(x, eights@[x]),
            r@.len() == if ABREAST * g <= q@.at@.len() {
                ABREAST * g
            } else {
                q@.at@.len() as int
            },
            forall|p: int| 0 <= p < r@.len() ==> q@.right(p, #[trigger] r@[p]),
        decreases eights@.len() - g,
    {
        assert(q@.answered(g as int, eights@[g as int]));
        let its = &eights[g].each;
        let mut j: usize = 0;
        while j < its.len()
            invariant
                j <= its@.len(),
                r@.len() == ABREAST * g + j,
                forall|j: int|
                    0 <= j < its@.len() ==> q@.right(ABREAST * g + j, #[trigger] its@[j]),
                forall|p: int| 0 <= p < r@.len() ==> q@.right(p, #[trigger] r@[p]),
            decreases its@.len() - j,
        {
            r.push(its[j]);
            j += 1;
        }
        g += 1;
    }
    r
}

/// **The digest of each of `files`**, whose pieces `hands` sum: side by side, whichever file they
/// are of. `None`: a file is longer than a machine word counts.
pub fn digests_of_files<H: CheckExecutor<'static>>(files: &[FileBytes], hands: &H) -> (r: Option<
    Vec<[u8; 32]>,
>)
    ensures
        r matches Some(d) ==> d@.len() == files@.len() && forall|f: int|
            0 <= f < d@.len() ==> (#[trigger] d@[f])@ == spec_file_digest(files@[f].bytes()),
{
    let q = pieces_of(files)?;
    let ghost asked = q;
    let count = q.at.len();
    let whole = count / ABREAST;
    #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
    let parts = if count % ABREAST == 0 {
        whole
    } else {
        whole + 1
    };
    let eights = match hands.every(q, parts, &mut 0) {
        Ok(x) => x,
        Err(()) => return None,
    };
    let pieces = one_list(eights.as_slice(), Ghost(asked));
    let mut out: Vec<[u8; 32]> = Vec::new();
    let all = pieces.len();
    let mut first: usize = 0;
    let mut f: usize = 0;
    while f < files.len()
        invariant
            f <= files@.len(),
            first == pieces_before(files@, f as int),
            asked.files@ =~= files@,
            asked.askable(),
            asked.at@.len() == pieces_before(files@, files@.len() as int) == pieces@.len() == all,
            names_all(files@, asked.at@, files@.len() as int),
            forall|p: int| 0 <= p < pieces@.len() ==> asked.right(p, #[trigger] pieces@[p]),
            out@.len() == f,
            forall|g: int|
                0 <= g < f ==> (#[trigger] out@[g])@ == spec_file_digest(files@[g].bytes()),
        decreases files@.len() - f,
    {
        let file = &files[f];
        let len = file.header.len().checked_add(file.data.len())?;
        let n = count_pieces(len);
        proof {
            lemma_before(files@, f as int, files@.len() as int);
            assert(first + n <= all);
        }
        let its = slice_subrange(pieces.as_slice(), first, first + n);
        let ghost m = files@[f as int].bytes();
        proof {
            assert forall|k: int| 0 <= k < its@.len() implies (#[trigger] its@[k])@ == spec_sha256(
                piece(m, k),
            ) by {
                let p = first + k;
                assert(asked.right(p, pieces@[p]));
                assert(named(files@, asked.at@, f as int, k));
            }
        }
        out.push(digest_list(its, Ghost(m)));
        first += n;
        f += 1;
    }
    Some(out)
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{digest_of, digests_of_files, file_digest, FileBytes, PIECE};
    use coral_plan_ir::each_part::Threaded;
    use coral_tcb::digest::sha256;
    use std::sync::Arc;

    /// The digest by its words: the pieces cut by the library, each summed, and the sum of the
    /// list.
    fn by_its_words(bytes: &[u8]) -> [u8; 32] {
        let list: Vec<u8> = bytes.chunks(PIECE).flat_map(sha256).collect();
        sha256(&list)
    }

    /// Files at the edges of a piece, and one of three pieces cut between header and data in its
    /// first piece and behind it. Whoever sums, the digest is the one of the words, each file of
    /// several has its own, and nobody holds the bytes afterwards.
    #[test]
    fn the_digest_is_the_sum_of_the_pieces_sums() {
        let whole: Vec<u8> = (0..=u8::MAX)
            .cycle()
            .zip(0..2 * PIECE + 77)
            .map(|(b, i)| b ^ (i >> 20) as u8)
            .collect();
        let right = by_its_words(&whole);
        for cut in [9, PIECE + 5] {
            let (header, data) = whole.split_at(cut);
            assert_eq!(digest_of(header, data), Some(right), "{cut}");
        }
        let lens = [0, 9, PIECE, PIECE + 1];
        let files: Vec<FileBytes> = lens
            .iter()
            .map(|n| {
                let (header, data) = whole[..*n].split_at((*n).min(9));
                FileBytes {
                    header: Arc::new(header.to_vec()),
                    data: Arc::new(data.to_vec()),
                }
            })
            .collect();
        let each: Vec<[u8; 32]> = lens.iter().map(|n| by_its_words(&whole[..*n])).collect();
        assert_eq!(digests_of_files(&files, &Threaded { most: 3 }), Some(each));
        assert!(files.iter().all(|f| Arc::strong_count(&f.data) == 1));
    }

    /// The digest of three pieces of the letter `a`, the last of 77 bytes, by another program:
    /// Python's hashlib, as the README of coral-server-command writes it.
    #[test]
    fn the_digest_is_the_one_of_another_program() {
        let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(
            hex(file_digest(&vec![b'a'; 2 * PIECE + 77])),
            "032a2ba5d6a335a8dee6cfa39f63b750b3f84ff8ca09680ef95bd1da7217414a"
        );
    }

    /// The digest of a file is not the plain sum, so that no list of digests can pass for the file
    /// it is made of.
    #[test]
    fn a_list_of_digests_is_not_its_file() {
        let list = sha256(b"abc");
        assert_ne!(file_digest(&list), file_digest(b"abc"));
        assert_eq!(file_digest(b"abc"), sha256(&list));
    }
}
