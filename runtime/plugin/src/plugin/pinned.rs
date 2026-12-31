//! **A set of files with one pin.** One digest, the SHA-256 of the set's list, fixes every path and
//! every byte of the set. Nothing here depends on the target.
use coral_collections::same::same_bytes;
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use std::collections::VecDeque;
use vstd::prelude::*;
use vstd::thread::{spawn, JoinHandle};
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

/// One file as its reader gives it: its name (a path under some root), and its bytes.
pub type NamedBytes = (String, Vec<u8>);

/// One pinned file: its path, relative to the vendor root, its bytes, and its SHA-256 digest.
pub type PinnedFile = (String, Vec<u8>, [u8; 32]);

/// The lower-case hex digit of `x`, below 16.
spec fn digit(x: int) -> u8 {
    if x < 10 {
        (48 + x) as u8
    } else {
        (87 + x) as u8
    }
}

/// `d` in lower-case hex, high digit first.
pub(super) closed spec fn hex_text(d: Seq<u8>) -> Seq<u8> {
    Seq::new(
        2 * d.len(),
        |i: int|
            if i % 2 == 0 {
                digit(d[i / 2] as int / 16)
            } else {
                digit(d[i / 2] as int % 16)
            },
    )
}

/// The line of one file in its set's list: `<path> <sha256 in hex>` and a newline.
spec fn list_line(f: PinnedFile) -> Seq<u8> {
    encode_utf8(f.0@) + seq![32u8] + hex_text(f.2@) + seq![10u8]
}

/// **The list of a set of files**, a line each, in order: the text whose SHA-256 names the set.
pub closed spec fn set_list(files: Seq<PinnedFile>) -> Seq<u8>
    decreases files.len(),
{
    if files.len() == 0 {
        Seq::empty()
    } else {
        set_list(files.drop_last()) + list_line(files.last())
    }
}

/// `path` holds no space and no newline, so a line of the list spells one path.
spec fn spells_one(path: Seq<char>) -> bool {
    !encode_utf8(path).contains(32u8) && !encode_utf8(path).contains(10u8)
}

/// Every file's bytes hash to its pin, and `list` is the SHA-256 of the set's list, whose every
/// line spells one path: so it names these paths and pins.
pub closed spec fn set_pinned(files: Seq<PinnedFile>, list: Seq<u8>) -> bool {
    &&& forall|i: int|
        0 <= i < files.len() ==> spec_sha256((#[trigger] files[i]).1@) == files[i].2@ && spells_one(
            files[i].0@,
        )
    &&& spec_sha256(set_list(files)) == list
}

/// The lower-case hex digit of `x`.
fn digit_of(x: u8) -> (r: u8)
    requires
        x < 16,
    ensures
        r == digit(x as int),
{
    if x < 10 {
        48 + x
    } else {
        87 + x
    }
}

/// Appends `a` to `out`.
pub(super) fn append(out: &mut Vec<u8>, a: &[u8])
    ensures
        final(out)@ == old(out)@ + a@,
{
    let ghost was = out@;
    let mut i: usize = 0;
    while i < a.len()
        invariant
            i <= a@.len(),
            out@ == was + a@.take(i as int),
        decreases a@.len() - i,
    {
        out.push(a[i]);
        assert(a@.take(i + 1) =~= a@.take(i as int).push(a@[i as int]));
        assert(out@ =~= was + a@.take(i + 1));
        i += 1;
    }
    assert(a@.take(i as int) =~= a@);
}

/// Appends `d` in hex to `out`.
pub(super) fn append_hex(out: &mut Vec<u8>, d: &[u8; 32])
    ensures
        final(out)@ == old(out)@ + hex_text(d@),
{
    let ghost was = out@;
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            out@ == was + hex_text(d@).take(2 * i),
        decreases 32 - i,
    {
        let x = d[i];
        let ghost full = hex_text(d@);
        out.push(digit_of(x / 16));
        out.push(digit_of(x % 16));
        proof {
            assert(full[2 * i] == digit(x as int / 16));
            assert(full[2 * i + 1] == digit(x as int % 16));
            assert(full.take(2 * (i + 1)) =~= full.take(2 * i).push(full[2 * i]).push(
                full[2 * i + 1],
            ));
            assert(out@ =~= was + full.take(2 * (i + 1)));
        }
        i += 1;
    }
    assert(hex_text(d@).take(64) =~= hex_text(d@));
}

/// Whether `path` holds a space or a newline: a list with such a path could be another set's.
fn splits_a_line(path: &[u8]) -> (r: bool)
    ensures
        r == (path@.contains(32u8) || path@.contains(10u8)),
{
    let mut i: usize = 0;
    while i < path.len()
        invariant
            i <= path@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] path@[j] != 32 && path@[j] != 10,
        decreases path@.len() - i,
    {
        if path[i] == 32 || path[i] == 10 {
            assert(path@.contains(path@[i as int]));
            return true;
        }
        i += 1;
    }
    false
}

/// **The digest of a set of files**: the SHA-256 of its list, as [`pinned_files`] compares it with
/// a pin.
pub fn set_digest(files: &[PinnedFile]) -> (d: [u8; 32])
    ensures
        d@ == spec_sha256(set_list(files@)),
{
    let mut list: Vec<u8> = Vec::new();
    let mut i: usize = 0;
    while i < files.len()
        invariant
            i <= files@.len(),
            list@ == set_list(files@.take(i as int)),
        decreases files@.len() - i,
    {
        let ghost before = list@;
        let path = files[i].0.as_str();
        append(&mut list, path.as_bytes());
        list.push(32);
        append_hex(&mut list, &files[i].2);
        list.push(10);
        proof {
            let now = files@.take(i + 1);
            assert(now.drop_last() =~= files@.take(i as int));
            assert(list@ =~= before + list_line(now.last()));
        }
        i += 1;
    }
    assert(files@.take(i as int) =~= files@);
    sha256(list.as_slice())
}

/// The most files that are hashed at once, a thread each.
const MOST: usize = 16;

/// A file that the thread `h` gives back has the digest of its bytes. Opaque, since the queue only
/// moves handles: a proof needs the content where a handle starts and where it ends.
#[verifier::opaque]
spec fn hashes(h: JoinHandle<PinnedFile>) -> bool {
    forall|f: PinnedFile| #[trigger] h.predicate(f) ==> spec_sha256(f.1@) == f.2@
}

/// Hashes one file on its own thread. The thread takes the bytes, so none is copied.
fn hash_on_thread(file: NamedBytes) -> (h: JoinHandle<PinnedFile>)
    ensures
        hashes(h),
{
    let h = spawn(
        move || -> (f: PinnedFile)
            ensures
                spec_sha256(f.1@) == f.2@,
            {
                let (path, bytes) = file;
                let digest = sha256(bytes.as_slice());
                (path, bytes, digest)
            },
    );
    proof {
        reveal(hashes);
    }
    h
}

/// Every file of `files` has the digest of its bytes, and if `spelled`, each path spells one.
spec fn hashed(files: Seq<PinnedFile>, spelled: bool) -> bool {
    &&& forall|i: int| 0 <= i < files.len() ==> spec_sha256((#[trigger] files[i]).1@) == files[i].2@
    &&& spelled ==> forall|i: int| 0 <= i < files.len() ==> spells_one((#[trigger] files[i]).0@)
}

/// Waits for the thread `h` and puts its file after `out`. `false`: it panicked, or the file's path
/// splits a line of the list.
fn join_hashed(h: JoinHandle<PinnedFile>, out: &mut Vec<PinnedFile>, whole: bool) -> (now: bool)
    requires
        hashes(h) && hashed(old(out)@, whole),
    ensures
        hashed(final(out)@, now) && (now ==> whole),
{
    proof {
        reveal(hashes);
    }
    match h.join() {
        Ok(file) => {
            let text = file.0.as_str();
            let one = !splits_a_line(text.as_bytes());
            out.push(file);
            whole && one
        },
        Err(()) => false,
    }
}

/// **The set of files that `list_sha256` names**, each with the digest of its bytes as its pin.
/// `list_sha256` is the SHA-256 of the set's list: a line `<path> <sha256 in hex>` for each file,
/// in order. So one digest fixes every path and every byte. If any file is missing, added, renamed,
/// moved or changed, the set is refused and the files are handed back.
///
/// Each file is hashed on its own thread, at most `MOST` at once, and all threads have ended when
/// this returns. A thread that panicked is a refusal too, and its file is not handed back.
#[allow(clippy::len_zero, reason = "vstd says nothing of a queue's is_empty")]
pub fn pinned_files(files: Vec<NamedBytes>, list_sha256: &[u8; 32]) -> (r: Result<
    Vec<PinnedFile>,
    Vec<PinnedFile>,
>)
    ensures
        r matches Ok(x) ==> set_pinned(x@, list_sha256@),
{
    let n = files.len();
    let mut out: Vec<PinnedFile> = Vec::new();
    let mut threads: VecDeque<JoinHandle<PinnedFile>> = VecDeque::new();
    let mut whole = true;
    for file in files
        invariant
            hashed(out@, whole),
            forall|i: int| 0 <= i < threads@.len() ==> hashes(#[trigger] threads@[i]),
    {
        if threads.len() >= MOST {
            if let Some(first) = threads.pop_front() {
                whole = join_hashed(first, &mut out, whole);
            }
        }
        threads.push_back(hash_on_thread(file));
    }
    while threads.len() > 0
        invariant
            hashed(out@, whole),
            forall|i: int| 0 <= i < threads@.len() ==> hashes(#[trigger] threads@[i]),
        decreases threads@.len(),
    {
        if let Some(first) = threads.pop_front() {
            whole = join_hashed(first, &mut out, whole);
        }
    }
    let whole = whole && n > 0 && same_bytes(
        set_digest(out.as_slice()).as_slice(),
        list_sha256.as_slice(),
    );
    if whole {
        Ok(out)
    } else {
        Err(out)
    }
}

} // verus!
