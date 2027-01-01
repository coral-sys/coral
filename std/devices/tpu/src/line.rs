//! **What a start reads in a program's manifest**, which is one file for each compiled file:
//! - the first line: the SHA-256 of the program's text and that of its compiled file, each in
//!   lower-case hex, with a space between and a newline behind ([`joins`]);
//! - the line of the chips that the file was compiled for, `"mesh": "v5e-8"`: their kind and how
//!   many ([`made_for`]).
//!
//! Whatever else the file says is not read here. The builder (`tools/tpubuild`) writes both, and
//! the pin holds the whole file.
use coral_collections::same::same_bytes;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The lower-case hex digit of `x`, below 16.
spec fn digit(x: int) -> u8 {
    if x < 10 {
        (48 + x) as u8
    } else {
        (87 + x) as u8
    }
}

// verus-lint: allow(bytes): a digest and a manifest are bytes, as SHA-256 gives and takes them
/// `d` in lower-case hex, high digit first.
spec fn hex(d: Seq<u8>) -> Seq<u8> {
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

// verus-lint: allow(bytes): a digest and a manifest are bytes, as SHA-256 gives and takes them
/// The line of a program whose text and compiled file have these digests.
spec fn line(text: Seq<u8>, compiled: Seq<u8>) -> Seq<u8> {
    hex(text) + seq![32u8] + hex(compiled) + seq![10u8]
}

// verus-lint: allow(bytes): a digest and a manifest are bytes, as SHA-256 gives and takes them
/// **`manifest` begins with the line of a program** whose text has the digest `text` and whose
/// compiled file has the digest `compiled`.
pub closed spec fn joins(manifest: Seq<u8>, text: Seq<u8>, compiled: Seq<u8>) -> bool {
    let l = line(text, compiled);
    l.len() <= manifest.len() && manifest.subrange(0, l.len() as int) == l
}

/// The hex digit of `x`.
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

/// Appends `d` in hex to `out`.
fn append_hex(out: &mut Vec<u8>, d: &[u8; 32])
    ensures
        final(out)@ == old(out)@ + hex(d@),
{
    let ghost was = out@;
    let mut i: usize = 0;
    while i < 32
        invariant
            i <= 32,
            out@ == was + hex(d@).take(2 * i),
        decreases 32 - i,
    {
        let x = d[i];
        let ghost full = hex(d@);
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
    assert(hex(d@).take(64) =~= hex(d@));
}

/// Whether [`joins`] holds.
pub fn check_joins(manifest: &[u8], text: &[u8; 32], compiled: &[u8; 32]) -> (r: bool)
    ensures
        r == joins(manifest@, text@, compiled@),
{
    let mut l: Vec<u8> = Vec::new();
    append_hex(&mut l, text);
    l.push(32);
    append_hex(&mut l, compiled);
    l.push(10);
    assert(l@ =~= line(text@, compiled@));
    l.len() <= manifest.len() && same_bytes(slice_subrange(manifest, 0, l.len()), l.as_slice())
}

// ---------------------------------------------------------------- The kind of chip
/// A newline and ` "mesh": "`: how the line begins that says for which chips a program is. The
/// builder writes the lines as JSON, one entry a line, and JSON has no newline within a word, so
/// these bytes stand nowhere else.
const MESH: [u8; 11] = [0x0a, 0x20, 0x22, 0x6d, 0x65, 0x73, 0x68, 0x22, 0x3a, 0x20, 0x22];

/// `-8",` and a newline: eight chips, and the end of that line.
const OF_EIGHT: [u8; 5] = [0x2d, 0x38, 0x22, 0x2c, 0x0a];

// verus-lint: allow(bytes): a manifest is bytes, as SHA-256 takes them
/// `l` stands in `m` from byte `at` on.
spec fn stands(m: Seq<u8>, at: int, l: Seq<u8>) -> bool {
    0 <= at && at + l.len() <= m.len() && m.subrange(at, at + l.len()) == l
}

// verus-lint: allow(bytes): a manifest is bytes, as SHA-256 takes them
/// The line of a program for eight chips of the kind `chip`, such as `v5e`.
spec fn mesh_line(chip: Seq<u8>) -> Seq<u8> {
    MESH@ + chip + OF_EIGHT@
}

// verus-lint: allow(bytes): a manifest is bytes, as SHA-256 takes them
/// **`manifest` says that its program was compiled for eight chips of the kind `chip`**, such as
/// `v5e`, and says so of no other chips.
pub closed spec fn made_for(manifest: Seq<u8>, chip: Seq<u8>) -> bool {
    &&& exists|at: int| #[trigger] stands(manifest, at, mesh_line(chip))
    &&& forall|at: int| #[trigger]
        stands(manifest, at, MESH@) ==> stands(manifest, at, mesh_line(chip))
}

/// Whether `l` stands in `m` from byte `at` on.
fn check_stands(m: &[u8], at: usize, l: &[u8]) -> (r: bool)
    ensures
        r == stands(m@, at as int, l@),
{
    at <= m.len() && l.len() <= m.len() - at && same_bytes(slice_subrange(m, at, at + l.len()), l)
}

/// `mesh_line`.
fn mesh_line_of(chip: &[u8]) -> (l: Vec<u8>)
    ensures
        l@ == mesh_line(chip@),
{
    let mut l: Vec<u8> = Vec::new();
    l.extend_from_slice(MESH.as_slice());
    l.extend_from_slice(chip);
    l.extend_from_slice(OF_EIGHT.as_slice());
    assert(l@ =~= mesh_line(chip@));
    l
}

/// Whether [`made_for`] holds.
pub fn check_made_for(manifest: &[u8], chip: &[u8]) -> (r: bool)
    ensures
        r ==> made_for(manifest@, chip@),
{
    let l = mesh_line_of(chip);
    let mut said = false;
    let mut at: usize = 0;
    while at < manifest.len()
        invariant
            at <= manifest@.len(),
            l@ == mesh_line(chip@),
            said ==> exists|i: int| #[trigger] stands(manifest@, i, mesh_line(chip@)),
            forall|i: int|
                i < at && #[trigger] stands(manifest@, i, MESH@) ==> stands(
                    manifest@,
                    i,
                    mesh_line(chip@),
                ),
        decreases manifest@.len() - at,
    {
        if check_stands(manifest, at, MESH.as_slice()) {
            if !check_stands(manifest, at, l.as_slice()) {
                return false;
            }
            said = true;
        }
        at += 1;
    }
    said
}

/// The names of the chips that the builder compiles for (`tools/tpubuild/tpubuild/targets.py`),
/// each with the quote behind it.
fn mesh_name(k: usize) -> (&'static str, &'static str) {
    match k {
        0 => ("v5e-1", "v5e-1\""),
        1 => ("v5e-4", "v5e-4\""),
        2 => ("v5e-8", "v5e-8\""),
        3 => ("v6e-1", "v6e-1\""),
        4 => ("v6e-4", "v6e-4\""),
        _ => ("v6e-8", "v6e-8\""),
    }
}

/// The first chips that `manifest` says its program is for and that are not eight of the kind
/// `chip`, by the builder's name. For the words of a refusal: nothing is promised of the answer.
pub fn mesh_said(manifest: &[u8], chip: &[u8]) -> &'static str {
    let wanted = mesh_line_of(chip);
    let mut at: usize = 0;
    while at < manifest.len()
        invariant
            at <= manifest@.len(),
        decreases manifest@.len() - at,
    {
        if check_stands(manifest, at, MESH.as_slice()) && !check_stands(
            manifest,
            at,
            wanted.as_slice(),
        ) {
            let mut k: usize = 0;
            while k < 6
                invariant
                    k <= 6,
                decreases 6 - k,
            {
                let (name, quoted) = mesh_name(k);
                let Some(from) = at.checked_add(MESH.len()) else { return "other chips" };
                if check_stands(manifest, from, quoted.as_bytes()) {
                    return name;
                }
                k += 1;
            }
            return "other chips";
        }
        at += 1;
    }
    "no chips that it names"
}

// verus-lint: allow(bytes): a manifest is bytes, as SHA-256 takes them
/// **A manifest is for one kind of chip**: of two names as long as each other, both of which it is
/// `made_for`, one is the other.
pub proof fn theorem_made_for_one_kind(manifest: Seq<u8>, a: Seq<u8>, b: Seq<u8>)
    requires
        made_for(manifest, a),
        made_for(manifest, b),
        a.len() == b.len(),
    ensures
        a == b,
{
    let (x, y) = (mesh_line(a), mesh_line(b));
    let at = choose|at: int| #[trigger] stands(manifest, at, x);
    assert(stands(manifest, at, MESH@)) by {
        assert(manifest.subrange(at, at + 11) =~= x.subrange(0, 11));
        assert(x.subrange(0, 11) =~= MESH@);
    }
    assert(stands(manifest, at, y));
    assert(x == y);
    let end = 11 + a.len() as int;
    assert(x.subrange(11, end) =~= a && y.subrange(11, end) =~= b);
}

/// Whether the digest `d` in hex stands in `manifest` from byte `at` on. For the words of a
/// refusal: nothing is promised of the answer.
pub fn stands_at(manifest: &[u8], at: usize, d: &[u8; 32]) -> bool {
    let mut h: Vec<u8> = Vec::new();
    append_hex(&mut h, d);
    match at.checked_add(h.len()) {
        Some(end) => end <= manifest.len() && same_bytes(
            slice_subrange(manifest, at, end),
            h.as_slice(),
        ),
        None => false,
    }
}

/// `d` in hex, as words.
pub fn hex_words(d: &[u8]) -> String {
    let mut out = String::new();
    let mut i: usize = 0;
    while i < d.len()
        invariant
            i <= d@.len(),
        decreases d@.len() - i,
    {
        out = out.concat(digit_word(d[i] / 16)).concat(digit_word(d[i] % 16));
        i += 1;
    }
    out
}

/// The hex digit of `x`, as a word.
fn digit_word(x: u8) -> &'static str {
    match x {
        0 => "0",
        1 => "1",
        2 => "2",
        3 => "3",
        4 => "4",
        5 => "5",
        6 => "6",
        7 => "7",
        8 => "8",
        9 => "9",
        10 => "a",
        11 => "b",
        12 => "c",
        13 => "d",
        14 => "e",
        _ => "f",
    }
}

} // verus!
