//! **The programs that a start was given** ([`CheckedPrograms`]): each text with the compiled file
//! that a pinned manifest names for it.
use crate::line::{check_joins, check_made_for, hex_words, mesh_said, stands_at};
#[cfg(verus_keep_ghost)]
use crate::line::{joins, made_for};
use crate::vendor::ProgramVendor;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::said::ProgramText;
use coral_collections::same::same_bytes;
use coral_plan_schema::program::ProgramWire;
use coral_runtime_plugin::plugin::pinned::{NamedBytes, PinnedFile};
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

/// **A program of the mesh**: its text, what is said of it, and the file that was compiled from it.
/// That the file came from this text is what its manifest says, and that it takes and gives what
/// its data say is the vendor's word: nothing here shows either.
///
/// Only `join_programs` makes one, so whoever has one has bytes that a pinned manifest names: the
/// driver takes a compiled file by its bytes and does not hash them again. No code can make one by
/// hand, nor change one that it was given:
///
/// ```compile_fail,E0451
/// use coral_plan_schema::program::ProgramWire;
/// fn made(text: Vec<u8>, data: ProgramWire, compiled: Vec<u8>) -> coral_device_tpu::LaunchProgram {
///     coral_device_tpu::LaunchProgram { text, text_sha256: [0; 32], data, compiled, compiled_sha256: [0; 32] }
/// }
/// ```
///
/// ```compile_fail,E0616
/// fn changed(p: &mut coral_device_tpu::LaunchProgram) {
///     p.compiled.clear();
/// }
/// ```
pub struct LaunchProgram {
    /// The StableHLO text.
    text: Vec<u8>,
    /// The text's SHA-256: the digest by which a launch names the program.
    text_sha256: [u8; 32],
    /// What a launch of it takes and gives. They name this text.
    data: ProgramWire,
    /// The compiled file.
    compiled: Vec<u8>,
    /// Its SHA-256.
    compiled_sha256: [u8; 32],
}

impl LaunchProgram {
    /// Both digests are those of the bytes, and the data are said of this text. A backend knows a
    /// program by the digest in its data alone, so with the data of two programs exchanged a launch
    /// of one would run the other.
    #[verifier::type_invariant]
    pub closed spec fn hashed(&self) -> bool {
        &&& spec_sha256(self.text@) == self.text_sha256@
        &&& spec_sha256(self.compiled@) == self.compiled_sha256@
        &&& self.data.text_sha256@ == self.text_sha256@
    }

    /// What a launch of the program takes and gives.
    pub closed spec fn data(&self) -> ProgramWire {
        self.data
    }

    // verus-lint: allow(bytes): the digest is the core's Launch.digest, a Seq<u8>
    /// The digest by which a launch names the program.
    pub closed spec fn digest(&self) -> Seq<u8> {
        self.text_sha256@
    }

    // verus-lint: allow(bytes): a file is named by the bytes of its digest
    /// The SHA-256 of the compiled file.
    pub closed spec fn file(&self) -> Seq<u8> {
        self.compiled_sha256@
    }

    /// One of `manifests` names the compiled file for the text.
    pub closed spec fn named_by(&self, manifests: Seq<PinnedFile>) -> bool {
        exists|j: int|
            0 <= j < manifests.len() && joins(
                (#[trigger] manifests[j]).1@,
                self.text_sha256@,
                self.compiled_sha256@,
            )
    }

    /// The manifest that names the compiled file for the text begins with the line that joins their
    /// digests.
    pub(crate) proof fn lemma_named(&self, manifests: Seq<PinnedFile>)
        requires
            self.named_by(manifests),
        ensures
            exists|j: int|
                0 <= j < manifests.len() && joins(
                    (#[trigger] manifests[j]).1@,
                    self.digest(),
                    self.file(),
                ),
    {
    }

    /// The digest by which a launch names the program is that of its text.
    pub(crate) proof fn lemma_hashed(&self)
        requires
            self.hashed(),
        ensures
            spec_sha256(self.text_bytes()) == self.digest(),
    {
    }

    /// The data of a program name its text.
    pub(crate) proof fn lemma_data(&self)
        requires
            self.hashed(),
        ensures
            self.data().text_sha256@ == self.digest(),
    {
    }

    /// What a launch of the program takes and gives.
    pub fn wire(&self) -> (w: &ProgramWire)
        ensures
            *w == self.data(),
    {
        &self.data
    }

    // verus-lint: allow(bytes): a text is bytes, as its digest takes them
    /// The bytes of the text.
    pub closed spec fn text_bytes(&self) -> Seq<u8> {
        self.text@
    }

    /// The StableHLO text.
    pub fn text(&self) -> (t: &[u8])
        ensures
            t@ == self.text_bytes(),
    {
        self.text.as_slice()
    }

    /// The text's SHA-256: the digest by which a launch names the program.
    pub fn text_sha256(&self) -> (d: &[u8; 32])
        ensures
            d@ == self.digest(),
    {
        &self.text_sha256
    }

    /// What a launch takes and gives, and the compiled file with its SHA-256.
    pub fn into_compiled(self) -> (r: (ProgramWire, Vec<u8>, [u8; 32]))
        ensures
            r.0 == self.data(),
            spec_sha256(r.1@) == r.2@ && r.2@ == self.file(),
    {
        proof {
            use_type_invariant(&self);
        }
        (self.data, self.compiled, self.compiled_sha256)
    }
}

/// The files that the mesh opens. Only the target's `check` makes one, from files that it compared
/// with the pins.
pub struct CheckedPrograms {
    pub(crate) runtime: Vec<PinnedFile>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "specifications alone read it"))]
    pub(crate) manifests: Vec<PinnedFile>,
    pub(crate) programs: Vec<LaunchProgram>,
}

impl CheckedPrograms {
    /// Each program's text, in the programs' order.
    pub closed spec fn texts(&self) -> Seq<ProgramText> {
        Seq::new(
            self.programs@.len(),
            |i: int| ProgramText { bytes: self.programs@[i].text_bytes() },
        )
    }

    /// One for each program, and program `i`'s is its own.
    pub(crate) proof fn lemma_texts(&self)
        ensures
            self.texts().len() == self.programs@.len(),
            forall|i: int|
                0 <= i < self.programs@.len() ==> (#[trigger] self.texts()[i]).bytes
                    == self.programs@[i].text_bytes(),
    {
    }
}

/// Every one of `programs` has the digests of its bytes, and one of `manifests` joins them.
pub(crate) open spec fn all_joined(
    programs: Seq<LaunchProgram>,
    manifests: Seq<PinnedFile>,
) -> bool {
    forall|i: int|
        0 <= i < programs.len() ==> (#[trigger] programs[i]).hashed() && programs[i].named_by(
            manifests,
        )
}

// verus-lint: allow(bytes): the name of a kind of chip, as a manifest has it
/// **Every one of `manifests` is of a program that was compiled for eight chips of the kind
/// `chip`**, such as `v5e` (`made_for`).
pub(crate) closed spec fn all_made_for(manifests: Seq<PinnedFile>, chip: Seq<u8>) -> bool {
    forall|j: int| 0 <= j < manifests.len() ==> made_for((#[trigger] manifests[j]).1@, chip)
}

/// One of them, for the target's theorem.
pub(crate) proof fn lemma_made_for(manifests: Seq<PinnedFile>, chip: Seq<u8>, j: int)
    requires
        all_made_for(manifests, chip),
        0 <= j < manifests.len(),
    ensures
        made_for(manifests[j].1@, chip),
{
}

/// Whether [`all_made_for`] holds, or the words that name the first manifest of other chips, of two
/// kinds of them, or of none.
pub(crate) fn check_all_made_for(manifests: &[PinnedFile], chip: &str) -> (r: Result<(), String>)
    ensures
        r is Ok ==> all_made_for(manifests@, encode_utf8(chip@)),
{
    let mut j: usize = 0;
    while j < manifests.len()
        invariant
            j <= manifests@.len(),
            forall|i: int|
                0 <= i < j ==> made_for((#[trigger] manifests@[i]).1@, encode_utf8(chip@)),
        decreases manifests@.len() - j,
    {
        if !check_made_for(manifests[j].1.as_slice(), chip.as_bytes()) {
            return Err(
                manifests[j].0.as_str().to_owned().concat(
                    " says that its program was compiled for ",
                ).concat(mesh_said(manifests[j].1.as_slice(), chip.as_bytes())).concat(
                    ", and this server runs programs for ",
                ).concat(chip).concat("-8 alone"),
            );
        }
        j += 1;
    }
    Ok(())
}

/// Every one of `files` has the digest of its bytes.
spec fn all_hashed(files: Seq<PinnedFile>) -> bool {
    forall|i: int| 0 <= i < files.len() ==> spec_sha256((#[trigger] files[i]).1@) == files[i].2@
}

/// Each of `files` with its digest.
fn with_digests(files: Vec<NamedBytes>) -> (r: Vec<PinnedFile>)
    ensures
        all_hashed(r@),
{
    let mut out: Vec<PinnedFile> = Vec::new();
    for file in files
        invariant
            all_hashed(out@),
    {
        let digest = sha256(file.1.as_slice());
        out.push((file.0, file.1, digest));
    }
    out
}

/// The byte of a manifest at which the digest of the compiled file begins: behind 64 hex digits and
/// a space.
const COMPILED_AT: usize = 65;

/// Whether one of `manifests` has the digest `d` in hex from byte `at` on. For the words of a
/// refusal.
fn some_manifest_has(manifests: &[PinnedFile], at: usize, d: &[u8; 32]) -> bool {
    let mut i: usize = 0;
    while i < manifests.len()
        invariant
            i <= manifests@.len(),
        decreases manifests@.len() - i,
    {
        if stands_at(manifests[i].1.as_slice(), at, d) {
            return true;
        }
        i += 1;
    }
    false
}

/// The place in `compiled` of a file that one of `manifests` names for the text of digest `text`.
fn compiled_of(manifests: &[PinnedFile], compiled: &[PinnedFile], text: &[u8; 32]) -> (r: Option<
    usize,
>)
    ensures
        r matches Some(k) ==> k < compiled@.len() && exists|j: int|
            0 <= j < manifests@.len() && joins(
                (#[trigger] manifests@[j]).1@,
                text@,
                compiled@[k as int].2@,
            ),
{
    let mut j: usize = 0;
    while j < manifests.len()
        invariant
            j <= manifests@.len(),
        decreases manifests@.len() - j,
    {
        let mut k: usize = 0;
        while k < compiled.len()
            invariant
                k <= compiled@.len(),
                j < manifests@.len(),
            decreases compiled@.len() - k,
        {
            if check_joins(manifests[j].1.as_slice(), text, &compiled[k].2) {
                return Some(k);
            }
            k += 1;
        }
        j += 1;
    }
    None
}

/// The refusal of a group of files: the group's name, and why.
pub(crate) type GroupRefused = (&'static str, String);

/// What the vendor says of the program with the text `text`, whose SHA-256 is `digest`. Refused by
/// its digest: a program of which it knows nothing, and one of which it gives the data of another.
fn data_of_text<V: ProgramVendor>(text: &[u8], digest: &[u8; 32]) -> (r: Result<
    ProgramWire,
    String,
>)
    ensures
        r matches Ok(x) ==> x.text_sha256@ == digest@,
{
    let Some(wire) = V::wire_of(text, digest) else {
        return Err(
            "nobody says what the program ".to_owned().concat(
                hex_words(digest.as_slice()).as_str(),
            ).concat(" takes and gives"),
        );
    };
    if same_bytes(wire.text_sha256.as_slice(), digest.as_slice()) {
        Ok(wire)
    } else {
        let other = hex_words(wire.text_sha256.as_slice());
        Err(
            "what is said of the program ".to_owned().concat(
                hex_words(digest.as_slice()).as_str(),
            ).concat(" is said of another, ").concat(other.as_str()),
        )
    }
}

/// **The programs of `texts`, all of them in their order**, each with the file of `compiled` that a
/// manifest names for it. Refused by name: a compiled file with a digest that no manifest names, a
/// text that no manifest names, and a text whose compiled file was not given, or of which the
/// vendor says nothing. A compiled file whose text was not given is left out.
pub(crate) fn join_programs<V: ProgramVendor>(
    manifests: &[PinnedFile],
    texts: Vec<NamedBytes>,
    compiled: Vec<NamedBytes>,
) -> (r: Result<Vec<LaunchProgram>, GroupRefused>)
    ensures
        r matches Ok(x) ==> all_joined(x@, manifests@) && x@.len() == texts@.len() && forall|i: int|

            0 <= i < texts@.len() ==> (#[trigger] x@[i]).text_bytes() == texts@[i].1@,
{
    let compiled = with_digests(compiled);
    let mut i: usize = 0;
    while i < compiled.len()
        invariant
            i <= compiled@.len(),
        decreases compiled@.len() - i,
    {
        let file = &compiled[i];
        if !some_manifest_has(manifests, COMPILED_AT, &file.2) {
            let why = file.0.as_str().to_owned().concat(" has the digest ").concat(
                hex_words(file.2.as_slice()).as_str(),
            ).concat(", which no kernel manifest names");
            return Err(("compiled programs", why));
        }
        i += 1;
    }
    let mut out: Vec<LaunchProgram> = Vec::new();
    let ghost given = texts@;
    for file in it: texts
        invariant
            it.seq() == given,
            all_hashed(compiled@),
            all_joined(out@, manifests@),
            out@.len() == it.index@,
            forall|i: int| 0 <= i < out@.len() ==> (#[trigger] out@[i]).text_bytes() == given[i].1@,
    {
        let text_sha256 = sha256(file.1.as_slice());
        match compiled_of(manifests, compiled.as_slice(), &text_sha256) {
            Some(k) => {
                let data = match data_of_text::<V>(file.1.as_slice(), &text_sha256) {
                    Ok(x) => x,
                    Err(why) => return Err(("code objects", why)),
                };
                let x = LaunchProgram {
                    text: file.1,
                    text_sha256,
                    data,
                    compiled: slice_to_vec(compiled[k].1.as_slice()),
                    compiled_sha256: compiled[k].2,
                };
                assert(x.hashed() && x.named_by(manifests@));
                out.push(x);
            },
            None => {
                let says = if some_manifest_has(manifests, 0, &text_sha256) {
                    ", and the compiled file that its manifest names was not given"
                } else {
                    ", which no kernel manifest names"
                };
                let why = file.0.as_str().to_owned().concat(" has the digest ").concat(
                    hex_words(text_sha256.as_slice()).as_str(),
                ).concat(says);
                return Err(("code objects", why));
            },
        }
    }
    Ok(out)
}

/// What a launch of each of `programs` takes and gives.
// verus-lint: allow(no-new-open-spec): one field of each, which the target's sentence speaks of
pub open spec fn data_of_all<'a>(programs: Seq<LaunchProgram>) -> Seq<&'a ProgramWire> {
    Seq::new(programs.len(), |i: int| &programs[i].data())
}

/// `data_of_all`, for the checks.
pub(crate) fn all_data(programs: &[LaunchProgram]) -> (r: Vec<&ProgramWire>)
    ensures
        r@ == data_of_all(programs@),
{
    let mut out: Vec<&ProgramWire> = Vec::new();
    while out.len() < programs.len()
        invariant
            out@.len() <= programs@.len(),
            forall|i: int| 0 <= i < out@.len() ==> *#[trigger] out@[i] == programs@[i].data(),
        decreases programs@.len() - out@.len(),
    {
        out.push(programs[out.len()].wire());
    }
    assert(out@ =~= data_of_all(programs@));
    out
}

// verus-lint: allow(bytes): a digest and a manifest are bytes, as SHA-256 gives and takes them
/// One of `programs` has a text of the digest `digest`.
pub(crate) closed spec fn has_text(programs: Seq<LaunchProgram>, digest: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < programs.len() && (#[trigger] programs[i]).digest() == digest
}

/// Whether [`has_text`] holds.
pub(crate) fn check_has_text(programs: &[LaunchProgram], digest: &[u8]) -> (r: bool)
    ensures
        r ==> has_text(programs@, digest@),
{
    let mut i: usize = 0;
    while i < programs.len()
        invariant
            i <= programs@.len(),
        decreases programs@.len() - i,
    {
        if same_bytes(programs[i].text_sha256.as_slice(), digest) {
            return true;
        }
        i += 1;
    }
    false
}

} // verus!
