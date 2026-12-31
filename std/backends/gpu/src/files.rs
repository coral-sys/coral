//! **The files that a SIMT backend opens, checked from their bytes.** The caller read them and
//! gives each as its path's text and its bytes; this file opens none. [`kernel_files`] pairs
//! code-object manifests with the objects they pin, and [`pick_files`] takes the library manifests.
//! A whole set of library files is checked against one digest in coral-runtime-plugin
//! (`plugin::pinned`). The bytes of every code object are hashed here, and the hashed bytes are the
//! ones handed on; a manifest is read, not hashed.
use coral_kernel_manifest::{
    decode_sha256, parse_manifest, AbiLine, CodeForm, KernelLine, ManifestSpan, ParsedManifest,
};
use crate::layout::args::args_of;
use crate::layout::maps::{with_maps, KernelLines};
use crate::layout::{copy_layout, ByValue};
#[cfg(verus_keep_ghost)]
use crate::layout::args::{args_ask, by_value_to, ParamSays};
#[cfg(verus_keep_ghost)]
use crate::layout::{layout_view, ByValueView};
use coral_collections::same::same;
#[cfg(verus_keep_ghost)]
use crate::layout::maps::{all_without_maps, maps_said, KernelLinesView};
#[cfg(verus_keep_ghost)]
use params::{all_params_said, all_lines_said};
use params::{asks_table, says_of_params};
use facts::facts_of;
#[cfg(verus_keep_ghost)]
use facts::{cluster_said, pdl_said};
pub use facts::EarlyStart;
use coral_plan_devices::shared_need::SharedMemoryNeed;
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use need::need_of;
#[cfg(verus_keep_ghost)]
use need::need_said;
use coral_tcb::digest::sha256;
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{spec_decode_sha256, spec_parse, ParsedManifestView};
use coral_runtime_plugin::plugin::pinned::NamedBytes;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

pub mod builds;
mod facts;
mod format_spec;
mod need;
pub mod order;
mod params;
pub mod rows;

/// The enum with a field, apart so the lint exception below covers only Verus's generated accessor.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod faults {
    use vstd::prelude::*;

    verus! {

/// What is wrong with a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ManifestFault {
    /// It is no manifest.
    NotAManifest,
    /// Its `code-sha256` is not 64 lower-case hex digits.
    NoPin,
    /// The size of a parameter in its `abi` lines does not fit in 32 bits.
    AbiSize,
    /// It has not as many `abi` lines as `param` lines, or the `abi` line of a pointer, a
    /// number or an unused slot gives another size than its `param` line's kind has.
    Slots,
    /// The parameter with this index, from 0, has the name of an earlier one.
    Name(usize),
    /// A `param` line has a hint that is not `range32` on a pointer.
    Hint,
    /// The number of the `param` line of the parameter with this index, from 0, can be asked of
    /// no argument: it does not divide 256 (it is 0, over 256 or no power of two), it is over 1
    /// on a float or a flag, or it is not 16 on a tensor map.
    Multiple(usize),
    /// Its `family shared-need` line is not `<fixed> [<item> <parameter>]`, with 32-bit numbers
    /// and an integer parameter that it names, or there are two such lines.
    Need,
    /// The parameter with this index, from 0, is passed by value and its bytes are not known.
    /// It is a struct whose table has a malformed line, or whose runs do not cover its bytes,
    /// each once; a flag of another size than one byte; a tensor map of another size than 128;
    /// or a struct without a table where one is asked for
    /// ([`by_value_of`](super::by_value_of)).
    Table(usize),
    /// The manifest does not describe the tensor map of the parameter with this index, from 0,
    /// or describes it twice or in another form, such as with a size that no argument holds.
    /// When the index is the number of parameters, a line describes a map that is not there.
    Map(usize),
    /// It is a struct table that no kernel's manifest asks for.
    TableUnasked,
    /// Its `cluster` line is not three numbers from 1 to 8.
    Cluster,
    /// Its `pdl` line is none of `wait-first`, `wait-first trigger-after-wait` and
    /// `wait-first-after <name>`.
    Pdl,
    /// The object it names has other bytes than its `code-sha256`.
    OffItsPin,
}

} // verus!
}
pub use faults::ManifestFault;

verus! {

/// One kernel the backend opens.
#[derive(Clone, Debug)]
pub struct KernelFile {
    /// The code object's bytes.
    pub code: Vec<u8>,
    /// Their SHA-256, the pin the manifest gives: the open checks the bytes against it.
    pub code_sha256: [u8; 32],
    /// The symbol the loader looks up.
    pub symbol: Vec<u8>,
    /// Dynamic shared memory bytes.
    pub smem: u32,
    /// The block it is registered with.
    pub block: [u32; 3],
    /// The cluster of blocks that it is launched in, `[1, 1, 1]` for none.
    pub cluster: [u32; 3],
    /// Whether a launch of it may start early, and what it then does for the launch behind it. A
    /// plain launch does not ask for an early start.
    pub pdl: Option<EarlyStart>,
    /// The parameter sizes that its manifest's `abi` lines give, in order. The open refuses a
    /// kernel whose registered sizes (from the binary itself) differ, so a wrong line is refused at
    /// start-up, not at the first launch.
    pub abi_sizes: Vec<usize>,
    /// What the build says of each argument of a launch, in order: its kind and the number that it
    /// is a multiple of, from its manifest's `param` line or, for a field, from the struct's table.
    /// A plan may pass nothing else there (`coral_plan_devices::marked_pointers`).
    pub slots: Vec<ArgumentRequirement>,
    /// The index, from 0, of the first parameter that nothing is said of: a struct passed by value
    /// without a table. Then nothing is said of any argument, and a plan may not launch the kernel.
    pub unread: Option<usize>,
    /// What a launch needs of its shared memory, when its manifest says it (`family shared-need`).
    pub need: Option<SharedMemoryNeed>,
    /// Its parameters that are flags or structs, by their lines. Empty: each argument of a launch
    /// is one parameter.
    pub by_value: Vec<ByValue>,
    /// The name of its manifest, for the words of a refusal.
    pub manifest: String,
}

/// **One product of the vendor's matrix library that the backend admits**, a pick. Its manifest
/// gives the set digest of the library's files (`code-sha256`), the row bucket (`rows`) and the
/// eight `family lt-*` lines. The manifest states no parameter of the kernel that the library runs,
/// so the target gives what the library asks of the six words of a launch, beside the library's
/// pin.
#[derive(Clone, Debug)]
pub struct PickFile {
    /// The name of its manifest, for the words of a refusal.
    pub name: String,
    /// The manifest's bytes.
    pub manifest: Vec<u8>,
    /// The number that the library takes each word of a launch for a multiple of: the weight, x, d,
    /// the rows, the workspace and its size. 1 asks nothing.
    pub takes: [u64; 6],
}

/// `a` and `b` are the same kernel: every byte, and every fact of its launch.
closed spec fn same_kernel(a: KernelFile, b: KernelFile) -> bool {
    &&& a.code@ == b.code@ && a.code_sha256 == b.code_sha256 && a.symbol@ == b.symbol@
    &&& a.smem == b.smem && a.block == b.block && a.cluster == b.cluster && a.pdl == b.pdl
        && a.abi_sizes@ == b.abi_sizes@
    &&& a.slots@ == b.slots@ && a.unread == b.unread && a.need == b.need && a.manifest@
        == b.manifest@
    &&& layout_view(a.by_value@) == layout_view(b.by_value@)
}

/// `a` and `b` are the same kernels, in the same order.
pub closed spec fn same_kernels(a: Seq<KernelFile>, b: Seq<KernelFile>) -> bool {
    a.len() == b.len() && forall|i: int| 0 <= i < a.len() ==> same_kernel(#[trigger] a[i], b[i])
}

/// Kernel `i` of the two lists holds the same code, under the same symbol, with the same shared
/// memory, block, cluster, early start and parameters passed by value, and its manifest says the
/// same of its parameters.
pub proof fn lemma_same_kernel(a: Seq<KernelFile>, b: Seq<KernelFile>, i: int)
    requires
        same_kernels(a, b),
        0 <= i < a.len(),
    ensures
        i < b.len() && a[i].code_sha256 == b[i].code_sha256 && a[i].symbol@ == b[i].symbol@
            && a[i].smem == b[i].smem && a[i].block == b[i].block,
        a[i].cluster == b[i].cluster && a[i].pdl == b[i].pdl,
        a[i].slots@ == b[i].slots@ && a[i].unread == b[i].unread && a[i].need == b[i].need
            && a[i].manifest@ == b[i].manifest@,
        layout_view(a[i].by_value@) == layout_view(b[i].by_value@),
{
    assert(same_kernel(a[i], b[i]));
}

/// `a` and `b` are the same picks, in the same order.
pub closed spec fn same_picks(a: Seq<PickFile>, b: Seq<PickFile>) -> bool {
    a.len() == b.len() && forall|i: int|
        0 <= i < a.len() ==> (#[trigger] a[i]).manifest@ == b[i].manifest@ && a[i].name@
            == b[i].name@ && a[i].takes == b[i].takes
}

/// Pick `i` of the two lists has the same name, manifest and numbers `takes`.
pub proof fn lemma_same_pick(a: Seq<PickFile>, b: Seq<PickFile>, i: int)
    requires
        same_picks(a, b),
        0 <= i < a.len(),
    ensures
        a[i].manifest@ == b[i].manifest@ && a[i].name@ == b[i].name@ && a[i].takes == b[i].takes,
{
}

/// Lists of the same files have the same lengths.
pub proof fn lemma_same_lengths(
    a: Seq<KernelFile>,
    pa: Seq<PickFile>,
    b: Seq<KernelFile>,
    pb: Seq<PickFile>,
)
    requires
        same_kernels(a, b) && same_picks(pa, pb),
    ensures
        a.len() == b.len() && pa.len() == pb.len(),
{
}

/// A copy of the kernels, for one more device.
pub fn copy_kernels(ks: &[KernelFile]) -> (r: Vec<KernelFile>)
    ensures
        same_kernels(r@, ks@),
{
    let mut out: Vec<KernelFile> = Vec::new();
    let mut i: usize = 0;
    while i < ks.len()
        invariant
            i <= ks@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> same_kernel(#[trigger] out@[k], ks@[k]),
        decreases ks@.len() - i,
    {
        let k = &ks[i];
        out.push(
            KernelFile {
                code: slice_to_vec(k.code.as_slice()),
                code_sha256: k.code_sha256,
                symbol: slice_to_vec(k.symbol.as_slice()),
                smem: k.smem,
                block: k.block,
                cluster: k.cluster,
                pdl: k.pdl,
                abi_sizes: slice_to_vec(k.abi_sizes.as_slice()),
                slots: slice_to_vec(k.slots.as_slice()),
                unread: k.unread,
                need: k.need,
                by_value: copy_layout(k.by_value.as_slice()),
                manifest: k.manifest.clone(),
            },
        );
        i += 1;
    }
    out
}

/// A copy of the picks, for one more device.
pub fn copy_picks(ps: &[PickFile]) -> (r: Vec<PickFile>)
    ensures
        same_picks(r@, ps@),
{
    let mut out: Vec<PickFile> = Vec::new();
    let mut i: usize = 0;
    while i < ps.len()
        invariant
            i <= ps@.len() && out@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] out@[k]).manifest@ == ps@[k].manifest@ && out@[k].name@
                    == ps@[k].name@ && out@[k].takes == ps@[k].takes,
        decreases ps@.len() - i,
    {
        out.push(
            PickFile {
                name: ps[i].name.clone(),
                manifest: slice_to_vec(ps[i].manifest.as_slice()),
                takes: ps[i].takes,
            },
        );
        i += 1;
    }
    out
}

/// A manifest that was refused, and why.
#[derive(Clone, Debug)]
pub struct ManifestRefusal {
    /// The manifest's name.
    pub manifest: String,
    /// Why.
    pub why: ManifestFault,
}

/// What word `s` of a product's launch is: the rows are a number of 4 bytes, the workspace's size
/// is one of 8, and every other word is a pointer. The library's own kernels are not looked at, so
/// nothing says that they keep a pointer's index in 32 bits. A workspace of no bytes is NULL.
spec fn pick_kind(s: int) -> ArgumentKind {
    if s == 3 {
        ArgumentKind::Number { width: 4 }
    } else if s == 5 {
        ArgumentKind::Number { width: 8 }
    } else {
        ArgumentKind::Pointer { near: false }
    }
}

/// **What is asked of the six words of a product's launch** (weight, x, d, rows, workspace, its
/// size): the kind of each, and the number that the library takes it for a multiple of
/// (`PickFile::takes`).
pub closed spec fn pick_asks(takes: [u64; 6]) -> Seq<ArgumentRequirement> {
    Seq::new(6, |s: int| ArgumentRequirement { kind: pick_kind(s), multiple_of: takes@[s] })
}

/// What `pick_asks` asks of word `s`.
pub proof fn lemma_pick_asks(takes: [u64; 6], s: int)
    requires
        0 <= s < 6,
    ensures
        pick_asks(takes).len() == 6 && pick_asks(takes)[s].multiple_of == takes@[s],
        s == 3 ==> pick_asks(takes)[s].kind == (ArgumentKind::Number { width: 4 }),
        s == 5 ==> pick_asks(takes)[s].kind == (ArgumentKind::Number { width: 8 }),
        s != 3 && s != 5 ==> pick_asks(takes)[s].kind == (ArgumentKind::Pointer { near: false }),
{
}

/// `pick_asks`, computed.
pub fn pick_asks_of(takes: &[u64; 6]) -> (r: Vec<ArgumentRequirement>)
    ensures
        r@ == pick_asks(*takes),
{
    let mut out: Vec<ArgumentRequirement> = Vec::new();
    let mut s: usize = 0;
    while s < 6
        invariant
            s <= 6 && out@.len() == s,
            forall|k: int|
                0 <= k < s ==> #[trigger] out@[k] == (ArgumentRequirement {
                    kind: pick_kind(k),
                    multiple_of: takes@[k],
                }),
        decreases 6 - s,
    {
        let kind = match s {
            3 => ArgumentKind::Number { width: 4 },
            5 => ArgumentKind::Number { width: 8 },
            _ => ArgumentKind::Pointer { near: false },
        };
        out.push(ArgumentRequirement { kind, multiple_of: takes[s] });
        s += 1;
    }
    assert(out@ =~= pick_asks(*takes));
    out
}

/// The kernels of a table, and the manifests whose object was not given.
pub struct KernelFiles {
    /// The kernels, in the manifests' order.
    pub kernels: Vec<KernelFile>,
    /// The names of the manifests with no object.
    pub missing: Vec<String>,
}

/// The bytes of `b` that `s` spans.
spec fn word(b: Seq<u8>, s: ManifestSpan) -> Seq<u8> {
    b.subrange(s.start as int, s.end as int)
}

/// The kind `ptr`.
spec fn ptr_word() -> Seq<u8> {
    seq![112u8, 116, 114]
}

/// The hint `range32`.
spec fn range32_word() -> Seq<u8> {
    seq![114u8, 97, 110, 103, 101, 51, 50]
}

/// The kind `f32`.
spec fn float_word() -> Seq<u8> {
    seq![102u8, 51, 50]
}

/// `sizes` are the sizes that the `abi` lines give.
#[verifier::opaque]
closed spec fn sizes_said(abis: Seq<AbiLine>, sizes: Seq<usize>) -> bool {
    sizes.len() == abis.len() && forall|i: int|
        0 <= i < sizes.len() ==> #[trigger] sizes[i] == abis[i].size
}

/// The bytes of `table`, if there is one.
pub closed spec fn seen(table: Option<&[u8]>) -> Option<Seq<u8>> {
    match table {
        Some(t) => Some(t@),
        None => None,
    }
}

/// `k` has the arguments that `says` gives, and its maps are what manifest `b` says of each. When
/// there is a parameter that nothing is said of, nothing is said of any argument, and none is
/// passed by value.
spec fn args_from(k: KernelFile, b: Seq<u8>, m: ParsedManifestView, says: Seq<ParamSays>) -> bool {
    if k.unread is Some {
        k.slots@.len() == 0 && k.by_value@.len() == 0
    } else {
        &&& k.slots@ == args_ask(says, says.len() as int)
        &&& all_without_maps(layout_view(k.by_value@)) == by_value_to(
            says,
            k.abi_sizes@,
            says.len() as int,
        )
        &&& forall|i: int|
            0 <= i < k.by_value@.len() ==> maps_said(
                KernelLinesView { b, family: m.family, params: m.params, says },
                #[trigger] k.by_value@[i],
            )
    }
}

/// **What is asked of `k`'s arguments, and its parameters passed by value, are what manifest `b`
/// and its table say.**
#[verifier::opaque]
closed spec fn args_said(
    k: KernelFile,
    b: Seq<u8>,
    m: ParsedManifestView,
    table: Option<Seq<u8>>,
) -> bool {
    &&& all_lines_said(b, m.params, m.abis)
    &&& exists|says: Seq<ParamSays>|
        (k.unread is None ==> all_params_said(b, m.params, m.abis, table, says))
            && #[trigger] args_from(k, b, m, says)
}

/// The ending of the file of a kernel's struct table.
spec fn table_ext() -> Seq<u8> {
    seq![46u8, 102, 105, 101, 108, 100, 115]
}

/// `table`, if there is one, is the one of `tables` that is named after `entry`.
spec fn table_named(tables: Seq<NamedBytes>, entry: Seq<u8>, table: Option<Seq<u8>>) -> bool {
    table matches Some(t) ==> exists|j: int|
        0 <= j < tables.len() && encode_utf8((#[trigger] tables[j]).0@) == entry + table_ext()
            && tables[j].1@ == t
}

/// **`k` is the kernel that `manifest` describes**, with its struct table from `tables`: its
/// symbol, shared memory, block, cluster, early start and pin are the manifest's, its code hashes
/// to that pin, and what is asked of its arguments and of its shared memory is what the lines say
/// (`args_said`, `need_said`).
pub closed spec fn kernel_is(k: KernelFile, manifest: NamedBytes, tables: Seq<NamedBytes>) -> bool {
    &&& spec_sha256(k.code@) == k.code_sha256@
    &&& spec_parse(manifest.1@) matches Ok(m) && {
        &&& spec_decode_sha256(manifest.1@, m.code_sha256) == Some(k.code_sha256@)
        &&& m.code matches CodeForm::Kernel(l) && {
            &&& k.symbol@ == manifest.1@.subrange(l.symbol.start as int, l.symbol.end as int)
            &&& k.smem == l.shared && k.block@ == seq![l.block.x, l.block.y, l.block.z]
        }
        &&& cluster_said(manifest.1@, m.optional.cluster) == Some(k.cluster@) && pdl_said(
            manifest.1@,
            m.optional.pdl,
            k.pdl,
        )
        &&& k.manifest@ == manifest.0@ && sizes_said(m.abis, k.abi_sizes@)
        &&& need_said(manifest.1@, m, k.smem, k.need)
        &&& exists|table: Option<Seq<u8>>| #[trigger]
            table_named(tables, word(manifest.1@, m.entry), table) && args_said(
                k,
                manifest.1@,
                m,
                table,
            )
    }
}

/// Every kernel is the one that some manifest of `manifests` describes, with its table of `tables`.
pub closed spec fn kernels_pinned(
    ks: Seq<KernelFile>,
    manifests: Seq<NamedBytes>,
    tables: Seq<NamedBytes>,
) -> bool {
    forall|i: int|
        0 <= i < ks.len() ==> exists|j: int|
            0 <= j < manifests.len() && kernel_is(#[trigger] ks[i], #[trigger] manifests[j], tables)
}

/// `manifest` describes a kernel.
pub closed spec fn describes_kernel(manifest: NamedBytes) -> bool {
    spec_parse(manifest.1@) matches Ok(m) && m.code is Kernel
}

/// No kernel is left out: each manifest of a kernel has its kernel in `ks` or its name in
/// `missing`. A name may be in `missing` without a reason: nothing here says that the object was
/// not given. That no kernel of a launch is missing is `every_launch_loaded`
/// (coral-runtime-serving), which device initialization checks once the devices are open.
pub closed spec fn kernels_whole(
    ks: Seq<KernelFile>,
    missing: Seq<String>,
    manifests: Seq<NamedBytes>,
    tables: Seq<NamedBytes>,
) -> bool {
    forall|j: int|
        0 <= j < manifests.len() && describes_kernel(#[trigger] manifests[j]) ==> {
            ||| exists|i: int|
                0 <= i < ks.len() && kernel_is(#[trigger] ks[i], manifests[j], tables)
            ||| exists|i: int| 0 <= i < missing.len() && (#[trigger] missing[i])@ == manifests[j].0@
        }
}

/// One more manifest, whose kernel is the last of `ks` or whose name is the last of `missing`, or
/// that describes none.
proof fn lemma_whole_step(
    ks: Seq<KernelFile>,
    ks1: Seq<KernelFile>,
    ms: Seq<String>,
    ms1: Seq<String>,
    all: Seq<NamedBytes>,
    tables: Seq<NamedBytes>,
    n: int,
)
    requires
        0 <= n < all.len(),
        kernels_whole(ks, ms, all.take(n), tables),
        ks1 == ks || ks1 == ks.push(ks1.last()) && ks1.len() > 0,
        ms1 == ms || ms1 == ms.push(ms1.last()) && ms1.len() > 0,
        describes_kernel(all[n]) ==> (ks1.len() > ks.len() && kernel_is(ks1.last(), all[n], tables))
            || (ms1.len() > ms.len() && ms1.last()@ == all[n].0@),
    ensures
        kernels_whole(ks1, ms1, all.take(n + 1), tables),
{
    assert forall|j: int|
        0 <= j < n + 1 && describes_kernel(#[trigger] all.take(n + 1)[j]) implies {
        ||| exists|i: int|
            0 <= i < ks1.len() && kernel_is(#[trigger] ks1[i], all.take(n + 1)[j], tables)
        ||| exists|i: int| 0 <= i < ms1.len() && (#[trigger] ms1[i])@ == all.take(n + 1)[j].0@
    } by {
        if j < n {
            assert(all.take(n)[j] == all[j]);
            if exists|i: int| 0 <= i < ks.len() && kernel_is(#[trigger] ks[i], all[j], tables) {
                let i = choose|i: int|
                    0 <= i < ks.len() && kernel_is(#[trigger] ks[i], all[j], tables);
                assert(ks1[i] == ks[i]);
            } else {
                let i = choose|i: int| 0 <= i < ms.len() && (#[trigger] ms[i])@ == all[j].0@;
                assert(ms1[i] == ms[i]);
            }
        }
    }
}

/// The bytes of `s` in `b`; `None` when it does not lie in it.
fn bytes_of(b: &[u8], s: ManifestSpan) -> (r: Option<Vec<u8>>)
    ensures
        r matches Some(x) ==> s.start <= s.end <= b@.len() && x@ == b@.subrange(
            s.start as int,
            s.end as int,
        ),
{
    bytes_at(b, s)
}

/// [`bytes_of`], with why there are none. It stands apart for the cost of the proofs that need no
/// reason.
fn bytes_at(b: &[u8], s: ManifestSpan) -> (r: Option<Vec<u8>>)
    ensures
        r matches Some(x) ==> s.start <= s.end <= b@.len() && x@ == b@.subrange(
            s.start as int,
            s.end as int,
        ),
        r is None ==> !(s.start <= s.end <= b@.len()),
{
    if s.start > s.end || s.end > b.len() {
        return None;
    }
    Some(slice_to_vec(slice_subrange(b, s.start, s.end)))
}

/// The kind of file that a GPU's code objects are. A device takes one kind, its vendor's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    /// A HIP GPU's: `<entry>.hsaco`.
    Hsaco,
    /// A CUDA GPU's: `<entry>.cubin`.
    Cubin,
}

/// The ending of the file of a code object of kind `kind`, with its dot.
spec fn object_ext(kind: ObjectKind) -> Seq<u8> {
    match kind {
        ObjectKind::Hsaco => seq![46u8, 104, 115, 97, 99, 111],
        ObjectKind::Cubin => seq![46u8, 99, 117, 98, 105, 110],
    }
}

/// Whether `name` is `<entry><ext>`.
fn names_file(name: &[u8], entry: &[u8], ext: &[u8]) -> (r: bool)
    ensures
        r == (name@ == entry@ + ext@),
{
    if entry.len() > name.len() || name.len() - entry.len() != ext.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < name.len()
        invariant
            i <= name@.len(),
            name@.len() == entry@.len() + ext@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] name@[j] == (entry@ + ext@)[j],
        decreases name@.len() - i,
    {
        let want = if i < entry.len() {
            entry[i]
        } else {
            ext[i - entry.len()]
        };
        assert(want == (entry@ + ext@)[i as int]);
        if name[i] != want {
            return false;
        }
        i += 1;
    }
    assert(name@ =~= entry@ + ext@);
    true
}

/// Whether `name` is `<entry>` with the ending of `kind`.
fn names_object(name: &[u8], entry: &[u8], kind: ObjectKind) -> (r: bool)
    ensures
        r == (name@ == entry@ + object_ext(kind)),
{
    let ext: [u8; 6] = match kind {
        ObjectKind::Hsaco => [46, 104, 115, 97, 99, 111],
        ObjectKind::Cubin => [46, 99, 117, 98, 105, 110],
    };
    assert(ext@ =~= object_ext(kind));
    names_file(name, entry, ext.as_slice())
}

/// Which of `tables` is `<entry>.fields`.
fn table_at(tables: &[NamedBytes], entry: &[u8]) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < tables@.len() && encode_utf8(tables@[i as int].0@) == entry@
            + table_ext(),
{
    let ext: [u8; 7] = [46, 102, 105, 101, 108, 100, 115];
    assert(ext@ =~= table_ext());
    let mut i: usize = 0;
    while i < tables.len()
        invariant
            i <= tables@.len() && ext@ == table_ext(),
        decreases tables@.len() - i,
    {
        let name = tables[i].0.as_str();
        if names_file(name.as_bytes(), entry, ext.as_slice()) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Which of `objects` is `<entry>` with the ending of `kind`.
fn object_of(objects: &[NamedBytes], entry: &[u8], kind: ObjectKind) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < objects@.len() && encode_utf8(objects@[i as int].0@) == entry@
            + object_ext(kind),
{
    let mut i: usize = 0;
    while i < objects.len()
        invariant
            i <= objects@.len(),
        decreases objects@.len() - i,
    {
        let name = objects[i].0.as_str();
        if names_object(name.as_bytes(), entry, kind) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// The parameter sizes of `abi` lines; `None` when one does not fit in 32 bits.
fn sizes_of(abis: &[AbiLine]) -> (r: Option<Vec<usize>>)
    ensures
        r matches Some(x) ==> x@.len() == abis@.len() && forall|i: int|
            0 <= i < x@.len() ==> #[trigger] x@[i] == abis@[i].size,
{
    let mut out: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < abis.len()
        invariant
            i <= abis@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] out@[j] == abis@[j].size,
        decreases abis@.len() - i,
    {
        let size = abis[i].size;
        if size > 0xffff_ffff {
            return None;
        }
        out.push(size as usize);
        i += 1;
    }
    Some(out)
}

/// Whether the bytes at `s` are `lit`; `false` when `s` does not lie in `b`.
fn says(b: &[u8], s: ManifestSpan, lit: &[u8]) -> (r: bool)
    ensures
        r ==> word(b@, s) == lit@,
        !r && s.start <= s.end <= b@.len() ==> word(b@, s) != lit@,
{
    s.start <= s.end && s.end <= b.len() && same(slice_subrange(b, s.start, s.end), lit)
}

/// What a manifest and its table say of the kernel's arguments, with the manifest's name.
struct Said {
    manifest: String,
    slots: Vec<ArgumentRequirement>,
    unread: Option<usize>,
    by_value: Vec<ByValue>,
}

/// **What manifest `b` with table `table` says of its kernel's arguments**, for a kernel of name
/// `name` whose parameters are of `sizes` bytes.
fn said_of(b: &[u8], m: &ParsedManifest, sizes: &[usize], table: Option<&[u8]>, name: String) -> (r:
    Result<Said, ManifestFault>)
    requires
        sizes_said(m.abis@, sizes@),
    ensures
        r matches Ok(x) ==> x.manifest@ == name@ && forall|k: KernelFile|
            k.slots@ == x.slots@ && k.unread == x.unread && k.by_value@ == x.by_value@
                && k.abi_sizes@ == sizes@ ==> #[trigger] args_said(k, b@, m@, seen(table)),
{
    let (says, unread) = says_of_params(b, m.params.as_slice(), m.abis.as_slice(), table)?;
    proof {
        reveal(args_said);
        reveal(sizes_said);
    }
    if unread.is_some() {
        let out = Said { manifest: name, slots: Vec::new(), unread, by_value: Vec::new() };
        proof {
            assert forall|k: KernelFile|
                k.slots@ == out.slots@ && k.unread == unread && k.by_value@ == out.by_value@
                    && k.abi_sizes@ == sizes@ implies #[trigger] args_said(
                k,
                b@,
                m@,
                seen(table),
            ) by {
                assert(args_from(k, b@, m@, says@));
            }
        }
        return Ok(out);
    }
    let Some(x) = args_of(says.as_slice(), sizes) else {
        return Err(ManifestFault::AbiSize);
    };
    let lines = KernelLines {
        b,
        family: m.family.as_slice(),
        params: m.params.as_slice(),
        says: says.as_slice(),
    };
    let by_value = match with_maps(&lines, x.by_value.as_slice()) {
        Ok(y) => y,
        Err(p) => return Err(ManifestFault::Map(p)),
    };
    proof {
        assert forall|k: KernelFile|
            k.slots@ == x.slots@ && k.unread == unread && k.by_value@ == by_value@ && k.abi_sizes@
                == sizes@ implies #[trigger] args_said(k, b@, m@, seen(table)) by {
            assert(args_from(k, b@, m@, says@));
        }
    }
    Ok(Said { manifest: name, slots: x.slots, unread, by_value })
}

/// `by_value` is what manifest `b` and the table `table` say that its kernel takes by value: what a
/// kernel of that manifest has (`args_said`), whichever object it is opened with.
pub closed spec fn by_value_said(
    b: Seq<u8>,
    table: Option<Seq<u8>>,
    by_value: Seq<ByValueView>,
) -> bool {
    spec_parse(b) matches Ok(m) && m.code is Kernel && exists|k: KernelFile|
        k.unread is None && sizes_said(m.abis, k.abi_sizes@) && layout_view(k.by_value@) == by_value
            && #[trigger] args_said(k, b, m, table)
}

/// `cluster` is the cluster that manifest `b` gives its kernel.
pub closed spec fn cluster_is(b: Seq<u8>, cluster: Seq<u32>) -> bool {
    spec_parse(b) matches Ok(m) && cluster_said(b, m.optional.cluster) == Some(cluster)
}

/// **The parameters that the kernel of `manifest` takes by value**, from the manifest and its table
/// alone, without the object: what [`kernel_files`] gives such a kernel as `by_value`, which its
/// launch digest covers. A struct without a table is refused, by its index.
///
/// # Errors
/// Why the manifest or its table is refused.
pub fn by_value_of(manifest: &[u8], table: Option<&[u8]>) -> (r: Result<
    Vec<ByValue>,
    ManifestFault,
>)
    ensures
        r matches Ok(x) ==> by_value_said(manifest@, seen(table), layout_view(x@)),
{
    let Ok(m) = parse_manifest(manifest) else {
        return Err(ManifestFault::NotAManifest);
    };
    let CodeForm::Kernel(_) = m.code else {
        return Err(ManifestFault::NotAManifest);
    };
    let Some(sizes) = sizes_of(m.abis.as_slice()) else {
        return Err(ManifestFault::AbiSize);
    };
    assert(sizes_said(m.abis@, sizes@)) by {
        reveal(sizes_said);
    }
    let said = said_of(manifest, &m, sizes.as_slice(), table, String::new())?;
    proof {
        let k = KernelFile {
            slots: said.slots,
            unread: said.unread,
            by_value: said.by_value,
            abi_sizes: sizes,
            ..arbitrary()
        };
        assert(args_said(k, manifest@, m@, seen(table)));
    }
    match said.unread {
        Some(p) => Err(ManifestFault::Table(p)),
        None => Ok(said.by_value),
    }
}

/// **The cluster and the early start that `manifest` gives its kernel**, without the object: what
/// [`kernel_files`] gives such a kernel as `cluster` and `pdl`. The launch digest covers the
/// cluster; the early start is what a launch may ask for.
///
/// # Errors
/// Why the manifest or one of the two lines is refused.
pub fn launch_facts_of(manifest: &[u8]) -> (r: Result<
    ([u32; 3], Option<EarlyStart>),
    ManifestFault,
>)
    ensures
        r matches Ok(x) ==> cluster_is(manifest@, x.0@),
{
    let Ok(m) = parse_manifest(manifest) else {
        return Err(ManifestFault::NotAManifest);
    };
    facts_of(manifest, m.optional.cluster, m.optional.pdl)
}

/// The kernel of line `k` with pin `pin`, launched as `facts` says, over `code`; refused when the
/// bytes do not hash to the pin.
fn kernel_of(
    b: &[u8],
    k: &KernelLine,
    abi_sizes: Vec<usize>,
    pin: [u8; 32],
    facts: ([u32; 3], Option<EarlyStart>),
    given: (Said, Option<SharedMemoryNeed>),
    code: Vec<u8>,
) -> (r: Result<KernelFile, ManifestFault>)
    ensures
        r matches Ok(x) ==> {
            &&& x.code_sha256 == pin && spec_sha256(x.code@) == pin@
            &&& x.symbol@ == b@.subrange(k.symbol.start as int, k.symbol.end as int)
            &&& x.smem == k.shared && x.block@ == seq![k.block.x, k.block.y, k.block.z]
            &&& x.cluster == facts.0 && x.pdl == facts.1
            &&& x.slots@ == given.0.slots@ && x.manifest@ == given.0.manifest@
            &&& x.unread == given.0.unread && x.need == given.1 && x.by_value@ == given.0.by_value@
                && x.abi_sizes@ == abi_sizes@
        },
{
    let (said, need) = given;
    let Some(symbol) = bytes_of(b, k.symbol) else {
        return Err(ManifestFault::NotAManifest);
    };
    if !same(sha256(code.as_slice()).as_slice(), pin.as_slice()) {
        return Err(ManifestFault::OffItsPin);
    }
    let block = [k.block.x, k.block.y, k.block.z];
    assert(block@ =~= seq![k.block.x, k.block.y, k.block.z]);
    Ok(
        KernelFile {
            code,
            code_sha256: pin,
            symbol,
            smem: k.shared,
            block,
            cluster: facts.0,
            pdl: facts.1,
            abi_sizes,
            slots: said.slots,
            unread: said.unread,
            need,
            by_value: said.by_value,
            manifest: said.manifest,
        },
    )
}

/// **The kernels of the code-object manifests in `manifests`**, each with the bytes of the object
/// named `<entry>` with the ending of `kind`, checked against the manifest's `code-sha256`; its
/// symbol, shared memory and block are the manifest's.
///
/// Library and image manifests are skipped. A manifest whose object is not given is listed in
/// `missing`; of two manifests with one entry, the first takes the object. `tables` are the tables
/// of the kernels' structs, each named `<entry>.fields`. A kernel with a struct and no table has
/// that struct's index in `unread`.
///
/// Refused, naming the manifest: a file that is no manifest; a `cluster` or `pdl` line of another
/// form (`ManifestFault::Cluster`, `ManifestFault::Pdl`); lines that do not say what the parameters
/// take, or a number of theirs that can be asked of no argument (`ManifestFault::Multiple`); and an
/// object whose bytes do not hash to its pin. A table that does not read, or that no kernel asks
/// for, is refused too.
pub fn kernel_files(
    kind: ObjectKind,
    manifests: &[NamedBytes],
    tables: &[NamedBytes],
    objects: Vec<NamedBytes>,
) -> (r: Result<KernelFiles, ManifestRefusal>)
    ensures
        r matches Ok(x) ==> kernels_pinned(x.kernels@, manifests@, tables@) && kernels_whole(
            x.kernels@,
            x.missing@,
            manifests@,
            tables@,
        ),
{
    let mut objects = objects;
    let mut kernels: Vec<KernelFile> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    // For each table, whether a kernel has asked for it.
    let mut asked: Vec<bool> = Vec::new();
    while asked.len() < tables.len()
        invariant
            asked@.len() <= tables@.len(),
        decreases tables@.len() - asked@.len(),
    {
        asked.push(false);
    }
    let mut i: usize = 0;
    assert(manifests@.take(0) =~= Seq::<NamedBytes>::empty());
    while i < manifests.len()
        invariant
            i <= manifests@.len(),
            kernels_pinned(kernels@, manifests@, tables@),
            kernels_whole(kernels@, missing@, manifests@.take(i as int), tables@),
            asked@.len() == tables@.len(),
        decreases manifests@.len() - i,
    {
        let (name, bytes) = (&manifests[i].0, manifests[i].1.as_slice());
        let ghost (ks0, ms0) = (kernels@, missing@);
        i += 1;
        let Ok(m) = parse_manifest(bytes) else {
            return Err(
                ManifestRefusal { manifest: name.clone(), why: ManifestFault::NotAManifest },
            );
        };
        let CodeForm::Kernel(k) = m.code else {
            proof {
                lemma_whole_step(ks0, ks0, ms0, ms0, manifests@, tables@, i - 1);
            }
            continue;
        };
        let (Some(entry), Some(pin)) = (
            bytes_of(bytes, m.entry),
            decode_sha256(bytes, m.code_sha256),
        ) else {
            return Err(ManifestRefusal { manifest: name.clone(), why: ManifestFault::NoPin });
        };
        let Some(sizes) = sizes_of(m.abis.as_slice()) else {
            return Err(ManifestRefusal { manifest: name.clone(), why: ManifestFault::AbiSize });
        };
        assert(sizes_said(m.abis@, sizes@)) by {
            reveal(sizes_said);
        }
        // Read also when the manifest's object is not given.
        let facts = match facts_of(bytes, m.optional.cluster, m.optional.pdl) {
            Ok(x) => x,
            Err(why) => return Err(ManifestRefusal { manifest: name.clone(), why }),
        };
        let table = match table_at(tables, entry.as_slice()) {
            Some(j) => {
                asked.set(j, true);
                Some(tables[j].1.as_slice())
            },
            None => None,
        };
        assert(table_named(tables@, word(bytes@, m.entry), seen(table)));
        // Read also when the manifest's object is not given.
        let said = match said_of(bytes, &m, sizes.as_slice(), table, name.clone()) {
            Ok(x) => x,
            Err(why) => return Err(ManifestRefusal { manifest: name.clone(), why }),
        };
        if let (Some(j), false) = (
            table_at(tables, entry.as_slice()),
            asks_table(bytes, m.params.as_slice()),
        ) {
            return Err(
                ManifestRefusal { manifest: tables[j].0.clone(), why: ManifestFault::TableUnasked },
            );
        }
        let need = match need_of(bytes, &m, k.shared) {
            Ok(x) => x,
            Err(why) => return Err(ManifestRefusal { manifest: name.clone(), why }),
        };
        let Some(at) = object_of(objects.as_slice(), entry.as_slice(), kind) else {
            missing.push(name.clone());
            proof {
                lemma_whole_step(ks0, ks0, ms0, missing@, manifests@, tables@, i - 1);
            }
            continue;
        };
        let code = objects.swap_remove(at).1;
        match kernel_of(bytes, &k, sizes, pin, facts, (said, need), code) {
            Ok(x) => {
                assert(args_said(x, bytes@, m@, seen(table)));
                assert(x.manifest@ == manifests@[i - 1].0@);
                assert(sizes_said(m@.abis, x.abi_sizes@));
                assert(table_named(tables@, word(manifests@[i - 1].1@, m@.entry), seen(table)));
                assert(m@.code is Kernel);
                assert(kernel_is(x, manifests@[i - 1], tables@));
                kernels.push(x);
                proof {
                    lemma_whole_step(ks0, kernels@, ms0, ms0, manifests@, tables@, i - 1);
                }
            },
            Err(why) => return Err(ManifestRefusal { manifest: name.clone(), why }),
        }
    }
    assert(manifests@.take(i as int) =~= manifests@);
    let mut j: usize = 0;
    while j < tables.len()
        invariant
            j <= tables@.len() && asked@.len() == tables@.len(),
        decreases tables@.len() - j,
    {
        if !asked[j] {
            return Err(
                ManifestRefusal { manifest: tables[j].0.clone(), why: ManifestFault::TableUnasked },
            );
        }
        j += 1;
    }
    Ok(KernelFiles { kernels, missing })
}

/// `manifest` describes a library call.
pub closed spec fn describes_pick(manifest: NamedBytes) -> bool {
    spec_parse(manifest.1@) matches Ok(m) && m.code is Library
}

/// The picks are the library manifests of `manifests`, all of them, in order, each with the numbers
/// `takes`.
pub closed spec fn picks_of(manifests: Seq<NamedBytes>, takes: [u64; 6]) -> Seq<PickFile>
    decreases manifests.len(),
{
    if manifests.len() == 0 {
        Seq::empty()
    } else {
        let before = picks_of(manifests.drop_last(), takes);
        if describes_pick(manifests.last()) {
            before.push(PickFile { name: manifests.last().0, manifest: manifests.last().1, takes })
        } else {
            before
        }
    }
}

/// `ps` are the picks of the library manifests in `manifests`, all of them, in order, each with the
/// numbers `takes`.
pub closed spec fn picks_pinned(
    ps: Seq<PickFile>,
    manifests: Seq<NamedBytes>,
    takes: [u64; 6],
) -> bool {
    ps == picks_of(manifests, takes)
}

/// **The picks of the library manifests in `manifests`** (code objects and images are skipped),
/// whose library asks `takes` of the words of a launch. A file that is no manifest is refused, by
/// its name.
pub fn pick_files(manifests: Vec<NamedBytes>, takes: [u64; 6]) -> (r: Result<
    Vec<PickFile>,
    ManifestRefusal,
>)
    ensures
        r matches Ok(x) ==> picks_pinned(x@, manifests@, takes),
{
    let ghost given = manifests@;
    let ghost mut n: int = 0;
    let mut manifests = manifests;
    let mut out: Vec<PickFile> = Vec::new();
    assert(given.take(0) =~= Seq::<NamedBytes>::empty() && out@ =~= Seq::<PickFile>::empty());
    while !manifests.is_empty()
        invariant
            0 <= n <= given.len() && manifests@ == given.skip(n),
            out@ == picks_of(given.take(n), takes),
        decreases manifests@.len(),
    {
        let (name, manifest) = manifests.remove(0);
        proof {
            assert(given.take(n + 1).drop_last() =~= given.take(n) && given.take(n + 1).last()
                == given[n]);
            assert(manifests@ =~= given.skip(n + 1));
            n = n + 1;
        }
        match parse_manifest(manifest.as_slice()) {
            Ok(m) => {
                if let CodeForm::Library = m.code {
                    out.push(PickFile { name, manifest, takes });
                }
            },
            Err(_) => return Err(
                ManifestRefusal { manifest: name, why: ManifestFault::NotAManifest },
            ),
        }
    }
    assert(given.take(n) =~= given);
    Ok(out)
}

} // verus!
