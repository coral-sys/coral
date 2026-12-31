//! **The launch digest that each kernel of a SIMT backend is found by.** A kernel file is a pinned
//! code object (its bytes and their SHA-256, the pin its manifest gives), the facts of its launch
//! that the digest covers ([`KernelCode`](crate::key::KernelCode): symbol, dynamic shared memory,
//! cluster, attributes, parameters passed by value) and the block it is registered with. Its launch
//! digest is [`kernel_digest`]: [`launch_digest`] of the object's pin and the
//! `coral.simt/kernel-code` key of those facts, computed here from what is opened, never typed. A
//! plan's `Launch.digest` finds the kernel by it; an unknown digest is refused at pack. Grid and
//! block are not in it: the launch passes the plan's grid, and among the kernels with its digest,
//! pack takes the one registered with its block, or refuses the block.
use crate::files::{by_value_of, launch_facts_of, KernelFile};
use crate::layout::ByValue;
use crate::key::{blaslt_key, kernel_key_of};
#[cfg(verus_keep_ghost)]
use crate::key::{blaslt_words, kernel_words, KernelCodeView, BLASLT, KERNEL_CODE};
use crate::launch_digest::launch_digest;
#[cfg(verus_keep_ghost)]
use crate::launch_digest::launch_said;
#[cfg(verus_keep_ghost)]
use crate::files::{by_value_said, cluster_is, seen};
#[cfg(verus_keep_ghost)]
use crate::layout::{layout_view, ByValueView};
#[cfg(verus_keep_ghost)]
use crate::lt::lines::{lemma_lt_family_one, spec_lt_family, LtFamilyView};
use crate::lt::lines::{lt_family, lt_rows};
use crate::lt::{LtAxis, LtMatrix, LtProblem};
#[cfg(verus_keep_ghost)]
use crate::lt::LtBatch;
use coral_driver_ffi::{LibBatch, LtRowAxis, LtTemplate, LtTemplateMat};
use coral_kernel_manifest::{decode_sha256, family_spans, parse_manifest, CodeForm};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{
    spec_decode_sha256, spec_parse, KernelLine, ManifestSpan, ParsedManifestView,
};
#[cfg(verus_keep_ghost)]
use coral_tcb::digest::spec_sha256;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

// ---------------------------------------------------------------- A kernel
/// Every byte of `b` is of ASCII, as those of a symbol are.
spec fn ascii(b: Seq<u8>) -> bool {
    forall|i: int| 0 <= i < b.len() ==> #[trigger] b[i] < 128
}

/// Whether every byte of `b` is of ASCII.
fn is_ascii(b: &[u8]) -> (r: bool)
    ensures
        r == ascii(b@),
{
    let mut i: usize = 0;
    while i < b.len()
        invariant
            i <= b@.len(),
            forall|j: int| 0 <= j < i ==> #[trigger] b@[j] < 128,
        decreases b@.len() - i,
    {
        if b[i] >= 128 {
            assert(b@[i as int] >= 128);
            return false;
        }
        i += 1;
    }
    true
}

/// **The bytes whose SHA-256 is the launch digest of a kernel**: the SHA-256 `sha` of its object
/// and the words of `k`. None for a symbol that is not ASCII.
pub closed spec fn facts_said(sha: Seq<u8>, k: KernelCodeView) -> Option<Seq<u8>> {
    if ascii(k.symbol) {
        Some(launch_said(sha, KERNEL_CODE@, kernel_words(k)))
    } else {
        None
    }
}

/// The SHA-256 of `facts_said`.
fn facts_digest(
    sha: &[u8; 32],
    symbol: &[u8],
    smem: u32,
    cluster: &[u32; 3],
    by_value: &[ByValue],
) -> (r: Option<[u8; 32]>)
    ensures
        ({
            let said = facts_said(
                sha@,
                KernelCodeView {
                    symbol: symbol@,
                    smem,
                    cluster: cluster@,
                    attrs: Seq::empty(),
                    by_value: layout_view(by_value@),
                },
            );
            (r is Some <==> said is Some) && (r matches Some(d) ==> d@ == spec_sha256(said->0))
        }),
{
    if !is_ascii(symbol) {
        return None;
    }
    let attrs: [(u32, u64); 0] = [];
    let key = kernel_key_of(symbol, smem, cluster, attrs.as_slice(), by_value);
    assert(attrs@ =~= Seq::<(u32, u64)>::empty());
    Some(launch_digest(sha, &key))
}

/// **The launch digest of kernel `k`**, what a plan's `Launch.digest` names: the SHA-256 of
/// `facts_said` of its object's pin, its symbol, its shared memory, its cluster and its parameters
/// passed by value; `None` when its symbol is not ASCII. Its block is not in it. It names the
/// launch that is made: one that starts after the work ahead of it has ended, so it has no
/// attribute, whether or not the manifest says that the kernel could start early (`k.pdl`). A
/// launch that asks for the early start ([`EARLY_START`](crate::key::EARLY_START)) has another
/// digest, which no kernel here has, so it is refused as unknown.
pub fn kernel_digest(k: &KernelFile) -> (r: Option<[u8; 32]>)
    ensures
        ({
            let said = facts_said(
                k.code_sha256@,
                KernelCodeView {
                    symbol: k.symbol@,
                    smem: k.smem,
                    cluster: k.cluster@,
                    attrs: Seq::empty(),
                    by_value: layout_view(k.by_value@),
                },
            );
            (r is Some <==> said is Some) && (r matches Some(d) ==> d@ == spec_sha256(said->0))
        }),
{
    facts_digest(&k.code_sha256, k.symbol.as_slice(), k.smem, &k.cluster, k.by_value.as_slice())
}

// ---------------------------------------------------------------- A pick
/// **What a pick's manifest says, read by the backend's own reader** ([`crate::lt::lines`]): the
/// product at every row count of its bucket, the bucket, the algorithm, the workspace bound, the
/// library set's digest, and the launch digest a plan's `Launch.digest` names (`launch_digest` of
/// that set digest and the pick's `coral.simt/blaslt` key).
#[derive(Debug)]
pub struct PickParts {
    /// The product.
    pub template: LtTemplate,
    /// The row bucket `(lo, hi]`.
    pub rows: (u64, u64),
    /// The algorithm.
    pub algo: [u64; 8],
    /// The workspace bound in bytes.
    pub max_workspace: u64,
    /// The library files' set digest.
    pub code_sha256: [u8; 32],
    /// The launch digest.
    pub digest: [u8; 32],
}

/// The family lines of `m`, as places in its text.
spec fn family_of(m: ParsedManifestView) -> Seq<(usize, usize)> {
    m.family.map_values(|s: ManifestSpan| (s.start, s.end))
}

/// What the family lines of manifest `b` say.
spec fn product_said(b: Seq<u8>) -> Option<LtFamilyView> {
    match spec_parse(b) {
        Ok(m) => spec_lt_family(b, family_of(m)),
        Err(_) => None,
    }
}

/// **The digest of the library that pick manifest `b` is for**, by its `code-sha256` line.
pub closed spec fn library_said(b: Seq<u8>) -> Option<Seq<u8>> {
    match spec_parse(b) {
        Ok(m) => spec_decode_sha256(b, m.code_sha256),
        Err(_) => None,
    }
}

/// **The bytes whose SHA-256 is the launch digest of the pick of manifest `b`**: the pin of its
/// library's files and the words of its product (`blaslt_words`). None for a manifest that does not
/// say them. Neither its name nor its rows are in them.
pub closed spec fn pick_said(b: Seq<u8>) -> Option<Seq<u8>> {
    match (spec_parse(b), product_said(b)) {
        (Ok(m), Some(x)) => match spec_decode_sha256(b, m.code_sha256) {
            Some(sha) => Some(
                launch_said(sha, BLASLT@, blaslt_words(x.problem, x.algo, x.workspace_max)),
            ),
            None => None,
        },
        _ => None,
    }
}

/// The driver's form of matrix `x` is `y`.
spec fn same_matrix(x: LtMatrix, y: LtTemplateMat) -> bool {
    &&& x.dtype == y.dtype && x.rows == y.rows && x.cols == y.cols && x.ld == y.ld
    &&& match x.m_axis {
        LtAxis::Fixed => y.m_axis is Fixed,
        LtAxis::Rows => y.m_axis is Rows,
        LtAxis::Cols => y.m_axis is Cols,
    }
}

/// The driver's form of batch `x` is `y`.
spec fn same_batch(x: LtBatch, y: LibBatch) -> bool {
    y.count == x.count && y.strides@ == seq![x.stride_a, x.stride_b, x.stride_c, x.stride_d]
}

/// **`t` is product `p` in the driver's form**: every field of the one is the same field of the
/// other.
pub closed spec fn same_product(p: LtProblem, t: LtTemplate) -> bool {
    &&& t.compute == p.op.compute && t.scale == p.op.scale && t.beta == p.op.beta
    &&& t.trans@ == seq![p.op.trans_a, p.op.trans_b]
    &&& same_matrix(p.a, t.mats@[0]) && same_matrix(p.b, t.mats@[1])
    &&& same_matrix(p.c, t.mats@[2]) && same_matrix(p.d, t.mats@[3])
    &&& same_batch(p.batch, t.batch)
}

/// Matrix `x` in the driver's form.
fn matrix_of(x: &LtMatrix) -> (r: LtTemplateMat)
    ensures
        same_matrix(*x, r),
{
    let m_axis = match x.m_axis {
        LtAxis::Fixed => LtRowAxis::Fixed,
        LtAxis::Rows => LtRowAxis::Rows,
        LtAxis::Cols => LtRowAxis::Cols,
    };
    LtTemplateMat { dtype: x.dtype, rows: x.rows, cols: x.cols, ld: x.ld, m_axis }
}

/// Product `p` in the driver's form.
fn product_of(p: &LtProblem) -> (r: LtTemplate)
    ensures
        same_product(*p, r),
{
    let b = &p.batch;
    let strides = [b.stride_a, b.stride_b, b.stride_c, b.stride_d];
    let trans = [p.op.trans_a, p.op.trans_b];
    let batch = LibBatch { count: b.count as u64, strides };
    assert(batch.strides@ =~= seq![b.stride_a, b.stride_b, b.stride_c, b.stride_d]);
    assert(trans@ =~= seq![p.op.trans_a, p.op.trans_b]);
    LtTemplate {
        compute: p.op.compute,
        scale: p.op.scale,
        trans,
        beta: p.op.beta,
        mats: [matrix_of(&p.a), matrix_of(&p.b), matrix_of(&p.c), matrix_of(&p.d)],
        batch,
    }
}

/// **The parts `x` are those of the pick of manifest `b`**: the product, the algorithm and the
/// workspace bound are what its lines say.
pub closed spec fn parts_of(b: Seq<u8>, x: PickParts) -> bool {
    product_said(b) matches Some(v) && same_product(v.problem, x.template) && x.algo@ == v.algo
        && x.max_workspace == v.workspace_max
}

/// **The parts of pick manifest `b`**, or why it is refused. The multiples that the library asks of
/// a launch's words are not in the manifest: they are `crate::files::PickFile::takes`.
pub fn pick_parts(b: &[u8]) -> (r: Result<PickParts, String>)
    ensures
        r matches Ok(x) ==> parts_of(b@, x) && (pick_said(b@) matches Some(s) && x.digest@
            == spec_sha256(s)) && library_said(b@) == Some(x.code_sha256@),
{
    let m = match parse_manifest(b) {
        Ok(m) => m,
        Err(_) => return Err("does not parse".to_owned()),
    };
    if !matches!(m.code, CodeForm::Library) {
        return Err("not a library call".to_owned());
    }
    let Some(sha) = decode_sha256(b, m.code_sha256) else {
        return Err("no code-sha256".to_owned());
    };
    let Some(at) = m.optional.rows else {
        return Err("no rows line".to_owned());
    };
    let Some(rows) = lt_rows(b, at.start, at.end) else {
        return Err("a rows line refused".to_owned());
    };
    let Some(spans) = family_spans(&m, b) else {
        return Err("a family line past the manifest".to_owned());
    };
    let (p, c) = match lt_family(b, spans.as_slice()) {
        Ok(x) => x,
        Err(_) => return Err("family lines refused".to_owned()),
    };
    let digest = launch_digest(&sha, &blaslt_key(&p, &c));
    let x = PickParts {
        template: product_of(&p),
        rows: (rows.lo, rows.hi),
        algo: c.algo.data,
        max_workspace: c.workspace_max,
        code_sha256: sha,
        digest,
    };
    proof {
        assert(spans@ =~= family_of(m@));
        lemma_lt_family_one(b@, family_of(m@), p, c);
    }
    Ok(x)
}

/// `d` is the launch digest of the build that manifest `b` with the struct table `table` describes:
/// for a product the SHA-256 of `pick_said`; for a kernel that of `facts_said`, of the pin, symbol,
/// shared memory and cluster that the manifest gives and of what the two files say that it takes by
/// value.
pub closed spec fn digest_said(b: Seq<u8>, table: Option<Seq<u8>>, d: Seq<u8>) -> bool {
    spec_parse(b) matches Ok(m) && match m.code {
        CodeForm::Library => pick_said(b) matches Some(s) && d == spec_sha256(s),
        CodeForm::Kernel(k) => exists|sha: Seq<u8>, cluster: Seq<u32>, by_value: Seq<ByValueView>|
            {
                &&& spec_decode_sha256(b, m.code_sha256) == Some(sha) && cluster_is(b, cluster)
                &&& #[trigger] kernel_said(b, table, k, sha, cluster, by_value, d)
            },
        _ => false,
    }
}

/// The kernel's half of `digest_said`, of one way to read what it takes by value.
spec fn kernel_said(
    b: Seq<u8>,
    table: Option<Seq<u8>>,
    k: KernelLine,
    sha: Seq<u8>,
    cluster: Seq<u32>,
    by_value: Seq<ByValueView>,
    d: Seq<u8>,
) -> bool {
    &&& by_value_said(b, table, by_value)
    &&& facts_said(
        sha,
        KernelCodeView {
            symbol: b.subrange(k.symbol.start as int, k.symbol.end as int),
            smem: k.shared,
            cluster,
            attrs: Seq::empty(),
            by_value,
        },
    ) matches Some(s) && d == spec_sha256(s)
}

/// **The launch digest of the build that `manifest` describes**, a kernel with its struct table
/// `table` or a product, from these two files alone: the code's SHA-256 is the manifest's own line.
/// So a build has its digest where nobody has its object. None for a manifest that a start refuses.
pub fn build_digest(manifest: &[u8], table: Option<&[u8]>) -> (r: Option<[u8; 32]>)
    ensures
        r matches Some(d) ==> digest_said(manifest@, seen(table), d@),
{
    let Ok(m) = parse_manifest(manifest) else {
        return None;
    };
    let k = match m.code {
        CodeForm::Kernel(k) => k,
        CodeForm::Library => return match pick_parts(manifest) {
            Ok(x) => Some(x.digest),
            Err(_) => None,
        },
        CodeForm::Image => return None,
    };
    let (at, to) = (k.symbol.start, k.symbol.end);
    if at > to || to > manifest.len() {
        return None;
    }
    let (Some(sha), Ok(facts), Ok(by_value)) = (
        decode_sha256(manifest, m.code_sha256),
        launch_facts_of(manifest),
        by_value_of(manifest, table),
    ) else {
        return None;
    };
    let r = facts_digest(
        &sha,
        slice_subrange(manifest, at, to),
        k.shared,
        &facts.0,
        by_value.as_slice(),
    );
    proof {
        if let Some(d) = r {
            assert(kernel_said(
                manifest@,
                seen(table),
                k,
                sha@,
                facts.0@,
                layout_view(by_value@),
                d@,
            ));
        }
    }
    r
}

} // verus!
mod coll;
pub use coll::coll_digest;

#[cfg(test)]
mod tests {
    use super::*;

    /// The hex of `d`.
    fn hex(d: &[u8]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// **The backend's own reading of a pick's manifest gives the catalog's launch digest**: the
    /// MI210 pick `lt_g3_tp2_down_m1024_8c4e3458` reads to its library set (`code-sha256`) and to
    /// the digest that its generated row in `launch_digests.rs` holds, so a plan's `Launch.digest`
    /// for it is found in the table. Negative controls: a code object's manifest is refused as no
    /// library call, and one changed algorithm digit changes the digest.
    #[test]
    fn a_picks_digest_is_the_catalogs() {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../kernels/mi210/kernels/hipblaslt/manifests/"
        );
        let b = std::fs::read(format!("{dir}lt_g3_tp2_down_m1024_8c4e3458.manifest"))
            .expect("the pick's manifest");
        let p = pick_parts(&b).expect("a pick");
        assert_eq!(
            hex(&p.code_sha256),
            "8c4e3458e04d5cc14c7ddcb80200d70422c4647f25e410799928b9bc8e265ec7"
        );
        assert_eq!(
            hex(&p.digest),
            "e5a6182faa79d3639923a3c2e82593e7d31c65cd8bdabfe9a797db2d433ee965"
        );
        assert_eq!(
            (p.rows, p.max_workspace, p.template.trans),
            ((704, 1024), 0, [111, 111])
        );
        let text = String::from_utf8(b.clone()).expect("utf-8");
        let changed = text.replacen("lt-algo 950b", "lt-algo 950c", 1);
        assert_ne!(
            pick_parts(changed.as_bytes()).expect("still a pick").digest,
            p.digest,
            "the algorithm is in the key"
        );
        let code = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../kernels/mi210/kernels/gfx90a/manifests/"
        );
        let first = std::fs::read_dir(code)
            .expect("code objects")
            .filter_map(Result::ok)
            .find(|e| e.path().extension().is_some_and(|x| x == "manifest"));
        if let Some(e) = first {
            let b = std::fs::read(e.path()).expect("a code object's manifest");
            assert!(pick_parts(&b).is_err(), "a code object is no library call");
        }
    }
}
