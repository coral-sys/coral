//! **The SIMT backend's launch kinds**: what the words of a `coral.simt/*` [`LaunchKey`] mean, how
//! they are built from a launch. A [`LaunchKey`] is a kind's name and its words, and knows no kind;
//! this module owns these:
//!
//! - [`KERNEL_CODE`]: a code object's symbol, dynamic shared memory, cluster, launch attributes and
//!   the parameters it takes by value ([`KernelCode`], [`ByValue`]). `Launch` states grid and block
//!   itself;
//! - [`COLL_CODE`]: a collective (NCCL or RCCL) without its count, which is a launch argument: op,
//!   element type, world, peers and the environment the library reads ([`CollCode`]);
//! - [`BLASLT`]: a BLASLt pick (cuBLASLt or hipBLASLt): the algorithm bytes, the op, the four
//!   matrix layouts, the batch and the workspace bound, as its manifest's `family lt-*` lines spell
//!   them ([`blaslt_key`] from [`crate::lt`]).
//!
//! This is verified code. The words of each kind are a specification (`kernel_words`,
//! `blaslt_words`, `coll_words`), and each key has exactly those. Lists are preceded by their
//! length, so equal words are of equal facts (`lemma_kernel_words_once`, `lemma_blaslt_words_once`,
//! `lemma_coll_words_once`). A kernel's block is no word, and neither are the rows of a pick: two
//! files that differ in these alone have one key.
//!
//! The table of launch digests (`tools/contract-scaffold`) builds keys with
//! the `*_key` functions, and so does the backend at open from what it opened; a plan finds its
//! launches by the digest.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "some types and fields are read by specifications only"
    )
)]
#![allow(
    clippy::redundant_as_str,
    reason = "Verus has a specification for the bytes of a str, not for those of a String"
)]
#[cfg(verus_keep_ghost)]
use crate::launch_digest::{
    delimits, each_le, joined, lemma_algo_once, lemma_joined_alike, lemma_joined_from,
    lemma_joined_more, lemma_joined_once, lemma_regroup, lemma_split, WordView,
};
use crate::launch_digest::{algo_bytes, LaunchKey};
#[cfg(verus_keep_ghost)]
use crate::layout::{by_value_view, layout_view, lemma_layout_said, lemma_map_said, map_view, MapView};
use crate::layout::{ByValue, ByValueView, ByteRun, Holds, Map, OwnedRole, SizeExpr};
use crate::lt::{LtAxis, LtConfig, LtMatrix, LtProblem};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::*;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

verus! {

/// A BLASLt pick.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const BLASLT: &'static str = "coral.simt/blaslt";

/// A collective without its count: what the launch digest names (the count is a launch argument,
/// checked at the call).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const COLL_CODE: &'static str = "coral.simt/coll-code";

/// A code object's launch without its grid and block: what the launch digest names (`Launch` states
/// grid and block itself, and the contract digest covers them).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const KERNEL_CODE: &'static str = "coral.simt/kernel-code";

/// The launch attribute of an early start, as (id, value):
/// `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` of the vendor's header, on.
pub const EARLY_START: (u32, u64) = (6, 1);

/// **A code object's launch facts that do not change with the row class**: everything of a launch
/// but its grid and block. Its key ([`kernel_code_key`]) is what the launch digest hashes, so the
/// backend computes it at open from what it opened, before any plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelCode {
    /// The symbol the loader looks up.
    pub symbol: String,
    /// Dynamic shared memory bytes.
    pub smem: u32,
    /// The cluster shape (`[1, 1, 1]` for none).
    pub cluster: [u32; 3],
    /// The launch attributes, (id, value), strictly sorted by id.
    pub attrs: Vec<(u32, u64)>,
    /// The parameters passed by value, structs and tensor maps, in order.
    pub tma: Vec<ByValue>,
}

/// **A collective's facts that do not change with the row class**: everything of a call but its
/// count. Its key ([`coll_code_key`]) is what the launch digest hashes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CollCode {
    /// The op code.
    pub op: u8,
    /// The element type code.
    pub dtype: u8,
    /// The number of ranks.
    pub world: u32,
    /// A broadcast's root `[root]`, a send/receive pair's `[src, dst]`, none for the other calls.
    pub peers: Vec<u32>,
    /// The environment variables the library and its tuner plugin read (`None`: unset), strictly
    /// sorted by name.
    pub env: Vec<(String, Option<String>)>,
}

// ---------------------------------------------------------------- Lists of words
/// `new` is `old` with the words `ws` behind its own.
spec fn added(new: LaunchKey, old: LaunchKey, ws: Seq<WordView>) -> bool {
    new.kind == old.kind && new.said() == old.said() + ws
}

/// Something with words of its own in a key.
trait InWords: Sized {
    /// Its words.
    spec fn words(self) -> Seq<WordView>;

    /// Adds them to `k`.
    fn put(&self, k: &mut LaunchKey)
        ensures
            added(*final(k), *old(k), self.words()),
    ;
}

/// The words of a thing, as what each of a list gives.
spec fn each<A: InWords>() -> spec_fn(A) -> Seq<WordView> {
    |a: A| a.words()
}

/// The length of a list, then what `f` gives for each of it.
spec fn listed<A>(xs: Seq<A>, f: spec_fn(A) -> Seq<WordView>) -> Seq<WordView> {
    seq![WordView::Nat(xs.len() as u64)] + joined(xs, f)
}

/// The length of `xs` can be a word.
spec fn list_fits<A>(xs: Seq<A>) -> bool {
    xs.len() <= u64::MAX
}

/// Adds the words of each of `xs`, without their number.
fn put_each<A: InWords>(k: &mut LaunchKey, xs: &[A])
    ensures
        added(*final(k), *old(k), joined(xs@, each::<A>())),
{
    let ghost (was, f) = (*k, each::<A>());
    let mut i: usize = 0;
    proof {
        lemma_joined_from(xs@, f);
        assert(k.said() =~= was.said() + joined(xs@.take(0), f));
    }
    while i < xs.len()
        invariant
            i <= xs@.len() && f == each::<A>(),
            added(*k, was, joined(xs@.take(i as int), f)),
        decreases xs@.len() - i,
    {
        xs[i].put(k);
        proof {
            lemma_joined_more(xs@, i as int, f);
            assert(k.said() =~= was.said() + joined(xs@.take(i + 1), f));
        }
        i += 1;
    }
    assert(xs@.take(i as int) =~= xs@);
}

/// Adds the number of `xs`, then the words of each.
fn put_list<A: InWords>(k: &mut LaunchKey, xs: &[A])
    ensures
        added(*final(k), *old(k), listed(xs@, each::<A>())) && list_fits(xs@),
{
    let ghost was = *k;
    k.put_nat(xs.len() as u64);
    put_each(k, xs);
    assert(k.said() =~= was.said() + listed(xs@, each::<A>()));
}

/// Nothing is asked of an element.
spec fn any<A>() -> spec_fn(A) -> bool {
    |a: A| true
}

/// **Equal lists**: their lengths are equal, so each element ends where the other's does.
proof fn lemma_listed_once<A>(
    xs: Seq<A>,
    ys: Seq<A>,
    f: spec_fn(A) -> Seq<WordView>,
    ok: spec_fn(A) -> bool,
    x: Seq<WordView>,
    y: Seq<WordView>,
)
    requires
        delimits(f, ok) && list_fits(xs) && list_fits(ys),
        forall|i: int| 0 <= i < xs.len() ==> ok(#[trigger] xs[i]),
        forall|i: int| 0 <= i < ys.len() ==> ok(#[trigger] ys[i]),
        listed(xs, f) + x == listed(ys, f) + y,
    ensures
        xs == ys && x == y,
{
    let (a, b) = (seq![WordView::Nat(xs.len() as u64)], seq![WordView::Nat(ys.len() as u64)]);
    assert(listed(xs, f) + x =~= a + (joined(xs, f) + x));
    assert(listed(ys, f) + y =~= b + (joined(ys, f) + y));
    lemma_split(a, b, joined(xs, f) + x, joined(ys, f) + y);
    assert(a[0] == b[0]);
    lemma_joined_once(xs, ys, f, ok, x, y);
}

// ---------------------------------------------------------------- A kernel
/// What a [`KernelCode`] says, with its lists as sequences and its symbol as bytes.
pub struct KernelCodeView {
    /// The bytes of [`KernelCode::symbol`].
    pub symbol: Seq<u8>,
    /// [`KernelCode::smem`].
    pub smem: u32,
    /// [`KernelCode::cluster`].
    pub cluster: Seq<u32>,
    /// [`KernelCode::attrs`].
    pub attrs: Seq<(u32, u64)>,
    /// [`KernelCode::tma`].
    pub by_value: Seq<ByValueView>,
}

/// 1 for true, 0 for false.
spec fn bit(b: bool) -> u64 {
    if b {
        1
    } else {
        0
    }
}

/// The key's code of what an address of the backend's own stands for, in the order of
/// [`OwnedRole`].
spec fn role_code(r: OwnedRole) -> u64 {
    match r {
        OwnedRole::Table => 0,
        OwnedRole::Buffer => 1,
        OwnedRole::Multicast => 2,
        OwnedRole::Flags => 3,
    }
}

/// The words of what a run holds: its code; for a pointer also its multiple and whether its index
/// has 32 bits (1) or 64 (0), and for an address of the backend's own also what it stands for
/// (`role_code`).
spec fn holds_words(r: Holds) -> Seq<WordView> {
    match r {
        Holds::Number => seq![WordView::Nat(0)],
        Holds::Map => seq![WordView::Nat(1)],
        Holds::Pad => seq![WordView::Nat(2)],
        Holds::Unread => seq![WordView::Nat(3)],
        Holds::Flag => seq![WordView::Nat(4)],
        Holds::Pointer { near, multiple } => seq![
            WordView::Nat(5),
            WordView::Nat(multiple),
            WordView::Nat(bit(near)),
        ],
        Holds::Owned { role } => seq![WordView::Nat(6), WordView::Nat(role_code(role))],
    }
}

impl InWords for ByteRun {
    /// Its first byte, its bytes, then what it holds.
    spec fn words(self) -> Seq<WordView> {
        seq![WordView::Nat(self.at as u64), WordView::Nat(self.bytes as u64)] + holds_words(
            self.run,
        )
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_nat(self.at as u64);
        k.put_nat(self.bytes as u64);
        match self.run {
            Holds::Number => k.put_nat(0),
            Holds::Map => k.put_nat(1),
            Holds::Pad => k.put_nat(2),
            Holds::Unread => k.put_nat(3),
            Holds::Flag => k.put_nat(4),
            Holds::Pointer { near, multiple } => {
                k.put_nat(5);
                k.put_nat(multiple);
                k.put_nat(
                    if near {
                        1
                    } else {
                        0
                    },
                );
            },
            Holds::Owned { role } => {
                k.put_nat(6);
                k.put_nat(
                    match role {
                        OwnedRole::Table => 0,
                        OwnedRole::Buffer => 1,
                        OwnedRole::Multicast => 2,
                        OwnedRole::Flags => 3,
                    },
                );
            },
        }
        assert(k.said() =~= was.said() + self.words());
    }
}

impl InWords for SizeExpr {
    /// Its form and two numbers.
    spec fn words(self) -> Seq<WordView> {
        let (form, x, y) = match self {
            SizeExpr::Constant(x) => (0u64, x, 0u64),
            SizeExpr::Arg(i) => (1u64, i as u64, 0u64),
            SizeExpr::Times(x, y) => (2u64, x as u64, y as u64),
            SizeExpr::CeilDiv(x, by) => (3u64, x as u64, by),
            SizeExpr::Least(x, y) => (4u64, x as u64, y as u64),
        };
        seq![WordView::Nat(form), WordView::Nat(x), WordView::Nat(y)]
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        let (form, x, y) = match *self {
            SizeExpr::Constant(x) => (0u64, x, 0u64),
            SizeExpr::Arg(i) => (1u64, i as u64, 0u64),
            SizeExpr::Times(x, y) => (2u64, x as u64, y as u64),
            SizeExpr::CeilDiv(x, by) => (3u64, x as u64, by),
            SizeExpr::Least(x, y) => (4u64, x as u64, y as u64),
        };
        k.put_nat(form);
        k.put_nat(x);
        k.put_nat(y);
        assert(k.said() =~= was.said() + self.words());
    }
}

impl InWords for u32 {
    spec fn words(self) -> Seq<WordView> {
        seq![WordView::Nat(self as u64)]
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_nat(*self as u64);
        assert(k.said() =~= was.said() + self.words());
    }
}

impl InWords for (u32, u64) {
    /// A launch attribute: its id, then its value.
    spec fn words(self) -> Seq<WordView> {
        seq![WordView::Nat(self.0 as u64), WordView::Nat(self.1)]
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_nat(self.0 as u64);
        k.put_nat(self.1);
        assert(k.said() =~= was.said() + self.words());
    }
}

/// The words of a tensor map: element, rank, dims, strides, tile, swizzle, L2, fill, and whether
/// the kernel writes through it (1). Of the three lists the rank alone gives the lengths:
/// `map_shaped`.
spec fn map_words(m: MapView) -> Seq<WordView> {
    map_head(m) + (joined(m.sizes.0, each::<u32>()) + (joined(m.sizes.1, each::<u32>()) + (joined(
        m.sizes.2,
        each::<u32>(),
    ) + map_tail(m))))
}

/// `m` has a size and a tile for each dimension and a stride for each but the first, as every map
/// has that the driver may be asked to encode (`encodable`).
spec fn map_shaped(m: MapView) -> bool {
    &&& 1 <= m.sizes.0.len() <= u64::MAX
    &&& m.sizes.1.len() == m.sizes.0.len() - 1 && m.sizes.2.len() == m.sizes.0.len()
}

/// `map_words` and `map_shaped`, for the maps of a list.
spec fn each_map() -> spec_fn(MapView) -> Seq<WordView> {
    |m: MapView| map_words(m)
}

spec fn each_map_shaped() -> spec_fn(MapView) -> bool {
    |m: MapView| map_shaped(m)
}

impl InWords for Map {
    spec fn words(self) -> Seq<WordView> {
        map_words(map_view(self))
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_nat(self.elem as u64);
        k.put_nat(self.dims.len() as u64);
        put_each(k, self.dims.as_slice());
        put_each(k, self.strides.as_slice());
        put_each(k, self.tile.as_slice());
        k.put_nat(self.swizzle as u64);
        k.put_nat(self.l2 as u64);
        k.put_nat(self.fill as u64);
        k.put_nat(
            if self.written {
                1
            } else {
                0
            },
        );
        proof {
            lemma_map_said(*self);
            assert(k.said() =~= was.said() + self.words());
        }
    }
}

/// The words of one parameter passed by value: its index and its bytes, then its runs, its steps
/// and its maps, each list preceded by its length.
spec fn by_value_words(b: ByValueView) -> Seq<WordView> {
    seq![WordView::Nat(b.param as u64), WordView::Nat(b.bytes as u64)] + (listed(
        b.spans,
        each::<ByteRun>(),
    ) + (listed(b.steps, each::<SizeExpr>()) + listed(b.maps, each_map())))
}

/// The lengths of `b`'s lists can be words, and its maps have the shape that their rank says.
spec fn by_value_fits(b: ByValueView) -> bool {
    &&& list_fits(b.spans) && list_fits(b.steps) && list_fits(b.maps)
    &&& forall|i: int| 0 <= i < b.maps.len() ==> map_shaped(#[trigger] b.maps[i])
}

/// `by_value_words` and `by_value_fits`, for the parameters of a list.
spec fn each_by_value() -> spec_fn(ByValueView) -> Seq<WordView> {
    |b: ByValueView| by_value_words(b)
}

spec fn each_by_value_fits() -> spec_fn(ByValueView) -> bool {
    |b: ByValueView| by_value_fits(b)
}

impl InWords for ByValue {
    spec fn words(self) -> Seq<WordView> {
        by_value_words(by_value_view(self))
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_nat(self.param as u64);
        k.put_nat(self.fields.bytes as u64);
        put_list(k, self.fields.spans.as_slice());
        put_list(k, self.steps.as_slice());
        put_list(k, self.maps.as_slice());
        proof {
            let v = by_value_view(*self);
            lemma_layout_said(seq![*self], 0);
            assert forall|i: int| 0 <= i < self.maps@.len() implies each::<Map>()(
                #[trigger] self.maps@[i],
            ) == each_map()(v.maps[i]) by {
                assert(v.maps[i] == map_view(self.maps@[i]));
            }
            lemma_joined_alike(self.maps@, v.maps, each::<Map>(), each_map());
            assert(k.said() =~= was.said() + self.words());
        }
    }
}

/// **The words of a kernel**: its symbol, its shared memory, its cluster (3), the attribute count
/// then (id, value) per attribute, the count of parameters passed by value, 0 for most kernels,
/// then each.
pub closed spec fn kernel_words(k: KernelCodeView) -> Seq<WordView> {
    seq![
        WordView::Text(k.symbol),
        WordView::Nat(k.smem as u64),
        WordView::Nat(k.cluster[0] as u64),
        WordView::Nat(k.cluster[1] as u64),
        WordView::Nat(k.cluster[2] as u64),
    ] + (listed(k.attrs, each::<(u32, u64)>()) + listed(k.by_value, each_by_value()))
}

/// **What `lemma_kernel_words_once` asks of a kernel**: a cluster of three numbers, lists whose
/// lengths can be words, and tensor maps of the shape that their rank says.
pub closed spec fn kernel_words_fit(k: KernelCodeView) -> bool {
    &&& k.cluster.len() == 3 && list_fits(k.attrs) && list_fits(k.by_value)
    &&& forall|i: int| 0 <= i < k.by_value.len() ==> by_value_fits(#[trigger] k.by_value[i])
}

/// The key of the kernel of symbol `symbol`, given as its bytes.
pub(crate) fn kernel_key_of(
    symbol: &[u8],
    smem: u32,
    cluster: &[u32; 3],
    attrs: &[(u32, u64)],
    by_value: &[ByValue],
) -> (r: LaunchKey)
    ensures
        r.kind@ == KERNEL_CODE@,
        r.said() == kernel_words(
            KernelCodeView {
                symbol: symbol@,
                smem,
                cluster: cluster@,
                attrs: attrs@,
                by_value: layout_view(by_value@),
            },
        ),
{
    let mut k = LaunchKey::of_kind(KERNEL_CODE);
    k.put_text(symbol);
    k.put_nat(smem as u64);
    k.put_nat(cluster[0] as u64);
    k.put_nat(cluster[1] as u64);
    k.put_nat(cluster[2] as u64);
    put_list(&mut k, attrs);
    put_list(&mut k, by_value);
    proof {
        let v = layout_view(by_value@);
        assert forall|i: int| 0 <= i < by_value@.len() implies each::<ByValue>()(
            #[trigger] by_value@[i],
        ) == each_by_value()(v[i]) by {
            lemma_layout_said(by_value@, i);
        }
        crate::layout::lemma_view_of(by_value@);
        lemma_joined_alike(by_value@, v, each::<ByValue>(), each_by_value());
        assert(k.said() =~= kernel_words(
            KernelCodeView { symbol: symbol@, smem, cluster: cluster@, attrs: attrs@, by_value: v },
        ));
    }
    k
}

/// **The key of a code object's launch facts without grid and block** (the launch digest's key):
/// `kernel_words`.
#[must_use]
pub fn kernel_code_key(k: &KernelCode) -> (r: LaunchKey)
    ensures
        r.kind@ == KERNEL_CODE@,
        r.said() == kernel_words(
            KernelCodeView {
                symbol: encode_utf8(k.symbol@),
                smem: k.smem,
                cluster: k.cluster@,
                attrs: k.attrs@,
                by_value: layout_view(k.tma@),
            },
        ),
{
    kernel_key_of(
        k.symbol.as_str().as_bytes(),
        k.smem,
        &k.cluster,
        k.attrs.as_slice(),
        k.tma.as_slice(),
    )
}

/// The words of a run end where its code says.
proof fn lemma_run_once(a: ByteRun, b: ByteRun, x: Seq<WordView>, y: Seq<WordView>)
    requires
        a.words() + x == b.words() + y,
    ensures
        a == b && x == y,
{
    let (s, t) = (a.words() + x, b.words() + y);
    assert(s[0] == a.words()[0] && s[1] == a.words()[1] && s[2] == a.words()[2]);
    assert(t[0] == b.words()[0] && t[1] == b.words()[1] && t[2] == b.words()[2]);
    assert(holds_words(a.run)[0] == a.words()[2] && holds_words(b.run)[0] == b.words()[2]);
    lemma_split(a.words(), b.words(), x, y);
    let (v, w) = (holds_words(a.run), holds_words(b.run));
    assert forall|i: int| 0 <= i < v.len() implies v[i] == w[i] by {
        assert(a.words()[i + 2] == v[i] && b.words()[i + 2] == w[i]);
    }
}

/// The words of a tensor map before its lists.
spec fn map_head(m: MapView) -> Seq<WordView> {
    seq![WordView::Nat(m.codes.0 as u64), WordView::Nat(m.sizes.0.len() as u64)]
}

/// The words of a tensor map behind its lists.
spec fn map_tail(m: MapView) -> Seq<WordView> {
    seq![
        WordView::Nat(m.codes.1 as u64),
        WordView::Nat(m.codes.2 as u64),
        WordView::Nat(m.codes.3 as u64),
        WordView::Nat(bit(m.written)),
    ]
}

/// The words of a tensor map and what follows them, part by part.
proof fn lemma_map_parts(m: MapView, x: Seq<WordView>)
    ensures
        map_words(m) + x == map_head(m) + (joined(m.sizes.0, each::<u32>()) + (joined(
            m.sizes.1,
            each::<u32>(),
        ) + (joined(m.sizes.2, each::<u32>()) + (map_tail(m) + x)))),
{
    let f = each::<u32>();
    let (p, q, r, t) = (
        joined(m.sizes.0, f),
        joined(m.sizes.1, f),
        joined(m.sizes.2, f),
        map_tail(m),
    );
    lemma_regroup(map_head(m), p + (q + (r + t)), x);
    lemma_regroup(p, q + (r + t), x);
    lemma_regroup(q, r + t, x);
    lemma_regroup(r, t, x);
}

/// The words of a tensor map end where its rank says.
proof fn lemma_map_once(a: MapView, b: MapView, x: Seq<WordView>, y: Seq<WordView>)
    requires
        map_shaped(a) && map_shaped(b),
        map_words(a) + x == map_words(b) + y,
    ensures
        a == b && x == y,
{
    let f = each::<u32>();
    let (x1, y1) = (map_tail(a) + x, map_tail(b) + y);
    let (x2, y2) = (joined(a.sizes.2, f) + x1, joined(b.sizes.2, f) + y1);
    let (x3, y3) = (joined(a.sizes.1, f) + x2, joined(b.sizes.1, f) + y2);
    let (x4, y4) = (joined(a.sizes.0, f) + x3, joined(b.sizes.0, f) + y3);
    lemma_map_parts(a, x);
    lemma_map_parts(b, y);
    let (v, w) = (map_head(a), map_head(b));
    lemma_split(v, w, x4, y4);
    assert(v[0] == w[0] && v[1] == w[1]);
    lemma_numbers_delimited();
    lemma_joined_once(a.sizes.0, b.sizes.0, f, any(), x3, y3);
    lemma_joined_once(a.sizes.1, b.sizes.1, f, any(), x2, y2);
    lemma_joined_once(a.sizes.2, b.sizes.2, f, any(), x1, y1);
    let (v, w) = (map_tail(a), map_tail(b));
    lemma_split(v, w, x, y);
    assert(v[0] == w[0] && v[1] == w[1] && v[2] == w[2] && v[3] == w[3]);
}

/// The numbers of a list can be told apart.
proof fn lemma_numbers_delimited()
    ensures
        delimits(each::<u32>(), any()),
{
    reveal(delimits);
    let f = each::<u32>();
    assert forall|a: u32, b: u32, x: Seq<WordView>, y: Seq<WordView>|
        #![trigger f(a) + x, f(b) + y]
        f(a) + x == f(b) + y implies a == b && x == y by {
        lemma_split(a.words(), b.words(), x, y);
        assert(a.words()[0] == b.words()[0]);
    }
}

/// So can the attributes, the runs and the steps.
proof fn lemma_plain_delimited()
    ensures
        delimits(each::<(u32, u64)>(), any()),
        delimits(each::<ByteRun>(), any()),
        delimits(each::<SizeExpr>(), any()),
{
    reveal(delimits);
    let f = each::<(u32, u64)>();
    assert forall|a: (u32, u64), b: (u32, u64), x: Seq<WordView>, y: Seq<WordView>|
        #![trigger f(a) + x, f(b) + y]
        f(a) + x == f(b) + y implies a == b && x == y by {
        lemma_split(a.words(), b.words(), x, y);
        assert(a.words()[0] == b.words()[0] && a.words()[1] == b.words()[1]);
    }
    let g = each::<ByteRun>();
    assert forall|a: ByteRun, b: ByteRun, x: Seq<WordView>, y: Seq<WordView>|
        #![trigger g(a) + x, g(b) + y]
        g(a) + x == g(b) + y implies a == b && x == y by {
        lemma_run_once(a, b, x, y);
    }
    let h = each::<SizeExpr>();
    assert forall|a: SizeExpr, b: SizeExpr, x: Seq<WordView>, y: Seq<WordView>|
        #![trigger h(a) + x, h(b) + y]
        h(a) + x == h(b) + y implies a == b && x == y by {
        lemma_split(a.words(), b.words(), x, y);
        assert(a.words()[0] == b.words()[0] && a.words()[1] == b.words()[1]);
        assert(a.words()[2] == b.words()[2]);
    }
}

/// The words of a parameter passed by value end where its lists do.
proof fn lemma_by_value_once(a: ByValueView, b: ByValueView, x: Seq<WordView>, y: Seq<WordView>)
    requires
        by_value_fits(a) && by_value_fits(b),
        by_value_words(a) + x == by_value_words(b) + y,
    ensures
        a == b && x == y,
{
    let head = |v: ByValueView| seq![WordView::Nat(v.param as u64), WordView::Nat(v.bytes as u64)];
    let (f, g, h) = (each::<ByteRun>(), each::<SizeExpr>(), each_map());
    let (x1, y1) = (listed(a.maps, h) + x, listed(b.maps, h) + y);
    let (x2, y2) = (listed(a.steps, g) + x1, listed(b.steps, g) + y1);
    let (x3, y3) = (listed(a.spans, f) + x2, listed(b.spans, f) + y2);
    assert(by_value_words(a) + x =~= head(a) + x3);
    assert(by_value_words(b) + y =~= head(b) + y3);
    lemma_split(head(a), head(b), x3, y3);
    assert(head(a)[0] == head(b)[0] && head(a)[1] == head(b)[1]);
    lemma_plain_delimited();
    lemma_listed_once(a.spans, b.spans, f, any(), x2, y2);
    lemma_listed_once(a.steps, b.steps, g, any(), x1, y1);
    let ok = each_map_shaped();
    assert(delimits(h, ok)) by {
        reveal(delimits);
        assert forall|p: MapView, q: MapView, u: Seq<WordView>, v: Seq<WordView>|
            #![trigger h(p) + u, h(q) + v]
            ok(p) && ok(q) && h(p) + u == h(q) + v implies p == q && u == v by {
            lemma_map_once(p, q, u, v);
        }
    }
    assert forall|i: int| 0 <= i < a.maps.len() implies ok(#[trigger] a.maps[i]) by {}
    assert forall|i: int| 0 <= i < b.maps.len() implies ok(#[trigger] b.maps[i]) by {}
    lemma_listed_once(a.maps, b.maps, h, ok, x, y);
}

/// **Equal words are of one kernel**: the same symbol, shared memory, cluster, attributes and
/// parameters passed by value.
pub proof fn lemma_kernel_words_once(a: KernelCodeView, b: KernelCodeView)
    requires
        kernel_words_fit(a) && kernel_words_fit(b),
        kernel_words(a) == kernel_words(b),
    ensures
        a == b,
{
    let head = |k: KernelCodeView|
        seq![
            WordView::Text(k.symbol),
            WordView::Nat(k.smem as u64),
            WordView::Nat(k.cluster[0] as u64),
            WordView::Nat(k.cluster[1] as u64),
            WordView::Nat(k.cluster[2] as u64),
        ];
    let (f, g, ok) = (each::<(u32, u64)>(), each_by_value(), each_by_value_fits());
    let (x, y) = (listed(a.by_value, g), listed(b.by_value, g));
    lemma_split(head(a), head(b), listed(a.attrs, f) + x, listed(b.attrs, f) + y);
    assert(head(a)[0] == head(b)[0] && head(a)[1] == head(b)[1] && head(a)[2] == head(b)[2]);
    assert(head(a)[3] == head(b)[3] && head(a)[4] == head(b)[4]);
    assert(a.cluster =~= b.cluster);
    lemma_plain_delimited();
    lemma_listed_once(a.attrs, b.attrs, f, any(), x, y);
    assert(delimits(g, ok)) by {
        reveal(delimits);
        assert forall|p: ByValueView, q: ByValueView, u: Seq<WordView>, v: Seq<WordView>|
            #![trigger g(p) + u, g(q) + v]
            ok(p) && ok(q) && g(p) + u == g(q) + v implies p == q && u == v by {
            lemma_by_value_once(p, q, u, v);
        }
    }
    let none = Seq::<WordView>::empty();
    assert(x + none =~= x && y + none =~= y);
    assert forall|i: int| 0 <= i < a.by_value.len() implies ok(#[trigger] a.by_value[i]) by {}
    assert forall|i: int| 0 <= i < b.by_value.len() implies ok(#[trigger] b.by_value[i]) by {}
    lemma_listed_once(a.by_value, b.by_value, g, ok, none, none);
}

// ---------------------------------------------------------------- A library product
/// The key's axis code of a matrix axis: 0 fixed, 1 rows, 2 columns.
spec fn axis_code(a: LtAxis) -> u64 {
    match a {
        LtAxis::Fixed => 0,
        LtAxis::Rows => 1,
        LtAxis::Cols => 2,
    }
}

impl InWords for LtMatrix {
    /// Its element type, rows, columns, leading dimension and axis code.
    spec fn words(self) -> Seq<WordView> {
        seq![
            WordView::Int(self.dtype as i64),
            WordView::Nat(self.rows),
            WordView::Nat(self.cols),
            WordView::Nat(self.ld),
            WordView::Nat(axis_code(self.m_axis)),
        ]
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_int(self.dtype as i64);
        k.put_nat(self.rows);
        k.put_nat(self.cols);
        k.put_nat(self.ld);
        k.put_nat(
            match self.m_axis {
                LtAxis::Fixed => 0,
                LtAxis::Rows => 1,
                LtAxis::Cols => 2,
            },
        );
        assert(k.said() =~= was.said() + self.words());
    }
}

/// The words of a product before its matrices: the 64 algorithm bytes and the op (compute, scale,
/// transpose A, transpose B, beta).
spec fn op_words(p: LtProblem, algo: Seq<u64>) -> Seq<WordView> {
    seq![
        WordView::Bytes(joined(algo, each_le())),
        WordView::Int(p.op.compute as i64),
        WordView::Int(p.op.scale as i64),
        WordView::Int(p.op.trans_a as i64),
        WordView::Int(p.op.trans_b as i64),
        WordView::Nat(p.op.beta as u64),
    ]
}

/// The words of a product behind its matrices: the batch (count, four strides) and the workspace
/// bound.
spec fn batch_words(p: LtProblem, workspace_max: u64) -> Seq<WordView> {
    seq![
        WordView::Nat(p.batch.count as u64),
        WordView::Nat(p.batch.stride_a),
        WordView::Nat(p.batch.stride_b),
        WordView::Nat(p.batch.stride_c),
        WordView::Nat(p.batch.stride_d),
        WordView::Nat(workspace_max),
    ]
}

/// **The words of a library product**: the bytes of the algorithm's words `algo` (each
/// little-endian); the op; per matrix A, B, C, D: dtype, rows, columns, leading dimension, axis
/// code; the batch; the workspace bound.
pub closed spec fn blaslt_words(p: LtProblem, algo: Seq<u64>, workspace_max: u64) -> Seq<WordView> {
    op_words(p, algo) + (p.a.words() + (p.b.words() + (p.c.words() + (p.d.words() + batch_words(
        p,
        workspace_max,
    )))))
}

/// Adds `op_words`.
fn put_op(k: &mut LaunchKey, p: &LtProblem, c: &LtConfig)
    ensures
        added(*final(k), *old(k), op_words(*p, c.algo.data@)),
{
    let ghost was = *k;
    k.put_bytes(algo_bytes(&c.algo.data));
    k.put_int(p.op.compute as i64);
    k.put_int(p.op.scale as i64);
    k.put_int(p.op.trans_a as i64);
    k.put_int(p.op.trans_b as i64);
    k.put_nat(p.op.beta as u64);
    assert(k.said() =~= was.said() + op_words(*p, c.algo.data@));
}

/// Adds `batch_words`.
fn put_batch(k: &mut LaunchKey, p: &LtProblem, c: &LtConfig)
    ensures
        added(*final(k), *old(k), batch_words(*p, c.workspace_max)),
{
    let ghost was = *k;
    k.put_nat(p.batch.count as u64);
    k.put_nat(p.batch.stride_a);
    k.put_nat(p.batch.stride_b);
    k.put_nat(p.batch.stride_c);
    k.put_nat(p.batch.stride_d);
    k.put_nat(c.workspace_max);
    assert(k.said() =~= was.said() + batch_words(*p, c.workspace_max));
}

/// **The key of a BLASLt pick**, from its manifest's facts ([`crate::lt::lines::lt_family`]):
/// `blaslt_words`.
#[must_use]
pub fn blaslt_key(p: &LtProblem, c: &LtConfig) -> (r: LaunchKey)
    ensures
        r.kind@ == BLASLT@,
        r.said() == blaslt_words(*p, c.algo.data@, c.workspace_max),
{
    let mut k = LaunchKey::of_kind(BLASLT);
    put_op(&mut k, p, c);
    p.a.put(&mut k);
    p.b.put(&mut k);
    p.c.put(&mut k);
    p.d.put(&mut k);
    put_batch(&mut k, p, c);
    proof {
        let (h, t) = (op_words(*p, c.algo.data@), batch_words(*p, c.workspace_max));
        let (v, w, x, y) = (p.a.words(), p.b.words(), p.c.words(), p.d.words());
        assert(Seq::<WordView>::empty() + h =~= h);
        lemma_regroup(h + v + w + x, y, t);
        lemma_regroup(h + v + w, x, y + t);
        lemma_regroup(h + v, w, x + (y + t));
        lemma_regroup(h, v, w + (x + (y + t)));
    }
    k
}

/// Equal words of two matrices are of one.
proof fn lemma_matrix_once(a: LtMatrix, b: LtMatrix, x: Seq<WordView>, y: Seq<WordView>)
    requires
        a.words() + x == b.words() + y,
    ensures
        a == b && x == y,
{
    lemma_split(a.words(), b.words(), x, y);
    let (v, w) = (a.words(), b.words());
    assert(v[0] == w[0] && v[1] == w[1] && v[2] == w[2] && v[3] == w[3] && v[4] == w[4]);
}

/// **Equal words are of one product**: the same algorithm, operation, matrices, batch and workspace
/// bound. So of several picks with one key it does not matter which runs, as long as its row bucket
/// holds the call's rows.
pub proof fn lemma_blaslt_words_once(
    p: LtProblem,
    g: Seq<u64>,
    m: u64,
    q: LtProblem,
    h: Seq<u64>,
    n: u64,
)
    requires
        g.len() == h.len(),
        blaslt_words(p, g, m) == blaslt_words(q, h, n),
    ensures
        p == q && g == h && m == n,
{
    let (x1, y1) = (batch_words(p, m), batch_words(q, n));
    let (x2, y2) = (p.d.words() + x1, q.d.words() + y1);
    let (x3, y3) = (p.c.words() + x2, q.c.words() + y2);
    let (x4, y4) = (p.b.words() + x3, q.b.words() + y3);
    let (v, w) = (op_words(p, g), op_words(q, h));
    lemma_split(v, w, p.a.words() + x4, q.a.words() + y4);
    assert(v[0] == w[0] && v[1] == w[1] && v[2] == w[2]);
    assert(v[3] == w[3] && v[4] == w[4] && v[5] == w[5]);
    lemma_matrix_once(p.a, q.a, x4, y4);
    lemma_matrix_once(p.b, q.b, x3, y3);
    lemma_matrix_once(p.c, q.c, x2, y2);
    lemma_matrix_once(p.d, q.d, x1, y1);
    assert(x1[0] == y1[0] && x1[1] == y1[1] && x1[2] == y1[2]);
    assert(x1[3] == y1[3] && x1[4] == y1[4] && x1[5] == y1[5]);
    lemma_algo_once(g, h);
}

// ---------------------------------------------------------------- A collective
/// One variable of a collective's environment, its name and its value as bytes.
pub struct VariableView {
    /// The name.
    pub name: Seq<u8>,
    /// The value; none for a variable that is not set.
    pub value: Option<Seq<u8>>,
}

/// What a variable says.
spec fn variable_view(v: (String, Option<String>)) -> VariableView {
    VariableView {
        name: encode_utf8(v.0@),
        value: match v.1 {
            Some(x) => Some(encode_utf8(x@)),
            None => None,
        },
    }
}

/// What a list of variables says.
pub closed spec fn env_view(env: Seq<(String, Option<String>)>) -> Seq<VariableView> {
    Seq::new(env.len(), |i: int| variable_view(env[i]))
}

/// The words of a variable: its name, and its value or that it is not set.
spec fn variable_words(v: VariableView) -> Seq<WordView> {
    seq![
        WordView::Text(v.name),
        match v.value {
            Some(x) => WordView::Text(x),
            None => WordView::Absent,
        },
    ]
}

/// `variable_words`, for the variables of a list.
spec fn each_variable() -> spec_fn(VariableView) -> Seq<WordView> {
    |v: VariableView| variable_words(v)
}

impl InWords for (String, Option<String>) {
    spec fn words(self) -> Seq<WordView> {
        variable_words(variable_view(self))
    }

    fn put(&self, k: &mut LaunchKey) {
        let ghost was = *k;
        k.put_text(self.0.as_str().as_bytes());
        match &self.1 {
            Some(x) => k.put_text(x.as_str().as_bytes()),
            None => k.put_absent(),
        }
        assert(k.said() =~= was.said() + self.words());
    }
}

/// What a [`CollCode`] says, with its lists as sequences.
pub struct CollCodeView {
    /// [`CollCode::op`].
    pub op: u8,
    /// [`CollCode::dtype`].
    pub dtype: u8,
    /// [`CollCode::world`].
    pub world: u32,
    /// [`CollCode::peers`].
    pub peers: Seq<u32>,
    /// [`CollCode::env`].
    pub env: Seq<VariableView>,
}

/// **The words of a collective**: op, dtype, world; then the peer count then each peer; the
/// environment's length then per variable its name and its value (`Absent` when unset).
pub closed spec fn coll_words(c: CollCodeView) -> Seq<WordView> {
    seq![WordView::Nat(c.op as u64), WordView::Nat(c.dtype as u64), WordView::Nat(c.world as u64)]
        + (listed(c.peers, each::<u32>()) + listed(c.env, each_variable()))
}

/// The lengths of a collective's lists can be words.
pub closed spec fn coll_words_fit(c: CollCodeView) -> bool {
    list_fits(c.peers) && list_fits(c.env)
}

/// **The key of a collective without its count** (the launch digest's key): `coll_words`.
#[must_use]
pub fn coll_code_key(c: &CollCode) -> (r: LaunchKey)
    ensures
        r.kind@ == COLL_CODE@,
        r.said() == coll_words(
            CollCodeView {
                op: c.op,
                dtype: c.dtype,
                world: c.world,
                peers: c.peers@,
                env: env_view(c.env@),
            },
        ),
{
    let mut k = LaunchKey::of_kind(COLL_CODE);
    k.put_nat(c.op as u64);
    k.put_nat(c.dtype as u64);
    k.put_nat(c.world as u64);
    put_list(&mut k, c.peers.as_slice());
    put_list(&mut k, c.env.as_slice());
    proof {
        let (f, g, v) = (each::<(String, Option<String>)>(), each_variable(), env_view(c.env@));
        assert forall|i: int| 0 <= i < c.env@.len() implies f(#[trigger] c.env@[i]) == g(v[i]) by {}
        lemma_joined_alike(c.env@, v, f, g);
        assert(k.said() =~= coll_words(
            CollCodeView { op: c.op, dtype: c.dtype, world: c.world, peers: c.peers@, env: v },
        ));
    }
    k
}

/// **Equal words are of one collective**: the same op, element type, world, peers and environment.
pub proof fn lemma_coll_words_once(a: CollCodeView, b: CollCodeView)
    requires
        coll_words_fit(a) && coll_words_fit(b),
        coll_words(a) == coll_words(b),
    ensures
        a == b,
{
    let head = |c: CollCodeView|
        seq![
            WordView::Nat(c.op as u64),
            WordView::Nat(c.dtype as u64),
            WordView::Nat(c.world as u64),
        ];
    let (f, g) = (each::<u32>(), each_variable());
    let (x, y) = (listed(a.env, g), listed(b.env, g));
    lemma_split(head(a), head(b), listed(a.peers, f) + x, listed(b.peers, f) + y);
    assert(head(a)[0] == head(b)[0] && head(a)[1] == head(b)[1] && head(a)[2] == head(b)[2]);
    lemma_numbers_delimited();
    lemma_listed_once(a.peers, b.peers, f, any(), x, y);
    assert(delimits(g, any())) by {
        reveal(delimits);
        assert forall|p: VariableView, q: VariableView, u: Seq<WordView>, v: Seq<WordView>|
            #![trigger g(p) + u, g(q) + v]
            g(p) + u == g(q) + v implies p == q && u == v by {
            lemma_split(variable_words(p), variable_words(q), u, v);
            let (s, t) = (variable_words(p), variable_words(q));
            assert(s[0] == t[0] && s[1] == t[1]);
        }
    }
    let none = Seq::<WordView>::empty();
    assert(x + none =~= x && y + none =~= y);
    lemma_listed_once(a.env, b.env, g, any(), none, none);
}

} // verus!
#[cfg(test)]
#[path = "key_tests.rs"]
pub(crate) mod tests;
