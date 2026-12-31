//! **What a start knows of every build whose manifest it opens** ([`builds_of`]): what the files
//! say of it and the digest of its launch, both from the manifest and the table of its structs,
//! without the object. So it knows them too of a build that no plan launches by its own name.
use super::rows::{row_of, BuildSaid};
#[cfg(verus_keep_ghost)]
use super::rows::row_said;
use super::{bytes_of, table_at};
#[cfg(verus_keep_ghost)]
use super::{seen, table_named, word};
use crate::table::build_digest;
#[cfg(verus_keep_ghost)]
use crate::table::digest_said;
use coral_kernel_manifest::parse_manifest;
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::spec_parse;
use coral_runtime_plugin::plugin::pinned::NamedBytes;
use vstd::prelude::*;

verus! {

/// What a build's files say of it, and the digest of its launch.
#[derive(Clone, Debug)]
pub struct BuildFacts {
    /// What the files say.
    pub said: BuildSaid,
    /// The digest.
    pub digest: [u8; 32],
}

/// `f` is what manifest `m` says, with the table of its structs from `tables`, where the library
/// takes the words of a product for multiples of `takes`.
spec fn is_facts_of(
    f: BuildFacts,
    m: NamedBytes,
    tables: Seq<NamedBytes>,
    takes: [u64; 6],
) -> bool {
    spec_parse(m.1@) matches Ok(p) && exists|table: Option<Seq<u8>>| #[trigger]
        table_named(tables, word(m.1@, p.entry), table) && row_said(f.said, m.1@, table, takes)
            && digest_said(m.1@, table, f.digest@)
}

/// Some manifest of `ms` says `f`.
spec fn is_said(
    f: BuildFacts,
    ms: Seq<NamedBytes>,
    tables: Seq<NamedBytes>,
    takes: [u64; 6],
) -> bool {
    exists|j: int| 0 <= j < ms.len() && is_facts_of(f, #[trigger] ms[j], tables, takes)
}

/// Each of `fs` is what a manifest of `ms` says.
pub closed spec fn facts_pinned(
    fs: Seq<BuildFacts>,
    ms: Seq<NamedBytes>,
    tables: Seq<NamedBytes>,
    takes: [u64; 6],
) -> bool {
    forall|i: int| 0 <= i < fs.len() ==> is_said(#[trigger] fs[i], ms, tables, takes)
}

/// The facts of one manifest; `None` when it does not say them, as that of a collective.
#[allow(clippy::manual_map, reason = "Verus has no specification for Option::map with a closure")]
fn facts_of(m: &NamedBytes, tables: &[NamedBytes], takes: &[u64; 6]) -> (r: Option<BuildFacts>)
    ensures
        r matches Some(f) ==> is_facts_of(f, *m, tables@, *takes),
{
    let bytes = m.1.as_slice();
    let Ok(p) = parse_manifest(bytes) else {
        return None;
    };
    let entry = bytes_of(bytes, p.entry)?;
    let table = match table_at(tables, entry.as_slice()) {
        Some(j) => Some(tables[j].1.as_slice()),
        None => None,
    };
    assert(table_named(tables@, word(bytes@, p.entry), seen(table)));
    let Ok(said) = row_of(bytes, table, takes) else {
        return None;
    };
    let digest = build_digest(bytes, table)?;
    let f = BuildFacts { said, digest };
    proof {
        let t = seen(table);
        assert(row_said(f.said, m.1@, t, *takes));
        assert(digest_said(m.1@, t, f.digest@));
        assert(table_named(tables@, word(m.1@, p@.entry), t));
        assert(is_facts_of(f, *m, tables@, *takes));
    }
    Some(f)
}

/// **What the manifests `ms` say of their builds**, appended to `out`. A manifest that does not say
/// all that a contract reads of a build is left out: a plan that reaches its build is then refused
/// by the build's name.
pub fn builds_of(ms: &[NamedBytes], tables: &[NamedBytes], takes: &[u64; 6]) -> (r: Vec<BuildFacts>)
    ensures
        facts_pinned(r@, ms@, tables@, *takes),
{
    let mut out: Vec<BuildFacts> = Vec::new();
    let mut i: usize = 0;
    while i < ms.len()
        invariant
            i <= ms@.len(),
            facts_pinned(out@, ms@, tables@, *takes),
        decreases ms@.len() - i,
    {
        if let Some(f) = facts_of(&ms[i], tables, takes) {
            assert(is_said(f, ms@, tables@, *takes)) by {
                assert(is_facts_of(f, ms@[i as int], tables@, *takes));
            }
            out.push(f);
        }
        i += 1;
    }
    out
}

/// Facts of the manifests `ma`, then of `mb`, are facts of both lists.
pub proof fn lemma_facts_joined(
    a: Seq<BuildFacts>,
    b: Seq<BuildFacts>,
    ma: Seq<NamedBytes>,
    mb: Seq<NamedBytes>,
    tables: Seq<NamedBytes>,
    takes: [u64; 6],
)
    requires
        facts_pinned(a, ma, tables, takes) && facts_pinned(b, mb, tables, takes),
    ensures
        facts_pinned(a + b, ma + mb, tables, takes),
{
    let (fs, ms) = (a + b, ma + mb);
    assert forall|i: int| 0 <= i < fs.len() implies is_said(
        #[trigger] fs[i],
        ms,
        tables,
        takes,
    ) by {
        if i < a.len() {
            assert(fs[i] == a[i]);
            let j = choose|j: int|
                0 <= j < ma.len() && is_facts_of(a[i], #[trigger] ma[j], tables, takes);
            assert(ms[j] == ma[j]);
        } else {
            let k = i - a.len();
            assert(fs[i] == b[k]);
            let j = choose|j: int|
                0 <= j < mb.len() && is_facts_of(b[k], #[trigger] mb[j], tables, takes);
            assert(ms[ma.len() + j] == mb[j]);
        }
    }
}

} // verus!
