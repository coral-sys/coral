//! **The `family` lines as plain spans**: [`family_spans`] gives each `family` line of a parsed
//! manifest as a `(start, end)` pair inside the manifest's bytes, the form the family readers (such
//! as `lt_family` of `coral_backend_gpu`) take, so every binder and backend gets it from one place.
use vstd::prelude::*;

use crate::ParsedManifest;

verus! {

/// **The `family` lines of `m`** as `(start, end)` spans of `bytes`, in order, each inside `bytes`;
/// `None` when one is not.
pub fn family_spans(m: &ParsedManifest, bytes: &[u8]) -> (r: Option<Vec<(usize, usize)>>)
    ensures
        r matches Some(v) ==> {
            &&& v@.len() == m.family@.len()
            &&& forall|j: int|
                0 <= j < v@.len() ==> #[trigger] v@[j] == (m.family@[j].start, m.family@[j].end)
            &&& forall|j: int| 0 <= j < v@.len() ==> #[trigger] v@[j].0 <= v@[j].1 <= bytes@.len()
        },
        r is None ==> exists|j: int|
            0 <= j < m.family@.len() && !(#[trigger] m.family@[j].start <= m.family@[j].end
                <= bytes@.len()),
{
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < m.family.len()
        invariant
            i <= m.family@.len(),
            spans@.len() == i,
            forall|j: int|
                0 <= j < i ==> #[trigger] spans@[j] == (m.family@[j].start, m.family@[j].end),
            forall|j: int| 0 <= j < i ==> #[trigger] spans@[j].0 <= spans@[j].1 <= bytes@.len(),
        decreases m.family@.len() - i,
    {
        let f = m.family[i];
        if f.start > f.end || f.end > bytes.len() {
            return None;
        }
        spans.push((f.start, f.end));
        i += 1;
    }
    Some(spans)
}

} // verus!
