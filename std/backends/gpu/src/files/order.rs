//! **The order of a kernel's tensor maps is the order of the arguments that they are made from**
//! (`lemma_maps_in_order`), for a kernel that its manifest describes (`kernel_is`).
#[cfg(verus_keep_ghost)]
use super::params::{all_params_said, lemma_no_box};
#[cfg(verus_keep_ghost)]
use super::{args_from, args_said, kernel_is, table_named, word, KernelFile};
#[cfg(verus_keep_ghost)]
use crate::layout::args::{
    args_ask,
    boxes::{lemma_box_of_run, lemma_param_of, maps_before, maps_whole},
    rows_ask, ParamSays,
};
#[cfg(verus_keep_ghost)]
use crate::layout::maps::{all_without_maps, lemma_maps_counted, KernelLinesView};
#[cfg(verus_keep_ghost)]
use crate::layout::{layout_view, lemma_view_of, maps_in};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::slot_asks::boxes_to;
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::spec_parse;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::pinned::NamedBytes;
use vstd::prelude::*;

verus! {

/// **The argument that a tensor map is made from takes that map's box**, for a kernel that a
/// manifest describes. Let run `i` of the `q`-th parameter passed by value hold a map. Then its
/// argument `s` takes a box, and as many arguments before `s` take one as the kernel has maps
/// before this one. The plan's check matches the two lists by this order alone.
pub proof fn lemma_maps_in_order(
    k: KernelFile,
    manifest: NamedBytes,
    tables: Seq<NamedBytes>,
    q: int,
    i: int,
) -> (s: int)
    requires
        kernel_is(k, manifest, tables),
        0 <= q < k.by_value@.len() && 0 <= i < k.by_value@[q].fields.spans@.len()
            && k.by_value@[q].fields.spans@[i].run is Map,
    ensures
        0 <= s < k.slots@.len() && k.slots@[s].kind is Box,
        maps_in(k.by_value@[q].fields.spans@, i) < k.by_value@[q].maps@.len(),
        boxes_to(k.slots@, s) == maps_before(layout_view(k.by_value@), q) + maps_in(
            k.by_value@[q].fields.spans@,
            i,
        ),
{
    reveal(args_said);
    reveal(maps_whole);
    let b = manifest.1@;
    let m = spec_parse(b)->Ok_0;
    let table = choose|table: Option<Seq<u8>>| #[trigger]
        table_named(tables, word(b, m.entry), table) && args_said(k, b, m, table);
    let says = choose|says: Seq<ParamSays>|
        (k.unread is None ==> all_params_said(b, m.params, m.abis, table, says))
            && #[trigger] args_from(k, b, m, says);
    let (l, sizes, n) = (layout_view(k.by_value@), k.abi_sizes@, says.len() as int);
    lemma_view_of(k.by_value@);
    lemma_no_box(b, m.params, m.abis, table, says);
    assert forall|j: int| 0 <= j < l.len() implies (#[trigger] l[j]).maps.len() == maps_in(
        l[j].spans,
        l[j].spans.len() as int,
    ) by {
        lemma_maps_counted(
            KernelLinesView { b, family: m.family, params: m.params, says },
            k.by_value@[j],
        );
    }
    lemma_maps_counted(
        KernelLinesView { b, family: m.family, params: m.params, says },
        k.by_value@[q],
    );
    assert(all_without_maps(l)[q].spans == l[q].spans);
    let p = lemma_param_of(says, sizes, q, n);
    let _ = lemma_box_of_run(says, sizes, l, p, i);
    (args_ask(says, p).len() + rows_ask(l[q].spans, i).len()) as int
}

} // verus!
