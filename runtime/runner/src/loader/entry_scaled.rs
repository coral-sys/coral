//! **The entry fact of a weight source with scales, against its source.** Files store the scales in
//! one form and a kernel reads them in another, which the source's number format names (its loaded
//! form). So verified startup makes the new scales once and puts them after the codes in the
//! weight's one host buffer. It checks that the fact's view reads codes and scales there in that
//! form, with the source's own columns and blocks ([`check_scaled`]). Then each element reads as
//! the source's does in its files, and is no number where the source's is none
//! (`lemma_scaled_lands`).
use crate::loader::entry::{ArrayLayout, EntryFactRefusal, ScaleLayout};
use crate::loader::entry_pairs::whole_pairs;
use crate::loader::model_weights::linked;
use crate::loader::same_words;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::AssertData;
use coral_plan_ir::model::{WeightScalesData, WeightSourceData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::text::same_text;
use coral_runtime_plugin::plugin::checkpoint::file::{stored_bytes, CheckpointFile};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use vstd::prelude::*;
use vstd::slice::slice_subrange;
#[cfg(verus_keep_ghost)]
use {
    crate::loader::{
        entry::{
            array_at, weight_buffer_bytes, leaf_named, leaf_value, lemma_reads_as,
            codec_matches_source, EntryState, CheckedCheckpoint,
        },
        entry_pairs::{
            lemma_image_element, lemma_pair_places, lemma_pairs_land, lemma_pairs_read, pair_fact,
            pair_read, pairs_ready, reads_pair, source_layout, scale_index_of, scales_there,
        },
        lemma_elements,
        model_weights::lemma_matrix,
        source_checked,
    },
    coral_runtime_plugin::plugin::checkpoint::served::{source_element, source_holds},
    coral_plan_ir::model::elements_of,
    coral_graph_ir::plugin::op::attr_words,
    coral_plan_ir::plugin::{
        codec::{lemma_scales_read, scales_same},
        library::codecs_of,
    },
    coral_runtime_plugin::plugin::checkpoint::file::stored,
    coral_spec::model::eval::Scalar,
    coral_spec::execution::memory::{byte_range, footprint, holds, BufferId},
};

verus! {

/// The parameters of the source's number format in its loaded form.
// verus-lint: allow(no-new-open-spec): one application of the codec list
pub open spec fn loaded_words<C: CodecList>(source: WeightSourceData) -> Seq<nat> {
    C::loaded_at(C::index_of(source.codec.id@) as int, attr_words(source.codec.attributes@))
}

/// **Layout `l` is that of the codes and scales that `fact` speaks of, and they are the source's.**
/// The codes have the width of the tensors at `at`. The columns, the blocks and the number of
/// scales in a row of blocks are those that the source names. The first scale lies right after the
/// last code. The codec `named` is the source's in its loaded form. The layout's scales mean what
/// the scales in the files do.
#[verifier::opaque]
pub open spec fn scaled_checked<F: CheckpointFormat, C: CodecList>(
    fact: AssertData,
    files: Seq<CheckpointFile<F>>,
    source: WeightSourceData,
    at: Seq<(usize, usize)>,
    named: RegisteredSpec,
    l: ArrayLayout,
) -> bool {
    &&& pair_fact(fact, l) && l.scales is Some && source_layout(source, source.scales->0, l)
        && l.scales->0.start == l.width * l.count
    &&& at.len() > 0 && l.width == files[at[0].0 as int].listing()[at[0].1 as int].elem_bytes
    &&& named.id@ == source.codec.id@ && attr_words(named.attributes@) == loaded_words::<C>(source)
    &&& scales_there::<F, C>(files, source, at, l, loaded_words::<C>(source))
}

/// Checks a fact about a source with scales `s` and gives its layout. `at` has the places of the
/// source's tensors: the codes' and then the scales'.
pub fn check_scaled<F: CheckpointFormat, C: CodecList>(
    fact: &AssertData,
    files: &[CheckpointFile<F>],
    source: &WeightSourceData,
    s: &WeightScalesData,
    at: &[(usize, usize)],
    table: &[RegisteredSpec],
) -> (r: Result<ArrayLayout, EntryFactRefusal>)
    requires
        source.scales == Some(*s),
    ensures
        r matches Ok(l) ==> l.codec < table@.len() && scaled_checked::<F, C>(
            *fact,
            files@,
            *source,
            at@,
            table@[l.codec as int],
            l,
        ),
{
    let n = source.tensors.len();
    // The codes' places and as many of the scales, in the order in which `check_weights` lists them
    // and `weight_buffer_bytes` takes them.
    if n == 0 || at.len() / 2 != n || at.len() - at.len() / 2 != n {
        return Err(EntryFactRefusal::NoSource);
    }
    let codec = match linked::<C>(&source.codec) {
        Some(c) => c,
        None => return Err(EntryFactRefusal::Codec),
    };
    let words = C::loaded_at_exec(codec, source.codec.attributes.as_slice());
    let scales = slice_subrange(at, n, at.len());
    assert(scales@ =~= at@.skip(n as int));
    let (bytes, width) = match made_scales::<F, C>(codec, source, words.as_slice(), files, scales) {
        Some(x) => x,
        None => return Err(EntryFactRefusal::Size),
    };
    let l = match whole_pairs(fact, bytes) {
        Some(l) => l,
        None => return Err(EntryFactRefusal::View),
    };
    let x = match &l.scales {
        Some(x) => x,
        None => return Err(EntryFactRefusal::View),
    };
    if x.width != width {
        return Err(EntryFactRefusal::Codec);
    }
    check_layout(source, s, &l, x)?;
    let (f, t) = at[0];
    if f >= files.len() || t >= files[f].count() || l.width != files[f].entry(t).elem_bytes {
        return Err(EntryFactRefusal::Size);
    }
    if l.codec >= table.len() as u64 {
        return Err(EntryFactRefusal::Codec);
    }
    let named = &table[l.codec as usize];
    if !same_text(named.id.as_str(), source.codec.id.as_str()) || !same_words(
        named.attributes.as_slice(),
        words.as_slice(),
    ) {
        return Err(EntryFactRefusal::Codec);
    }
    proof {
        assert(at@[0] == (f, t));
        reveal(scales_there);
        reveal(scaled_checked);
    }
    Ok(l)
}

/// Checks that the numbers of the view are the source's.
fn check_layout(
    source: &WeightSourceData,
    s: &WeightScalesData,
    l: &ArrayLayout,
    x: &ScaleLayout,
) -> (r: Result<(), EntryFactRefusal>)
    requires
        l.scales == Some(*x),
    ensures
        r is Ok ==> source_layout(*source, *s, *l) && x.start == l.width * l.count,
{
    let n = source.tensors.len();
    if s.tensors.len() != n || x.block.0 != s.block_rows || x.block.1 != s.block_cols {
        return Err(EntryFactRefusal::Blocks);
    }
    let mut count: u64 = 0;
    let mut p: usize = 0;
    while p < n
        invariant
            p <= n,
            n == source.tensors@.len() && n == s.tensors@.len(),
            count == elements_of(source.tensors@.take(p as int)),
            forall|q: int| 0 <= q < p ==> (#[trigger] source.tensors@[q]).shape@[1] == x.cols,
            forall|q: int| 0 <= q < p ==> (#[trigger] s.tensors@[q]).shape@[1] == x.across,
        decreases n - p,
    {
        let (codes, scales) = (source.tensors[p].shape.as_slice(), s.tensors[p].shape.as_slice());
        assert(codes@ == source.tensors@[p as int].shape@ && scales@
            == s.tensors@[p as int].shape@);
        if codes.len() != 2 || scales.len() != 2 || codes[1] != x.cols || scales[1] != x.across {
            return Err(EntryFactRefusal::Blocks);
        }
        proof {
            lemma_elements(codes@);
            lemma_matrix(codes@);
            assert(source.tensors@.take(p + 1).drop_last() =~= source.tensors@.take(p as int));
        }
        count =
        match codes[0].checked_mul(codes[1]) {
            Some(one) => match count.checked_add(one) {
                Some(count) => count,
                None => return Err(EntryFactRefusal::Size),
            },
            None => return Err(EntryFactRefusal::Size),
        };
        p += 1;
    }
    assert(source.tensors@.take(p as int) =~= source.tensors@);
    proof {
        reveal(source_layout);
    }
    if count != l.count {
        return Err(EntryFactRefusal::Size);
    }
    match l.width.checked_mul(l.count) {
        Some(start) if start == x.start => Ok(()),
        _ => Err(EntryFactRefusal::Blocks),
    }
}

/// The scales at `at` in the loaded form `words` of the source's codec, which is entry `codec` of
/// the list, and the width of one scale in bytes.
fn made_scales<F: CheckpointFormat, C: CodecList>(
    codec: usize,
    source: &WeightSourceData,
    words: &[u64],
    files: &[CheckpointFile<F>],
    at: &[(usize, usize)],
) -> (r: Option<(Vec<u8>, u64)>)
    requires
        codec < C::len() && codec == C::index_of(source.codec.id@),
        attr_words(words@) == loaded_words::<C>(*source),
    ensures
        r matches Some((v, m)) ==> scales_same(
            stored(files@, at@),
            v@,
            C::cells_at(codec as int, attr_words(source.codec.attributes@))[1],
            m as nat,
            reads_pair::<C>(*source, attr_words(source.codec.attributes@)),
            reads_pair::<C>(*source, loaded_words::<C>(*source)),
        ),
{
    let from = source.codec.attributes.as_slice();
    let raw = stored_bytes(files, at)?;
    let cells = C::cells_at_exec(codec, words);
    if cells.len() != 2 {
        return None;
    }
    if same_words(from, words) {
        // The files already have the loaded form.
        #[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
        if cells[1] == 0 || raw.len() as u64 % cells[1] != 0 {
            return None;
        }
        proof {
            reveal(scales_same);
            assert(attr_words(cells@)[1] == cells@[1]);
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(
                raw@.len() as int,
                cells@[1] as int,
            );
        }
        return Some((raw, cells[1]));
    }
    let made = C::loaded_scales_at(codec, from, raw.as_slice())?;
    proof {
        let (w0, w1) = (attr_words(from@), attr_words(words@));
        let i = codec as int;
        assert(attr_words(cells@)[1] == cells@[1]);
        lemma_scales_read(
            (raw@, made@, C::cells_at(i, w0)[1], C::cells_at(i, w1)[1]),
            |c: Seq<u8>, s: Seq<u8>| C::decode_at(i, w0, 0, seq![c, s]),
            |c: Seq<u8>, s: Seq<u8>| C::decode_at(i, w1, 0, seq![c, s]),
            reads_pair::<C>(*source, w0),
            reads_pair::<C>(*source, w1),
        );
    }
    Some((made, cells[1]))
}

/// **Entry fact `i`, of a source with scales, holds** where its buffer has the weight's bytes, and
/// it reads only those bytes.
pub proof fn lemma_scaled_lands<F: CheckpointFormat, C: CodecList>(
    x: EntryState,
    fact: AssertData,
    k: CheckedCheckpoint<F>,
    i: int,
)
    requires
        ({
            let (r, l) = (k.found[i].0 as int, k.found[i].1);
            let (source, at) = (k.model.weights@[r], k.at.of(r));
            &&& source.scales is Some && source_checked::<F, C>(k.files, source, at)
                && source_holds::<F, C>(k.files, source, leaf_value(x, fact, l))
            &&& l.codec < k.table.len() && scaled_checked::<F, C>(
                fact,
                k.files,
                source,
                at,
                k.table[l.codec as int],
                l,
            )
            &&& leaf_named(x, fact, l) && x.args.base.contains_key(BufferId(l.buffer as nat))
            &&& array_at(
                x.m,
                x.args.base[BufferId(l.buffer as nat)],
                weight_buffer_bytes(k.files, at, l),
            )
        }),
    ensures
        holds(codecs_of::<C>(k.table), x.m, x.args, x.names, fact.den(), x.env),
        footprint(x.m, x.args, fact.den()).subset_of(
            byte_range(k.base_of(x.args, i), k.bytes_of(i)),
        ),
{
    let (r, l, cx) = (k.found[i].0 as int, k.found[i].1, codecs_of::<C>(k.table));
    let (source, at) = (k.model.weights@[r], k.at.of(r));
    let (s, bytes, v) = (
        source.scales->0,
        weight_buffer_bytes(k.files, at, l),
        leaf_value(x, fact, l),
    );
    let (idx, named) = (C::index_of(source.codec.id@) as int, k.table[l.codec as int]);
    reveal(scaled_checked);
    reveal(source_checked);
    assert(source.tensors@.len() > 0 && v.len() == l.count) by {
        reveal(source_layout);
        reveal(source_holds);
    }
    lemma_pair_places::<F, C>(k.files, source, s, at, 0);
    let plain = WeightSourceData { codec: named, ..source };
    lemma_reads_as::<C>(k.table, l.codec, plain);
    assert forall|e: int| 0 <= e < l.count implies {
        &&& #[trigger] pair_read(cx, l, bytes, e) == Scalar::Finite(v[e])
        &&& l.width * e + l.width <= bytes.len() && 0 <= scale_index_of(l, e)
        &&& l.scales->0.start + l.scales->0.width * scale_index_of(l, e) + l.scales->0.width
            <= bytes.len()
    } by {
        lemma_image_element::<F, C>(k.files, source, s, at, l, loaded_words::<C>(source), e);
        assert(source_element::<F, C>(k.files, source, e) == Scalar::Finite(v[e])) by {
            reveal(source_holds);
        }
        reveal(codec_matches_source);
    }
    assert(pairs_ready(cx, x, fact, l, bytes)) by {
        reveal(pairs_ready);
        reveal(leaf_named);
    }
    lemma_pairs_land(cx, x, fact, l, bytes);
    lemma_pairs_read(cx, x, fact, l, bytes);
}

} // verus!
