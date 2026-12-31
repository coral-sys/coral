//! That the words which were built are well formed and say what the source's words say, in a slice
//! and at the source.
#[cfg(verus_keep_ghost)]
use super::{
    atoms_den, maps_slice, maps_source, names_paired, vars_slice, vars_source, vf_of,
    word_map_as_nat, word_maps_as_nat, words_of,
};
use coral_plan_ir::data::*;
use coral_spec::execution::memory::*;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reindex_alias_x::*;
use crate::reindex_words::*;
use super::{AliasView, Built, NameMaps, WordMap};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The slice half of `words_wf`.
pub(super) proof fn lemma_wf_slice(
    va: ViewData,
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x: (Seq<WordMap>, Seq<WordMap>),
    np: nat,
)
    requires
        maps_slice(va, sig, at, x.0, x.1),
        vars_slice(va, sig, at, np),
    ensures
        ({
            &&& forall|i: int|
                0 <= i < atoms_den(at).len() ==> kind_ok((#[trigger] atoms_den(at)[i]).kind)
                    && vars_in(atoms_den(at)[i].index, va.den().rank, np)
            &&& forall|k: int|
                0 <= k < va.den().bounds.len() ==> vars_in(
                    #[trigger] va.den().bounds[k],
                    va.den().rank,
                    np,
                )
            &&& forall|k: int|
                0 <= k < sig_den(sig).len() ==> vars_in(
                    #[trigger] sig_den(sig)[k],
                    va.den().rank,
                    np,
                )
            &&& word_maps_as_nat(x.0).len() == va.den().guards.len()
            &&& forall|i: int|
                0 <= i < va.den().guards.len() ==> vars_in(
                    (#[trigger] va.den().guards[i]).linear,
                    va.den().rank,
                    np,
                ) && maps_ok(
                    va.den().guards[i],
                    atoms_den(at),
                    word_maps_as_nat(x.0)[i].atom_index,
                    sig_den(sig),
                    true,
                )
            &&& word_maps_as_nat(x.1).len() == va.den().cells.len()
            &&& forall|k: int|
                0 <= k < va.den().cells.len() ==> vars_in(
                    (#[trigger] va.den().cells[k]).offset.linear,
                    va.den().rank,
                    np,
                ) && maps_ok(
                    va.den().cells[k].offset,
                    atoms_den(at),
                    word_maps_as_nat(x.1)[k].atom_index,
                    sig_den(sig),
                    true,
                )
            &&& vars_in(va.den().lane, va.den().rank, np)
        }),
{
    reveal(maps_slice);
    reveal(vars_slice);
    reveal(ViewData::den);
    reveal(sig_den);
    let vad = va.den();

    let sd = sig_den(sig);

    let ad = atoms_den(at);
    assert forall|i: int| 0 <= i < ad.len() implies kind_ok((#[trigger] ad[i]).kind) && vars_in(
        ad[i].index,
        vad.rank,
        np,
    ) by {
        assert(ad[i] == at[i].den());
    }
    assert forall|k: int| 0 <= k < vad.bounds.len() implies vars_in(
        #[trigger] vad.bounds[k],
        vad.rank,
        np,
    ) by {
        assert(vad.bounds[k] == va.bounds@[k].den());
    }
    assert forall|k: int| 0 <= k < sd.len() implies vars_in(#[trigger] sd[k], vad.rank, np) by {
        assert(sd[k] == sig[k].den());
    }
    assert forall|i: int| 0 <= i < vad.guards.len() implies vars_in(
        (#[trigger] vad.guards[i]).linear,
        vad.rank,
        np,
    ) && maps_ok(vad.guards[i], ad, word_maps_as_nat(x.0)[i].atom_index, sd, true) by {
        assert(vad.guards[i] == va.guards@[i].den());
        assert(word_maps_as_nat(x.0)[i].atom_index == word_map_as_nat(x.0[i]@));
    }
    assert forall|k: int| 0 <= k < vad.cells.len() implies vars_in(
        (#[trigger] vad.cells[k]).offset.linear,
        vad.rank,
        np,
    ) && maps_ok(vad.cells[k].offset, ad, word_maps_as_nat(x.1)[k].atom_index, sd, true) by {
        assert(vad.cells[k] == va.cells@[k].den());
        assert(word_maps_as_nat(x.1)[k].atom_index == word_map_as_nat(x.1[k]@));
    }
}

/// The source half of `words_wf`.
pub(super) proof fn lemma_wf_source(
    vb: ViewData,
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x: (Seq<WordMap>, Seq<WordMap>),
    vf: AliasView,
    np: nat,
)
    requires
        maps_source(vb, sig, at, x, vf),
        vars_source(vb, np),
    ensures
        ({
            &&& forall|k: int|
                0 <= k < vb.den().bounds.len() ==> vars_in(
                    #[trigger] vb.den().bounds[k],
                    vb.den().rank,
                    np,
                )
            &&& word_maps_as_nat(x.1).len() == vb.den().guards.len() && vf.1.len()
                == vb.den().guards.len() && vf.3.len() == at.len()
            &&& forall|i: int|
                0 <= i < vb.den().guards.len() ==> vars_in(
                    (#[trigger] vb.den().guards[i]).linear,
                    vb.den().rank,
                    np,
                ) && links_ok(
                    vb.den().guards[i],
                    atoms_den(at),
                    word_maps_as_nat(x.1)[i].atom_index,
                    vf.1[i].aliases,
                    sig_den(sig),
                    (vf.2, vf.3),
                ) && forall|k: int|
                    0 <= k < vb.den().guards[i].words.len() ==> vars_in(
                        (#[trigger] vb.den().guards[i].words[k]).1.index,
                        vb.den().rank,
                        np,
                    )
            &&& word_maps_as_nat(x.0).len() == vb.den().cells.len() && vf.0.len()
                == vb.den().cells.len()
            &&& forall|k: int|
                0 <= k < vb.den().cells.len() ==> {
                    &&& vars_in((#[trigger] vb.den().cells[k]).offset.linear, vb.den().rank, np)
                    &&& links_ok(
                        vb.den().cells[k].offset,
                        atoms_den(at),
                        word_maps_as_nat(x.0)[k].atom_index,
                        vf.0[k].aliases,
                        sig_den(sig),
                        (vf.2, vf.3),
                    )
                    &&& forall|i: int|
                        0 <= i < vb.den().cells[k].offset.words.len() ==> vars_in(
                            (#[trigger] vb.den().cells[k].offset.words[i]).1.index,
                            vb.den().rank,
                            np,
                        )
                }
            &&& vars_in(vb.den().lane, vb.den().rank, np)
        }),
{
    reveal(maps_source);
    reveal(vars_source);
    reveal(ViewData::den);
    let vbd = vb.den();

    let sd = sig_den(sig);

    let ad = atoms_den(at);
    assert forall|k: int| 0 <= k < vbd.bounds.len() implies vars_in(
        #[trigger] vbd.bounds[k],
        vbd.rank,
        np,
    ) by {
        assert(vbd.bounds[k] == vb.bounds@[k].den());
    }
    assert forall|i: int| 0 <= i < vbd.guards.len() implies vars_in(
        (#[trigger] vbd.guards[i]).linear,
        vbd.rank,
        np,
    ) && links_ok(
        vbd.guards[i],
        ad,
        word_maps_as_nat(x.1)[i].atom_index,
        vf.1[i].aliases,
        sd,
        (vf.2, vf.3),
    ) && forall|k: int|
        0 <= k < vbd.guards[i].words.len() ==> vars_in(
            (#[trigger] vbd.guards[i].words[k]).1.index,
            vbd.rank,
            np,
        ) by {
        assert(vbd.guards[i] == vb.guards@[i].den());
        assert(word_maps_as_nat(x.1)[i].atom_index == word_map_as_nat(x.1[i]@));
        assert forall|k: int| 0 <= k < vbd.guards[i].words.len() implies vars_in(
            (#[trigger] vbd.guards[i].words[k]).1.index,
            vbd.rank,
            np,
        ) by {
            assert(vbd.guards[i].words[k] == (
                vb.guards@[i].words@[k].0 as int,
                vb.guards@[i].words@[k].1.den(),
            ));
        }
    }
    assert forall|k: int| 0 <= k < vbd.cells.len() implies {
        &&& vars_in((#[trigger] vbd.cells[k]).offset.linear, vbd.rank, np)
        &&& links_ok(
            vbd.cells[k].offset,
            ad,
            word_maps_as_nat(x.0)[k].atom_index,
            vf.0[k].aliases,
            sd,
            (vf.2, vf.3),
        )
        &&& forall|i: int|
            0 <= i < vbd.cells[k].offset.words.len() ==> vars_in(
                (#[trigger] vbd.cells[k].offset.words[i]).1.index,
                vbd.rank,
                np,
            )
    } by {
        assert(vbd.cells[k] == vb.cells@[k].den());
        assert(word_maps_as_nat(x.0)[k].atom_index == word_map_as_nat(x.0[k]@));
        assert forall|i: int| 0 <= i < vbd.cells[k].offset.words.len() implies vars_in(
            (#[trigger] vbd.cells[k].offset.words[i]).1.index,
            vbd.rank,
            np,
        ) by {
            assert(vbd.cells[k].offset.words[i] == (
                vb.cells@[k].offset.words@[i].0 as int,
                vb.cells@[k].offset.words@[i].1.den(),
            ));
        }
    }
}

/// The computed checks give `words_wf`.
pub(super) proof fn lemma_wf_intro(
    vs: (ViewData, ViewData),
    ts: (TargetData, TargetData),
    sig: Seq<LinearData>,
    b: Built,
    x: NameMaps,
    fs: Seq<MemAssert>,
    np: nat,
)
    requires
        vs.0.bounds@.len() == vs.0.rank,
        vs.1.bounds@.len() == vs.1.rank,
        sig.len() == vs.1.rank,
        maps_slice(vs.0, sig, b.atoms@, b.slice_guard_maps@, b.cell_maps@),
        maps_source(vs.1, sig, b.atoms@, (b.cell_maps@, b.source_guard_maps@), vf_of(b, fs)),
        vars_slice(vs.0, sig, b.atoms@, np),
        vars_source(vs.1, np),
        names_paired(ts, x, b, (sig, fs), (vs.0.rank as nat, vs.1.rank as nat, np)),
    ensures
        words_wf(words_of(vs, ts, sig, b, x, fs, np)),
{
    let va = vs.0;
    let vb = vs.1;
    let at = b.atoms@;
    let vf = vf_of(b, fs);
    lemma_wf_slice(va, sig, at, (b.slice_guard_maps@, b.cell_maps@), np);
    lemma_wf_source(vb, sig, at, (b.cell_maps@, b.source_guard_maps@), vf, np);
    reveal(names_paired);
    reveal(words_wf);
    let vad = va.den();

    let vbd = vb.den();

    let sd = sig_den(sig);

    let ad = atoms_den(at);
    assert(vad.rank == va.rank && vbd.rank == vb.rank && vad.bounds.len() == va.bounds@.len()
        && vbd.bounds.len() == vb.bounds@.len() && sd.len() == sig.len()) by {
        reveal(ViewData::den);
        reveal(sig_den);
    }
    let cx = word_maps_as_nat(b.cell_maps@);
    assert(vad.cells.len() == vbd.cells.len());
    assert forall|k: int| 0 <= k < vad.cells.len() implies {
        &&& vars_in((#[trigger] vad.cells[k]).offset.linear, vad.rank, np)
        &&& vars_in(vbd.cells[k].offset.linear, vbd.rank, np)
        &&& maps_ok(vad.cells[k].offset, ad, cx[k].atom_index, sd, true)
        &&& links_ok(vbd.cells[k].offset, ad, cx[k].atom_index, vf.0[k].aliases, sd, (vf.2, vf.3))
        &&& cx[k] == cx[k]
        &&& forall|i: int|
            0 <= i < vbd.cells[k].offset.words.len() ==> vars_in(
                (#[trigger] vbd.cells[k].offset.words[i]).1.index,
                vbd.rank,
                np,
            )
    } by {
        assert(vars_in(vbd.cells[k].offset.linear, vbd.rank, np));
    }
}

/// The frame's parameters have values at every argument that fits it.
pub proof fn lemma_frame_known(f: FrameData)
    ensures
        forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> params_known(args, f.params@.len() as nat),
{
    reveal(FrameData::den);
    reveal(args_frame);
    reveal(params_known);
    assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies params_known(
        args,
        f.params@.len() as nat,
    ) by {
        assert forall|p: nat| p < f.params@.len() implies #[trigger] args.ints.contains_key(
            ParamId(p),
        ) by {
            assert(f.den().params.contains_key(ParamId(p)));
        }
    }
}

/// A view's rank, denoted.
pub proof fn lemma_view_rank(v: ViewData)
    ensures
        v.den().rank == v.rank as nat,
{
    reveal(ViewData::den);
}

/// The checked bounds give `atoms_bounded`.
pub(super) proof fn lemma_bounded(
    va: ViewData,
    at: Seq<WordData>,
    lims: Seq<u64>,
    f: FrameData,
    w: WordReindex,
)
    requires
        lims_hold(va.den(), at, lims, f.den()),
        lims.len() == at.len(),
        w.slice_view == va.den(),
        w.atoms == atoms_den(at),
        w.lim == lims_of(lims),
    ensures
        forall|args: Args| #[trigger] args_frame(args, f.den()) ==> atoms_bounded(args, w),
{
    reveal(lims_hold);
    reveal(atoms_bounded);
    reveal(atoms_within);
    assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies atoms_bounded(
        args,
        w,
    ) by {
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, w.slice_view.rank, w.slice_view.bounds) implies atoms_within(
            args,
            pt,
            w,
        ) by {
            assert forall|j: int|
                #![trigger w.lim[j]]
                0 <= j < w.atoms.len() && 0 < w.lim[j] implies 0 <= lv(args, pt, w.atoms[j].index)
                < w.lim[j] by {
                assert(w.atoms[j] == at[j].den());
                assert(w.lim[j] == lims[j] as int);
                assert(lims[j] > 0);
            }
        }
    }
}

} // verus!
