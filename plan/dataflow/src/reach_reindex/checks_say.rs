//! **What the checks of a reindex piece say** of its two views and targets, in the specs' words.
use super::*;

verus! {

/// The computed checks' facts, on the denotations.
proof fn lemma_check_shape(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    tb: &TargetData,
    rx: &ReindexData,
    np: u64,
    f: &FrameData,
)
    requires
        np as int == f.params@.len(),
        va.bounds@.len() == va.rank,
        vb.bounds@.len() == vb.rank,
        rx.sig@.len() == vb.rank,
        va.codec == vb.codec,
        forall|k: int|
            0 <= k < va.bounds@.len() ==> vars_in(
                (#[trigger] va.bounds@[k]).den(),
                va.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < vb.bounds@.len() ==> vars_in(
                (#[trigger] vb.bounds@[k]).den(),
                vb.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < rx.sig@.len() ==> vars_in(
                (#[trigger] rx.sig@[k]).den(),
                va.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < va.guards@.len() ==> (#[trigger] va.guards@[k]).den().words.len() == 0
                && vars_in(va.guards@[k].den().linear, va.rank as nat, np as nat),
        forall|k: int|
            0 <= k < vb.guards@.len() ==> (#[trigger] vb.guards@[k]).den().words.len() == 0
                && vars_in(vb.guards@[k].den().linear, vb.rank as nat, np as nat),
        vars_in(va.lane.den(), va.rank as nat, np as nat),
        vars_in(vb.lane.den(), vb.rank as nat, np as nat),
        same_after_substitution(va.lane.den(), vb.lane.den(), sig_den(rx.sig@)),
        va.cells@.len() == vb.cells@.len(),
        forall|k: int|
            0 <= k < va.cells@.len() ==> {
                &&& (#[trigger] va.cells@[k]).den().offset.words.len() == 0
                &&& vb.cells@[k].den().offset.words.len() == 0
                &&& va.cells@[k].den().dtype == vb.cells@[k].den().dtype
                &&& vars_in(va.cells@[k].den().offset.linear, va.rank as nat, np as nat)
                &&& vars_in(vb.cells@[k].den().offset.linear, vb.rank as nat, np as nat)
                &&& addr_eq(
                    f.den(),
                    va.cells@[k].den(),
                    vb.cells@[k].den(),
                    sig_den(rx.sig@),
                    np as nat,
                )
            },
        target_loads_no_word(ta.den()) && target_loads_no_word(tb.den()) && ta.den().node
            == tb.den().node,
        vars_in(ta.den().group.linear, va.rank as nat, np as nat) && vars_in(
            ta.den().index.linear,
            va.rank as nat,
            np as nat,
        ) && vars_in(ta.den().element.linear, va.rank as nat, np as nat),
        vars_in(tb.den().group.linear, vb.rank as nat, np as nat) && vars_in(
            tb.den().index.linear,
            vb.rank as nat,
            np as nat,
        ) && vars_in(tb.den().element.linear, vb.rank as nat, np as nat),
        same_after_substitution(ta.den().group.linear, tb.den().group.linear, sig_den(rx.sig@))
            && same_after_substitution(
            ta.den().index.linear,
            tb.den().index.linear,
            sig_den(rx.sig@),
        ) && same_after_substitution(
            ta.den().element.linear,
            tb.den().element.linear,
            sig_den(rx.sig@),
        ),
        reindex_needed(va.den(), f.params@, vb.den(), sig_den(rx.sig@), rx.hints@),
        rx.hints@.len() == 2 * vb.rank + vb.guards@.len(),
    ensures
        reindex_shape(va.den(), ta.den(), vb.den(), tb.den(), sig_den(rx.sig@), np as nat),
{
    reveal(ViewData::den);
    reveal(reindex_shape);
    reveal(sig_den);
    reveal(view_free);
    let (vad, vbd, sd) = (va.den(), vb.den(), sig_den(rx.sig@));
    let hs = rx.hints@;
    assert forall|k: int| 0 <= k < vad.cells.len() implies (#[trigger] vad.cells[k]).dtype
        == vbd.cells[k].dtype by {
        assert(vad.cells[k] == va.cells@[k].den());
        assert(vbd.cells[k] == vb.cells@[k].den());
    }
    assert(view_free(vad)) by {
        assert forall|k: int| 0 <= k < vad.guards.len() implies (
        #[trigger] vad.guards[k]).words.len() == 0 by {
            assert(vad.guards[k] == va.guards@[k].den());
        }
        assert forall|k: int| 0 <= k < vad.cells.len() implies (
        #[trigger] vad.cells[k]).offset.words.len() == 0 by {
            assert(vad.cells[k] == va.cells@[k].den());
        }
    }
    assert(view_free(vbd)) by {
        assert forall|k: int| 0 <= k < vbd.guards.len() implies (
        #[trigger] vbd.guards[k]).words.len() == 0 by {
            assert(vbd.guards[k] == vb.guards@[k].den());
        }
        assert forall|k: int| 0 <= k < vbd.cells.len() implies (
        #[trigger] vbd.cells[k]).offset.words.len() == 0 by {
            assert(vbd.cells[k] == vb.cells@[k].den());
            assert(va.cells@[k].den().offset.words.len() == 0);
        }
    }
    assert forall|k: int| 0 <= k < vad.rank implies vars_in(
        #[trigger] vad.bounds[k],
        vad.rank,
        np as nat,
    ) by {
        assert(vad.bounds[k] == va.bounds@[k].den());
    }
    assert forall|k: int| 0 <= k < vbd.rank implies vars_in(
        #[trigger] vbd.bounds[k],
        vbd.rank,
        np as nat,
    ) by {
        assert(vbd.bounds[k] == vb.bounds@[k].den());
    }
    assert forall|k: int| 0 <= k < sd.len() implies vars_in(
        #[trigger] sd[k],
        vad.rank,
        np as nat,
    ) by {
        assert(sd[k] == rx.sig@[k].den());
    }
    assert forall|k: int| 0 <= k < vad.guards.len() implies vars_in(
        (#[trigger] vad.guards[k]).linear,
        vad.rank,
        np as nat,
    ) by {
        assert(vad.guards[k] == va.guards@[k].den());
    }
    assert forall|k: int| 0 <= k < vbd.guards.len() implies vars_in(
        (#[trigger] vbd.guards[k]).linear,
        vbd.rank,
        np as nat,
    ) by {
        assert(vbd.guards[k] == vb.guards@[k].den());
    }
    assert forall|k: int| 0 <= k < vad.cells.len() implies vars_in(
        (#[trigger] vad.cells[k]).offset.linear,
        vad.rank,
        np as nat,
    ) by {
        assert(vad.cells[k] == va.cells@[k].den());
    }
    assert forall|k: int| 0 <= k < vbd.cells.len() implies vars_in(
        (#[trigger] vbd.cells[k]).offset.linear,
        vbd.rank,
        np as nat,
    ) by {
        assert(vbd.cells[k] == vb.cells@[k].den());
        assert(vars_in(va.cells@[k].den().offset.linear, va.rank as nat, np as nat));
    }
    assert(reindex_shape(vad, ta.den(), vbd, tb.den(), sd, np as nat));
}

proof fn lemma_check_terms(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    tb: &TargetData,
    rx: &ReindexData,
    np: u64,
    f: &FrameData,
)
    requires
        np as int == f.params@.len(),
        va.bounds@.len() == va.rank,
        vb.bounds@.len() == vb.rank,
        rx.sig@.len() == vb.rank,
        va.codec == vb.codec,
        forall|k: int|
            0 <= k < va.bounds@.len() ==> vars_in(
                (#[trigger] va.bounds@[k]).den(),
                va.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < vb.bounds@.len() ==> vars_in(
                (#[trigger] vb.bounds@[k]).den(),
                vb.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < rx.sig@.len() ==> vars_in(
                (#[trigger] rx.sig@[k]).den(),
                va.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < va.guards@.len() ==> (#[trigger] va.guards@[k]).den().words.len() == 0
                && vars_in(va.guards@[k].den().linear, va.rank as nat, np as nat),
        forall|k: int|
            0 <= k < vb.guards@.len() ==> (#[trigger] vb.guards@[k]).den().words.len() == 0
                && vars_in(vb.guards@[k].den().linear, vb.rank as nat, np as nat),
        vars_in(va.lane.den(), va.rank as nat, np as nat),
        vars_in(vb.lane.den(), vb.rank as nat, np as nat),
        same_after_substitution(va.lane.den(), vb.lane.den(), sig_den(rx.sig@)),
        va.cells@.len() == vb.cells@.len(),
        forall|k: int|
            0 <= k < va.cells@.len() ==> {
                &&& (#[trigger] va.cells@[k]).den().offset.words.len() == 0
                &&& vb.cells@[k].den().offset.words.len() == 0
                &&& va.cells@[k].den().dtype == vb.cells@[k].den().dtype
                &&& vars_in(va.cells@[k].den().offset.linear, va.rank as nat, np as nat)
                &&& vars_in(vb.cells@[k].den().offset.linear, vb.rank as nat, np as nat)
                &&& addr_eq(
                    f.den(),
                    va.cells@[k].den(),
                    vb.cells@[k].den(),
                    sig_den(rx.sig@),
                    np as nat,
                )
            },
        target_loads_no_word(ta.den()) && target_loads_no_word(tb.den()) && ta.den().node
            == tb.den().node,
        vars_in(ta.den().group.linear, va.rank as nat, np as nat) && vars_in(
            ta.den().index.linear,
            va.rank as nat,
            np as nat,
        ) && vars_in(ta.den().element.linear, va.rank as nat, np as nat),
        vars_in(tb.den().group.linear, vb.rank as nat, np as nat) && vars_in(
            tb.den().index.linear,
            vb.rank as nat,
            np as nat,
        ) && vars_in(tb.den().element.linear, vb.rank as nat, np as nat),
        same_after_substitution(ta.den().group.linear, tb.den().group.linear, sig_den(rx.sig@))
            && same_after_substitution(
            ta.den().index.linear,
            tb.den().index.linear,
            sig_den(rx.sig@),
        ) && same_after_substitution(
            ta.den().element.linear,
            tb.den().element.linear,
            sig_den(rx.sig@),
        ),
        reindex_needed(va.den(), f.params@, vb.den(), sig_den(rx.sig@), rx.hints@),
        rx.hints@.len() == 2 * vb.rank + vb.guards@.len(),
    ensures
        reindex_terms(va.den(), ta.den(), vb.den(), tb.den(), sig_den(rx.sig@), f.den(), np as nat),
{
    reveal(FrameData::den);
    reveal(ViewData::den);  /* reveals */
    reveal(addr_eq);
    reveal(buf_start);
    reveal(needed_ok);
    reveal(reindex_needed);
    reveal(reindex_terms);
    reveal(same_after_substitution);
    reveal(sig_den);
    reveal(sig_total);
    reveal(sub_at);
    reveal(target_loads_no_word);
    reveal(vars_in);
    let (vad, vbd, sd) = (va.den(), vb.den(), sig_den(rx.sig@));
    let hs = rx.hints@;
    assert forall|k: int| 0 <= k < vad.cells.len() implies addr_eq(
        f.den(),
        #[trigger] vad.cells[k],
        vbd.cells[k],
        sd,
        np as nat,
    ) by {
        assert(vad.cells[k] == va.cells@[k].den());
        assert(vbd.cells[k] == vb.cells@[k].den());
    }
    assert(reindex_terms(vad, ta.den(), vbd, tb.den(), sd, f.den(), np as nat));
}

pub(super) proof fn lemma_check_den(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    tb: &TargetData,
    rx: &ReindexData,
    np: u64,
    f: &FrameData,
)
    requires
        np as int == f.params@.len(),
        va.bounds@.len() == va.rank,
        vb.bounds@.len() == vb.rank,
        rx.sig@.len() == vb.rank,
        va.codec == vb.codec,
        forall|k: int|
            0 <= k < va.bounds@.len() ==> vars_in(
                (#[trigger] va.bounds@[k]).den(),
                va.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < vb.bounds@.len() ==> vars_in(
                (#[trigger] vb.bounds@[k]).den(),
                vb.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < rx.sig@.len() ==> vars_in(
                (#[trigger] rx.sig@[k]).den(),
                va.rank as nat,
                np as nat,
            ),
        forall|k: int|
            0 <= k < va.guards@.len() ==> (#[trigger] va.guards@[k]).den().words.len() == 0
                && vars_in(va.guards@[k].den().linear, va.rank as nat, np as nat),
        forall|k: int|
            0 <= k < vb.guards@.len() ==> (#[trigger] vb.guards@[k]).den().words.len() == 0
                && vars_in(vb.guards@[k].den().linear, vb.rank as nat, np as nat),
        vars_in(va.lane.den(), va.rank as nat, np as nat),
        vars_in(vb.lane.den(), vb.rank as nat, np as nat),
        same_after_substitution(va.lane.den(), vb.lane.den(), sig_den(rx.sig@)),
        va.cells@.len() == vb.cells@.len(),
        forall|k: int|
            0 <= k < va.cells@.len() ==> {
                &&& (#[trigger] va.cells@[k]).den().offset.words.len() == 0
                &&& vb.cells@[k].den().offset.words.len() == 0
                &&& va.cells@[k].den().dtype == vb.cells@[k].den().dtype
                &&& vars_in(va.cells@[k].den().offset.linear, va.rank as nat, np as nat)
                &&& vars_in(vb.cells@[k].den().offset.linear, vb.rank as nat, np as nat)
                &&& addr_eq(
                    f.den(),
                    va.cells@[k].den(),
                    vb.cells@[k].den(),
                    sig_den(rx.sig@),
                    np as nat,
                )
            },
        target_loads_no_word(ta.den()) && target_loads_no_word(tb.den()) && ta.den().node
            == tb.den().node,
        vars_in(ta.den().group.linear, va.rank as nat, np as nat) && vars_in(
            ta.den().index.linear,
            va.rank as nat,
            np as nat,
        ) && vars_in(ta.den().element.linear, va.rank as nat, np as nat),
        vars_in(tb.den().group.linear, vb.rank as nat, np as nat) && vars_in(
            tb.den().index.linear,
            vb.rank as nat,
            np as nat,
        ) && vars_in(tb.den().element.linear, vb.rank as nat, np as nat),
        same_after_substitution(ta.den().group.linear, tb.den().group.linear, sig_den(rx.sig@))
            && same_after_substitution(
            ta.den().index.linear,
            tb.den().index.linear,
            sig_den(rx.sig@),
        ) && same_after_substitution(
            ta.den().element.linear,
            tb.den().element.linear,
            sig_den(rx.sig@),
        ),
        reindex_needed(va.den(), f.params@, vb.den(), sig_den(rx.sig@), rx.hints@),
        rx.hints@.len() == 2 * vb.rank + vb.guards@.len(),
    ensures
        forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> reindex_ok(
                args,
                stores_den(*va, *ta),
                stores_den(*vb, *tb),
                sig_den(rx.sig@),
            ),
{
    reveal(FrameData::den);
    reveal(args_frame);
    reveal(params_known);
    reveal(stores_den);
    lemma_check_shape(va, ta, vb, tb, rx, np, f);
    lemma_check_terms(va, ta, vb, tb, rx, np, f);
    let (vad, vbd, sd) = (va.den(), vb.den(), sig_den(rx.sig@));
    let hs = rx.hints@;
    assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies reindex_ok(
        args,
        stores_den(*va, *ta),
        stores_den(*vb, *tb),
        sd,
    ) by {
        assert forall|p: nat| p < np as nat implies #[trigger] args.ints.contains_key(
            ParamId(p),
        ) by {
            assert(f.den().params.contains_key(ParamId(p)));
        }
        assert(params_in(args, f.params@)) by {
            reveal(params_in);
            assert forall|p: int| 0 <= p < f.params@.len() implies args.ints.contains_key(
                ParamId(p as nat),
            ) && within(args.ints[ParamId(p as nat)], #[trigger] f.params@[p]) by {
                assert(f.den().params.contains_key(ParamId(p as nat)));
            }
        }
        lemma_reindex_from_checks(
            args,
            (vad, ta.den()),
            (vbd, tb.den()),
            sd,
            hs,
            (f.den(), f.params@),
            np as nat,
        );
    }
}

} // verus!
