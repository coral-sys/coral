//! **The source of one argument, found or made** (`source`), and several copies of the host's put
//! together into one (`bring_together`). No byte of the memory changes by either.
use super::super::super::stopped::CallStopped;
use super::super::super::words;
use super::super::copies::part;
#[cfg(verus_keep_ghost)]
use super::super::copies::parts_of;
#[cfg(verus_keep_ghost)]
use super::super::cut_moves::lemma_had_already;
#[cfg(verus_keep_ghost)]
use super::super::given_up::*;
#[cfg(verus_keep_ghost)]
use super::super::settle::sent::is_placed;
#[cfg(verus_keep_ghost)]
use super::super::view::*;
use super::super::{copy_of, lost, CutArray, Laid, RangeContents, Span};
use super::fresh::value;
#[cfg(verus_keep_ghost)]
use super::fresh::{calls_grew, lemma_quiet_grew};
#[cfg(verus_keep_ghost)]
use super::grown::*;
#[cfg(verus_keep_ghost)]
use super::kept::*;
#[cfg(verus_keep_ghost)]
use super::request::*;
#[cfg(verus_keep_ghost)]
use super::sources::*;
#[cfg(verus_keep_ghost)]
use super::spans::*;
use super::taking::{cut_at, zeros};
#[cfg(verus_keep_ghost)]
use super::taking::*;
use super::{Made, Source};
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_fit::data::*;
#[cfg(verus_keep_ghost)]
use crate::own::line::*;
#[cfg(verus_keep_ghost)]
use crate::own::view::*;
use crate::own::DeviceOwner;
#[cfg(verus_keep_ghost)]
use crate::own::{did, DeviceValue};
use coral_backend_compiled_driver::driver::ProgramDriver;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::calls::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::laid::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_ranges::*;
use coral_backend_compiled_ranges::{Inside, Owned};
use coral_plan_schema::program::ProgramTakesWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// What the source `s` of an argument is, by the zeros that were made for it: at most one array of
/// zeros is made, and it is this argument's. An argument that the program takes for good came from
/// an array over just its range, or from such zeros.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn is_for(
    map: RangeView,
    made: Seq<Made>,
    made2: Seq<Made>,
    takes: ProgramTakesWire,
    span: Span,
    s: Source,
) -> bool {
    &&& takes.donated ==> is_placed(map, made2, s, span)
    &&& made2 == made || (made2.len() == made.len() + 1 && made2.drop_last() == made && s
        == Source::Zeros(made.len() as usize) && made2.last().donated == takes.donated)
}

/// The state before and after one step of the preparing: the owner may have more values, and every
/// source that was found has its arrays still.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub(in crate::seam::memory) open spec fn step_kept<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    made: Seq<Made>,
    o2: DeviceOwner<D>,
    c2: RangeContents,
    made2: Seq<Made>,
) -> bool {
    &&& o2.wf() && prepared(o2.view(), c2, c.mem(), c.told().dev, made2)
    &&& c2.told() == c.told() && c2.map@ == c.map@
    &&& went_on_but_values(o.view(), o2.view(), did::<D>()) && values_stay(o.view(), o2.view())
    &&& sources_stay(c.laid@, made, c2.laid@, made2)
}

/// Nothing was done.
pub(super) proof fn lemma_step_none<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    made: Seq<Made>,
)
    requires
        o.wf(),
        prepared(o.view(), c, c.mem(), c.told().dev, made),
    ensures
        step_kept(o, c, made, o, c, made),
        calls_grew(o, o),
{
    lemma_quiet_none(o.view().calls, did::<D>());
    lemma_quiet_grew(o, o);
    reveal(values_stay);
    reveal(sources_stay);
}

/// **A refusal of the owner's**: it saw ends or sent bytes, and all else is as it was.
pub(in crate::seam::memory) proof fn lemma_step_refused<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    made: Seq<Made>,
    o2: DeviceOwner<D>,
)
    requires
        prepared(o.view(), c, c.mem(), c.told().dev, made),
        o2.wf(),
        went_on(o.view(), o2.view(), did::<D>()),
    ensures
        step_kept(o, c, made, o2, c, made),
{
    let (v, v2, dev) = (o.view(), o2.view(), c.told().dev);
    assert(values_stay(v, v2)) by {
        reveal(values_stay);
    }
    reveal(prepared);
    reveal(sources_stay);
    c.lemma_right_with_more(v, v2, dev);
    let (before, after) = (Named { owner: v, laid: c.laid@ }, Named { owner: v2, laid: c.laid@ });
    lemma_made_stay(before, after, c.mem(), dev, made, ISet::empty());
}

/// **Zeros were made for an argument** over whose range nothing lies.
pub(super) proof fn lemma_step_zeros<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    made: Seq<Made>,
    o2: DeviceOwner<D>,
    takes: ProgramTakesWire,
    one: Made,
)
    requires
        prepared(o.view(), c, c.mem(), c.told().dev, made),
        super::fresh::grew(o, o2, one.array.values@),
        one_array(one.array.wire, takes.array),
        size_of(kind_of(takes.array)) == one.span.len,
        one.span.at + one.span.len <= u64::MAX,
        nothing_there(c.map@, one.span),
        values_hold(
            o2.view(),
            takes.array,
            one.array.values@,
            super::fresh::made_of(takes.array, None),
        ),
        made.len() <= usize::MAX,
    ensures
        step_kept(o, c, made, o2, c, made.push(one)),
        source_right(
            o2.view(),
            c.laid@,
            made.push(one),
            takes.array,
            wanted(c.mem(), c.told().dev, one.span),
            Source::Zeros(made.len() as usize),
        ),
{
    let (v, v2, dev, m) = (o.view(), o2.view(), c.told().dev, c.mem());
    let (values, want) = (one.array.values@, wanted(m, dev, one.span));
    reveal(prepared);
    assert(want.bytes() == super::fresh::made_of(takes.array, None::<Seq<u8>>)) by {
        reveal(nothing_there);
        c.lemma_from_nothing(v, dev, one.span);
    }
    lemma_added_stay(v, v2, values);
    lemma_added_once(v, v2, values);
    c.lemma_right_with_more(v, v2, dev);
    c.lemma_all_owned(v, dev);
    assert(made_right(v2, want, one)) by {
        reveal(made_right);
        lemma_as_one_array(v2, takes.array, one.array.wire, values, want.bytes());
    }
    lemma_made_joins(v, v2, c.laid@, m, dev, made, one);
    let all = made.push(one);
    assert(made.is_prefix_of(all)) by {
        assert(all.subrange(0, made.len() as int) =~= made);
    }
    lemma_sources_stay(c.laid@, made, c.laid@, all, 0, arbitrary());
    reveal(source_right);
    assert(all[made.len() as int] == one);
    reveal(added);
}

/// An argument whose range is a part of a copy of the host's.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs only"))]
ghost struct PartOf {
    /// The argument.
    takes: ProgramTakesWire,
    /// Its range.
    span: Span,
    /// Where the range lies in the copy.
    inside: Inside,
}

/// **An array was cut out of a copy of the host's** for an argument, and the copy keeps it.
proof fn lemma_step_cut<D: ProgramDriver>(
    o: DeviceOwner<D>,
    c: RangeContents,
    made: Seq<Made>,
    o2: DeviceOwner<D>,
    c2: RangeContents,
    part: PartOf,
    cut: CutArray,
)
    requires
        prepared(o.view(), c, c.mem(), c.told().dev, made),
        super::fresh::grew(o, o2, cut.values@),
        one_array(cut.wire, part.takes.array),
        size_of(kind_of(part.takes.array)) == part.span.len,
        0 < part.span.len,
        is_inside(c.told().map, part.span, part.inside),
        cut.from == part.inside.offset,
        c2.same_but_table(&c),
        has_cut_more(c.laid@, c2.laid@, part.inside.id.0, cut),
        c.laid@[part.inside.id.0]->cuts@.len() <= usize::MAX,
        values_hold(
            o2.view(),
            part.takes.array,
            cut.values@,
            wanted(c.mem(), c.told().dev, part.span).bytes(),
        ),
    ensures
        step_kept(o, c, made, o2, c2, made),
        source_right(
            o2.view(),
            c2.laid@,
            made,
            part.takes.array,
            wanted(c.mem(), c.told().dev, part.span),
            Source::Cut(part.inside.id, c.laid@[part.inside.id.0]->cuts@.len() as usize),
        ),
{
    let PartOf { takes, span, inside } = part;
    let (v, v2, dev, m) = (o.view(), o2.view(), c.told().dev, c.mem());
    let (values, want, t) = (cut.values@, wanted(m, dev, span), c.told());
    reveal(prepared);
    lemma_added_stay(v, v2, values);
    lemma_added_once(v, v2, values);
    c.lemma_right_with_more(v, v2, dev);
    c.lemma_all_owned(v, dev);
    c.lemma_parts(v, dev);
    assert forall|i: int|
        0 <= i < t.ids.len() && #[trigger] t.ids[i] == Some(inside.id) implies cut_holds(
        v2,
        cut,
        t.laid[i],
    ) by {
        reveal(list_right);
        assert(laid_whole(t.laid[i]));
        c.lemma_part_is_mem(v, dev, span, inside, i);
        lemma_as_one_array(v2, takes.array, cut.wire, values, want.bytes());
        reveal(cut_holds);
    }
    assert(listed(values).disjoint(named(c.laid@)));
    c.lemma_cut_joins(&c2, v2, dev, inside.id, cut);
    let (before, after) = (Named { owner: v, laid: c.laid@ }, Named { owner: v2, laid: c2.laid@ });
    lemma_made_stay(before, after, m, dev, made, listed(values));
    assert(made.is_prefix_of(made)) by {
        assert(made.subrange(0, made.len() as int) =~= made);
    }
    lemma_sources_stay(c.laid@, made, c2.laid@, made, inside.id.0, cut);
    reveal(source_right);
    reveal(added);
}

impl RangeContents {
    /// Where the argument over `span` comes from, which [`Self::no_source`] says nothing against.
    pub(super) fn source<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        takes: &ProgramTakesWire,
        span: Span,
        of: Option<Owned>,
        made: &mut Vec<Made>,
    ) -> (r: Result<Source, CallStopped>)
        requires
            old(owner).wf(),
            is_whole(takes.array.place),
            size_of(kind_of(takes.array)) == span.len,
            0 < span.len,
            span.at + span.len <= u64::MAX,
            is_whose(old(self).map@, span, of),
            can_take(old(self).map@, old(self).laid@, *takes, span),
            prepared(
                old(owner).view(),
                *old(self),
                old(self).mem(),
                old(self).told().dev,
                old(made)@,
            ),
        ensures
            final(owner).wf(),
            final(self).told() == old(self).told() && final(self).map@ == old(self).map@,
            r matches Ok(s) ==> source_right(
                final(owner).view(),
                final(self).laid@,
                final(made)@,
                takes.array,
                wanted(old(self).mem(), old(self).told().dev, span),
                s,
            ),
            r matches Ok(s) ==> is_for(old(self).map@, old(made)@, final(made)@, *takes, span, s),
            (r matches Err(why) ==> !why.lost_it()) ==> step_kept(
                *old(owner),
                *old(self),
                old(made)@,
                *final(owner),
                *final(self),
                final(made)@,
            ),
            calls_grew(*old(owner), *final(owner)),
    {
        let ghost (o, c, made0, dev) = (*owner, *self, made@, self.told().dev);
        proof {
            lemma_step_none(o, c, made0);
            reveal(prepared);
            reveal(can_take);
        }
        let Some(of) = of else {
            let found = zeros(owner, takes, span, made);
            let ghost said = found;
            proof {
                match said {
                    Ok(_) => {
                        let one = made@.last();
                        assert(made.len() <= usize::MAX);
                        assert(made@ =~= made0.push(one));
                        lemma_step_zeros(o, c, made0, *owner, *takes, one);
                    },
                    Err(_) => {
                        if !said->Err_0.lost_it() {
                            lemma_step_refused(o, c, made0, *owner);
                        }
                    },
                }
            }
            return found;
        };
        proof {
            lemma_of_inside(self.map@, span, of);
        }
        let inside = Inside { id: of.id, offset: span.at - of.at };
        assert(is_inside(c.told().map, span, inside));
        let own = match self.laid.get(&inside.id.0) {
            Some(Laid::Array(array)) => {
                proof {
                    c.lemma_from_array(o.view(), dev, span, inside.id);
                    lemma_as_one_array(
                        o.view(),
                        array.wire,
                        takes.array,
                        array.values@,
                        wanted(c.mem(), dev, span).bytes(),
                    );
                    reveal(source_right);
                }
                return Ok(Source::Laid(inside.id));
            },
            Some(Laid::Host { bytes, cuts }) => {
                if let Some(at) = cut_at(cuts, inside.offset, &takes.array) {
                    proof {
                        c.lemma_from_cut(o.view(), dev, span, inside, at as int);
                        lemma_as_one_array(
                            o.view(),
                            cuts@[at as int].wire,
                            takes.array,
                            cuts@[at as int].values@,
                            wanted(c.mem(), dev, span).bytes(),
                        );
                        reveal(source_right);
                    }
                    return Ok(Source::Cut(inside.id, at));
                }
                let mut own: Vec<u8> = Vec::new();
                let from_copy = lost(part(bytes.as_slice(), inside.offset, span.len))?;
                own.extend_from_slice(from_copy);
                proof {
                    c.lemma_from_host(o.view(), dev, span, inside);
                    assert forall|j: int| 0 <= j < own@.len() implies own@[j] == from_copy@[j] by {
                        assert(cloned(from_copy@[j], own@[j]));
                    }
                    assert(own@ =~= wanted(c.mem(), dev, span).bytes());
                }
                own
            },
            None => return Err(CallStopped::lost(words::LOST_ARRAY)),
        };
        let wire = copy_of(&takes.array);
        let made_values = value(owner, &takes.array, Some(own));
        let ghost said = made_values;
        proof {
            if let Err(why) = said {
                if !why.lost_it() {
                    lemma_step_refused(o, c, made0, *owner);
                }
            }
        }
        let cut = CutArray { from: inside.offset, wire, values: made_values? };
        let ghost joins = cut;
        let mut copy = self.take_copy(inside.id)?;
        let at = copy.cuts.len();
        copy.cuts.push(cut);
        self.put_back(inside.id, copy);
        proof {
            assert(kind_of(joins.wire) == kind_of(takes.array));
            assert(self.laid@ =~= c.laid@.insert(inside.id.0, self.laid@[inside.id.0]));
            let part = PartOf { takes: *takes, span, inside };
            lemma_step_cut(o, c, made0, *owner, *self, part, joins);
        }
        Ok(Source::Cut(inside.id, at))
    }

    /// The array that a part of the range lies in is a copy of the host's as long as its bytes, and
    /// it ends below the last address.
    proof fn lemma_copy_ends(
        &self,
        o: OwnerView,
        dev: DeviceId,
        from: int,
        to: int,
        piece: PieceOver,
        of: Owned,
    )
        requires
            self.wf(o, dev),
            part_of(self.told().map.of, from, to, piece),
            of == self.told().map.of[piece.at as int],
            of.at + of.len <= u64::MAX,
            self.laid@.contains_key(piece.over.id.0),
            self.laid@[piece.over.id.0] is Host,
        ensures
            piece.over.offset <= piece.at,
            piece.at - piece.over.offset + self.laid@[piece.over.id.0]->Host_bytes@.len()
                <= u64::MAX,
    {
        let t = self.told();
        self.lemma_parts(o, dev);
        reveal(part_of);
        assert(t.map.of.contains_key(piece.at as int));
        let i = self.lemma_at_number(o, dev, piece.over.id);
        lemma_told_at(t, i, piece.at as int);
        reveal(holds_all);
    }

    /// Makes one copy of the host's of `span`, if it is several that lie inside it. No byte
    /// changes.
    pub(super) fn bring_together<D: ProgramDriver>(
        &mut self,
        owner: &mut DeviceOwner<D>,
        span: Span,
    ) -> (r: Result<(), CallStopped>)
        requires
            old(owner).wf(),
            old(self).wf(old(owner).view(), old(self).told().dev),
            0 < span.len,
            span.at + span.len <= u64::MAX,
        ensures
            final(owner).wf(),
            final(self).told().dev == old(self).told().dev,
            r is Ok ==> {
                &&& final(owner).wf() && final(self).wf(final(owner).view(), old(self).told().dev)
                &&& final(self).told().dev == old(self).told().dev && final(self).mem() == old(
                    self,
                ).mem()
                &&& went_on_but_values(old(owner).view(), final(owner).view(), did::<D>())
            },
            r matches Err(why) ==> why.lost_it(),
            final(self).map@.allocations == old(self).map@.allocations,
            calls_grew(*old(owner), *final(owner)),
    {
        let ghost (o, c, dev) = (*owner, *self, self.told().dev);
        proof {
            lemma_quiet_none(o.view().calls, did::<D>());
            lemma_quiet_grew(o, o);
        }
        if self.map.inside_one(span.at, span.len).is_some() {
            return Ok(());
        }
        let pieces = self.map.pieces(span.at, span.len);
        if pieces.is_empty() {
            return Ok(());
        }
        let mut i: usize = 0;
        while i < pieces.len()
            invariant
                i <= pieces@.len(),
                *self == c,
                *owner == o,
                dev == c.told().dev,
                c.wf(o.view(), dev),
                o.wf(),
                calls_grew(o, o),
                went_on_but_values(o.view(), o.view(), did::<D>()),
                span.at + span.len <= u64::MAX,
                forall|k: int|
                    0 <= k < pieces@.len() ==> part_of(
                        c.map@.of,
                        span.at as int,
                        span.at + span.len,
                        #[trigger] pieces@[k],
                    ),
            decreases pieces@.len() - i,
        {
            let piece = pieces[i];
            let Some(Laid::Host { bytes, .. }) = self.laid.get(&piece.over.id.0) else {
                return Ok(());
            };
            proof {
                let a = piece.at as int;
                assert(c.map@.of.contains_key(a)) by {
                    reveal(part_of);
                }
                self.map.lemma_byte(a);
                c.lemma_copy_ends(
                    o.view(),
                    dev,
                    span.at as int,
                    span.at + span.len,
                    piece,
                    c.map@.of[a],
                );
            }
            let begins = piece.at - piece.over.offset;
            if begins < span.at || begins + bytes.len() as u64 > span.at + span.len {
                return Ok(());
            }
            i += 1;
        }
        proof {
            assert(parts_of(c.told().map, span.at as int, span.len as int, pieces@)) by {
                reveal(parts_of);
            }
        }
        let bytes = lost(self.gathered(span, &pieces))?;
        let cuts = Vec::new();
        let ghost it = Laid::Host { bytes, cuts };
        let ghost a = over_span(o.view(), dev, span, it);
        proof {
            lemma_bytes_may_lie(o.view(), c.laid@, dev, span, bytes, cuts);
            assert(mem_has(c.mem(), a)) by {
                assert(holds_at(c.mem(), on_device(dev, span), bytes@));
                reveal(holds_at);
                reveal(mem_has);
                assert forall|x: Addr| #[trigger] covers(a, x) implies c.mem().bytes.contains_key(x)
                    && c.mem().bytes[x] == byte_at(a, x) by {
                    let k = x.offset - span.at;
                    assert(x == Addr { device: dev, offset: span.at + k });
                    assert(c.mem().bytes[Addr { device: dev, offset: span.at + k }] == bytes@[k]);
                }
            }
            lemma_had_already(c.told().laid, a);
        }
        let laid = self.lay(owner, span, Laid::Host { bytes, cuts });
        proof {
            if laid is Ok {
                assert(owner.view().calls == o.view().calls && went_on_but_values(
                    o.view(),
                    owner.view(),
                    did::<D>(),
                )) by {
                    reveal(gave_up);
                }
            }
        }
        laid
    }
}

} // verus!
