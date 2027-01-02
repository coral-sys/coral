//! **The check**, and what its yes says (`all_stand` and `all_keep`). It walks over the values of
//! the chips' program that have a tag. An argument, and a value whose tag says that it is given, is
//! the caller's to answer for: of it the check asks that the tag has the right lengths. Any other
//! tag must be shown by the rule for its line (`is_shown`), from the tags of the values before it.
use crate::own_tags::Tags;
#[cfg(verus_keep_ghost)]
use crate::apart::keeps::{all_keep, keep_below, keeps_own};
use crate::every_run::TextFacts;
#[cfg(verus_keep_ghost)]
use crate::every_run::are_facts_of;
use crate::reads::own_width;
#[cfg(verus_keep_ghost)]
use crate::reads::stand_below;
use crate::rules;
use crate::shares;
use crate::tags::{TagGuard, Tag};
#[cfg(verus_keep_ghost)]
use crate::tags::{is_given, tag_stands};
use coral_tpu_program::lines::{Line, ProgramText};
use coral_tpu_program::order::is_ordered;
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// **What a yes says**: each tag holds in every run in which the arguments are what their tags say.
#[verifier::opaque]
pub open spec fn all_stand(t: ProgramText, d: ProgramText, tags: Seq<Option<Tag>>) -> bool {
    forall|v: int|
        0 <= v < tags.len() && #[trigger] tags[v] is Some ==> crate::tags::tag_stands(
            t,
            d,
            tags,
            v,
            tags[v]->0,
        )
}

/// The same of a tag that says only whose the value is; `w` is how many numbers a point has.
fn whose_has_its_lengths(w: usize, g: &Tag) -> (r: bool)
    ensures
        r ==> w > 0 && g.only is None && !g.given && !g.share && (g.item matches Some(l)
            ==> l.ks@.len() == w),
{
    w > 0 && g.only.is_none() && !g.given && !g.share && match &g.item {
        Some(l) => l.ks.len() == w,
        None => true,
    }
}

/// Whether the guard names a truth value of the definition, at a place for each dimension.
fn is_guard_made(d: &ProgramText, only: &Option<TagGuard>, w: usize) -> (r: bool)
    ensures
        r ==> crate::tags::guard_made(*d, *only, w as int),
{
    let Some(u) = only else {
        return true;
    };
    if u.node >= d.values.len() || !matches!(d.values[u.node].element, Element::Bool) || own_width(
        d,
        u.node,
    ) != u.at.len() || u.at.len() == 0 {
        return false;
    }
    let mut k: usize = 0;
    while k < u.at.len()
        invariant
            k <= u.at@.len(),
            forall|j: int| 0 <= j < k ==> (#[trigger] u.at@[j]).ks@.len() == w,
        decreases u.at@.len() - k,
    {
        if u.at[k].ks.len() != w {
            return false;
        }
        k += 1;
    }
    true
}

/// Whether the tag has the lengths that it should.
fn has_its_lengths(t: &ProgramText, d: &ProgramText, v: usize, g: &Tag) -> (r: bool)
    requires
        v < t.values@.len(),
    ensures
        r ==> crate::tags::well_made(*t, *d, v as int, *g),
{
    let w = own_width(t, v);
    if !is_guard_made(d, &g.only, w) || g.share && g.only.is_some() {
        return false;
    }
    if g.whose_alone {
        return whose_has_its_lengths(w, g);
    }
    if w == 0 || g.node >= d.values.len() || g.at.len() != own_width(d, g.node) || g.at.len() == 0 {
        return false;
    }
    let mut k: usize = 0;
    while k < g.at.len()
        invariant
            k <= g.at@.len() && w > 0,
            forall|j: int| 0 <= j < k ==> (#[trigger] g.at@[j]).ks@.len() == w,
            g.share ==> forall|j: int| 0 <= j < k ==> crate::tags::off_chip(#[trigger] g.at@[j]),
        decreases g.at@.len() - k,
    {
        if g.at[k].ks.len() != w || g.share && g.at[k].ks[0] != 0 {
            return false;
        }
        k += 1;
    }
    if let Some(l) = &g.item {
        if l.ks.len() != w || g.share && l.ks[0] != 0 {
            return false;
        }
    }
    !g.share || rules::is_a_float(t.values[v].element)
}

/// The rule for the line of value `v`, by its instruction alone. A line that no rule is for is
/// refused.
fn is_shown((t, d, tags): (&ProgramText, &ProgramText, &Tags), (v, g): (usize, &Tag)) -> (r: bool)
    requires
        rules::asked(*t, *d, tags@, v as int, *g),
    ensures
        r ==> tag_stands(*t, *d, tags@, v as int, *g) && keeps_own(*t, *d, tags@, v as int, *g),
{
    match &t.values[v].line {
        Line::Barrier(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. } => rules::moves(t, d, tags, v, g) || shares::moves_a_share(
            t,
            d,
            tags,
            v,
            g,
        ),
        Line::AllReduce(_) => rules::joins(t, d, tags, v, g),
        _ => rules::element_by_element(t, d, tags, v, g) || shares::nought_is_a_share(
            t,
            d,
            tags,
            v,
            g,
        ),
    }
}

/// Before the first tag there is nothing to show.
proof fn lemma_none_below(t: ProgramText, d: ProgramText, tags: Seq<Option<Tag>>, n: int)
    requires
        tags.len() == t.values@.len(),
        forall|u: int| 0 <= u < n ==> #[trigger] tags[u] is None,
    ensures
        stand_below(t, d, tags, n) && keep_below(t, d, tags, n),
{
    reveal(stand_below);
    reveal(keep_below);
}

/// One tag more that stands, and none from there to value `n`.
proof fn lemma_one_more(t: ProgramText, d: ProgramText, tags: Seq<Option<Tag>>, v: int, n: int)
    requires
        0 <= v && stand_below(t, d, tags, v) && keep_below(t, d, tags, v),
        tags[v] matches Some(g) ==> tag_stands(t, d, tags, v, g) && keeps_own(t, d, tags, v, g),
        forall|u: int| v < u < n ==> #[trigger] tags[u] is None,
    ensures
        stand_below(t, d, tags, n) && keep_below(t, d, tags, n),
{
    reveal(stand_below);
    reveal(keep_below);
}

/// A tag that the caller owes is not shown here: it stands by the premise.
proof fn lemma_a_given_one(
    t: ProgramText,
    d: ProgramText,
    tags: Seq<Option<Tag>>,
    (v, g): (int, Tag),
)
    requires
        0 <= v < tags.len() && is_given(t, tags, v) && tags[v] == Some(g),
        crate::tags::well_made(t, d, v, g),
    ensures
        tag_stands(t, d, tags, v, g) && keeps_own(t, d, tags, v, g),
{
    reveal(tag_stands);
    reveal(keeps_own);
}

/// Each tag was shown, so a yes says what it has to.
proof fn lemma_all_of_them(t: ProgramText, d: ProgramText, tags: Seq<Option<Tag>>)
    requires
        coral_tpu_program::steps::ordered(t) && tags.len() == t.values@.len(),
        stand_below(t, d, tags, tags.len() as int) && keep_below(t, d, tags, tags.len() as int),
    ensures
        all_stand(t, d, tags) && all_keep(t, d, tags),
{
    reveal(all_stand);
    reveal(all_keep);
    reveal(stand_below);
}

/// **The check.** It gives back the first value whose tag it cannot show. `facts` says that the
/// text is in order.
pub fn check(t: &ProgramText, facts: &TextFacts, d: &ProgramText, tags: &Tags) -> (r: Result<
    (),
    usize,
>)
    requires
        are_facts_of(*facts, *t),
    ensures
        r is Ok ==> all_stand(*t, *d, tags@) && tags@.len() == t.values@.len(),
        r is Ok ==> all_keep(*t, *d, tags@),
{
    if tags.len() != t.values.len() || !is_ordered(d) {
        return Err(t.values.len());
    }
    let mut v = tags.next(0);
    proof {
        reveal(are_facts_of);
        lemma_none_below(*t, *d, tags@, v as int);
    }
    while v < tags.len()
        invariant
            v <= tags@.len() && tags@.len() == t.values@.len(),
            coral_tpu_program::steps::ordered(*t) && coral_tpu_program::steps::ordered(*d),
            stand_below(*t, *d, tags@, v as int),
            keep_below(*t, *d, tags@, v as int),
        decreases tags@.len() - v,
    {
        if let Some(g) = tags.of(v) {
            if !has_its_lengths(t, d, v, g) {
                return Err(v);
            }
            let yes = if g.given || matches!(t.values[v].line, Line::Argument(_)) {
                proof {
                    lemma_a_given_one(*t, *d, tags@, (v as int, *g));
                }
                // A chip's share may be given of a kernel's call alone.
                !g.share || matches!(t.values[v].line, Line::Call { .. })
            } else {
                !g.whose_alone && !rules::it_decides(t, v) && is_shown((t, d, tags), (v, g))
            };
            if !yes {
                return Err(v);
            }
        }
        let next = tags.next(v + 1);
        proof {
            lemma_one_more(*t, *d, tags@, v as int, next as int);
        }
        v = next;
    }
    proof {
        lemma_all_of_them(*t, *d, tags@);
    }
    Ok(())
}

} // verus!
