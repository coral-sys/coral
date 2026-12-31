//! **The facts that a record's uploads state of its block follow from the laws of what was
//! written** (`lemma_uploads_covered`). Verified startup looks up each fact once for each plan
//! ([`cover_uploads`]), so a step has the facts that a law gives without looking at a word. A fact
//! that no law gives is noted at that time, and is evaluated on each finished block
//! ([`ask_facts`]). Both ways end in the same statement, `uploads_hold`. Such a fact costs time at
//! every record of the plan, so a fact that every step states should get a law.
//!
//! The facts that the copy itself gives, and those of a later upload of the same part, stay as
//! `record_uploads` has them.
use super::super::record_uploads::{check_fact, BlockUpload, BlockUploads, FactFrom, UploadFault};
use super::super::{FactCause, FactScratch};
#[cfg(verus_keep_ghost)]
use super::super::{
    eval::params_are,
    fact_in,
    record_check::{block_in, parts_inside},
    record_uploads::{
        lemma_copy_in, lemma_like_holds, of_copy, one_fact_holds, stated, upload_ends, upload_fits,
        upload_holds, upload_like, uploads_hold, uploads_ordered,
    },
};
#[cfg(verus_keep_ghost)]
use super::laws::{fact_by, law_holds, lemma_fact_by, lemma_once_by, once_by, once_holds};
use super::laws::{is_fact, is_once, IndexedLaw, DistinctLaw};
use super::apart_laws::{is_apart, ApartLaw};
#[cfg(verus_keep_ghost)]
use super::apart_laws::{apart_by, apart_holds, lemma_apart_by};
use super::guarded::{is_guarded, GuardedLaw};
#[cfg(verus_keep_ghost)]
use super::guarded::{fact_guarded, guarded_holds, lemma_guarded_by};
use super::count_laws::{is_count, CountLaw};
#[cfg(verus_keep_ghost)]
use super::count_laws::{count_by, count_holds, lemma_count_by};
use super::pairs_laws::{is_pairs, GuardedDistinctLaw};
use super::part_laws::is_part_covered;
#[cfg(verus_keep_ghost)]
use super::part_laws::{lemma_part_by, part_by, part_covered};
#[cfg(verus_keep_ghost)]
use super::pairs_laws::{lemma_pairs_by, pairs_by, pairs_hold};
use coral_plan_ir::data::{AssertData, ContractData};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;

verus! {

/// The laws of a plan's tables.
pub struct Laws {
    /// The inequalities.
    pub lines: Vec<IndexedLaw>,
    /// The words that have another value at each place of their range.
    pub onces: Vec<DistinctLaw>,
    /// The inequalities that hold only where the block says so.
    pub guarded: Vec<GuardedLaw>,
    /// Two lines that share no value.
    pub aparts: Vec<ApartLaw>,
    /// The words that differ at any two points of two coordinates.
    pub pairs: Vec<GuardedDistinctLaw>,
    /// What a GPU's own count of rows says.
    pub counts: Vec<CountLaw>,
}

/// All the laws `l` are true of block `b` under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn laws_hold(b: Seq<u8>, params: Seq<i64>, l: Laws) -> bool {
    &&& forall|j: int| 0 <= j < l.lines@.len() ==> law_holds(b, params, #[trigger] l.lines@[j])
    &&& forall|j: int| 0 <= j < l.onces@.len() ==> once_holds(b, params, #[trigger] l.onces@[j])
    &&& forall|j: int|
        0 <= j < l.guarded@.len() ==> guarded_holds(b, params, #[trigger] l.guarded@[j])
    &&& forall|j: int| 0 <= j < l.aparts@.len() ==> apart_holds(b, params, #[trigger] l.aparts@[j])
    &&& forall|j: int| 0 <= j < l.pairs@.len() ==> pairs_hold(b, params, #[trigger] l.pairs@[j])
    &&& forall|j: int| 0 <= j < l.counts@.len() ==> count_holds(params, #[trigger] l.counts@[j])
}

/// Fact `a` of upload `u` is one of the laws.
#[verifier::opaque]
pub open spec fn covered(a: AssertData, u: BlockUpload, l: Laws) -> bool {
    ||| exists|j: int| 0 <= j < l.lines@.len() && fact_by(a, #[trigger] l.lines@[j], u)
    ||| exists|j: int| 0 <= j < l.onces@.len() && once_by(a, #[trigger] l.onces@[j], u)
    ||| exists|j: int| 0 <= j < l.guarded@.len() && fact_guarded(a, #[trigger] l.guarded@[j], u)
    ||| exists|j: int| 0 <= j < l.aparts@.len() && apart_by(a, #[trigger] l.aparts@[j], u)
    ||| exists|j: int| 0 <= j < l.pairs@.len() && pairs_by(a, #[trigger] l.pairs@[j], u)
    ||| exists|j: int| 0 <= j < l.counts@.len() && count_by(a, #[trigger] l.counts@[j])
}

/// Fact `a` is one of the laws, or a GPU's part of what a law gives.
// verus-lint: allow(no-new-open-spec): two opaque words
pub open spec fn given(a: AssertData, u: BlockUpload, l: Laws) -> bool {
    covered(a, u, l) || part_covered(a, u, l)
}

/// Fact `i` of upload `x` is one of `asked`, the facts that are evaluated on each block.
#[verifier::opaque]
pub open spec fn is_asked(asked: Seq<(usize, usize)>, x: int, i: int) -> bool {
    exists|j: int| 0 <= j < asked.len() && (#[trigger] asked[j]).0 == x && asked[j].1 == i
}

/// The part of upload `x` lies in a block of `len` bytes, and each fact that the block has to give
/// is given by the laws or is evaluated on each block.
#[verifier::opaque]
pub open spec fn upload_covered(
    facts: Seq<AssertData>,
    u: BlockUpload,
    l: Laws,
    asked: Seq<(usize, usize)>,
    x: int,
    len: int,
) -> bool {
    &&& u.part.start <= u.part.end <= len
    &&& forall|i: int|
        0 <= i < facts.len() && i < u.from@.len() && u.from@[i] is Block ==> given(
            #[trigger] facts[i],
            u,
            l,
        ) || is_asked(asked, x, i)
}

/// **Every fact is given by a law or evaluated on each block**, for each upload that does not take
/// its facts from another one.
#[verifier::opaque]
pub open spec fn uploads_covered(
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
    l: Laws,
    asked: Seq<(usize, usize)>,
    len: int,
) -> bool {
    forall|x: int|
        0 <= x < us.len() && (#[trigger] us[x]).like is None ==> upload_covered(
            stated(ks, us[x].contract as int),
            us[x],
            l,
            asked,
            x,
            len,
        )
}

/// Fact `at.1` of upload `at.0` holds in every memory that has the block at both ends of the
/// upload.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
// verus-lint: allow(no-new-open-spec): `one_fact_holds`, which is opaque, at a place of the list
pub open spec fn evaluated_fact_holds(
    b: Seq<u8>,
    params: Seq<i64>,
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
    at: (usize, usize),
) -> bool {
    at.0 < us.len() && one_fact_holds(
        b,
        params,
        stated(ks, us[at.0 as int].contract as int),
        us[at.0 as int],
        at.1 as int,
    )
}

/// **All the facts `asked` hold** for block `b` under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn asked_hold(
    b: Seq<u8>,
    params: Seq<i64>,
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
    asked: Seq<(usize, usize)>,
) -> bool {
    forall|j: int|
        0 <= j < asked.len() ==> evaluated_fact_holds(b, params, ks, us, #[trigger] asked[j])
}

/// **Evaluates the facts `asked` on a finished block.** The first one that does not hold refuses
/// the block, and the error names it. If nothing is asked, it does nothing.
pub fn ask_facts(
    block: &[u8],
    params: &[i64],
    u: &BlockUploads<'_>,
    asked: &[(usize, usize)],
) -> (r: Result<(), UploadFault>)
    requires
        u.wf(),
    ensures
        r is Ok ==> asked_hold(block@, params@, u.contracts@, u.list@, asked@),
{
    let mut scratch = FactScratch::new();
    let mut j: usize = 0;
    while j < asked.len()
        invariant
            j <= asked@.len() && u.wf(),
            forall|k: int|
                0 <= k < j ==> evaluated_fact_holds(
                    block@,
                    params@,
                    u.contracts@,
                    u.list@,
                    #[trigger] asked@[k],
                ),
        decreases asked@.len() - j,
    {
        let (x, i) = asked[j];
        if x >= u.list.len() {
            return Err(UploadFault { unit: 0, fact: i, cause: FactCause::NoValue });
        }
        proof {
            reveal(uploads_ordered);
            assert(upload_fits(u.contracts@, u.list@[x as int]));
        }
        check_fact(block, params, u.contracts, &u.list[x], i, &mut scratch)?;
        assert(evaluated_fact_holds(block@, params@, u.contracts@, u.list@, asked@[j as int]));
        j += 1;
    }
    proof {
        reveal(asked_hold);
    }
    Ok(())
}

/// A fact that is asked is still asked when the list gets longer.
proof fn lemma_still_asked(asked: (Seq<(usize, usize)>, Seq<(usize, usize)>), x: int, i: int)
    requires
        is_asked(asked.0, x, i) && asked.0.len() <= asked.1.len(),
        forall|j: int| 0 <= j < asked.0.len() ==> asked.1[j] == #[trigger] asked.0[j],
    ensures
        is_asked(asked.1, x, i),
{
    reveal(is_asked);
    let j = choose|j: int|
        0 <= j < asked.0.len() && (#[trigger] asked.0[j]).0 == x && asked.0[j].1 == i;
    assert(asked.1[j] == asked.0[j]);
}

/// The last entry of the list is asked.
proof fn lemma_last_asked(asked: Seq<(usize, usize)>)
    requires
        asked.len() >= 1,
    ensures
        is_asked(asked, asked.last().0 as int, asked.last().1 as int),
{
    reveal(is_asked);
    assert(asked[asked.len() - 1] == asked.last());
}

/// An upload stays covered when more facts are asked.
proof fn lemma_more_asked(
    facts: Seq<AssertData>,
    u: BlockUpload,
    l: Laws,
    asked: (Seq<(usize, usize)>, Seq<(usize, usize)>),
    x: int,
    len: int,
)
    requires
        upload_covered(facts, u, l, asked.0, x, len) && asked.0.len() <= asked.1.len(),
        forall|j: int| 0 <= j < asked.0.len() ==> asked.1[j] == #[trigger] asked.0[j],
    ensures
        upload_covered(facts, u, l, asked.1, x, len),
{
    reveal(upload_covered);
    assert forall|i: int|
        0 <= i < facts.len() && i < u.from@.len() && u.from@[i] is Block implies given(
        #[trigger] facts[i],
        u,
        l,
    ) || is_asked(asked.1, x, i) by {
        if !given(facts[i], u, l) {
            lemma_still_asked(asked, x, i);
        }
    }
}

/// Whether fact `a` is one of the laws.
pub(super) fn is_covered(a: &AssertData, u: &BlockUpload, l: &Laws) -> (r: bool)
    ensures
        r ==> covered(*a, *u, *l),
{
    let mut j: usize = 0;
    while j < l.lines.len()
        decreases l.lines@.len() - j,
    {
        if is_fact(a, &l.lines[j], u) {
            proof {
                reveal(covered);
                assert(fact_by(*a, l.lines@[j as int], *u));
            }
            return true;
        }
        j += 1;
    }
    let mut j: usize = 0;
    while j < l.onces.len()
        decreases l.onces@.len() - j,
    {
        if is_once(a, &l.onces[j], u) {
            proof {
                reveal(covered);
                assert(once_by(*a, l.onces@[j as int], *u));
            }
            return true;
        }
        j += 1;
    }
    let mut j: usize = 0;
    while j < l.guarded.len()
        decreases l.guarded@.len() - j,
    {
        if is_guarded(a, &l.guarded[j], u) {
            proof {
                reveal(covered);
                assert(fact_guarded(*a, l.guarded@[j as int], *u));
            }
            return true;
        }
        j += 1;
    }
    let mut j: usize = 0;
    while j < l.aparts.len()
        decreases l.aparts@.len() - j,
    {
        if is_apart(a, &l.aparts[j], u) {
            proof {
                reveal(covered);
                assert(apart_by(*a, l.aparts@[j as int], *u));
            }
            return true;
        }
        j += 1;
    }
    let mut j: usize = 0;
    while j < l.pairs.len()
        decreases l.pairs@.len() - j,
    {
        if is_pairs(a, &l.pairs[j], u) {
            proof {
                reveal(covered);
                assert(pairs_by(*a, l.pairs@[j as int], *u));
            }
            return true;
        }
        j += 1;
    }
    let mut j: usize = 0;
    while j < l.counts.len()
        decreases l.counts@.len() - j,
    {
        if is_count(a, &l.counts[j]) {
            proof {
                reveal(covered);
                assert(count_by(*a, l.counts@[j as int]));
            }
            return true;
        }
        j += 1;
    }
    false
}

/// **Looks up every fact of the plan's uploads in the plan's laws**, once at verified startup. It
/// returns the facts that no law gives, which are then evaluated on each block ([`ask_facts`]). It
/// refuses a part that does not lie in the block, and the error names it.
pub fn cover_uploads(ks: &[ContractData], us: &[BlockUpload], l: &Laws, len: usize) -> (r: Result<
    Vec<(usize, usize)>,
    UploadFault,
>)
    requires
        uploads_ordered(ks@, us@),
    ensures
        r matches Ok(asked) ==> uploads_covered(ks@, us@, *l, asked@, len as int),
{
    let mut asked: Vec<(usize, usize)> = Vec::new();
    let mut x: usize = 0;
    while x < us.len()
        invariant
            x <= us@.len(),
            uploads_ordered(ks@, us@),
            forall|y: int|
                0 <= y < x && (#[trigger] us@[y]).like is None ==> upload_covered(
                    stated(ks@, us@[y].contract as int),
                    us@[y],
                    *l,
                    asked@,
                    y,
                    len as int,
                ),
        decreases us@.len() - x,
    {
        let u = &us[x];
        let ghost before = asked@;
        if u.like.is_none() {
            proof {
                reveal(uploads_ordered);
                reveal(upload_fits);
                assert(upload_fits(ks@, us@[x as int]));
            }
            if u.part.end < u.part.start || u.part.end > len {
                return Err(UploadFault { unit: u.unit, fact: 0, cause: FactCause::NoValue });
            }
            let facts = &ks[u.contract].events[0].int_post;
            let mut i: usize = 0;
            while i < facts.len()
                invariant
                    i <= facts@.len() == u.from@.len(),
                    before.len() <= asked@.len(),
                    forall|k: int| 0 <= k < before.len() ==> asked@[k] == #[trigger] before[k],
                    forall|k: int|
                        0 <= k < i && u.from@[k] is Block ==> given(#[trigger] facts@[k], *u, *l)
                            || is_asked(asked@, x as int, k),
                decreases facts@.len() - i,
            {
                if matches!(u.from[i], FactFrom::Block) && !is_covered(&facts[i], u, l)
                    && !is_part_covered(&facts[i], u, l) {
                    let ghost had = asked@;
                    asked.push((x, i));
                    proof {
                        lemma_last_asked(asked@);
                        assert forall|k: int| 0 <= k < i && u.from@[k] is Block implies given(
                            #[trigger] facts@[k],
                            *u,
                            *l,
                        ) || is_asked(asked@, x as int, k) by {
                            if !given(facts@[k], *u, *l) {
                                lemma_still_asked((had, asked@), x as int, k);
                            }
                        }
                    }
                }
                i += 1;
            }
            proof {
                assert(facts@ == stated(ks@, u.contract as int));
                reveal(upload_covered);
            }
        }
        proof {
            assert forall|y: int|
                0 <= y < x && (#[trigger] us@[y]).like is None implies upload_covered(
                stated(ks@, us@[y].contract as int),
                us@[y],
                *l,
                asked@,
                y,
                len as int,
            ) by {
                lemma_more_asked(
                    stated(ks@, us@[y].contract as int),
                    us@[y],
                    *l,
                    (before, asked@),
                    y,
                    len as int,
                );
            }
        }
        x += 1;
    }
    proof {
        reveal(uploads_covered);
    }
    Ok(asked)
}

/// A fact that is one of the laws holds in every memory that has the block at both ends of the
/// upload.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_covered(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    a: AssertData,
    l: Laws,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        covered(a, u, l) && laws_hold(b, params, l),
    ensures
        fact_in(ma.0, ma.1, a),
{
    reveal(covered);
    reveal(laws_hold);
    if exists|j: int| 0 <= j < l.lines@.len() && fact_by(a, #[trigger] l.lines@[j], u) {
        let j = choose|j: int| 0 <= j < l.lines@.len() && fact_by(a, #[trigger] l.lines@[j], u);
        lemma_fact_by(ma, b, params, u, a, l.lines@[j]);
    } else if exists|j: int| 0 <= j < l.onces@.len() && once_by(a, #[trigger] l.onces@[j], u) {
        let j = choose|j: int| 0 <= j < l.onces@.len() && once_by(a, #[trigger] l.onces@[j], u);
        lemma_once_by(ma, b, params, u, a, l.onces@[j]);
    } else if exists|j: int|
        0 <= j < l.guarded@.len() && fact_guarded(a, #[trigger] l.guarded@[j], u) {
        let j = choose|j: int|
            0 <= j < l.guarded@.len() && fact_guarded(a, #[trigger] l.guarded@[j], u);
        lemma_guarded_by(ma, b, params, u, a, l.guarded@[j]);
    } else if exists|j: int| 0 <= j < l.aparts@.len() && apart_by(a, #[trigger] l.aparts@[j], u) {
        let j = choose|j: int| 0 <= j < l.aparts@.len() && apart_by(a, #[trigger] l.aparts@[j], u);
        lemma_apart_by(ma, b, params, u, a, l.aparts@[j]);
    } else if exists|j: int| 0 <= j < l.pairs@.len() && pairs_by(a, #[trigger] l.pairs@[j], u) {
        let j = choose|j: int| 0 <= j < l.pairs@.len() && pairs_by(a, #[trigger] l.pairs@[j], u);
        lemma_pairs_by(ma, b, params, u, a, l.pairs@[j]);
    } else {
        let j = choose|j: int| 0 <= j < l.counts@.len() && count_by(a, #[trigger] l.counts@[j]);
        lemma_count_by(ma, params, a, l.counts@[j]);
    }
}

/// One upload has its facts.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_upload_covered(
    b: Seq<u8>,
    params: Seq<i64>,
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
    x: int,
    l: Laws,
    asked: Seq<(usize, usize)>,
)
    requires
        0 <= x < us.len() && upload_fits(ks, us[x]) && upload_covered(
            stated(ks, us[x].contract as int),
            us[x],
            l,
            asked,
            x,
            b.len() as int,
        ),
        laws_hold(b, params, l) && asked_hold(b, params, ks, us, asked),
    ensures
        upload_holds(b, params, stated(ks, us[x].contract as int), us[x]),
{
    let u = us[x];
    reveal(upload_fits);
    reveal(upload_covered);
    reveal(upload_holds);
    let facts = stated(ks, u.contract as int);
    assert(parts_inside(upload_ends(u), b.len() as int)) by {
        reveal(parts_inside);
    }
    assert forall|m: Mem, args: Args, i: int| #[trigger]
        block_in(m, args, upload_ends(u), b) && params_are(params, args) && 0 <= i < facts.len()
            && !(u.from@[i] is Table) implies fact_in(m, args, #[trigger] facts[i]) by {
        if u.from@[i] is Block && covered(facts[i], u, l) {
            lemma_covered((m, args), b, params, u, facts[i], l);
        } else if u.from@[i] is Block && part_covered(facts[i], u, l) {
            reveal(part_covered);
            let (whole, j) = choose|whole: AssertData, j: int|
                0 <= j < l.counts@.len() && covered(whole, u, l) && #[trigger] part_by(
                    facts[i],
                    whole,
                    l.counts@[j],
                );
            lemma_covered((m, args), b, params, u, whole, l);
            assert(count_holds(params, l.counts@[j])) by {
                reveal(laws_hold);
            }
            lemma_part_by((m, args), params, facts[i], whole, l.counts@[j]);
        } else if u.from@[i] is Block {
            assert(is_asked(asked, x, i));
            reveal(is_asked);
            let j = choose|j: int|
                0 <= j < asked.len() && (#[trigger] asked[j]).0 == x && asked[j].1 == i;
            reveal(asked_hold);
            assert(evaluated_fact_holds(b, params, ks, us, asked[j]));
            reveal(one_fact_holds);
        } else {
            assert(of_copy(facts[i], u));
            lemma_copy_in(m, args, facts[i], u, b);
        }
    }
}

/// **If the laws are true of a block, and the asked facts too, the block has every fact of the
/// plan's uploads**, in the form in which the check of all facts gives them (`uploads_hold`).
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_uploads_covered(
    b: Seq<u8>,
    params: Seq<i64>,
    ks: Seq<ContractData>,
    us: Seq<BlockUpload>,
    l: Laws,
    asked: Seq<(usize, usize)>,
)
    requires
        uploads_ordered(ks, us) && uploads_covered(ks, us, l, asked, b.len() as int) && laws_hold(
            b,
            params,
            l,
        ) && asked_hold(b, params, ks, us, asked),
    ensures
        uploads_hold(b, params, ks, us),
{
    reveal(uploads_hold);
    reveal(uploads_ordered);
    reveal(uploads_covered);
    assert forall|x: int| 0 <= x < us.len() implies #[trigger] upload_holds(
        b,
        params,
        stated(ks, us[x].contract as int),
        us[x],
    ) by {
        assert(upload_fits(ks, us[x]));
        if let Some(y) = us[x].like {
            let v = us[y as int];
            assert(upload_like(ks, v, us[x]) && upload_fits(ks, v));
            assert(v.like is None) by {
                reveal(upload_like);
            }
            lemma_upload_covered(b, params, ks, us, y as int, l, asked);
            lemma_like_holds(b, params, ks, v, us[x]);
        } else {
            lemma_upload_covered(b, params, ks, us, x, l, asked);
        }
    }
}

} // verus!
