//! **The check of a block whose words mean nothing to the engine** ([`build_plain`]), for a plan
//! that only proposes (`record_writer/plain.rs`). The caller gives the words. They become a
//! [`PlainBlock`] only if every integer fact holds that the plan's copies from the host state of
//! them.
//!
//! **What is ensured** (`plain_checked`): every memory that has the block's bytes where a copy
//! leaves them has all the facts that the copy states, under the record's parameters
//! (`lemma_plain_fact`). `check_uploads` evaluates them, as for a serving plan. The facts of a
//! cache write depend on the page table on the GPU. They follow from the positions that the caller
//! gives for each batched request (`plain_pages`), where the GPU has the table's words.
//!
//! The block also holds the caller's words, each in its place (`words_placed`).
//!
//! **What is not ensured: what a word means.** A caller may give the page number of another
//! request, the length of another batched request or another token to go on from. If the facts hold
//! of it, the block is taken.
//!
//! - *The memory is still guarded, by the plan and not here.* `verify_plan` asks that each call
//!   stays inside its buffers wherever these facts hold. It also asks that the plan writes into no
//!   allocation that holds a value or an index word which any plan finds at its start
//!   (`proposals::keeps_apart`): no weight, page, state, kept output or page table.
//! - *The proposed token is not guarded.* It may be made from old cached positions of another
//!   request, or from positions that nobody wrote. Then it may be a bad proposal. Nothing here says
//!   which request's cached positions it rests on, except for a plan's own cache: its pages are
//!   those that the engine's table has for the batched request.
//! - *The counts are the caller's.* The parameters lie in the plan's ranges, and only the count of
//!   a cache write is held against the batched requests that the caller gives. A count that is too
//!   small leaves some out, of the facts and of the calls alike, since both take the same
//!   parameters.
#[cfg(verus_keep_ghost)]
use super::super::record_group::in_ranges;
use super::super::record_group::outside;
use super::super::record_uploads::{check_uploads, BlockUploads};
#[cfg(verus_keep_ghost)]
use super::super::record_uploads::FactFrom;
#[cfg(verus_keep_ghost)]
use super::super::record_uploads::{
    stated, upload_ends, upload_holds, uploads_hold, uploads_opened, uploads_ordered,
};
use super::super::record_writer::plain::{write_plain, ProposingPlan, PlainRun, ProposingPlanWriter};
#[cfg(verus_keep_ghost)]
use super::super::record_writer::plain::{plain_plan, runs_inside, words_placed};
#[cfg(verus_keep_ghost)]
use super::super::device_table::buffer_holds_words;
use super::super::FactScratch;
#[cfg(verus_keep_ghost)]
use super::super::{fact_in, params_are};
#[cfg(verus_keep_ghost)]
use super::plain_pages::{
    first_positions_given,
    first_rows::{ends_hold, first_counts, first_hold},
    lemma_table_fact, passes_hold, passes_judged, tables_hold, pass_table_words,
};
use super::plain_pages::{check_passes, PassInputs, RequestsOfPass};
use super::*;

pub use fault::PlainFault;

/// Why a block is refused, in a module of its own: Verus generates accessors for its data variants,
/// which carry no documentation.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use super::super::super::record_uploads::UploadFault;
    use super::super::super::record_writer::WriteFault;
    use super::super::plain_pages::PassFault;
    use vstd::prelude::*;

    verus! {

/// Why the words of a proposing record are not staged.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlainFault {
    /// This parameter is outside the plan's range for it.
    Range(usize),
    /// The words do not fill the block.
    Write(WriteFault),
    /// The plan's parts do not cover the block in order, with no gap and no overlap.
    Parts,
    /// A fact that a copy of the plan states of the block does not hold of it.
    Upload(UploadFault),
    /// The positions that the caller gives for this pass do not fit the block or the block
    /// table.
    Pass { pass: usize, why: PassFault },
}

} // verus!
}

verus! {

/// What a block was checked for.
pub ghost struct PlainCheckInputs {
    /// The plan.
    pub plan: ProposingPlan,
    /// The record's parameters.
    pub params: Seq<i64>,
    /// The words of the block table from which the pages of its batched requests were read; none
    /// for a record that was given no passes.
    pub words: Seq<u32>,
    /// The positions of each pass with which it was judged; none for a record that was given no
    /// passes.
    pub passes: Seq<RequestsOfPass>,
    /// For each batched request, the first cached position with which it was judged: the session's
    /// numbers; none for a record that was given no passes.
    pub first: Seq<u32>,
}

/// **What the check concludes of a block of plain words.** The plan only proposes, and the uploads
/// are all of its copies from the host that state a fact. Each of these facts holds of the block's
/// bytes, those of a cache write wherever the GPU has the table's words. The tables of each cache
/// write have the positions of its pass (`passes_hold`). Each table by which the plan's kernels
/// bound their reads of cached positions from below has the first positions with which the block
/// was judged (`first_hold`), and the lengths by which these reads end are those that the batched
/// requests have after the pass (`ends_hold`). **Of what any other word means it says nothing**
/// (see the module).
// verus-lint: allow(bytes): the block's bytes, which the check judges
#[verifier::opaque]
pub open spec fn plain_checked(bytes: Seq<u8>, made: PlainCheckInputs) -> bool {
    let p = made.plan;
    &&& plain_plan(p)
    &&& parts_cover(p.places.parts@, bytes.len() as int) && parts_apart(p.places.parts@)
        && parts_inside(p.places.parts@, bytes.len() as int)
    &&& in_ranges(made.params, p.d.plans@[p.q].frame.params@)
    &&& uploads_hold(bytes, made.params, p.d.contracts@, p.uploads)
    &&& tables_hold(bytes, made.params, made.words, p.d.contracts@, p.uploads)
    &&& passes_hold(bytes, made.params, made.words, made.passes, p.uploads)
    &&& first_hold(bytes, made.first, p.first, p.uploads) && first_counts(
        made.first,
        p.first,
        made.passes,
    ) && ends_hold(bytes, made.passes, p.first, p.uploads)
}

/// **Every fact that a copy of the plan states holds of a checked block**, in every memory that has
/// its bytes where the copy leaves them. No fact is excepted. For a fact of a cache write, the
/// memory must have the table's words where the fact reads them.
// verus-lint: allow(bytes): the block's bytes, which the check judges
pub proof fn lemma_plain_fact(
    bytes: Seq<u8>,
    made: PlainCheckInputs,
    x: int,
    i: int,
    m: Mem,
    args: Args,
)
    requires
        plain_checked(bytes, made),
        0 <= x < made.plan.uploads.len(),
        0 <= i < stated(made.plan.d.contracts@, made.plan.uploads[x].contract as int).len(),
        block_in(m, args, upload_ends(made.plan.uploads[x]), bytes) && params_are(
            made.params,
            args,
        ),
        made.plan.uploads[x].from@[i] matches FactFrom::Table(ids) ==> buffer_holds_words(
            m,
            args,
            ids.block,
            made.words,
        ),
    ensures
        fact_in(m, args, stated(made.plan.d.contracts@, made.plan.uploads[x].contract as int)[i]),
{
    reveal(plain_checked);
    reveal(uploads_hold);
    reveal(upload_holds);
    let u = made.plan.uploads[x];
    assert(upload_holds(bytes, made.params, stated(made.plan.d.contracts@, u.contract as int), u));
    if u.from@[i] is Table {
        lemma_table_fact(
            bytes,
            made.params,
            made.words,
            (made.plan.d.contracts@, made.plan.uploads),
            (x, i),
            m,
            args,
        );
    }
}

/// **A block of plain words that the check accepted**: the only value that fills an inbox of a plan
/// that only proposes. [`build_plain`] alone makes one.
pub struct PlainBlock {
    bytes: Vec<u8>,
    parts: Vec<InboxPart>,
    params: Vec<i64>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: what the block was checked for"))]
    made: Ghost<PlainCheckInputs>,
}

impl PlainBlock {
    /// The block's bytes.
    // verus-lint: allow(bytes): the block's bytes, which the check judges
    pub closed spec fn block(self) -> Seq<u8> {
        self.bytes@
    }

    /// What it was checked for.
    pub closed spec fn made(self) -> PlainCheckInputs {
        self.made@
    }

    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        self.parts@ == self.made@.plan.places.parts@ && self.params@ == self.made@.params
            && plain_checked(self.bytes@, self.made@)
    }

    /// The bytes, and what the check concluded of them.
    pub fn bytes(&self) -> (r: &[u8])
        ensures
            r@ == self.block() && plain_checked(self.block(), self.made()),
    {
        proof {
            use_type_invariant(self);
        }
        self.bytes.as_slice()
    }

    /// The parts: which bytes go to which host buffer.
    pub fn parts(&self) -> (r: &[InboxPart])
        ensures
            r@ == self.made().plan.places.parts@,
    {
        proof {
            use_type_invariant(self);
        }
        self.parts.as_slice()
    }

    /// The parameters that the block was checked under: the record's arguments must be these.
    pub fn params(&self) -> (r: &[i64])
        ensures
            r@ == self.made().params,
    {
        proof {
            use_type_invariant(self);
        }
        self.params.as_slice()
    }

    /// The memory of the block, for the next record's block. What the check concluded of it ends
    /// here.
    pub fn into_bytes(self) -> (r: Vec<u8>)
        ensures
            r@ == self.block(),
    {
        self.bytes
    }
}

/// What one invocation of a plan that only proposes is made of.
pub struct ProposingInvocation<'a> {
    /// The plan's writer.
    pub writer: &'a ProposingPlanWriter,
    /// The plan's uploads, with the contracts that state their facts.
    pub uploads: BlockUploads<'a>,
    /// The range of each parameter, from the plan's frame.
    pub ranges: &'a [(i64, i64)],
    /// The record's parameters.
    pub params: &'a [i64],
    /// Every word of the block, in order.
    pub runs: &'a [PlainRun<'a>],
    /// The positions of the record's passes, for a plan whose kernels keep their own keys and
    /// values.
    pub pass: Option<PassInputs<'a>>,
}

impl ProposingInvocation<'_> {
    /// Everything but the caller's numbers belongs to plan `p`.
    // verus-lint: allow(no-new-open-spec): the parts of one plan, named once
    pub open spec fn of_plan(self, p: ProposingPlan) -> bool {
        &&& self.writer.for_plan(p)
        &&& self.uploads.contracts@ == p.d.contracts@ && self.uploads.list@ == p.uploads
            && self.ranges@ == p.d.plans@[p.q].frame.params@
        &&& self.pass matches Some(r) ==> r.table.wf() && r.table.stands() && r.table.width()
            == p.table.width
    }
}

/// **Writes the caller's words into `block` and judges them** by every fact that plan `of` states
/// of them. A refusal names the parameter, the word or the fact, and gives the block back. Nothing
/// of it is staged.
pub fn build_plain(
    given: &ProposingInvocation<'_>,
    of: Ghost<ProposingPlan>,
    block: Vec<u8>,
    scratch: &mut FactScratch,
) -> (r: Result<PlainBlock, (PlainFault, Vec<u8>)>)
    requires
        given.of_plan(of@),
    ensures
        r matches Ok(c) ==> c.made() == (PlainCheckInputs {
            plan: of@,
            params: given.params@,
            words: pass_table_words(given.pass),
            passes: passes_judged(given.pass),
            first: first_positions_given(given.pass),
        }) && plain_checked(c.block(), c.made()),
        r matches Ok(c) ==> words_placed(c.block(), given.runs@) && runs_inside(
            of@.places.parts@,
            given.runs@,
        ),
{
    if let Some(p) = outside(given.params, given.ranges) {
        return Err((PlainFault::Range(p), block));
    }
    let block = match write_plain(given.writer, given.runs, block) {
        Ok(b) => b,
        Err((e, b)) => return Err((PlainFault::Write(e), b)),
    };
    if !parts_ok(given.writer.parts.as_slice(), block.len()) {
        return Err((PlainFault::Parts, block));
    }
    proof {
        reveal(plain_plan);
        reveal(uploads_opened);
    }
    if let Err(e) = check_uploads(
        block.as_slice(),
        given.params,
        given.uploads.contracts,
        given.uploads.list,
        scratch,
    ) {
        return Err((PlainFault::Upload(e), block));
    }
    if let Err((pass, why)) = check_passes(
        block.as_slice(),
        given.params,
        &given.pass,
        &given.uploads,
        given.writer.first.as_slice(),
        of,
    ) {
        return Err((PlainFault::Pass { pass, why }, block));
    }
    let made = Ghost(
        PlainCheckInputs {
            plan: of@,
            params: given.params@,
            words: pass_table_words(given.pass),
            passes: passes_judged(given.pass),
            first: first_positions_given(given.pass),
        },
    );
    proof {
        reveal(plain_checked);
    }
    let (parts, params) = (copy_parts(given.writer.parts.as_slice()), copy_words(given.params));
    Ok(PlainBlock { bytes: block, parts, params, made })
}

} // verus!
