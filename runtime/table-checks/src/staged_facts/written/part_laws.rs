//! **A fact about one GPU's rows is the record's own fact at those rows.** Where several GPUs share
//! the rows of a record, an upload states a fact of its tables for the rows of each GPU, which
//! counts its row `t` as `t + c`. With `t - c` for `t` it is a fact about all rows
//! (`fact_as_step`), and the engine's own count says that a GPU's rows are rows of the record
//! ([`CountLaw`](super::count_laws::CountLaw)). So where a law gives the fact about all rows, no
//! step has to look at the words for the other (`lemma_part_by`). The same goes for a fact about a
//! fixed number of rows from a GPU's first one on (`fact_from_row`).
use super::super::record_uploads::BlockUpload;
#[cfg(verus_keep_ghost)]
use super::count_laws::{count_holds, lemma_own_value, lemma_rest_value, own_term, rest_term, CountLaw};
use super::uploads::{is_covered, Laws};
#[cfg(verus_keep_ghost)]
use super::uploads::covered;
#[cfg(verus_keep_ghost)]
use super::super::{eval::params_are, fact_in, lemma_fact_in};
use coral_plan_analysis::moved_tokens::data::CardTokensData;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::moved_tokens::{
    fact_as_step, linear_sum, parameter_plus, rows_fact, CardTokens,
};
use coral_plan_ir::data::AssertData;
use coral_plan_ir::ids::ParamIx;
use coral_plan_analysis::moved_tokens::data::say_fact;
use coral_plan_dataflow::card_rows::facts::say_from_row;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::facts::{fact_from_row, lemma_fact_from_row, lemma_fact_part};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, guards_defined, guards_hold, in_box, Affine, Args, Mem, ParamId, Point, Var,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::int_fact_holds;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::no_codecs;
use vstd::prelude::*;

#[cfg(test)]
mod tests;

verus! {

/// The rows of the record that the GPU of `l` has.
spec fn rows_of(l: CountLaw) -> CardTokens {
    CardTokens {
        c: l.from as int,
        own: ParamId(l.count_param as nat),
        step: ParamId(l.tokens_param as nat),
    }
}

/// Fact `a` says of the rows of the GPU of `l` what `whole` says of all rows of the record, or of a
/// fixed number of rows from that GPU's first one on what `whole` says of all rows up to them.
#[verifier::opaque]
pub closed spec fn part_by(a: AssertData, whole: AssertData, l: CountLaw) -> bool {
    fact_as_step(a.den(), whole.den(), rows_of(l)) || exists|n: int| #[trigger]
        fact_from_row(a.den(), whole.den(), l.from as int, n)
}

/// **Fact `a` is a GPU's part of a fact that a law gives.**
#[verifier::opaque]
pub open spec fn part_covered(a: AssertData, u: BlockUpload, l: Laws) -> bool {
    exists|whole: AssertData, j: int|
        0 <= j < l.counts@.len() && covered(whole, u, l) && #[trigger] part_by(
            a,
            whole,
            l.counts@[j],
        )
}

/// Decides `part_covered`: the fact is said of all rows, for each GPU's first row, and that one is
/// looked up in the laws.
pub fn is_part_covered(a: &AssertData, u: &BlockUpload, l: &Laws) -> (r: bool)
    ensures
        r ==> part_covered(*a, *u, *l),
{
    let mut j: usize = 0;
    while j < l.counts.len()
        decreases l.counts@.len() - j,
    {
        let of = &l.counts[j];
        let rows = CardTokensData {
            c: of.from,
            own: ParamIx(of.count_param),
            step: ParamIx(of.tokens_param),
        };
        let whole = match say_fact(a, rows) {
            Some(whole) => Some(whole),
            None => say_from_row(a, of.from),
        };
        if let Some(whole) = whole {
            if is_covered(&whole, u, l) {
                proof {
                    reveal(part_covered);
                    assert(part_by(*a, whole, l.counts@[j as int])) by {
                        reveal(part_by);
                    }
                }
                return true;
            }
        }
        j += 1;
    }
    false
}

/// The rows that a GPU counts are rows of the record, as the fact that a card's unit takes.
proof fn lemma_rows_fact(m: Mem, args: Args, params: Seq<i64>, l: CountLaw)
    requires
        params_are(params, args) && count_holds(params, l),
    ensures
        int_fact_holds(m, args, rows_fact(rows_of(l), true)),
{
    reveal(rows_fact);
    let x = rows_of(l);
    let (g, e) = (own_term(-1, l.count_param), rest_term(-l.from, l.tokens_param, l.count_param));
    let (y, z) = (
        params[l.count_param as int] - 1,
        params[l.tokens_param as int] - l.from - params[l.count_param as int],
    );
    assert(l.tokens_param < params.len() && l.count_param < params.len() && (y >= 0 ==> z >= 0))
        by {
        reveal(count_holds);
    }
    let f = rows_fact(x, true);
    let gs = f->AllHold_guards;
    assert(gs =~= seq![g]) by {
        assert(parameter_plus(x.own, -1).terms =~= g.linear.terms);
        assert(parameter_plus(x.own, -1).stride_terms =~= g.linear.stride_terms);
        assert(gs[0].words =~= g.words);
    }
    assert(f->AllHold_conclusion == e) by {
        let s = linear_sum(-x.c, seq![(1, Var::Param(x.step)), (-1, Var::Param(x.own))]);
        assert(s.terms =~= e.linear.terms && s.stride_terms =~= e.linear.stride_terms);
        assert(f->AllHold_conclusion.words =~= e.words);
    }
    assert forall|q: Point| #[trigger] in_box(args, q, 0, f->AllHold_bounds) implies guards_defined(
        m,
        args,
        q,
        gs,
    ) && (guards_hold(m, args, q, gs) ==> (eval_affine(m, args, q, e) matches Some(v) && v
        >= 0)) by {
        lemma_own_value(m, args, params, q, -1, l.count_param);
        lemma_rest_value(m, args, params, q, -l.from, l.tokens_param, l.count_param);
        assert(eval_affine(m, args, q, gs[0]) == Some(y));
    }
}

/// **A fact of all rows gives the same of a GPU's rows**, in every memory.
pub(in crate::staged_facts) proof fn lemma_part_by(
    ma: (Mem, Args),
    params: Seq<i64>,
    a: AssertData,
    whole: AssertData,
    l: CountLaw,
)
    requires
        params_are(params, ma.1) && count_holds(params, l),
        part_by(a, whole, l) && fact_in(ma.0, ma.1, whole),
    ensures
        fact_in(ma.0, ma.1, a),
{
    let (m, args) = ma;
    reveal(part_by);
    assert(int_fact_holds(m, args, whole.den())) by {
        reveal(fact_in);
    }
    if fact_as_step(a.den(), whole.den(), rows_of(l)) {
        lemma_rows_fact(m, args, params, l);
        lemma_fact_part(m, args, a.den(), whole.den(), rows_of(l), true);
    } else {
        let n = choose|n: int| #[trigger] fact_from_row(a.den(), whole.den(), l.from as int, n);
        lemma_fact_from_row(m, args, a.den(), whole.den(), l.from as int, n);
    }
    assert(!(a is Stores)) by {
        reveal(fact_as_step);
        reveal(fact_from_row);
        reveal(AssertData::den);
    }
    lemma_fact_in(no_codecs(), m, args, IMap::empty(), a, IMap::empty());
}

} // verus!
