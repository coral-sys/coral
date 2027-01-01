//! **The scores that a chip makes are the operator's of its part** (`lemma_scores_are_the_parts`):
//! `coral/block-scores`, the score of each closed entry of the part, and 0 behind the last one. How
//! many there are is another operator's ([`super::part_counted`]).
//!
//! What is asked of the index is said of the entries that the contract names (`index_has`): entry
//! `e` of the row's text lies on the page that the text's list has at `e / each`, in line
//! `e mod each`, and reads as the contract's numbers wherever these are known. Of every other cell,
//! and of a page that is listed for no closed entry, nothing is asked.
#[cfg(verus_keep_ghost)]
use super::{
    elements::lemma_row_is, last_rows::*, rows::*, search_entries::*,
    search_members::lemma_member_lengths, search_places::*, search_rows::*, search_scores::*,
};
use super::{rows::TensorNumbers, search_entries::IndexArrays, search_rows::AskedValues};
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Number, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::{
    choice::entry_row,
    choice_by_scores::{
        block_scores_exact, entries_of, entry_at, law::lemma_entries_of, worth, BlockScores,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_basic_div, lemma_div_is_ordered, lemma_div_pos_is_pos, lemma_fundamental_div_mod,
        lemma_fundamental_div_mod_converse, lemma_mod_bound,
    },
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is asked
/// What a node of scores is made of: the rows' queries and weights, each row's text and its end,
/// and the index.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct ScoreValues {
    /// The queries, the weights, the texts and the entries.
    pub asked: AskedValues,
    /// The index.
    pub index: IndexArrays,
    /// `[rows]`: how many entries of its text a row may read.
    pub closed: HloMeaning,
    /// The chip's part.
    pub part: HloMeaning,
}

/// What a node of scores is made of but for the entries, which its text makes of the index.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct GivenScores {
    /// `[rows, heads, width]`.
    pub query: HloMeaning,
    /// `[rows, heads]`.
    pub weights: HloMeaning,
    /// `[rows]`: each row's text.
    pub text: HloMeaning,
    /// `[rows]`: how many entries of it the row may read.
    pub closed: HloMeaning,
    /// The index.
    pub index: IndexArrays,
    /// The chip's part.
    pub part: HloMeaning,
}

impl GivenScores {
    /// With the entries.
    pub(crate) open spec fn and(self, entries: HloMeaning) -> ScoreValues {
        ScoreValues {
            asked: AskedValues {
                query: self.query,
                weights: self.weights,
                text: self.text,
                entries,
            },
            index: self.index,
            closed: self.closed,
            part: self.part,
        }
    }
}

impl ScoreValues {
    /// Without them.
    pub(crate) open spec fn given(self) -> GivenScores {
        GivenScores {
            query: self.asked.query,
            weights: self.asked.weights,
            text: self.asked.text,
            closed: self.closed,
            index: self.index,
            part: self.part,
        }
    }
}

/// A text's closed entries, as the contract has them: an entry's codes, and its scales.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct ClosedEntries {
    /// The codes.
    pub codes: Seq<TensorNumbers>,
    /// The scales: one an entry.
    pub scales: Seq<TensorNumbers>,
    /// The types that the contract reads them in.
    pub of: (Element, Element),
}

/// Entry `e` of text `r` lies where its list says, and reads as the contract's numbers.
pub(crate) open spec fn entry_kept(
    z: IndexSizes,
    x: IndexArrays,
    (w, c): (RunStart, int),
    r: int,
    of: ClosedEntries,
    e: int,
) -> bool {
    let (page, line) = (told_at((x.lists)(w), c, (r, e / z.each as int)), e % z.each as int);
    &&& page is Int && 0 <= page->Int_0 < z.stored
    &&& forall|i: int|
        0 <= i < z.width && is_known(of.of.0, of.codes[e].get(i)) ==> code_read(
            w,
            x.kept.0,
            #[trigger] number_at((x.codes)(w), c, (page->Int_0, line), i),
        ) == HloNum::Real(real_of(of.codes[e].get(i)))
    &&& is_known(of.of.1, of.scales[e].get(0)) ==> scale_read(
        w,
        x.kept.1,
        told_at((x.scales)(w), c, (page->Int_0, line)),
    ) == HloNum::Real(real_of(of.scales[e].get(0)))
}

/// **The index has text `r`'s closed entries.**
#[verifier::opaque]
pub(crate) open spec fn index_has(
    z: IndexSizes,
    x: IndexArrays,
    at: (RunStart, int),
    r: int,
    of: ClosedEntries,
) -> bool {
    &&& of.codes.len() == of.scales.len()
    &&& forall|e: int| 0 <= e < of.codes.len() ==> #[trigger] entry_kept(z, x, at, r, of, e)
}

// ---------------------------------------------------------------- Which entry
/// The entry at place `j` of part `p` is on the page that stands there.
pub(crate) proof fn lemma_entry_listed(z: IndexSizes, p: int, j: int)
    requires
        0 < z.each && 0 < z.parts && 0 <= p < z.parts && 0 <= j,
    ensures
        ({
            let e = entry_at(z.each as nat, z.parts as nat, p, j);
            &&& 0 <= e && e / z.each as int == listed_page(z, j, p)
            &&& e % z.each as int == j % z.each as int
        }),
{
    let (each, parts) = (z.each as int, z.parts as int);
    let (a, line) = (j / each, j % each);
    lemma_fundamental_div_mod(j, each);
    lemma_mod_bound(j, each);
    lemma_div_pos_is_pos(j, each);
    lemma_mul_nonnegative(a, parts);
    let page = a * parts + p;
    lemma_mul_nonnegative(page, each);
    lemma_fundamental_div_mod_converse(page * each + line, each, page, line);
}

/// **What stands there is the contract's entry**, if its numbers are known.
proof fn lemma_line_is_entry(
    z: IndexSizes,
    x: IndexArrays,
    (part, entries): (HloMeaning, HloMeaning),
    at: (RunStart, int),
    (p, r, j): (int, int, int),
    of: ClosedEntries,
)
    requires
        at.0.exact && z.fit() && 0 < z.width && entries_stand(z, x, part, entries),
        index_has(z, x, at, r, of) && is_list(of.of.0, of.codes) && is_list(of.of.1, of.scales),
        (part(at.0).at)(at.1, Seq::<int>::empty()) == HloNum::Int(p) && 0 <= p < z.parts,
        0 <= r < z.texts && 0 <= j < z.places(),
        ({
            let e = entry_at(z.each as nat, z.parts as nat, p, j);
            e < of.codes.len() && of.codes[e].len() == z.width && of.scales[e].len() == 1
        }),
    ensures
        ({
            let (w, c) = at;
            let e = entry_at(z.each as nat, z.parts as nat, p, j);
            let (codes, scales) = (list_of(of.codes), list_of(of.scales));
            &&& line_known(entries, w, c, (r, j), z.width)
            &&& line_at(entries, w, c, (r, j), z.width) == entry_row(
                codes[e],
                scales[e],
                z.width as nat,
            )
        }),
{
    let (w, c) = at;
    let e = entry_at(z.each as nat, z.parts as nat, p, j);
    lemma_entry_listed(z, p, j);
    assert(entry_kept(z, x, at, r, of, e) && 0 <= e < of.scales.len()) by {
        reveal(index_has);
    }
    let page = told_at((x.lists)(w), c, (r, listed_page(z, j, p)))->Int_0;
    let (codes, scales) = (list_of(of.codes), list_of(of.scales));
    let row = entry_row(codes[e], scales[e], z.width as nat);
    assert(codes[e].len() == z.width && scales[e].len() == 1) by {
        reveal(list_of);
    }
    assert forall|i: int| 0 <= i < z.width implies #[trigger] number_at(entries(w), c, (r, j), i)
        == HloNum::Real(row[i]) by {
        assert(entry_stands(z, x, part, entries, at, (p, page), (r, j, i))) by {
            reveal(entries_stand);
        }
        assert(is_known(of.of.0, of.codes[e].get(i)) && is_known(of.of.1, of.scales[e].get(0))) by {
            reveal(is_list);
        }
        assert(code_read(w, x.kept.0, number_at((x.codes)(w), c, (page, j % z.each as int), i))
            == HloNum::Real(real_of(of.codes[e].get(i))));
        lemma_basic_div(i, z.width as int);
        assert(codes[e][i] == real_of(of.codes[e].get(i)) && scales[e][0] == real_of(
            of.scales[e].get(0),
        )) by {
            reveal(list_of);
        }
        reveal(two);
        reveal(two_reals);
    }
    assert(line_at(entries, w, c, (r, j), z.width) =~= row);
}

// ---------------------------------------------------------------- The list
/// The words of the node on one chip.
pub(crate) open spec fn score_words(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    p: int,
) -> bool {
    &&& words.len() == 8 && words[0] == s.heads && words[1] == s.width && words[3] == s.width
    &&& words[4] == z.each && words[5] == z.parts && words[6] == p && words[7] == s.places
    &&& s.width == z.width && s.places == z.places() && 0 < s.width && s.places < u64::MAX
}

/// The scores with 0 where nothing is to be read.
pub(crate) open spec fn scores_kept(
    s: ScoreSizes,
    score: HloMeaning,
    seen: HloMeaning,
) -> HloMeaning {
    means::select(seen, score, means::constant(Number::Int(0), s.all()), s.all())
}

/// The sizes of the places.
// verus-lint: allow(no-new-open-spec): the sizes of the scores, which a public promise names
pub open(crate) spec fn places_text(s: ScoreSizes, z: IndexSizes) -> PlacesText {
    PlacesText { rows: s.rows, places: s.places, parts: z.parts, each: z.each }
}

/// **Number `h * width + e` of a row's queries is number `e` of head `h`.**
pub(crate) open spec fn query_in_heads(
    s: ScoreSizes,
    query: HloMeaning,
    flat: HloMeaning,
    (w, c): (RunStart, int),
    t: int,
) -> bool {
    &&& flat(w).ty.shape == seq![s.rows, (s.heads * s.width) as u64] && float_format(
        flat(w).ty.element,
    )
    &&& s.heads * s.width <= u64::MAX
    &&& forall|h: int, e: int|
        0 <= h < s.heads && 0 <= e < s.width ==> #[trigger] number_at(query(w), c, (t, h), e)
            == cell(flat(w), c, t, h * s.width + e)
}

/// What is asked of a row, beside the index: its text and its end, and that the weights are the
/// node's own.
pub(crate) open spec fn row_given(
    s: ScoreSizes,
    z: IndexSizes,
    x: GivenScores,
    flat: HloMeaning,
    (w, c): (RunStart, int),
    (p, t, r, n): (int, int, int, nat),
) -> bool {
    &&& w.exact && 0 <= t < s.rows && 0 <= r < z.texts && 0 <= p < z.parts
    &&& ((x.part)(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p)
    &&& index_at((x.text)(w), c, t) == HloNum::Int(r)
    &&& index_at((x.closed)(w), c, t) == HloNum::Int(n as int)
    &&& query_in_heads(s, x.query, flat, (w, c), t)
    &&& (x.weights)(w).ty.shape == seq![s.rows, s.heads] && float_format((x.weights)(w).ty.element)
}

/// The row's operands as the operator takes them.
pub(crate) open spec fn score_operands(
    x: ScoreValues,
    flat: HloMeaning,
    (codes, scales): (ListMeaning, ListMeaning),
    of: (Element, Element),
) -> Seq<OperandMeaning> {
    seq![
        OperandMeaning::Rows(flat),
        OperandMeaning::Rows(x.asked.weights),
        OperandMeaning::List(of.0, codes),
        OperandMeaning::List(of.1, scales),
    ]
}

/// A known row asks: its queries head by head, and its weights.
proof fn lemma_row_asks(
    s: ScoreSizes,
    x: ScoreValues,
    flat: HloMeaning,
    (w, c): (RunStart, int),
    t: int,
)
    requires
        query_in_heads(s, x.asked.query, flat, (w, c), t) && is_row(flat(w), c, t),
        (x.asked.weights)(w).ty.shape == seq![s.rows, s.heads] && float_format(
            (x.asked.weights)(w).ty.element,
        ) && is_row((x.asked.weights)(w), c, t),
    ensures
        row_asks(s, x.asked, (w, c), t),
        forall|h: int, e: int|
            0 <= h < s.heads && 0 <= e < s.width ==> #[trigger] line_at(
                x.asked.query,
                w,
                c,
                (t, h),
                s.width,
            )[e] == row_of(flat(w), c, t)[h * s.width + e],
        forall|h: int|
            0 <= h < s.heads ==> real_of(#[trigger] told_at((x.asked.weights)(w), c, (t, h)))
                == row_of((x.asked.weights)(w), c, t)[h],
{
    let weights = (x.asked.weights)(w);
    assert forall|h: int, e: int| 0 <= h < s.heads && 0 <= e < s.width implies #[trigger] number_at(
        (x.asked.query)(w),
        c,
        (t, h),
        e,
    ) is Real && 0 <= h * s.width + e < s.heads * s.width by {
        lemma_mul_inequality(h + 1, s.heads as int, s.width as int);
        lemma_mul_is_distributive_add_other_way(s.width as int, h, 1);
        lemma_mul_basics(s.width as int);
        lemma_mul_nonnegative(h, s.width as int);
        reveal(is_row);
        assert(is_known(flat(w).ty.element, cell(flat(w), c, t, h * s.width + e)));
    }
    assert forall|h: int| 0 <= h < s.heads implies #[trigger] line_known(
        x.asked.query,
        w,
        c,
        (t, h),
        s.width,
    ) by {}
    assert forall|h: int| 0 <= h < s.heads implies (#[trigger] told_at(weights, c, (t, h))) is Real
        && real_of(told_at(weights, c, (t, h))) == row_of(weights, c, t)[h] by {
        reveal(is_row);
        reveal(row_of);
        assert(is_known(weights.ty.element, cell(weights, c, t, h)));
    }
    assert forall|h: int, e: int| 0 <= h < s.heads && 0 <= e < s.width implies #[trigger] line_at(
        x.asked.query,
        w,
        c,
        (t, h),
        s.width,
    )[e] == row_of(flat(w), c, t)[h * s.width + e] by {
        assert(number_at((x.asked.query)(w), c, (t, h), e) is Real);
        reveal(row_of);
    }
    reveal(row_asks);
}

/// The worth of the entry at place `j`, by what the program has and by the operator's inputs.
proof fn lemma_worth_is(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    x: ScoreValues,
    flat: HloMeaning,
    at: (RunStart, int),
    (p, t, r, j): (int, int, int, int),
    of: ClosedEntries,
)
    requires
        score_words(words, (s, z), p) && z.fit() && at.0.exact && 0 <= p < z.parts,
        entries_stand(z, x.index, x.part, x.asked.entries) && index_has(z, x.index, at, r, of),
        ((x.part)(at.0).at)(at.1, Seq::<int>::empty()) == HloNum::Int(p),
        query_in_heads(s, x.asked.query, flat, at, t) && is_row(flat(at.0), at.1, t),
        (x.asked.weights)(at.0).ty.shape == seq![s.rows, s.heads] && float_format(
            (x.asked.weights)(at.0).ty.element,
        ) && is_row((x.asked.weights)(at.0), at.1, t),
        is_list(of.of.0, of.codes) && is_list(of.of.1, of.scales),
        0 <= r < z.texts && 0 <= j < s.places,
        ({
            let e = entry_at(z.each as nat, z.parts as nat, p, j);
            e < of.codes.len() && of.codes[e].len() == z.width && of.scales[e].len() == 1
        }),
    ensures
        ({
            let ins = seq![
                seq![row_of(flat(at.0), at.1, t)],
                seq![row_of((x.asked.weights)(at.0), at.1, t)],
                list_of(of.codes),
                list_of(of.scales),
            ];
            &&& line_known(x.asked.entries, at.0, at.1, (r, j), s.width)
            &&& worth_to_row(s, x.asked, at, (t, r, j)) == worth(
                words,
                ins,
                entry_at(z.each as nat, z.parts as nat, p, j),
            )
        }),
{
    let (w, c) = at;
    let e = entry_at(z.each as nat, z.parts as nat, p, j);
    let (q, v) = (row_of(flat(w), c, t), row_of((x.asked.weights)(w), c, t));
    let ins = seq![seq![q], seq![v], list_of(of.codes), list_of(of.scales)];
    lemma_line_is_entry(z, x.index, (x.part, x.asked.entries), at, (p, r, j), of);
    lemma_row_asks(s, x, flat, at, t);
    let entry = line_at(x.asked.entries, w, c, (r, j), s.width);
    let queries = |h: int| line_at(x.asked.query, w, c, (t, h), s.width);
    assert(q.len() == words[0] * words[1]) by {
        reveal(row_of);
    }
    assert forall|h: int, i: int| 0 <= h < words[0] && 0 <= i < words[1] implies #[trigger] queries(
        h,
    )[i] == ins[0][0][h * words[1] + i] by {
        assert(line_at(x.asked.query, w, c, (t, h), s.width)[i] == q[h * s.width + i]);
    }
    lemma_is_worth(words, ins, e, (queries, entry));
    let mine = |h: int|
        head_adds(
            line_at(x.asked.query, w, c, (t, h), s.width),
            entry,
            real_of(told_at((x.asked.weights)(w), c, (t, h))),
        );
    let theirs = |h: int| head_adds(queries(h), entry, ins[1][0][h]);
    coral_math::sum::lemma_sum_range_ext(mine, theirs, 0, s.heads as int);
}

/// **At the place of an entry that the row may not read stands 0**, whatever the index has there:
/// a number, none at all, or another request's. Nothing is asked of the entry, of its page, of the
/// row's queries or of its weights.
proof fn lemma_unread_is_zero(
    (s, z): (ScoreSizes, IndexSizes),
    (raw, closed, part): (HloMeaning, HloMeaning, HloMeaning),
    (w, c): (RunStart, int),
    (t, j): (int, int),
    (p, n): (int, int),
)
    requires
        w.exact && places_text(s, z).fits() && 0 <= p < z.parts && 0 <= j < s.places,
        (part(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
        index_at(closed(w), c, t) == HloNum::Int(n),
        n <= entry_at(z.each as nat, z.parts as nat, p, j),
    ensures
        cell(scores_kept(s, raw, seen_entries(places_text(s, z), (closed, part)))(w), c, t, j)
            == HloNum::Real(0real),
{
    lemma_seen_at(places_text(s, z), (closed, part), (w, c), (t, j), (p, n));
    reveal(select);
    reveal(number);
}

/// The row's operands, as the operator takes them.
pub(crate) open spec fn inputs_of(
    x: ScoreValues,
    flat: HloMeaning,
    (w, c, t): (RunStart, int, int),
    given: ClosedEntries,
) -> Seq<Seq<Tensor>> {
    seq![
        seq![row_of(flat(w), c, t)],
        seq![row_of((x.asked.weights)(w), c, t)],
        list_of(given.codes),
        list_of(given.scales),
    ]
}

/// Each member has the length that the words say.
pub(crate) open spec fn members_fit(z: IndexSizes, given: ClosedEntries) -> bool {
    &&& given.scales.len() == given.codes.len()
    &&& forall|e: int|
        0 <= e < given.codes.len() ==> (#[trigger] given.codes[e]).len() == z.width
            && given.scales[e].len() == 1
}

/// That of one member.
proof fn lemma_member_fits(z: IndexSizes, given: ClosedEntries, e: int)
    requires
        members_fit(z, given),
        0 <= e,
        e < given.codes.len(),
    ensures
        given.codes[e].len() == z.width,
        given.scales[e].len() == 1,
{
    let member = given.codes[e];
    assert(member.len() == z.width);
}

/// **One place**: whether it has an entry that the row may read, and then the entry's worth,
/// else 0.
proof fn lemma_place_right(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    (x, flat, raw): (ScoreValues, HloMeaning, HloMeaning),
    given: ClosedEntries,
    (w, c): (RunStart, int),
    (p, t, r, j): (int, int, int, int),
)
    requires
        score_words(words, (s, z), p) && z.fit() && places_text(s, z).fits(),
        entries_stand(z, x.index, x.part, x.asked.entries),
        rows_right(s, z.texts, x.asked, (0, s.rows as int), raw) && 0 <= j < s.places,
        row_given(s, z, x.given(), flat, (w, c), (p, t, r, given.codes.len())),
        index_has(z, x.index, (w, c), r, given) && members_fit(z, given),
        is_row(flat(w), c, t) && is_row((x.asked.weights)(w), c, t),
        is_list(given.of.0, given.codes) && is_list(given.of.1, given.scales),
    ensures
        ({
            let m = entries_of(z.each as nat, z.parts as nat, p, given.codes.len());
            let seen = seen_entries(places_text(s, z), (x.closed, x.part));
            let e = entry_at(z.each as nat, z.parts as nat, p, j);
            &&& cell(seen(w), c, t, j) == truth(j < m)
            &&& cell(scores_kept(s, raw, seen)(w), c, t, j) == HloNum::Real(
                if j < m {
                    worth(words, inputs_of(x, flat, (w, c, t), given), e)
                } else {
                    0real
                },
            )
        }),
{
    let (at, n) = ((w, c), given.codes.len());
    let e = entry_at(z.each as nat, z.parts as nat, p, j);
    let m = entries_of(z.each as nat, z.parts as nat, p, n);
    lemma_entries_of(z.each as nat, z.parts as nat, p, n, j);
    assert((j < m) == (e < n));
    lemma_seen_at(places_text(s, z), (x.closed, x.part), at, (t, j), (p, n as int));
    if e < n {
        lemma_entry_listed(z, p, j);
        lemma_member_fits(z, given, e);
        lemma_worth_is(words, (s, z), x, flat, at, (p, t, r, j), given);
        lemma_row_asks(s, x, flat, at, t);
        assert(scored_so(s, z.texts, x.asked, (0, s.rows as int), raw, at, (t, r, j))) by {
            reveal(rows_right);
        }
        reveal(select);
    } else {
        lemma_unread_is_zero((s, z), (raw, x.closed, x.part), at, (t, j), (p, n as int));
    }
}

/// **The scores are the operator's of the part**, for a row whose text's closed entries the index
/// has.
pub(crate) proof fn lemma_part_right(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    (x, flat): (ScoreValues, HloMeaning),
    (raw, lists, of): (HloMeaning, (ListMeaning, ListMeaning), (Element, Element)),
    (w, c): (RunStart, int),
    (p, t, r): (int, int, int),
)
    requires
        score_words(words, (s, z), p) && z.fit() && places_text(s, z).fits(),
        entries_stand(z, x.index, x.part, x.asked.entries),
        rows_right(s, z.texts, x.asked, (0, s.rows as int), raw),
        ({
            let (codes, scales) = (lists.0(w, c, t), lists.1(w, c, t));
            &&& row_given(s, z, x.given(), flat, (w, c), (p, t, r, codes.len()))
            &&& index_has(z, x.index, (w, c), r, ClosedEntries { codes, scales, of })
        }),
    ensures
        lowers_at::<BlockScores>(
            words,
            score_operands(x, flat, lists, of),
            scores_kept(s, raw, seen_entries(places_text(s, z), (x.closed, x.part))),
            w,
            c,
            t,
        ),
{
    let out = scores_kept(s, raw, seen_entries(places_text(s, z), (x.closed, x.part)));
    let xs = score_operands(x, flat, lists, of);
    let given = ClosedEntries { codes: lists.0(w, c, t), scales: lists.1(w, c, t), of };
    let (n, places) = (given.codes.len(), s.places as int);
    let ins = tensors_of(xs, w, c, t);
    reveal(lowers_at);
    if all_known(xs, w, c, t) && BlockScores::exact(words, ins) is Some {
        let want = BlockScores::exact(words, ins)->0;
        lemma_inputs_known((x, flat), (lists, of), (w, c, t));
        assert(ins == inputs_of(x, flat, (w, c, t), given));
        lemma_members_fit(words, (s, z), p, given, ins);
        let m = entries_of(z.each as nat, z.parts as nat, p, n);
        lemma_none_below(z, p, n);
        lemma_value_is(words, (s, z), p, (given.codes, ins));
        assert forall|j: int| 0 <= j < want.len() implies #[trigger] cell(out(w), c, t, j)
            == HloNum::Real(want[j]) by {
            lemma_place_right(words, (s, z), (x, flat, raw), given, (w, c), (p, t, r, j));
        }
        assert(out(w).ty == s.all()) by {
            reveal(select);
        }
        lemma_row_is(out(w), c, t, want);
    }
}

/// What the operator's value is, number by number.
proof fn lemma_value_is(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    p: int,
    (codes, ins): (Seq<TensorNumbers>, Seq<Seq<Tensor>>),
)
    requires
        score_words(words, (s, z), p) && ins.len() == 4 && ins[2] == list_of(codes),
        BlockScores::exact(words, ins) is Some && 0 <= p,
    ensures
        ({
            let want = BlockScores::exact(words, ins)->0;
            let m = entries_of(z.each as nat, z.parts as nat, p, codes.len());
            &&& want.len() == s.places && m <= s.places
            &&& forall|j: int|
                0 <= j < s.places ==> #[trigger] want[j] == if j < m {
                    worth(words, ins, entry_at(z.each as nat, z.parts as nat, p, j))
                } else {
                    0real
                }
        }),
{
    reveal(block_scores_exact);
    reveal(list_of);
    assert(ins[2].len() == codes.len());
}

/// The operands that are known are the row's numbers.
proof fn lemma_inputs_known(
    (x, flat): (ScoreValues, HloMeaning),
    (lists, of): ((ListMeaning, ListMeaning), (Element, Element)),
    (w, c, t): (RunStart, int, int),
)
    requires
        all_known(score_operands(x, flat, lists, of), w, c, t),
    ensures
        is_row(flat(w), c, t) && is_row((x.asked.weights)(w), c, t),
        is_list(of.0, lists.0(w, c, t)) && is_list(of.1, lists.1(w, c, t)),
        tensors_of(score_operands(x, flat, lists, of), w, c, t) == inputs_of(
            x,
            flat,
            (w, c, t),
            ClosedEntries { codes: lists.0(w, c, t), scales: lists.1(w, c, t), of },
        ),
{
    reveal(tensors_at);
    let xs = score_operands(x, flat, lists, of);
    let given = ClosedEntries { codes: lists.0(w, c, t), scales: lists.1(w, c, t), of };
    reveal(all_known);
    reveal(tensor_of);
    assert(tensors_at(xs[0], w, c, t) is Some && tensors_at(xs[1], w, c, t) is Some);
    assert(tensors_at(xs[2], w, c, t) is Some && tensors_at(xs[3], w, c, t) is Some);
    assert(tensors_of(xs, w, c, t) =~= inputs_of(x, flat, (w, c, t), given));
}

/// A part has no fewer entries than none.
pub(crate) proof fn lemma_none_below(z: IndexSizes, p: int, n: nat)
    requires
        0 < z.each && 0 < z.parts && 0 <= p < z.parts,
    ensures
        0 <= entries_of(z.each as nat, z.parts as nat, p, n),
{
    let (each, round) = (z.each as int, (z.each as nat * z.parts as nat) as int);
    lemma_mul_inequality(1, z.parts as int, each);
    lemma_mul_is_commutative(each, z.parts as int);
    lemma_mul_basics(each);
    lemma_div_pos_is_pos(n as int, round);
    lemma_mul_nonnegative(n as int / round, each);
}

/// The lists' members have the words' lengths, where the operator has a value.
proof fn lemma_members_fit(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    p: int,
    given: ClosedEntries,
    ins: Seq<Seq<Tensor>>,
)
    requires
        score_words(words, (s, z), p) && ins.len() == 4,
        ins[2] == list_of(given.codes) && ins[3] == list_of(given.scales),
        BlockScores::exact(words, ins) is Some,
    ensures
        members_fit(z, given),
{
    lemma_member_lengths(words, ins, (given.codes, given.scales));
    assert forall|e: int| 0 <= e < given.codes.len() implies (#[trigger] given.codes[e]).len()
        == z.width && given.scales[e].len() == 1 by {
        assert(given.codes[e].len() == words[1]);
    }
}

// ---------------------------------------------------------------- What a text shows
/// The entries and the scores that a text made on the way to `score`.
pub(crate) open spec fn made_by_way(
    (s, z): (ScoreSizes, IndexSizes),
    x: GivenScores,
    (entries, raw): (HloMeaning, HloMeaning),
    score: HloMeaning,
) -> bool {
    &&& entries_stand(z, x.index, x.part, entries)
    &&& rows_right(s, z.texts, x.and(entries).asked, (0, s.rows as int), raw)
    &&& typed_as(raw, s.all())
    &&& score == scores_kept(s, raw, seen_entries(places_text(s, z), (x.closed, x.part)))
}

/// **`score` has the scores of the chip's part**: what a text that makes them shows, and what
/// `lemma_scores_are_the_parts` reads.
#[verifier::opaque]
pub open(crate) spec fn scores_made(
    of: (ScoreSizes, IndexSizes),
    x: GivenScores,
    score: HloMeaning,
) -> bool {
    exists|way: (HloMeaning, HloMeaning)| #[trigger] made_by_way(of, x, way, score)
}

/// Each array has its length, and an i32 counts the entries of a text.
// verus-lint: allow(no-new-open-spec): the sizes of the scores, which a public promise names
pub open(crate) spec fn scores_fit(s: ScoreSizes, z: IndexSizes) -> bool {
    &&& z.fit() && places_text(s, z).fits()
    &&& s.width == z.width && s.places == z.places()
}

/// **An entry without numbers reaches no row that may not read it** (`lemma_unread_is_zero`), of
/// the scores that a text shows to be the part's: the row's place for it has 0. So a row is owed
/// its list whatever lies behind its closed entries.
pub(crate) proof fn lemma_clean_behind_closed(
    (s, z): (ScoreSizes, IndexSizes),
    (x, score): (GivenScores, HloMeaning),
    (w, c): (RunStart, int),
    (t, j): (int, int),
    (p, n): (int, int),
)
    requires
        w.exact && scores_fit(s, z) && scores_made((s, z), x, score),
        0 <= p < z.parts && 0 <= j < s.places,
        ((x.part)(w).at)(c, Seq::<int>::empty()) == HloNum::Int(p),
        index_at((x.closed)(w), c, t) == HloNum::Int(n),
        n <= entry_at(z.each as nat, z.parts as nat, p, j),
    ensures
        cell(score(w), c, t, j) == HloNum::Real(0real),
{
    reveal(scores_made);
    let way = choose|way: (HloMeaning, HloMeaning)| #[trigger] made_by_way((s, z), x, way, score);
    lemma_unread_is_zero((s, z), (way.1, x.closed, x.part), (w, c), (t, j), (p, n));
}

/// **The node of scores is the operator's of the chip's part**, for a row whose text's closed
/// entries the index has.
pub(crate) proof fn lemma_scores_are_the_parts(
    words: Seq<nat>,
    (s, z): (ScoreSizes, IndexSizes),
    (x, flat): (GivenScores, HloMeaning),
    (score, lists, of): (HloMeaning, (ListMeaning, ListMeaning), (Element, Element)),
    (w, c): (RunStart, int),
    (p, t, r): (int, int, int),
)
    requires
        score_words(words, (s, z), p) && scores_fit(s, z) && scores_made((s, z), x, score),
        ({
            let (codes, scales) = (lists.0(w, c, t), lists.1(w, c, t));
            &&& row_given(s, z, x, flat, (w, c), (p, t, r, codes.len()))
            &&& index_has(z, x.index, (w, c), r, ClosedEntries { codes, scales, of })
        }),
    ensures
        lowers_at::<BlockScores>(
            words,
            seq![
                OperandMeaning::Rows(flat),
                OperandMeaning::Rows(x.weights),
                OperandMeaning::List(of.0, lists.0),
                OperandMeaning::List(of.1, lists.1),
            ],
            score,
            w,
            c,
            t,
        ),
{
    reveal(scores_made);
    let way = choose|way: (HloMeaning, HloMeaning)| #[trigger] made_by_way((s, z), x, way, score);
    let (entries, raw) = way;
    let own = (x.and(entries), flat);
    assert(x.and(entries).given() == x);
    lemma_part_right(words, (s, z), own, (raw, lists, of), (w, c), (p, t, r));
}

} // verus!
