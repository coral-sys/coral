//! The tokens a step's chain took in, held so that a chain can grow without a copy of all its
//! tokens.
//!
//! A [`History`] is a list of chunks. Chunks share their storage, so two steps of one chain share
//! the tokens they have in common. The last few tokens lie in the history itself: a step that takes
//! in one token shares the whole list and allocates no memory. When they are full they go into a
//! chunk, together with the last chunks while those are no longer than what is after them. So a
//! list has at most a logarithmic number of chunks, and each token is copied a logarithmic number
//! of times.
use super::{count_of, Lineage, StepHandle};
use coral_collections::same::same;
use std::sync::Arc;
use vstd::array::array_as_slice;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The first `len` tokens of a shared list.
pub(crate) struct Chunk {
    token_ids: Arc<Vec<u8>>,
    len: usize,
}

impl Chunk {
    /// The chunk's length is inside its list.
    spec fn wf(&self) -> bool {
        self.len <= self.token_ids@.len()
    }

    /// The chunk's tokens.
    spec fn seq(&self) -> Seq<u8> {
        self.token_ids@.subrange(0, self.len as int)
    }
}

/// The tokens of `chunks`, in order.
spec fn joined(chunks: Seq<Chunk>) -> Seq<u8>
    decreases chunks.len(),
{
    if chunks.len() == 0 {
        Seq::empty()
    } else {
        joined(chunks.drop_last()) + chunks.last().seq()
    }
}

/// How many bytes at the end of a history lie in the history itself.
const RECENT: usize = 32;

/// The tokens of a chain, oldest first.
pub(crate) struct History {
    /// All but the end, one list for every step that has the same.
    chunks: Arc<Vec<Chunk>>,
    /// The end: its first `len` bytes.
    recent: [u8; RECENT],
    len: usize,
}

impl History {
    /// Every chunk is well formed, and the end lies in its place.
    pub(crate) closed spec fn wf(&self) -> bool {
        self.len <= RECENT && forall|i: int|
            0 <= i < self.chunks@.len() ==> (#[trigger] self.chunks@[i]).wf()
    }

    /// The tokens.
    pub(crate) closed spec fn seq(&self) -> Seq<u8> {
        joined(self.chunks@) + self.end()
    }

    /// The tokens that lie in place.
    spec fn end(&self) -> Seq<u8> {
        self.recent@.subrange(0, self.len as int)
    }

    /// These chunks and nothing after them.
    fn of(chunks: Vec<Chunk>) -> (h: Self)
        requires
            forall|i: int| 0 <= i < chunks@.len() ==> (#[trigger] chunks@[i]).wf(),
        ensures
            h.wf(),
            h.seq() == joined(chunks@),
    {
        let h = History { chunks: Arc::new(chunks), recent: [0u8;RECENT], len: 0 };
        proof {
            assert(h.end() =~= Seq::<u8>::empty());
            assert(joined(chunks@) + h.end() =~= joined(chunks@));
        }
        h
    }

    /// No tokens.
    pub(crate) fn empty() -> (h: Self)
        ensures
            h.wf(),
            h.seq() == Seq::<u8>::empty(),
    {
        History::of(Vec::new())
    }

    /// The first `len` tokens of `token_ids`, sharing its storage.
    pub(crate) fn first(token_ids: &Arc<Vec<u8>>, len: usize) -> (h: Self)
        requires
            len <= token_ids@.len(),
        ensures
            h.wf(),
            h.seq() == token_ids@.subrange(0, len as int),
    {
        let mut chunks: Vec<Chunk> = Vec::with_capacity(1);
        let c = Chunk { token_ids: token_ids.clone(), len };
        proof {
            lemma_joined_push(chunks@, c);
            assert(joined(chunks@) == Seq::<u8>::empty());
            assert(Seq::<u8>::empty() + c.seq() =~= c.seq());
        }
        chunks.push(c);
        History::of(chunks)
    }

    /// These tokens followed by `more`. Most often `more` is short and fits at the end, and the
    /// chunks are shared.
    pub(crate) fn then(&self, more: &[u8]) -> (h: Self)
        requires
            self.wf(),
        ensures
            h.wf(),
            h.seq() == self.seq() + more@,
    {
        let at = self.len;
        if more.len() > RECENT - at {
            return self.then_chunk(more);
        }
        let mut recent = self.recent;
        let mut i: usize = 0;
        proof {
            assert(recent@.subrange(0, at + 0) =~= self.end() + more@.subrange(0, 0));
        }
        while i < more.len()
            invariant
                i <= more@.len() <= RECENT - at,
                at == self.len <= RECENT,
                recent@.subrange(0, at + i) == self.end() + more@.subrange(0, i as int),
            decreases more@.len() - i,
        {
            let ghost had = recent@;
            recent[at + i] = more[i];
            proof {
                assert(recent@.subrange(0, at + i + 1) =~= had.subrange(0, at + i).push(
                    more@[i as int],
                ));
                assert(more@.subrange(0, i + 1) =~= more@.subrange(0, i as int).push(
                    more@[i as int],
                ));
                assert(self.end() + more@.subrange(0, i + 1) =~= (self.end() + more@.subrange(
                    0,
                    i as int,
                )).push(more@[i as int]));
            }
            i += 1;
        }
        let h = History { chunks: self.chunks.clone(), recent, len: at + more.len() };
        proof {
            assert(more@.subrange(0, i as int) =~= more@);
            assert(h.end() =~= self.end() + more@);
            assert(joined(self.chunks@) + (self.end() + more@) =~= (joined(self.chunks@)
                + self.end()) + more@);
        }
        h
    }

    /// The same with one more chunk, which takes in the end, `more`, and each last chunk that is no
    /// longer than what is after it.
    fn then_chunk(&self, more: &[u8]) -> (h: Self)
        requires
            self.wf(),
        ensures
            h.wf(),
            h.seq() == self.seq() + more@,
    {
        let mut keep = self.chunks.len();
        // For the size of the list alone: nothing rests on it.
        let mut size = self.len.saturating_add(more.len());
        while keep > 0 && self.chunks[keep - 1].len <= size
            invariant
                keep <= self.chunks@.len(),
            decreases keep,
        {
            keep -= 1;
            size = size.saturating_add(self.chunks[keep].len);
        }
        let tail = self.tail_after(keep, size, more);
        let mut chunks = self.first_chunks(keep);
        let len = tail.len();
        let c = Chunk { token_ids: Arc::new(tail), len };
        proof {
            lemma_joined_push(chunks@, c);
            assert(c.seq() =~= c.token_ids@);
        }
        chunks.push(c);
        History::of(chunks)
    }

    /// All tokens after the first `keep` chunks, then `more`. `size` is how many there will be; the
    /// list is allocated for that many.
    fn tail_after(&self, keep: usize, size: usize, more: &[u8]) -> (tail: Vec<u8>)
        requires
            self.wf(),
            keep <= self.chunks@.len(),
        ensures
            joined(self.chunks@.subrange(0, keep as int)) + tail@ == self.seq() + more@,
    {
        let mut tail: Vec<u8> = Vec::with_capacity(size);
        let ghost kept = joined(self.chunks@.subrange(0, keep as int));
        assert(kept + tail@ =~= kept);
        let mut i = keep;
        while i < self.chunks.len()
            invariant
                keep <= i <= self.chunks@.len(),
                self.wf(),
                kept + tail@ == joined(self.chunks@.subrange(0, i as int)),
            decreases self.chunks@.len() - i,
        {
            let c = &self.chunks[i];
            assert(c.wf());
            let ghost had = tail@;
            tail.extend_from_slice(slice_subrange(c.token_ids.as_slice(), 0, c.len));
            proof {
                lemma_next(self.chunks@, i as int);
                assert(tail@ =~= had + c.seq());
                assert(kept + (had + c.seq()) =~= (kept + had) + c.seq());
            }
            i += 1;
        }
        let ghost had = tail@;
        tail.extend_from_slice(slice_subrange(array_as_slice(&self.recent), 0, self.len));
        tail.extend_from_slice(more);
        proof {
            assert(self.chunks@.subrange(0, i as int) =~= self.chunks@);
            assert(tail@ =~= (had + self.end()) + more@);
            assert(kept + ((had + self.end()) + more@) =~= ((kept + had) + self.end()) + more@);
        }
        tail
    }

    /// The first `keep` chunks, with their tokens shared, and room for one more.
    fn first_chunks(&self, keep: usize) -> (chunks: Vec<Chunk>)
        requires
            self.wf(),
            keep <= self.chunks@.len(),
        ensures
            chunks@ == self.chunks@.subrange(0, keep as int),
            forall|i: int| 0 <= i < chunks@.len() ==> (#[trigger] chunks@[i]).wf(),
    {
        let mut chunks: Vec<Chunk> = Vec::with_capacity(keep.saturating_add(1));
        let mut k: usize = 0;
        while k < keep
            invariant
                k <= keep <= self.chunks@.len(),
                self.wf(),
                chunks@ =~= self.chunks@.subrange(0, k as int),
            decreases keep - k,
        {
            let c = &self.chunks[k];
            chunks.push(Chunk { token_ids: c.token_ids.clone(), len: c.len });
            k += 1;
        }
        assert forall|i: int| 0 <= i < chunks@.len() implies (#[trigger] chunks@[i]).wf() by {
            assert(chunks@[i] == self.chunks@[i]);
        }
        chunks
    }

    /// Compares these tokens with the first `n` tokens of `with`, one comparison per token.
    /// `Some(k)`: they are its first `k` tokens. `None`: they are no prefix of its first `n`
    /// tokens.
    pub(crate) fn prefix_of(&self, with: &[u8], n: usize) -> (k: Option<usize>)
        requires
            self.wf(),
            n <= with@.len(),
        ensures
            match k {
                Some(k) => k <= n && self.seq() == with@.subrange(0, k as int),
                None => forall|k: int|
                    0 <= k <= n ==> self.seq() != #[trigger] with@.subrange(0, k),
            },
    {
        let mut done: usize = 0;
        let mut i: usize = 0;
        let m = self.chunks.len();
        proof {
            assert(with@.subrange(0, 0) =~= Seq::<u8>::empty());
            assert(self.chunks@.subrange(0, 0) =~= Seq::<Chunk>::empty());
        }
        while i < m
            invariant
                i <= m == self.chunks@.len(),
                done <= n <= with@.len(),
                self.wf(),
                begins_at(self.chunks@, i as int, with@, done as int),
            decreases m - i,
        {
            let c = &self.chunks[i];
            assert(c.wf());
            if c.len > n - done {
                proof {
                    lemma_too_long(self.chunks@, i as int, with@, done as int, n as int);
                    lemma_no_prefix_longer(joined(self.chunks@), self.end(), with@, n as int);
                }
                return None;
            }
            let rest = slice_subrange(with, done, done + c.len);
            if !same(slice_subrange(c.token_ids.as_slice(), 0, c.len), rest) {
                proof {
                    lemma_mismatch(self.chunks@, i as int, with@, done as int, n as int);
                    lemma_no_prefix_longer(joined(self.chunks@), self.end(), with@, n as int);
                }
                return None;
            }
            proof {
                lemma_match(self.chunks@, i as int, with@, done as int);
            }
            done += c.len;
            i += 1;
        }
        proof {
            assert(self.chunks@.subrange(0, m as int) =~= self.chunks@);
            assert(self.seq().len() == done + self.len);
        }
        if self.len > n - done {
            return None;
        }
        let ghost there = with@.subrange(done as int, done + self.len);
        if !same(
            slice_subrange(array_as_slice(&self.recent), 0, self.len),
            slice_subrange(with, done, done + self.len),
        ) {
            proof {
                assert forall|k: int| 0 <= k <= n implies self.seq() != #[trigger] with@.subrange(
                    0,
                    k,
                ) by {
                    if self.seq() == with@.subrange(0, k) {
                        assert(self.end() =~= self.seq().subrange(done as int, done + self.len));
                        assert(there =~= with@.subrange(0, k).subrange(
                            done as int,
                            done + self.len,
                        ));
                    }
                }
            }
            return None;
        }
        proof {
            assert(with@.subrange(0, done as int) + there =~= with@.subrange(0, done + self.len));
        }
        Some(done + self.len)
    }

    /// The tokens before place `skip` of chunk `from`, or of the end when no chunk has that number.
    spec fn before(&self, from: int, skip: int) -> Seq<u8> {
        joined(self.chunks@.subrange(0, from)) + if from < self.chunks@.len() {
            self.chunks@[from].seq().subrange(0, skip)
        } else {
            self.end().subrange(0, skip)
        }
    }

    /// Place `skip` of chunk `from`, or of the end, exists.
    spec fn has_place(&self, from: int, skip: int) -> bool {
        0 <= from <= self.chunks@.len() && 0 <= skip <= if from < self.chunks@.len() {
            self.chunks@[from].len
        } else {
            self.len
        }
    }

    /// Where the last `n` tokens begin. `None`: there are not so many.
    fn last_tokens_start(&self, n: usize) -> (r: Option<(usize, usize)>)
        requires
            self.wf(),
        ensures
            r is Some <==> n <= self.seq().len(),
            r matches Some((from, skip)) ==> self.has_place(from as int, skip as int) && joined(
                self.chunks@.subrange(0, from as int),
            ).len() + skip + n == self.seq().len(),
    {
        let m = self.chunks.len();
        let mut from = m;
        let mut skip = self.len;
        let mut need = n;
        proof {
            assert(self.chunks@.subrange(0, m as int) =~= self.chunks@);
        }
        while need > skip
            invariant
                self.wf(),
                m == self.chunks@.len(),
                need <= n,
                self.has_place(from as int, skip as int),
                joined(self.chunks@.subrange(0, from as int)).len() + skip + (n - need)
                    == self.seq().len(),
            decreases from,
        {
            if from == 0 {
                assert(joined(self.chunks@.subrange(0, 0)).len() == 0);
                return None;
            }
            proof {
                lemma_next(self.chunks@, from - 1);
                assert(self.chunks@[from - 1].wf());
            }
            need -= skip;
            from -= 1;
            skip = self.chunks[from].len;
        }
        Some((from, skip - need))
    }

    /// The tokens from place `skip` of chunk `from` on, `n` of them, copied.
    fn copied_from(&self, from: usize, skip: usize, n: usize) -> (w: Vec<u8>)
        requires
            self.wf(),
            self.has_place(from as int, skip as int),
        ensures
            self.before(from as int, skip as int) + w@ == self.seq(),
    {
        let mut w: Vec<u8> = Vec::with_capacity(n);
        let m = self.chunks.len();
        let recent = slice_subrange(array_as_slice(&self.recent), 0, self.len);
        let ghost front = self.before(from as int, skip as int);
        if from == m {
            w.extend_from_slice(slice_subrange(recent, skip, self.len));
            proof {
                assert(self.chunks@.subrange(0, m as int) =~= self.chunks@);
                assert(w@ =~= self.end().subrange(skip as int, self.end().len() as int));
                lemma_cut(joined(self.chunks@), self.end(), skip as int, w@);
            }
            return w;
        }
        let c = &self.chunks[from];
        assert(c.wf());
        w.extend_from_slice(slice_subrange(c.token_ids.as_slice(), skip, c.len));
        proof {
            assert(w@ =~= c.seq().subrange(skip as int, c.seq().len() as int));
            lemma_cut(joined(self.chunks@.subrange(0, from as int)), c.seq(), skip as int, w@);
            lemma_next(self.chunks@, from as int);
        }
        let mut i = from + 1;
        while i < m
            invariant
                self.wf(),
                i <= m == self.chunks@.len(),
                front + w@ == joined(self.chunks@.subrange(0, i as int)),
            decreases m - i,
        {
            let c = &self.chunks[i];
            assert(c.wf());
            let ghost had = w@;
            w.extend_from_slice(slice_subrange(c.token_ids.as_slice(), 0, c.len));
            proof {
                assert(w@ =~= had + c.seq());
                lemma_next(self.chunks@, i as int);
                lemma_joins(front, had, c.seq());
            }
            i += 1;
        }
        let ghost had = w@;
        w.extend_from_slice(recent);
        proof {
            assert(self.chunks@.subrange(0, m as int) =~= self.chunks@);
            assert(w@ =~= had + self.end());
            lemma_joins(front, had, self.end());
        }
        w
    }

    /// The last `n` tokens, copied; those before them are not read. `None`: there are not so many.
    pub(crate) fn last(&self, n: usize) -> (w: Option<Vec<u8>>)
        requires
            self.wf(),
        ensures
            w is Some <==> n <= self.seq().len(),
            w matches Some(w) ==> w@ == self.seq().subrange(
                self.seq().len() - n,
                self.seq().len() as int,
            ),
    {
        let (from, skip) = self.last_tokens_start(n)?;
        let w = self.copied_from(from, skip, n);
        proof {
            if from < self.chunks@.len() {
                assert(self.chunks@[from as int].wf());
            }
            lemma_tail_of_concat(self.before(from as int, skip as int), w@, self.seq());
        }
        Some(w)
    }

    /// The tokens, copied into one list.
    pub(crate) fn to_vec(&self) -> (w: Vec<u8>)
        requires
            self.wf(),
        ensures
            w@ == self.seq(),
    {
        // For the size of the list alone: nothing rests on it.
        let mut size = self.len;
        let mut k: usize = 0;
        while k < self.chunks.len()
            decreases self.chunks@.len() - k,
        {
            size = size.saturating_add(self.chunks[k].len);
            k += 1;
        }
        let mut w: Vec<u8> = Vec::with_capacity(size);
        let mut i: usize = 0;
        proof {
            assert(self.chunks@.subrange(0, 0) =~= Seq::<Chunk>::empty());
        }
        while i < self.chunks.len()
            invariant
                i <= self.chunks@.len(),
                self.wf(),
                w@ == joined(self.chunks@.subrange(0, i as int)),
            decreases self.chunks@.len() - i,
        {
            let c = &self.chunks[i];
            assert(c.wf());
            w.extend_from_slice(slice_subrange(c.token_ids.as_slice(), 0, c.len));
            proof {
                lemma_next(self.chunks@, i as int);
            }
            i += 1;
        }
        proof {
            assert(self.chunks@.subrange(0, i as int) =~= self.chunks@);
        }
        w.extend_from_slice(slice_subrange(array_as_slice(&self.recent), 0, self.len));
        w
    }
}

impl Lineage {
    /// The bytes of the input tokens that the chain of `t` took in, the first token first. `None`:
    /// no live step, or the host does not know one of the tokens.
    pub fn token_ids_of(&self, t: &StepHandle) -> (w: Option<Vec<u8>>)
        requires
            self.inv(),
        ensures
            match w {
                Some(w) => self.fact(*t) matches Some(f) && f.token_ids == Some(w@),
                None => self.fact(*t) matches Some(f) ==> f.token_ids is None,
            },
    {
        let _ = self.find(t)?;
        let h = self.slots.token_ids(t.slot)?;
        Some(h.to_vec())
    }

    /// **The last `n` bytes of the input tokens that the chain of `t` took in, and how many come
    /// before them**, which are not looked at. `None`: no live step, the host does not know one of
    /// the tokens, or there are fewer.
    pub fn last_token_ids(&self, t: &StepHandle, n: usize) -> (w: Option<(usize, Vec<u8>)>)
        requires
            self.inv(),
        ensures
            w matches Some((at, w)) ==> (self.fact(*t) matches Some(f) && (f.token_ids matches Some(
                all,
            ) && at + n == all.len() <= usize::MAX && w@ == all.subrange(
                at as int,
                all.len() as int,
            ))),
    {
        let line = self.find(t)?;
        let ghost step = self.slots@[t.slot as int].step->0;
        proof {
            assert(self.live_step_ok(step));
        }
        // One input token of the input's width for each step of the chain.
        let all = count_of(line.len)?.checked_mul(self.schema.input_form.width)?;
        let h = self.slots.token_ids(t.slot)?;
        proof {
            let (f, c) = (self.fact(*t)->0, step.chain);
            assert(self.fact(*t) == Some(step.fact()) && f.token_ids == Some(h.seq()) && f.chain
                == c);
            assert(all == c.len() * self.width());
            if step.step is Some {
                assert(c =~= c.subrange(0, c.len() as int));
                self.lemma_token_ids_prefix(*t, *t);
            } else {
                assert(h.seq().len() == 0 && c.len() == 0);
                assert(0 * self.width() == 0);
            }
            assert(all == h.seq().len());
        }
        if n > all {
            return None;
        }
        Some((all - n, h.last(n)?))
    }
}

/// The tokens of the first `i` chunks are the first `done` tokens of `with`.
spec fn begins_at(chunks: Seq<Chunk>, i: int, with: Seq<u8>, done: int) -> bool {
    joined(chunks.subrange(0, i)) == with.subrange(0, done)
}

/// One more chunk, longer than what is left of the first `n` tokens: the whole is no prefix of
/// them.
proof fn lemma_too_long(chunks: Seq<Chunk>, i: int, with: Seq<u8>, done: int, n: int)
    requires
        0 <= i < chunks.len(),
        0 <= done <= n <= with.len(),
        begins_at(chunks, i, with, done),
        chunks[i].wf(),
        chunks[i].len > n - done,
    ensures
        forall|k: int| 0 <= k <= n ==> joined(chunks) != #[trigger] with.subrange(0, k),
{
    lemma_next(chunks, i);
    lemma_joined_prefix(chunks, i + 1);
}

/// One more chunk that differs from the tokens after `done`: the whole is no prefix of the first
/// `n` tokens.
proof fn lemma_mismatch(chunks: Seq<Chunk>, i: int, with: Seq<u8>, done: int, n: int)
    requires
        0 <= i < chunks.len(),
        0 <= done <= n <= with.len(),
        begins_at(chunks, i, with, done),
        chunks[i].wf(),
        chunks[i].len <= n - done,
        chunks[i].seq() != with.subrange(done, done + chunks[i].len),
    ensures
        forall|k: int| 0 <= k <= n ==> joined(chunks) != #[trigger] with.subrange(0, k),
{
    lemma_next(chunks, i);
    lemma_joined_prefix(chunks, i + 1);
    let next = joined(chunks.subrange(0, i + 1));
    let c = chunks[i].seq();
    let m = chunks[i].len as int;
    assert(next.len() == done + m);
    assert(next.subrange(done, done + m) =~= c);
    assert forall|k: int| 0 <= k <= n implies joined(chunks) != #[trigger] with.subrange(0, k) by {
        if joined(chunks) == with.subrange(0, k) {
            assert(next == with.subrange(0, k).subrange(0, done + m));
            assert(with.subrange(0, k).subrange(0, done + m).subrange(done, done + m)
                =~= with.subrange(done, done + m));
        }
    }
}

/// One more chunk equal to the tokens after `done`.
proof fn lemma_match(chunks: Seq<Chunk>, i: int, with: Seq<u8>, done: int)
    requires
        0 <= i < chunks.len(),
        0 <= done,
        begins_at(chunks, i, with, done),
        done + chunks[i].len <= with.len(),
        chunks[i].seq() == with.subrange(done, done + chunks[i].len),
    ensures
        begins_at(chunks, i + 1, with, done + chunks[i].len),
{
    lemma_next(chunks, i);
    assert(with.subrange(0, done) + with.subrange(done, done + chunks[i].len) =~= with.subrange(
        0,
        done + chunks[i].len,
    ));
}

/// What is no prefix of the first `n` tokens is none with more after it.
proof fn lemma_no_prefix_longer(a: Seq<u8>, b: Seq<u8>, with: Seq<u8>, n: int)
    requires
        0 <= n <= with.len(),
        forall|k: int| 0 <= k <= n ==> a != #[trigger] with.subrange(0, k),
    ensures
        forall|k: int| 0 <= k <= n ==> a + b != #[trigger] with.subrange(0, k),
{
    assert forall|k: int| 0 <= k <= n implies a + b != #[trigger] with.subrange(0, k) by {
        if a + b == with.subrange(0, k) {
            assert((a + b).len() == k);
            assert(a =~= (a + b).subrange(0, a.len() as int));
            assert(with.subrange(0, k).subrange(0, a.len() as int) =~= with.subrange(
                0,
                a.len() as int,
            ));
        }
    }
}

/// The first `i + 1` chunks add the tokens of the `i`-th.
proof fn lemma_next(chunks: Seq<Chunk>, i: int)
    requires
        0 <= i < chunks.len(),
    ensures
        joined(chunks.subrange(0, i + 1)) == joined(chunks.subrange(0, i)) + chunks[i].seq(),
{
    assert(chunks.subrange(0, i + 1).drop_last() =~= chunks.subrange(0, i));
}

/// The front of `b` and the rest of it.
proof fn lemma_cut(a: Seq<u8>, b: Seq<u8>, k: int, rest: Seq<u8>)
    requires
        0 <= k <= b.len(),
        rest == b.subrange(k, b.len() as int),
    ensures
        (a + b.subrange(0, k)) + rest == a + b,
{
    assert((a + b.subrange(0, k)) + rest =~= a + b);
}

/// Joining three lists gives the same whichever two are joined first.
proof fn lemma_joins(a: Seq<u8>, b: Seq<u8>, c: Seq<u8>)
    ensures
        a + (b + c) == (a + b) + c,
{
    assert(a + (b + c) =~= (a + b) + c);
}

/// What comes after `a` is the end of the whole.
proof fn lemma_tail_of_concat(a: Seq<u8>, b: Seq<u8>, all: Seq<u8>)
    requires
        a + b == all,
    ensures
        b == all.subrange(all.len() - b.len(), all.len() as int),
        a.len() + b.len() == all.len(),
{
    assert(b =~= all.subrange(all.len() - b.len(), all.len() as int));
}

/// One more chunk adds its tokens at the end.
proof fn lemma_joined_push(chunks: Seq<Chunk>, c: Chunk)
    ensures
        joined(chunks.push(c)) == joined(chunks) + c.seq(),
{
    assert(chunks.push(c).drop_last() =~= chunks);
}

/// The tokens of the first `i` chunks are a prefix of all the tokens.
proof fn lemma_joined_prefix(chunks: Seq<Chunk>, i: int)
    requires
        0 <= i <= chunks.len(),
    ensures
        joined(chunks.subrange(0, i)).len() <= joined(chunks).len(),
        joined(chunks.subrange(0, i)) == joined(chunks).subrange(
            0,
            joined(chunks.subrange(0, i)).len() as int,
        ),
    decreases chunks.len() - i,
{
    let part = chunks.subrange(0, i);
    if i == chunks.len() {
        assert(part =~= chunks);
        assert(joined(chunks) =~= joined(chunks).subrange(0, joined(chunks).len() as int));
    } else {
        let next = chunks.subrange(0, i + 1);
        lemma_joined_prefix(chunks, i + 1);
        assert(next.drop_last() =~= part);
        assert(joined(next) == joined(part) + next.last().seq());
        assert(joined(part) =~= joined(chunks).subrange(0, joined(part).len() as int)) by {
            assert forall|k: int| 0 <= k < joined(part).len() implies joined(part)[k] == joined(
                chunks,
            )[k] by {
                assert(joined(next)[k] == joined(part)[k]);
                assert(joined(chunks).subrange(0, joined(next).len() as int)[k] == joined(
                    chunks,
                )[k]);
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{History, RECENT};
    use std::sync::Arc;

    /// A history of `n` bytes says those bytes, whether they came at once, one by one or four by
    /// four: in place up to 32, in a chunk beyond.
    #[test]
    fn a_history_says_its_tokens_on_both_sides_of_its_border() {
        let all: Vec<u8> = (0..200).collect();
        for n in [0, 1, 31, 32, 33, 64, 65, 66, 199, 200] {
            for step in [1, 4, 31, 32, 33, 200] {
                let h = all[..n]
                    .chunks(step)
                    .fold(History::empty(), |h, more| h.then(more));
                assert_eq!(h.to_vec(), &all[..n], "{n} bytes by {step}");
                assert_eq!(h.prefix_of(&all, all.len()), Some(n));
                for last in [0, 1, 4, 31, 32, 33, 64, n.saturating_sub(1), n] {
                    assert_eq!(
                        h.last(last),
                        (last <= n).then(|| all[n - last.min(n)..n].to_vec()),
                        "the last {last} of {n} bytes by {step}"
                    );
                }
                assert_eq!(h.last(n + 1), None);
                assert_eq!(h.prefix_of(&all, n), Some(n));
                if n > 0 {
                    assert_eq!(
                        h.prefix_of(&all, n - 1),
                        None,
                        "{n} bytes by {step}, one too many"
                    );
                    for wrong in [0, n / 2, n - 1] {
                        let mut other = all.clone();
                        other[wrong] ^= 1;
                        assert_eq!(
                            h.prefix_of(&other, all.len()),
                            None,
                            "{n} bytes by {step}, byte {wrong}"
                        );
                    }
                }
            }
        }
    }

    /// Two requests that go on from one history do not see each other's tokens, and what they went
    /// on from stays: in place, at the border and beyond it.
    #[test]
    fn two_that_go_on_from_one_history_stay_apart() {
        let input = Arc::new((100..150).collect::<Vec<u8>>());
        for n in [0, 28, 31, 32, 33, 50] {
            for from in [
                History::first(&input, n),
                input[..n]
                    .chunks(4)
                    .fold(History::empty(), |h, more| h.then(more)),
            ] {
                let (mut a, mut b) = (from.then(&[1]), from.then(&[2, 3]));
                assert_eq!(
                    (a.to_vec(), b.to_vec()),
                    (
                        [&input[..n], &[1]].concat(),
                        [&input[..n], &[2, 3]].concat()
                    )
                );
                for _ in 0..RECENT {
                    (a, b) = (a.then(&[7]), b.then(&[8]));
                }
                assert_eq!(a.to_vec(), [&input[..n], &[1], &[7; RECENT]].concat());
                assert_eq!(b.to_vec(), [&input[..n], &[2, 3], &[8; RECENT]].concat());
                assert_eq!(from.to_vec(), &input[..n]);
            }
        }
    }
}
