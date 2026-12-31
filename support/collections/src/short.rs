//! Bytes that lie in the value itself while there are at most eight of them ([`ShortBytes`]). A
//! word of a model's step input has four or eight bytes, and every running request supplies one a
//! step: a `Vec` for each would allocate for each.
use vstd::array::array_as_slice;
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// How many bytes lie in the value.
pub const SHORT: usize = 8;

/// A list of bytes of any length. Only more than [`SHORT`] of them need the heap.
pub struct ShortBytes {
    /// The bytes, while they fit here.
    here: [u8; 8],
    /// How many bytes of `here` are used.
    len: usize,
    /// All the bytes, once they do not fit in `here`; empty until then.
    more: Vec<u8>,
}

impl View for ShortBytes {
    type V = Seq<u8>;

    // verus-lint: allow(bytes): a list of bytes shows its bytes, and says nothing of what they mean
    closed spec fn view(&self) -> Seq<u8> {
        if self.more@.len() == 0 {
            self.here@.take(self.held())
        } else {
            self.more@
        }
    }
}

impl ShortBytes {
    /// How many bytes of `here` are used, at most [`SHORT`].
    spec fn held(&self) -> int {
        if self.len <= SHORT {
            self.len as int
        } else {
            SHORT as int
        }
    }

    /// No byte.
    #[allow(clippy::new_without_default, reason = "the empty value is named, as for the other containers")]
    pub fn new() -> (r: Self)
        ensures
            r@ == Seq::<u8>::empty(),
    {
        let r = ShortBytes { here: [0;8], len: 0, more: Vec::new() };
        assert(r@ =~= Seq::<u8>::empty());
        r
    }

    /// The bytes `s`.
    pub fn of(s: &[u8]) -> (r: Self)
        ensures
            r@ == s@,
    {
        let mut r = ShortBytes::new();
        r.extend(s);
        assert(r@ =~= s@);
        r
    }

    /// `n` zero bytes, for a word whose value is not known yet. The contract states their number,
    /// not that they are zero.
    pub fn zeros(n: usize) -> (r: Self)
        ensures
            r@.len() == n,
    {
        let mut r = ShortBytes::new();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n && r@.len() == i,
            decreases n - i,
        {
            r.push(0);
            i += 1;
        }
        r
    }

    /// Adds `b` at the end.
    pub fn push(&mut self, b: u8)
        ensures
            final(self)@ == old(self)@.push(b),
    {
        if !self.more.is_empty() {
            self.more.push(b);
            return;
        }
        let n = if self.len <= SHORT {
            self.len
        } else {
            SHORT
        };
        if n < SHORT {
            self.here[n] = b;
            self.len = n + 1;
            assert(self@ =~= old(self)@.push(b));
        } else {
            let mut v: Vec<u8> = Vec::with_capacity(2 * SHORT);
            v.extend_from_slice(array_as_slice(&self.here));
            v.push(b);
            self.more = v;
            assert(self@ =~= old(self)@.push(b));
        }
    }

    /// Adds the bytes `s` at the end.
    pub fn extend(&mut self, s: &[u8])
        ensures
            final(self)@ == old(self)@ + s@,
    {
        let ghost was = self@;
        if !self.more.is_empty() {
            self.more.extend_from_slice(s);
            assert(self@ =~= was + s@);
            return;
        }
        let n = if self.len <= SHORT {
            self.len
        } else {
            SHORT
        };
        if s.len() > SHORT - n {
            // They do not fit in the value, so all go to the heap in one allocation: a prompt can
            // have several hundred thousand bytes.
            let room = if s.len() < usize::MAX - SHORT {
                s.len() + SHORT
            } else {
                s.len()
            };
            let mut v: Vec<u8> = Vec::with_capacity(room);
            v.extend_from_slice(slice_subrange(array_as_slice(&self.here), 0, n));
            v.extend_from_slice(s);
            self.more = v;
            assert(self@ =~= was + s@);
            return;
        }
        let mut i: usize = 0;
        while i < s.len()
            invariant
                i <= s@.len() && self@ == was + s@.take(i as int),
            decreases s@.len() - i,
        {
            self.push(s[i]);
            i += 1;
            assert(self@ =~= was + s@.take(i as int));
        }
        assert(self@ =~= was + s@);
    }

    /// How many bytes there are.
    #[allow(clippy::len_without_is_empty, reason = "nobody asks it")]
    pub fn len(&self) -> (n: usize)
        ensures
            n == self@.len(),
    {
        self.as_slice().len()
    }

    /// The bytes.
    pub fn as_slice(&self) -> (s: &[u8])
        ensures
            s@ == self@,
    {
        if !self.more.is_empty() {
            return self.more.as_slice();
        }
        let n = if self.len <= SHORT {
            self.len
        } else {
            SHORT
        };
        slice_subrange(array_as_slice(&self.here), 0, n)
    }

    /// The bytes as a `Vec`.
    pub fn into_vec(self) -> (v: Vec<u8>)
        ensures
            v@ == self@,
    {
        if !self.more.is_empty() {
            return self.more;
        }
        let mut v: Vec<u8> = Vec::with_capacity(self.len());
        v.extend_from_slice(self.as_slice());
        assert(v@ =~= self@);
        v
    }
}

} // verus!
impl PartialEq for ShortBytes {
    fn eq(&self, o: &Self) -> bool {
        self.as_slice() == o.as_slice()
    }
}

impl Eq for ShortBytes {}

impl core::fmt::Debug for ShortBytes {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_list().entries(self.as_slice()).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::ShortBytes;

    #[test]
    fn bytes_keep_their_order_at_every_length() {
        let mut b = ShortBytes::new();
        for n in 0..40u8 {
            let want: Vec<u8> = (0..n).collect();
            assert_eq!((b.as_slice(), b.len()), (&want[..], want.len()));
            assert_eq!(ShortBytes::of(&want).into_vec(), want);
            assert_eq!(
                ShortBytes::zeros(want.len()).into_vec(),
                vec![0; want.len()]
            );
            b.push(n);
        }
    }

    /// Appended bytes are all there, whether the joined bytes fit in the value, were on the heap
    /// already, or move there.
    #[test]
    fn an_appended_list_is_whole_at_every_length() {
        for a in 0..20u8 {
            for n in 0..20u8 {
                let all: Vec<u8> = (0..a + n).collect();
                let (first, then) = all.split_at(usize::from(a));
                let mut b = ShortBytes::of(first);
                b.extend(then);
                assert_eq!((b.as_slice(), b.len()), (&all[..], all.len()));
                b.push(255);
                assert_eq!(b.as_slice().split_last(), Some((&255, &all[..])));
            }
        }
    }
}
