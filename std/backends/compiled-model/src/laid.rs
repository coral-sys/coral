//! **Device memory as arrays laid over ranges, in order.** A device that runs compiled programs
//! keeps no bytes at addresses: it has arrays, and a call takes and gives whole ones. The session
//! names ranges. What a range holds is told by the arrays that were laid over it: each address has
//! the byte of the newest array that covers it, and is undefined where none does (`mem_of`). On
//! which chip an array lies, and how the device keeps it, is not said here.
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// One array, laid over a range: its bytes, row-major, from the range's first address on.
pub ghost struct Laid {
    /// The range that it covers.
    pub at: MemRange,
    /// Its bytes, one for each address of the range (`laid_whole`).
    pub bytes: Seq<u8>,
}

/// The array has one byte for each address of its range.
// verus-lint: allow(no-new-open-spec): the model of memory, which every statement about such a device reads
pub open spec fn laid_whole(a: Laid) -> bool {
    a.bytes.len() == a.at.len
}

/// Array `a` covers address `x`.
// verus-lint: allow(no-new-open-spec): the model of memory, which every statement about such a device reads
pub open spec fn covers(a: Laid, x: Addr) -> bool {
    a.at.addrs().contains(x)
}

/// The byte that array `a` has for address `x`, which it covers.
// verus-lint: allow(no-new-open-spec): the model of memory, which every statement about such a device reads
pub open spec fn byte_at(a: Laid, x: Addr) -> u8 {
    a.bytes[x.offset - a.at.base]
}

/// The index of the newest array that covers `x`, if one does.
// verus-lint: allow(no-new-open-spec): the model of memory, which every statement about such a device reads
pub open spec fn newest(laid: Seq<Laid>, x: Addr) -> Option<int>
    decreases laid.len(),
{
    if laid.len() == 0 {
        None
    } else if covers(laid.last(), x) {
        Some(laid.len() - 1)
    } else {
        newest(laid.drop_last(), x)
    }
}

/// **The memory that the arrays `laid` make up**, the last one laid last.
// verus-lint: allow(no-new-open-spec): the model of memory, which every statement about such a device reads
pub open spec fn mem_of(laid: Seq<Laid>) -> Mem {
    Mem {
        bytes: IMap::new(
            |x: Addr| newest(laid, x) is Some,
            |x: Addr| byte_at(laid[newest(laid, x)->0], x),
        ),
    }
}

/// No byte of array `i` is visible: over each address that it covers a newer one was laid. The
/// device may free it.
#[verifier::opaque]
pub open spec fn unseen(laid: Seq<Laid>, i: int) -> bool {
    forall|x: Addr| #[trigger] newest(laid, x) != Some(i)
}

/// Every byte of array `i` is visible: none newer covers a part of it.
#[verifier::opaque]
pub open spec fn all_seen(laid: Seq<Laid>, i: int) -> bool {
    forall|x: Addr| covers(laid[i], x) ==> #[trigger] newest(laid, x) == Some(i)
}

/// The newest array is one of the list, it covers the address, and no later one does.
pub proof fn lemma_newest(laid: Seq<Laid>, x: Addr)
    ensures
        newest(laid, x) matches Some(i) ==> 0 <= i < laid.len() && covers(laid[i], x) && forall|
            j: int,
        |
            i < j < laid.len() ==> !covers(#[trigger] laid[j], x),
        newest(laid, x) is None ==> forall|j: int|
            0 <= j < laid.len() ==> !covers(#[trigger] laid[j], x),
    decreases laid.len(),
{
    if laid.len() > 0 && !covers(laid.last(), x) {
        let front = laid.drop_last();
        lemma_newest(front, x);
        assert forall|j: int| 0 <= j < laid.len() && covers(#[trigger] laid[j], x) implies newest(
            front,
            x,
        ) is Some && j <= newest(front, x)->0 by {
            assert(j < front.len() && front[j] == laid[j]);
        }
    }
}

/// An array that covers the address, and no later one does, is the newest there.
pub proof fn lemma_newest_is(laid: Seq<Laid>, x: Addr, i: int)
    requires
        0 <= i < laid.len(),
        covers(laid[i], x),
        forall|j: int| i < j < laid.len() ==> !covers(#[trigger] laid[j], x),
    ensures
        newest(laid, x) == Some(i),
{
    lemma_newest(laid, x);
}

/// **Laying an array changes exactly its own range**: there the memory has its bytes, and elsewhere
/// what it had.
pub proof fn lemma_lay(laid: Seq<Laid>, a: Laid)
    ensures
        same_outside(mem_of(laid), mem_of(laid.push(a)), a.at.addrs()),
        forall|x: Addr| #[trigger]
            covers(a, x) ==> mem_of(laid.push(a)).bytes.contains_key(x) && mem_of(
                laid.push(a),
            ).bytes[x] == byte_at(a, x),
{
    let all = laid.push(a);
    assert(all.drop_last() =~= laid);
    assert forall|x: Addr| !covers(a, x) implies #[trigger] newest(all, x) == newest(laid, x) by {}
    assert forall|x: Addr| #[trigger] a.at.addrs().complement().contains(x) implies (mem_of(
        laid,
    ).bytes.contains_key(x) <==> mem_of(all).bytes.contains_key(x)) && (mem_of(
        laid,
    ).bytes.contains_key(x) ==> mem_of(laid).bytes[x] == mem_of(all).bytes[x]) by {
        assert(!covers(a, x));
        assert(newest(all, x) == newest(laid, x));
        lemma_newest(laid, x);
    }
    assert forall|x: Addr| #[trigger] covers(a, x) implies mem_of(all).bytes.contains_key(x)
        && mem_of(all).bytes[x] == byte_at(a, x) by {
        assert(newest(all, x) == Some(all.len() - 1));
    }
}

/// Where the newest array is once array `i`, no byte of which is visible, is taken out of the list.
proof fn lemma_newest_without(laid: Seq<Laid>, i: int, x: Addr)
    requires
        0 <= i < laid.len(),
        newest(laid, x) != Some(i),
    ensures
        newest(laid.remove(i), x) == match newest(laid, x) {
            Some(j) => Some(
                if j > i {
                    j - 1
                } else {
                    j
                },
            ),
            None => None,
        },
{
    let less = laid.remove(i);
    lemma_newest(laid, x);
    lemma_newest(less, x);
    assert forall|j: int| 0 <= j < less.len() implies #[trigger] less[j] == laid[if j < i {
        j
    } else {
        j + 1
    }] by {}
    match newest(laid, x) {
        Some(j) => {
            let to = if j > i {
                j - 1
            } else {
                j
            };
            assert(less[to] == laid[j]);
            assert forall|k: int| to < k < less.len() implies !covers(#[trigger] less[k], x) by {
                let old = if k < i {
                    k
                } else {
                    k + 1
                };
                assert(less[k] == laid[old]);
                assert(old > j);
            }
            lemma_newest_is(less, x, to);
        },
        None => {
            if let Some(k) = newest(less, x) {
                assert(less[k] == laid[if k < i {
                    k
                } else {
                    k + 1
                }]);
            }
        },
    }
}

/// **An array of which no byte is visible can be dropped**: the memory stays as it is.
pub proof fn lemma_drop_unseen(laid: Seq<Laid>, i: int)
    requires
        0 <= i < laid.len(),
        unseen(laid, i),
    ensures
        mem_of(laid.remove(i)) == mem_of(laid),
{
    reveal(unseen);
    let less = laid.remove(i);
    assert forall|x: Addr|
        (#[trigger] newest(less, x) is Some <==> newest(laid, x) is Some) && (newest(
            laid,
            x,
        ) is Some ==> less[newest(less, x)->0] == laid[newest(laid, x)->0]) by {
        assert(newest(laid, x) != Some(i));
        lemma_newest_without(laid, i, x);
        lemma_newest(laid, x);
    }
    assert(mem_of(less).bytes =~= mem_of(laid).bytes);
}

/// **Two ranges apart do not affect each other**: arrays laid over them may be laid in either
/// order.
pub proof fn lemma_apart(laid: Seq<Laid>, a: Laid, b: Laid)
    requires
        a.at.addrs().disjoint(b.at.addrs()),
    ensures
        mem_of(laid.push(a).push(b)) == mem_of(laid.push(b).push(a)),
        agree_on(mem_of(laid.push(a)), mem_of(laid.push(a).push(b)), a.at.addrs()),
{
    let (ab, ba) = (laid.push(a).push(b), laid.push(b).push(a));
    lemma_lay(laid, a);
    lemma_lay(laid, b);
    lemma_lay(laid.push(a), b);
    lemma_lay(laid.push(b), a);
    assert forall|x: Addr|
        (#[trigger] mem_of(ab).bytes.contains_key(x) <==> mem_of(ba).bytes.contains_key(x)) && (
        mem_of(ab).bytes.contains_key(x) ==> mem_of(ab).bytes[x] == mem_of(ba).bytes[x]) by {
        assert(!(covers(a, x) && covers(b, x)));
        assert(a.at.addrs().complement().contains(x) || covers(a, x));
        assert(b.at.addrs().complement().contains(x) || covers(b, x));
    }
    assert(mem_of(ab).bytes =~= mem_of(ba).bytes);
    assert forall|x: Addr| #[trigger] a.at.addrs().contains(x) implies (mem_of(
        laid.push(a),
    ).bytes.contains_key(x) <==> mem_of(ab).bytes.contains_key(x)) && (mem_of(
        laid.push(a),
    ).bytes.contains_key(x) ==> mem_of(laid.push(a)).bytes[x] == mem_of(ab).bytes[x]) by {
        assert(b.at.addrs().complement().contains(x));
    }
}

/// **An array whose bytes the memory has already may be laid at any time**, and changes nothing:
/// arrays that were laid in parts may be put together, on the host or on the device.
pub proof fn lemma_lay_same(laid: Seq<Laid>, a: Laid)
    requires
        forall|x: Addr| #[trigger]
            covers(a, x) ==> mem_of(laid).bytes.contains_key(x) && mem_of(laid).bytes[x] == byte_at(
                a,
                x,
            ),
    ensures
        mem_of(laid.push(a)) == mem_of(laid),
{
    lemma_lay(laid, a);
    let (m0, m1) = (mem_of(laid), mem_of(laid.push(a)));
    assert forall|x: Addr|
        (#[trigger] m1.bytes.contains_key(x) <==> m0.bytes.contains_key(x)) && (
        m0.bytes.contains_key(x) ==> m1.bytes[x] == m0.bytes[x]) by {
        assert(covers(a, x) || a.at.addrs().complement().contains(x));
    }
    assert(m1.bytes =~= m0.bytes);
}

/// The ranges that the arrays cover, all together.
// verus-lint: allow(no-new-open-spec): the model of memory, which every statement about such a device reads
pub open spec fn ranges(laid: Seq<Laid>) -> ISet<Addr> {
    ISet::new(|x: Addr| newest(laid, x) is Some)
}

/// **Laying several arrays, one after the other**, changes exactly their ranges: there the memory
/// is that of the new ones alone, elsewhere it is what it was.
pub proof fn lemma_lay_all(laid: Seq<Laid>, more: Seq<Laid>)
    ensures
        same_outside(mem_of(laid), mem_of(laid + more), ranges(more)),
        forall|x: Addr| #[trigger]
            ranges(more).contains(x) ==> mem_of(laid + more).bytes.contains_key(x) && mem_of(
                laid + more,
            ).bytes[x] == mem_of(more).bytes[x],
{
    assert forall|x: Addr| #[trigger]
        newest(laid + more, x) == match newest(more, x) {
            Some(j) => Some(laid.len() + j),
            None => newest(laid, x),
        } by {
        lemma_newest_append(laid, more, x);
    }
    assert forall|x: Addr| #[trigger] newest(more, x) is Some implies (laid + more)[laid.len()
        + newest(more, x)->0] == more[newest(more, x)->0] by {
        lemma_newest(more, x);
    }
    assert forall|x: Addr| #[trigger] newest(laid, x) is Some implies (laid + more)[newest(
        laid,
        x,
    )->0] == laid[newest(laid, x)->0] by {
        lemma_newest(laid, x);
    }
}

/// The newest array of two lists, one behind the other.
pub proof fn lemma_newest_append(laid: Seq<Laid>, more: Seq<Laid>, x: Addr)
    ensures
        newest(laid + more, x) == match newest(more, x) {
            Some(j) => Some(laid.len() + j),
            None => newest(laid, x),
        },
{
    let all = laid + more;
    lemma_newest(all, x);
    lemma_newest(more, x);
    lemma_newest(laid, x);
    match newest(more, x) {
        Some(j) => {
            assert(all[laid.len() + j] == more[j]);
            assert forall|k: int| laid.len() + j < k < all.len() implies !covers(
                #[trigger] all[k],
                x,
            ) by {
                assert(all[k] == more[k - laid.len()]);
            }
            lemma_newest_is(all, x, laid.len() + j);
        },
        None => {
            if let Some(i) = newest(laid, x) {
                assert(all[i] == laid[i]);
                assert forall|k: int| i < k < all.len() implies !covers(#[trigger] all[k], x) by {
                    if k < laid.len() {
                        assert(all[k] == laid[k]);
                    } else {
                        assert(all[k] == more[k - laid.len()]);
                    }
                }
                lemma_newest_is(all, x, i);
            } else if let Some(k) = newest(all, x) {
                if k < laid.len() {
                    assert(all[k] == laid[k]);
                } else {
                    assert(all[k] == more[k - laid.len()]);
                }
            }
        },
    }
}

/// **Two calls whose results cover no byte in common give the same memory in either order.**
pub proof fn lemma_either_order(laid: Seq<Laid>, a: Seq<Laid>, b: Seq<Laid>)
    requires
        ranges(a).disjoint(ranges(b)),
    ensures
        mem_of(laid + a + b) == mem_of(laid + b + a),
{
    lemma_lay_all(laid, a);
    lemma_lay_all(laid, b);
    lemma_lay_all(laid + a, b);
    lemma_lay_all(laid + b, a);
    let (m, m2) = (mem_of(laid + a + b), mem_of(laid + b + a));
    assert forall|x: Addr|
        (#[trigger] m.bytes.contains_key(x) <==> m2.bytes.contains_key(x)) && (m.bytes.contains_key(
            x,
        ) ==> m.bytes[x] == m2.bytes[x]) by {
        assert(!(ranges(a).contains(x) && ranges(b).contains(x)));
        assert(ranges(a).contains(x) || ranges(a).complement().contains(x));
        assert(ranges(b).contains(x) || ranges(b).complement().contains(x));
    }
    assert(m.bytes =~= m2.bytes);
}

} // verus!
