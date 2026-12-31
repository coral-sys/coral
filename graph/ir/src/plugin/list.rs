//! Ids and lists of them. A plugin is a type with an id ([`Named`]); a root links plugins as the
//! types `()` and `Cons<A, T>` ([`IdList`]). A registered spec names its plugin by id, and
//! `index_of` is the entry it means: the first one with that id.
use crate::plugin::text::same_text;
use vstd::prelude::*;

/// A list of plugin types: `list![A, B, C]`, or `list![A, B, ..Rest]` to put entries before the
/// list `Rest`.
///
/// ```
/// use coral_graph_ir::list;
/// use coral_graph_ir::plugin::list::Cons;
/// use core::marker::PhantomData;
/// struct A;
/// struct B;
/// type Tail = list![B];
/// fn same<T>(_: PhantomData<T>, _: PhantomData<T>) {}
/// same(PhantomData::<list![A, ..Tail]>, PhantomData::<Cons<A, Cons<B, ()>>>);
/// ```
#[macro_export]
macro_rules! list {
    () => { () };
    (..$rest:ty) => { $rest };
    ($head:ty $(,)?) => { $crate::plugin::list::Cons<$head, ()> };
    ($head:ty, $($rest:tt)+) => { $crate::plugin::list::Cons<$head, $crate::list![$($rest)+]> };
}

verus! {

/// Two types beside each other in a type that holds neither: [`Beside::Unit`] is `()`, whatever
/// they are. The one impl covers every pair of types, so there can be no other. No specification
/// reads it. [`Cons`] says what it is for.
pub trait Beside<T: ?Sized> {
    /// `()`.
    type Unit;
}

impl<A: ?Sized, T: ?Sized> Beside<T> for A {
    type Unit = ();
}

/// The plugin `A` before the plugins of the list `T`. It holds no value, and nothing is ever built
/// of it.
///
/// It is a struct and not a pair, because Verus translates the last element of a pair twice: a list
/// of pairs takes it time that doubles with each entry, 44 seconds at 22.
///
/// **How long a list may be.** A proof about a list takes at most 99 entries: each is one step in a
/// chain of facts, and Z3 stops a chain at 100 (`--smt-option smt.qi.eager_threshold=1000` raises
/// it). rustc takes a server whose library has 98 operators, by a measurement, and no more: to say
/// that a session has a size it still goes through the list to its end, and it stops at 128 steps.
///
/// The field is `()` ([`Beside`]) and not `PhantomData<(A, T)>`, since rustc looks into a field to
/// decide whether threads may share a type. Through `PhantomData<(A, T)>` it walked the whole list,
/// three steps an entry, and stopped at 37 operators.
pub struct Cons<A, T>(<A as Beside<T>>::Unit);

/// A plugin with an id. A trait constant cannot serve, because a specification cannot match on one.
pub trait Named {
    /// The id, `org.name/plugin`. There is no central list of ids.
    spec fn id() -> Seq<char>;

    /// The id, executable.
    fn id_exec() -> (s: &'static str)
        ensures
            s@ == Self::id(),
    ;
}

/// The plugins of one kind that a root links. Entry 0 of `Cons<A, T>` is `A`; entry `i + 1` is
/// `T`'s entry `i`.
pub trait IdList {
    /// How many entries the list has.
    spec fn len() -> nat;

    /// Entry `i`'s id.
    spec fn id_at(i: int) -> Seq<char>;

    /// The first entry whose id is `id`, or `len()` when there is none.
    spec fn index_of(id: Seq<char>) -> nat;

    /// The length, or `None` when it does not fit a machine word.
    fn len_exec() -> (n: Option<usize>)
        ensures
            match n {
                Some(k) => k == Self::len(),
                None => Self::len() > usize::MAX,
            },
    ;

    /// Entry `i`'s id, executable.
    fn id_at_exec(i: usize) -> (s: &'static str)
        requires
            i < Self::len(),
        ensures
            s@ == Self::id_at(i as int),
    ;

    /// The first entry whose id is `id`.
    fn find(id: &str) -> (r: Option<usize>)
        requires
            Self::len() <= usize::MAX,
        ensures
            match r {
                Some(i) => i < Self::len() && i == Self::index_of(id@) && Self::id_at(i as int)
                    == id@,
                None => Self::index_of(id@) == Self::len(),
            },
    ;

    /// `index_of` finds an entry with that id, and no earlier one has it.
    proof fn lemma_index_of(id: Seq<char>)
        ensures
            Self::index_of(id) <= Self::len(),
            Self::index_of(id) < Self::len() ==> Self::id_at(Self::index_of(id) as int) == id,
            forall|i: int| 0 <= i < Self::index_of(id) ==> #[trigger] Self::id_at(i) != id,
    ;
}

impl IdList for () {
    open spec fn len() -> nat {
        0
    }

    open spec fn id_at(i: int) -> Seq<char> {
        Seq::empty()
    }

    open spec fn index_of(id: Seq<char>) -> nat {
        0
    }

    fn len_exec() -> (n: Option<usize>) {
        Some(0)
    }

    fn id_at_exec(i: usize) -> (s: &'static str) {
        ""
    }

    fn find(id: &str) -> (r: Option<usize>) {
        None
    }

    proof fn lemma_index_of(id: Seq<char>) {
    }
}

impl<A: Named, T: IdList> IdList for Cons<A, T> {
    open spec fn len() -> nat {
        1 + T::len()
    }

    open spec fn id_at(i: int) -> Seq<char> {
        if i == 0 {
            A::id()
        } else {
            T::id_at(i - 1)
        }
    }

    open spec fn index_of(id: Seq<char>) -> nat {
        if A::id() == id {
            0
        } else {
            1 + T::index_of(id)
        }
    }

    fn len_exec() -> (n: Option<usize>) {
        match T::len_exec() {
            Some(k) => if k < usize::MAX {
                Some(k + 1)
            } else {
                None
            },
            None => None,
        }
    }

    fn id_at_exec(i: usize) -> (s: &'static str) {
        if i == 0 {
            A::id_exec()
        } else {
            T::id_at_exec(i - 1)
        }
    }

    #[allow(clippy::manual_map, reason = "a closure would need a specification of its own")]
    fn find(id: &str) -> (r: Option<usize>) {
        if same_text(A::id_exec(), id) {
            return Some(0);
        }
        match T::find(id) {
            Some(i) => Some(i + 1),
            None => None,
        }
    }

    proof fn lemma_index_of(id: Seq<char>) {
        T::lemma_index_of(id);
        assert forall|i: int| 0 <= i < Self::index_of(id) implies #[trigger] Self::id_at(i)
            != id by {
            if i > 0 {
                assert(Self::id_at(i) == T::id_at(i - 1));
            }
        }
    }
}

/// No two entries of the list have one id.
// verus-lint: allow(no-new-open-spec): the one uniqueness condition every registered spec relies on
#[verifier::opaque]
pub open spec fn ids_distinct<L: IdList>() -> bool {
    forall|i: int, j: int|
        0 <= i < j < L::len() ==> #[trigger] L::id_at(i) != #[trigger] L::id_at(j)
}

/// With distinct ids, an id names its own entry.
pub proof fn lemma_index_of_entry<L: IdList>(i: int)
    requires
        ids_distinct::<L>(),
        0 <= i < L::len(),
    ensures
        L::index_of(L::id_at(i)) == i,
{
    reveal(ids_distinct);
    L::lemma_index_of(L::id_at(i));
    let k = L::index_of(L::id_at(i)) as int;
    if k < i {
        assert(L::id_at(k) != L::id_at(i));
    } else if k > i {
        assert(L::id_at(i) != L::id_at(i));
    }
}

/// The later of two entries with one id, if there are two.
pub fn repeated_id<L: IdList>(n: usize) -> (r: Option<usize>)
    requires
        n == L::len(),
    ensures
        match r {
            Some(j) => j < n && exists|i: int|
                0 <= i < j && #[trigger] L::id_at(i) == L::id_at(j as int),
            None => ids_distinct::<L>(),
        },
{
    proof {
        reveal(ids_distinct);
    }
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n,
            n == L::len(),
            forall|a: int, b: int|
                0 <= a < b < j ==> #[trigger] L::id_at(a) != #[trigger] L::id_at(b),
        decreases n - j,
    {
        let id = L::id_at_exec(j);
        proof {
            L::lemma_index_of(id@);
        }
        // `find` answers the first entry with this id; it is entry `j` itself unless an earlier one
        // has it too.
        if let Some(i) = L::find(id) {
            if i < j {
                return Some(j);
            }
        }
        j += 1;
    }
    None
}

} // verus!
