//! **Which variables a process may have when a vendor's library opens** ([`HeldEnv`]): every
//! variable whose name a watched word covers has to be allowed, with its value where one is named,
//! now and when the process began; and each line that the process is held to has to be set.
//! Verified once for both vendors. The driver has the tables, reads the process's environment and
//! words the refusal.
use super::text::RawText;
use vstd::prelude::*;
use vstd::slice::slice_to_vec;
#[cfg(verus_keep_ghost)]
use vstd::string::StringSliceAdditionalSpecFns;

verus! {

/// One variable of an environment, its bytes as they are.
#[derive(Debug)]
pub struct EnvVar {
    /// The name.
    pub name: RawText,
    /// The value.
    pub value: RawText,
}

/// A variable that may be set though its name is watched.
#[derive(Debug)]
pub struct AllowRow {
    /// The name.
    pub name: RawText,
    /// The one value it may have; `None`: any.
    pub exact: Option<RawText>,
}

/// The variable that is not allowed, by its place in the snapshot.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EnvRefusal {
    /// It is watched, and no row allows it with its value.
    NotAllowed(usize),
}

/// Why a process could not be held to a line.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LineFault {
    /// No watched word covers the name, so no check would look at it.
    NotWatched,
    /// The name may have any value, so it is on no list.
    AnyValue,
    /// The name has `=` or a zero byte: no variable has it.
    NoName,
    /// The name is on the list already.
    Twice,
}

/// What is wrong with an environment.
#[derive(Debug)]
pub enum EnvFault {
    /// This variable is set and is not allowed.
    NotAllowed(EnvVar),
    /// This line is not what the process has.
    Unset(EnvVar),
}

/// The word `w` covers the variable `name`: it begins the bytes `name=`. So `NCCL_` covers every
/// name that begins so, and `HSA_XNACK=` covers that one name.
pub closed spec fn covers(w: RawText, name: RawText) -> bool {
    w.0@.is_prefix_of(name.0@.push(61u8))
}

/// One of the words covers `name`.
pub closed spec fn is_watched(watched: Seq<RawText>, name: RawText) -> bool {
    exists|k: int| 0 <= k < watched.len() && covers(#[trigger] watched[k], name)
}

/// `row` allows `v`.
pub closed spec fn admits(row: AllowRow, v: EnvVar) -> bool {
    row.name.0@ == v.name.0@ && (row.exact is Some ==> (row.exact->0).0@ == v.value.0@)
}

/// Some row allows `v`.
pub closed spec fn is_allowed(allow: Seq<AllowRow>, v: EnvVar) -> bool {
    exists|j: int| 0 <= j < allow.len() && admits(#[trigger] allow[j], v)
}

/// **Every watched variable of `snap` is allowed**, whatever its place and however often its name
/// stands there.
pub closed spec fn env_allowed(
    snap: Seq<EnvVar>,
    allow: Seq<AllowRow>,
    watched: Seq<RawText>,
) -> bool {
    forall|i: int|
        0 <= i < snap.len() && is_watched(watched, (#[trigger] snap[i]).name) ==> is_allowed(
            allow,
            snap[i],
        )
}

/// What the C library answers for the name of `line` in `snap` is the line's value: the first
/// variable of that name has it.
pub closed spec fn is_set(snap: Seq<EnvVar>, line: EnvVar) -> bool {
    exists|i: int|
        0 <= i < snap.len() && (#[trigger] snap[i]).name.0@ == line.name.0@ && snap[i].value.0@
            == line.value.0@ && forall|k: int|
            0 <= k < i ==> (#[trigger] snap[k]).name.0@ != line.name.0@
}

/// `row` allows the variable of `line` with that value alone.
pub closed spec fn is_row_of(row: AllowRow, line: EnvVar) -> bool {
    row.name.0@ == line.name.0@ && row.exact is Some && (row.exact->0).0@ == line.value.0@
}

/// The word that covers every name that `beginning` begins.
pub fn prefix(beginning: &str) -> (r: RawText)
    ensures
        r.0@ == beginning.spec_bytes(),
{
    RawText(slice_to_vec(beginning.as_bytes()))
}

/// The word that covers `name` alone.
pub fn whole_name(name: &str) -> (r: RawText)
    ensures
        forall|n: RawText|
            !n.0@.contains(61u8) ==> (#[trigger] covers(r, n) <==> n.0@ == name.spec_bytes()),
{
    let ghost bytes = name.spec_bytes();
    let mut w = prefix(name);
    w.0.push(61u8);
    proof {
        assert forall|other: RawText| !other.0@.contains(61u8) implies (#[trigger] covers(w, other)
            <==> other.0@ == bytes) by {
            let n = other.0@;
            let (a, b) = (bytes.push(61u8), n.push(61u8));
            if covers(w, other) {
                assert(b.subrange(0, a.len() as int)[bytes.len() as int] == 61u8);
                if bytes.len() < n.len() {
                    assert(n[bytes.len() as int] == 61u8);
                }
                assert forall|k: int| 0 <= k < n.len() implies n[k] == bytes[k] by {
                    assert(b.subrange(0, a.len() as int)[k] == a[k]);
                }
                assert(n =~= bytes);
            }
            if n == bytes {
                assert(b.subrange(0, a.len() as int) =~= a);
            }
        }
    }
    w
}

impl EnvVar {
    /// `name` with `value`.
    pub fn of(name: &[u8], value: &[u8]) -> (r: EnvVar)
        ensures
            r.name.0@ == name@,
            r.value.0@ == value@,
    {
        EnvVar { name: RawText(slice_to_vec(name)), value: RawText(slice_to_vec(value)) }
    }

    fn copy(&self) -> (r: EnvVar)
        ensures
            r.name.0@ == self.name.0@,
            r.value.0@ == self.value.0@,
    {
        EnvVar::of(self.name.0.as_slice(), self.value.0.as_slice())
    }

    fn row(&self) -> (r: AllowRow)
        ensures
            is_row_of(r, *self),
    {
        let v = self.copy();
        AllowRow { name: v.name, exact: Some(v.value) }
    }
}

impl AllowRow {
    /// `name` with any value.
    pub fn any(name: &str) -> (r: AllowRow)
        ensures
            r.name.0@ == name.spec_bytes(),
            r.exact is None,
    {
        AllowRow { name: prefix(name), exact: None }
    }

    /// `name` with `value` alone.
    pub fn only(name: &str, value: &str) -> (r: AllowRow)
        ensures
            r.name.0@ == name.spec_bytes(),
            r.exact is Some,
            (r.exact->0).0@ == value.spec_bytes(),
    {
        AllowRow { name: prefix(name), exact: Some(prefix(value)) }
    }

    fn admits(&self, v: &EnvVar) -> (r: bool)
        ensures
            r == admits(*self, *v),
    {
        self.name.same(&v.name) && match &self.exact {
            Some(want) => want.same(&v.value),
            None => true,
        }
    }
}

fn covers_name(w: &RawText, name: &RawText) -> (r: bool)
    ensures
        r == covers(*w, *name),
{
    let ghost whole = name.0@.push(61u8);
    let n = w.0.len();
    if n > 0 && n - 1 > name.0.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == w.0.len(),
            n <= whole.len(),
            whole == name.0@.push(61u8),
            forall|k: int| 0 <= k < i ==> w.0@[k] == whole[k],
        decreases n - i,
    {
        let c = if i < name.0.len() {
            name.0[i]
        } else {
            61u8
        };
        assert(c == whole[i as int]);
        if w.0[i] != c {
            assert(whole.subrange(0, n as int)[i as int] == c);
            return false;
        }
        i += 1;
    }
    assert(w.0@ =~= whole.subrange(0, n as int));
    true
}

fn watches(watched: &[RawText], name: &RawText) -> (r: bool)
    ensures
        r == is_watched(watched@, *name),
{
    let mut k: usize = 0;
    while k < watched.len()
        invariant
            k <= watched.len(),
            forall|h: int| 0 <= h < k ==> !covers(#[trigger] watched@[h], *name),
        decreases watched.len() - k,
    {
        if covers_name(&watched[k], name) {
            return true;
        }
        k += 1;
    }
    false
}

fn allowed(allow: &[AllowRow], v: &EnvVar) -> (r: bool)
    ensures
        r == is_allowed(allow@, *v),
{
    let mut j: usize = 0;
    while j < allow.len()
        invariant
            j <= allow.len(),
            forall|h: int| 0 <= h < j ==> !admits(#[trigger] allow@[h], *v),
        decreases allow.len() - j,
    {
        if allow[j].admits(v) {
            return true;
        }
        j += 1;
    }
    false
}

/// **Refuses a snapshot with a watched variable that no row allows**, by the first one's place.
pub fn check_env(snap: &[EnvVar], allow: &[AllowRow], watched: &[RawText]) -> (r: Result<
    (),
    EnvRefusal,
>)
    ensures
        r is Ok ==> env_allowed(snap@, allow@, watched@),
        r matches Err(EnvRefusal::NotAllowed(i)) ==> i < snap.len() && is_watched(
            watched@,
            snap@[i as int].name,
        ) && !is_allowed(allow@, snap@[i as int]),
{
    let mut i: usize = 0;
    while i < snap.len()
        invariant
            i <= snap.len(),
            forall|h: int|
                0 <= h < i && is_watched(watched@, (#[trigger] snap@[h]).name) ==> is_allowed(
                    allow@,
                    snap@[h],
                ),
        decreases snap.len() - i,
    {
        if watches(watched, &snap[i].name) && !allowed(allow, &snap[i]) {
            return Err(EnvRefusal::NotAllowed(i));
        }
        i += 1;
    }
    Ok(())
}

fn line_is_set(snap: &[EnvVar], line: &EnvVar) -> (r: bool)
    ensures
        r == is_set(snap@, *line),
{
    let mut i: usize = 0;
    while i < snap.len()
        invariant
            i <= snap.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] snap@[k]).name.0@ != line.name.0@,
        decreases snap.len() - i,
    {
        if snap[i].name.same(&line.name) {
            let set = snap[i].value.same(&line.value);
            assert(set == is_set(snap@, *line)) by {
                assert(snap@[i as int].name.0@ == line.name.0@);
            }
            return set;
        }
        i += 1;
    }
    false
}

/// **What a process is held to**: the words that are watched, the rows that allow a variable though
/// it is watched, and the lines, each a variable with the one value that it must have.
#[derive(Debug)]
pub struct HeldEnv {
    watched: Vec<RawText>,
    rows: Vec<AllowRow>,
    lines: Vec<EnvVar>,
}

impl HeldEnv {
    /// The words.
    pub closed spec fn words(&self) -> Seq<RawText> {
        self.watched@
    }

    /// The rows, those of the lines among them.
    pub closed spec fn rows(&self) -> Seq<AllowRow> {
        self.rows@
    }

    /// The lines.
    pub closed spec fn held(&self) -> Seq<EnvVar> {
        self.lines@
    }

    /// Nothing changes but one more line, and one more row that allows that line's variable with
    /// that value alone.
    pub closed spec fn gained(&self, old: &HeldEnv, line: EnvVar) -> bool {
        &&& self.words() == old.words()
        &&& self.held() == old.held().push(line)
        &&& self.rows().len() == old.rows().len() + 1
        &&& self.rows().drop_last() == old.rows()
        &&& is_row_of(self.rows().last(), line)
    }

    /// Every watched variable of both environments is allowed.
    pub closed spec fn allows(&self, now: Seq<EnvVar>, start: Seq<EnvVar>) -> bool {
        env_allowed(now, self.rows(), self.words()) && env_allowed(start, self.rows(), self.words())
    }

    /// Every line is what `now` has.
    pub closed spec fn has_all(&self, now: Seq<EnvVar>) -> bool {
        forall|j: int| 0 <= j < self.held().len() ==> is_set(now, #[trigger] self.held()[j])
    }

    /// No line yet.
    pub fn new(watched: Vec<RawText>, rows: Vec<AllowRow>) -> (r: HeldEnv)
        ensures
            r.words() == watched@,
            r.rows() == rows@,
            r.held().len() == 0,
    {
        HeldEnv { watched, rows, lines: Vec::new() }
    }

    /// The lines, in the order they came.
    pub fn lines(&self) -> (r: &[EnvVar])
        ensures
            r@ == self.held(),
    {
        self.lines.as_slice()
    }

    /// Whether `v` would be refused.
    pub fn refuses(&self, v: &EnvVar) -> (r: bool)
        ensures
            r == (is_watched(self.words(), v.name) && !is_allowed(self.rows(), *v)),
    {
        watches(self.watched.as_slice(), &v.name) && !allowed(self.rows.as_slice(), v)
    }

    /// Takes `line` in.
    pub fn note(&mut self, line: EnvVar)
        ensures
            final(self).gained(old(self), line),
    {
        self.rows.push(line.row());
        self.lines.push(line);
        assert(self.rows@.drop_last() =~= old(self).rows@);
    }

    /// **Takes `line` in if a process can be held to it**: a watched word covers its name, no row
    /// allows that name yet, and it is a name.
    pub fn hold(&mut self, line: EnvVar) -> (r: Result<(), LineFault>)
        ensures
            r is Err ==> *final(self) == *old(self),
            r is Ok ==> {
                &&& final(self).gained(old(self), line)
                &&& is_watched(old(self).words(), line.name)
                &&& !line.name.0@.contains(61u8) && !line.name.0@.contains(0u8)
                &&& forall|k: int|
                    0 <= k < old(self).rows().len() ==> (#[trigger] old(self).rows()[k]).name.0@
                        != line.name.0@
            },
    {
        if !watches(self.watched.as_slice(), &line.name) {
            return Err(LineFault::NotWatched);
        }
        let mut k: usize = 0;
        while k < self.rows.len()
            invariant
                k <= self.rows.len(),
                *self == *old(self),
                forall|h: int| 0 <= h < k ==> (#[trigger] self.rows@[h]).name.0@ != line.name.0@,
            decreases self.rows.len() - k,
        {
            if self.rows[k].name.same(&line.name) {
                return Err(
                    if self.rows[k].exact.is_some() {
                        LineFault::Twice
                    } else {
                        LineFault::AnyValue
                    },
                );
            }
            k += 1;
        }
        let mut k: usize = 0;
        while k < line.name.0.len()
            invariant
                k <= line.name.0.len(),
                *self == *old(self),
                forall|h: int|
                    0 <= h < k ==> #[trigger] line.name.0@[h] != 61u8 && line.name.0@[h] != 0u8,
            decreases line.name.0.len() - k,
        {
            if line.name.0[k] == 61u8 || line.name.0[k] == 0u8 {
                return Err(LineFault::NoName);
            }
            k += 1;
        }
        self.note(line);
        Ok(())
    }

    /// **Refuses a process with a watched variable that is not allowed**, set now or when it began.
    pub fn clash(&self, now: &[EnvVar], start: &[EnvVar]) -> (r: Result<(), EnvFault>)
        ensures
            r is Ok <==> self.allows(now@, start@),
    {
        let (watched, rows) = (self.watched.as_slice(), self.rows.as_slice());
        if let Err(EnvRefusal::NotAllowed(i)) = check_env(now, rows, watched) {
            assert(!env_allowed(now@, rows@, watched@));
            return Err(EnvFault::NotAllowed(now[i].copy()));
        }
        if let Err(EnvRefusal::NotAllowed(i)) = check_env(start, rows, watched) {
            assert(!env_allowed(start@, rows@, watched@));
            return Err(EnvFault::NotAllowed(start[i].copy()));
        }
        Ok(())
    }

    /// **Refuses a process that is not as it is held to be**: [`HeldEnv::clash`], or a line that it
    /// does not have now.
    pub fn judge(&self, now: &[EnvVar], start: &[EnvVar]) -> (r: Result<(), EnvFault>)
        ensures
            r is Ok <==> self.allows(now@, start@) && self.has_all(now@),
    {
        self.clash(now, start)?;
        let mut j: usize = 0;
        while j < self.lines.len()
            invariant
                j <= self.lines.len(),
                forall|h: int| 0 <= h < j ==> is_set(now@, #[trigger] self.lines@[h]),
            decreases self.lines.len() - j,
        {
            if !line_is_set(now, &self.lines[j]) {
                assert(!is_set(now@, self.held()[j as int]));
                return Err(EnvFault::Unset(self.lines[j].copy()));
            }
            j += 1;
        }
        Ok(())
    }
}

} // verus!
