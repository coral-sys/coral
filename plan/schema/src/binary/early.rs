//! Refusals of `super` that others give as well: here a text or a table hears them when it
//! compiles. Not counted as trusted: it gives no value (rule `early-refusals-give-no-value`): a
//! wrong one here lets a text through that a start or the building of its contract refuses by name.
//!
//! - [`laid_out`]: a start holds a row's arguments, reaches, multiples and picks against the
//!   build's pinned files (`coral_backend_gpu_init::tables`). Where a field of a struct lies and
//!   which names stand in `masks` reach no contract.
//! - [`all_laid_out`] asks that of a whole table, and that no build has a parameter twice;
//!   [`untyped`], that a table names each build with a pointer of which it says no format.
//! - The words of a message: `refuse` never returns, so what it says gives nobody a value.
use super::{same, Binary, BinaryField, BinaryParam, BinaryParamKind};

/// A message under construction, cut at its room.
pub(super) struct Text {
    at: usize,
    bytes: [u8; 200],
}

impl Text {
    pub(super) const fn put(mut self, s: &str) -> Text {
        let (s, mut i) = (s.as_bytes(), 0);
        while i < s.len() && self.at < self.bytes.len() {
            self.bytes[self.at] = s[i];
            self.at += 1;
            i += 1;
        }
        self
    }
    pub(super) const fn number(mut self, n: usize) -> Text {
        let mut place = 1;
        while n / place >= 10 {
            place *= 10;
        }
        while place > 0 && self.at < self.bytes.len() {
            self.bytes[self.at] = match n / place % 10 {
                0 => b'0',
                1 => b'1',
                2 => b'2',
                3 => b'3',
                4 => b'4',
                5 => b'5',
                6 => b'6',
                7 => b'7',
                8 => b'8',
                _ => b'9',
            };
            self.at += 1;
            place /= 10;
        }
        self
    }
    #[track_caller]
    #[allow(
        clippy::panic,
        reason = "runs only in a `const`: beside a contract or a table, or where a format is made. So it is a compile error"
    )]
    pub(super) const fn refuse(&self) -> ! {
        match core::str::from_utf8(self.bytes.split_at(self.at).0) {
            Ok(t) => panic!("{}", t),
            Err(_) => panic!("a launch does not fit its binary"),
        }
    }
}

pub(super) const fn say(why: &str) -> Text {
    Text {
        at: 0,
        bytes: [b' '; 200],
    }
    .put(why)
}

#[track_caller]
pub(super) const fn refuse(why: &str, name: &str) -> ! {
    say(why).put(name).refuse()
}

/// Field `f` of kind `k` has the kind's bytes and lies on its alignment.
#[track_caller]
const fn placed(name: &str, k: BinaryParamKind, f: BinaryField) {
    // The bytes of the kind, and what its place is a multiple of: `None` for a struct whose
    // alignment the table does not state.
    let (bytes, align) = match k {
        BinaryParamKind::Ptr | BinaryParamKind::PtrTo(_) | BinaryParamKind::NullPtr => (8, Some(8)),
        BinaryParamKind::I64 | BinaryParamKind::U64 | BinaryParamKind::F64Bits => (8, Some(8)),
        BinaryParamKind::I32 | BinaryParamKind::U32 | BinaryParamKind::F32Bits => (4, Some(4)),
        BinaryParamKind::Bool => (1, Some(1)),
        BinaryParamKind::TensorMap(_) => (128, Some(64)),
        BinaryParamKind::Opaque { bytes, align } => (bytes, align),
    };
    if f.bytes != bytes {
        refuse("this field's kind does not fit its bytes: ", name);
    }
    let Some(align) = align else {
        refuse("the table does not say how this struct is aligned: ", name)
    };
    if !align.is_power_of_two() || !f.bytes.is_multiple_of(align) {
        refuse(
            "no struct of these bytes has the alignment the table states: ",
            name,
        );
    }
    if !f.at.is_multiple_of(align) {
        refuse("this field lies off its alignment: ", name);
    }
}

/// Each name of `names` is one of `b`'s constants in `consts`.
#[track_caller]
const fn held(b: &Binary, names: &[&str]) {
    let mut i = 0;
    while i < names.len() {
        let (mut j, mut found) = (0, false);
        while j < b.consts.len() {
            found = found || same(b.consts[j].0, names[i]);
            j += 1;
        }
        if !found {
            refuse(
                "the table picks or masks by a constant that the build does not have: ",
                names[i],
            );
        }
        i += 1;
    }
}

/// What parameter `p` was taken for a multiple of is a power of two, and 1 for a kind whose value
/// no launch is asked about.
#[track_caller]
const fn taken(p: &BinaryParam) {
    if !p.multiple_of.is_power_of_two() {
        refuse(
            "a parameter is a multiple of a power of two, 1 or more: ",
            p.name,
        );
    }
    let asked = !matches!(
        p.kind,
        BinaryParamKind::F32Bits
            | BinaryParamKind::F64Bits
            | BinaryParamKind::Bool
            | BinaryParamKind::TensorMap(_)
    );
    if p.multiple_of != 1 && !asked {
        refuse(
            "only an address or a whole number is a multiple of something: ",
            p.name,
        );
    }
}

/// The fields of each struct of `b` lie on their alignment, and they and its listed gaps cover
/// every byte of it once. A byte that neither covers is refused, padding too, so a field left out
/// of the table is always seen. No parameter but a pointer has 32-bit offsets, each is a multiple
/// of a power of two, no two have one name, and `b` has the constants that `picks` and `masks`
/// name.
#[track_caller]
pub const fn laid_out(b: &Binary) {
    if b.picks.len() > 2 {
        refuse("a list picks a build by one constant or by two: ", b.entry);
    }
    held(b, b.picks);
    held(b, b.masks);
    let mut s = 0;
    while s < b.structs.len() {
        let st = b.structs[s];
        let (mut i, mut runs) = (0, st.gaps.len());
        while i < b.params.len() {
            if let Some(f) = b.params[i].field {
                if f.param == st.param {
                    placed(b.params[i].name, b.params[i].kind, f);
                    runs += 1;
                }
            }
            i += 1;
        }
        // From run to run: each step passes the one field or gap that starts at `at`. The next
        // field is looked for behind the last. A run that starts where another does is never
        // passed, and the two counts tell.
        let (mut at, mut met, mut next) = (0, 0, 0);
        while at < st.bytes {
            let (mut left, mut here) = (b.params.len(), 0);
            while left > 0 && here == 0 {
                next = if next < b.params.len() { next } else { 0 };
                if let Some(f) = b.params[next].field {
                    if f.param == st.param && f.at == at {
                        here = f.bytes;
                    }
                }
                next += 1;
                left -= 1;
            }
            let mut g = 0;
            while g < st.gaps.len() && here == 0 {
                if st.gaps[g].0 == at {
                    here = st.gaps[g].1;
                }
                g += 1;
            }
            if here == 0 {
                // More runs start below than were passed: two of them lie on one another.
                let (mut below, mut i) = (0, 0);
                while i < b.params.len() || i < st.gaps.len() {
                    if i < b.params.len() {
                        below += matches!(b.params[i].field, Some(f) if f.param == st.param && f.at < at)
                            as usize;
                    }
                    below += (i < st.gaps.len() && st.gaps[i].0 < at) as usize;
                    i += 1;
                }
                if below != met {
                    refuse("fields or gaps overlap or pass the end of ", st.name);
                }
                say("no field and no listed gap covers byte ")
                    .number(at as usize)
                    .put(" of ")
                    .put(st.name)
                    .refuse();
            }
            at += here;
            met += 1;
        }
        if at != st.bytes || met != runs {
            refuse("fields or gaps overlap or pass the end of ", st.name);
        }
        s += 1;
    }
    let mut i = 0;
    while i < b.params.len() {
        let pointer = matches!(
            b.params[i].kind,
            BinaryParamKind::Ptr | BinaryParamKind::PtrTo(_) | BinaryParamKind::NullPtr
        );
        if b.params[i].range32 && !pointer {
            refuse("only a pointer has 32-bit offsets: ", b.params[i].name);
        }
        taken(&b.params[i]);
        if let Some(f) = b.params[i].field {
            let (mut s, mut found) = (0, false);
            while s < b.structs.len() {
                found = found || b.structs[s].param == f.param;
                s += 1;
            }
            if !found {
                refuse(
                    "a field of a struct the table does not list: ",
                    b.params[i].name,
                );
            }
        }
        i += 1;
    }
}

/// Refuses unless `named` has exactly the builds of `list` with a pointer whose format the table
/// does not state, in the order of `list`. A contract's words check nothing at such a pointer, so
/// the table has to name the builds that have one.
#[track_caller]
pub const fn untyped(list: &[&Binary], named: &[&str]) {
    let (mut i, mut n) = (0, 0);
    while i < list.len() {
        let (params, mut p) = (list[i].params, 0);
        while p < params.len() && !matches!(params[p].kind, BinaryParamKind::Ptr) {
            p += 1;
        }
        if p < params.len() {
            if n == named.len() || !same(named[n], list[i].entry) {
                refuse("a build with a pointer that nobody types, and the list does not name it here: ", list[i].entry);
            }
            n += 1;
        }
        i += 1;
    }
    if n < named.len() {
        refuse(
            "named as a build with a pointer that nobody types, and none has it: ",
            named[n],
        );
    }
}

/// Each parameter of `b` has a name of its own, so a search may begin anywhere: [`place`].
#[track_caller]
const fn named_once(b: &Binary) {
    // A name sets one mark by its length and its last bytes, and only names of one mark are
    // compared.
    let mut marks = [false; 1024];
    let mut i = 0;
    while i < b.params.len() {
        let name = b.params[i].name.as_bytes();
        let (mut mark, mut j) = (name.len(), 0);
        while j < 4 && j < name.len() {
            mark = mark * 31 + name[name.len() - 1 - j] as usize;
            j += 1;
        }
        mark %= marks.len();
        j = if marks[mark] { 0 } else { i };
        while j < i {
            if same(b.params[j].name, b.params[i].name) {
                refuse("the table has this parameter twice: ", b.params[i].name);
            }
            j += 1;
        }
        marks[mark] = true;
        i += 1;
    }
}

/// [`laid_out`] for every build of a table, and each parameter has a name of its own. It is called
/// once, where the table is.
#[track_caller]
pub const fn all_laid_out(list: &[&Binary]) {
    let mut i = 0;
    while i < list.len() {
        named_once(list[i]);
        laid_out(list[i]);
        i += 1;
    }
}
