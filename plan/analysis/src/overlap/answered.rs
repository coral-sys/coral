//! **Questions that were asked before** (`Answers`). The plans of a start ask the same question
//! many times: once for each layer, each plan and each unit, with nothing changed but which buffer
//! it is about, and the rule does not name the buffer. So an answer is kept with its question, and
//! a question that is the same, term by term, has the same answer.
//!
//! What is kept is an answer to the kept question, not to the one that was asked first
//! (`Kept::right`): so nothing hangs on how a question is copied. Which kept questions are compared
//! is by a number made of the question (`mark`); a wrong number costs a comparison and no more.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a pattern's fields out"
)]
use crate::int_pass::int_fact_eq;
use crate::overlap::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linears_eq, mark_affine, mark_linear, mix};

verus! {

/// How many lists the kept questions are spread over.
const LISTS: usize = 4096;

/// `AccessRef`, with its parts its own.
struct OwnAccess {
    bounds: Vec<LinearData>,
    guards: Vec<AffineData>,
    at: AffineData,
    factor: i64,
    by: i64,
    width: u64,
}

impl OwnAccess {
    spec fn den(self) -> Access {
        Access {
            bounds: linears_den(self.bounds@),
            guards: affines_den(self.guards@),
            at: self.at.den(),
            factor: self.factor as int,
            by: self.by as int,
            width: self.width as nat,
        }
    }

    fn of(a: &AccessRef<'_>) -> (r: OwnAccess) {
        OwnAccess {
            bounds: a.bounds.clone(),
            guards: a.guards.clone(),
            at: a.at.clone(),
            factor: a.factor,
            by: a.by,
            width: a.width,
        }
    }

    fn told(&self) -> (r: AccessRef<'_>)
        ensures
            r.den() == self.den(),
    {
        AccessRef {
            bounds: &self.bounds,
            guards: &self.guards,
            at: &self.at,
            factor: self.factor,
            by: self.by,
            width: self.width,
        }
    }

    /// Whether it is access `a`.
    fn is(&self, a: &AccessRef<'_>) -> (r: bool)
        ensures
            r ==> self.den() == a.den(),
    {
        self.width == a.width && self.by == a.by && self.factor == a.factor && affine_eq(
            &self.at,
            a.at,
        ) && linears_eq(&self.bounds, a.bounds) && affines_eq(&self.guards, a.guards)
    }
}

/// `MeetingRef`, with its terms its own.
enum OwnMeeting {
    Never,
    SamePoint,
    Says(AffineData, AffineData),
}

impl OwnMeeting {
    spec fn den(self) -> Meeting {
        match self {
            OwnMeeting::Never => Meeting::Never,
            OwnMeeting::SamePoint => Meeting::SamePoint,
            OwnMeeting::Says(x, y) => Meeting::Says(x.den(), y.den()),
        }
    }

    fn of(w: &MeetingRef<'_>) -> (r: OwnMeeting) {
        match w {
            MeetingRef::Never => OwnMeeting::Never,
            MeetingRef::SamePoint => OwnMeeting::SamePoint,
            MeetingRef::Says(x, y) => OwnMeeting::Says((*x).clone(), (*y).clone()),
        }
    }

    fn told(&self) -> (r: MeetingRef<'_>)
        ensures
            r.den() == self.den(),
    {
        match self {
            OwnMeeting::Never => MeetingRef::Never,
            OwnMeeting::SamePoint => MeetingRef::SamePoint,
            OwnMeeting::Says(x, y) => MeetingRef::Says(x, y),
        }
    }

    /// Whether it is `w`.
    fn is(&self, w: &MeetingRef<'_>) -> (r: bool)
        ensures
            r ==> self.den() == w.den(),
    {
        match (self, w) {
            (OwnMeeting::Never, MeetingRef::Never) => true,
            (OwnMeeting::SamePoint, MeetingRef::SamePoint) => true,
            (OwnMeeting::Says(x, y), MeetingRef::Says(u, v)) => affine_eq(x, u) && affine_eq(y, v),
            _ => false,
        }
    }
}

/// A question, its answer, and the question kept before it in its list.
struct Kept {
    mark: u64,
    ps: Vec<Ivl>,
    pre: Vec<AssertData>,
    a: OwnAccess,
    b: OwnAccess,
    w: OwnMeeting,
    yes: bool,
    next: usize,
}

impl Kept {
    /// A yes is right.
    spec fn right(self) -> bool {
        self.yes ==> meet_only(self.ps@, self.pre@, self.a.den(), self.b.den(), self.w.den())
    }
}

/// The questions of a start so far.
pub struct Answers {
    /// A question was given up.
    given_up: bool,
    kept: Vec<Kept>,
    /// The last question kept in each list, plus 1; 0 for none.
    heads: Vec<usize>,
}

impl Answers {
    /// Every yes that is kept is right.
    #[verifier::type_invariant]
    closed spec fn wf(self) -> bool {
        forall|i: int| 0 <= i < self.kept@.len() ==> (#[trigger] self.kept@[i]).right()
    }

    /// No question yet.
    #[allow(clippy::new_without_default, reason = "a start makes one, by name")]
    pub fn new() -> (r: Answers) {
        let mut heads: Vec<usize> = Vec::new();
        while heads.len() < LISTS
            decreases LISTS - heads.len(),
        {
            heads.push(0);
        }
        Answers { given_up: false, kept: Vec::new(), heads }
    }

    /// Whether a question so far was given up, past what is asked. It is no statement: a refusal
    /// says it, so that nobody looks for a fault where there is a limit.
    pub fn given_up(&self) -> bool {
        self.given_up
    }

    /// The answer of `check_meet_only`, from a question kept or a new one.
    pub fn meet_only(
        &mut self,
        ps: &Vec<Ivl>,
        pre: &Vec<&AssertData>,
        x: (AccessRef<'_>, AccessRef<'_>),
        w: MeetingRef<'_>,
        steps: &mut u64,
    ) -> (r: bool)
        ensures
            r ==> meet_only(ps@, listed(pre@), x.0.den(), x.1.den(), w.den()),
    {
        let mark = mark_of(ps, pre, &x.0, &x.1);
        proof {
            use_type_invariant(&*self);
        }
        // The upper bits: a product keeps nothing of a number's upper bits in its own lower ones,
        // and most numbers of a plan are multiples of a page.
        let list = ((mark >> 40) % LISTS as u64) as usize;
        let mut at = if list < self.heads.len() {
            self.heads[list]
        } else {
            0
        };
        let first = at;
        while at > 0 && at <= self.kept.len()
            invariant
                forall|i: int| 0 <= i < self.kept@.len() ==> (#[trigger] self.kept@[i]).right(),
            decreases at,
        {
            let k = &self.kept[at - 1];
            if k.mark == mark && same_ranges(&k.ps, ps) && same_facts(&k.pre, pre) && k.a.is(&x.0)
                && k.b.is(&x.1) && k.w.is(&w) {
                proof {
                    lemma_same_facts(
                        k.ps@,
                        k.pre@,
                        listed(pre@),
                        (k.a.den(), k.b.den()),
                        k.w.den(),
                    );
                }
                return k.yes;
            }
            if k.next >= at {
                break;
            }
            at = k.next;
        }
        let mut k = Kept {
            mark,
            ps: ps.clone(),
            pre: copy_facts(pre),
            a: OwnAccess::of(&x.0),
            b: OwnAccess::of(&x.1),
            w: OwnMeeting::of(&w),
            yes: false,
            next: first,
        };
        let told = tell(&k.pre);
        let said = check_meet_only_or_give_up(
            &k.ps,
            &told,
            k.a.told(),
            k.b.told(),
            k.w.told(),
            steps,
        );
        k.yes = said.yes;
        proof {
            assert(listed(told@) =~= k.pre@);
        }
        // The answer is to the kept question; the one that was asked has it if the two are one.
        let same = same_ranges(&k.ps, ps) && same_facts(&k.pre, pre) && k.a.is(&x.0) && k.b.is(&x.1)
            && k.w.is(&w);
        proof {
            if same {
                lemma_same_facts(k.ps@, k.pre@, listed(pre@), (k.a.den(), k.b.den()), k.w.den());
            }
        }
        let yes = k.yes && same;
        let mut all = Answers { given_up: false, kept: Vec::new(), heads: Vec::new() };
        core::mem::swap(self, &mut all);
        proof {
            use_type_invariant(&all);
        }
        let Answers { given_up, mut kept, mut heads } = all;
        kept.push(k);
        if list < heads.len() {
            heads.set(list, kept.len());
        }
        *self = Answers { given_up: given_up || said.given_up, kept, heads };
        yes
    }
}

/// `meet_only` looks at what the facts denote.
proof fn lemma_same_facts(
    ps: Seq<Ivl>,
    p: Seq<AssertData>,
    q: Seq<AssertData>,
    x: (Access, Access),
    w: Meeting,
)
    requires
        asserts_den(p) == asserts_den(q),
    ensures
        meet_only(ps, p, x.0, x.1, w) == meet_only(ps, q, x.0, x.1, w),
{
    reveal(meet_only);
}

fn same_ranges(a: &Vec<Ivl>, b: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> a@ == b@,
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len() && i <= a@.len(),
            forall|j: int| 0 <= j < i ==> a@[j] == b@[j],
        decreases a@.len() - i,
    {
        if a[i].0 != b[i].0 || a[i].1 != b[i].1 {
            return false;
        }
        i += 1;
    }
    proof {
        assert(a@ =~= b@);
    }
    true
}

fn same_facts(a: &Vec<AssertData>, b: &Vec<&AssertData>) -> (r: bool)
    ensures
        r ==> asserts_den(a@) == asserts_den(listed(b@)),
{
    if a.len() != b.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.len()
        invariant
            a@.len() == b@.len() && i <= a@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] a@[j]).den() == (*b@[j]).den(),
        decreases a@.len() - i,
    {
        if !int_fact_eq(&a[i], b[i]) {
            return false;
        }
        i += 1;
    }
    proof {
        let (x, y) = (asserts_den(a@), asserts_den(listed(b@)));
        assert forall|j: int| 0 <= j < x.len() implies x[j] == y[j] by {
            assert(a@[j].den() == (*b@[j]).den());
        }
        assert(x =~= y);
    }
    true
}

fn copy_facts(pre: &Vec<&AssertData>) -> (r: Vec<AssertData>) {
    let mut to: Vec<AssertData> = Vec::new();
    let mut i: usize = 0;
    while i < pre.len()
        decreases pre@.len() - i,
    {
        to.push(pre[i].clone());
        i += 1;
    }
    to
}

fn tell(pre: &Vec<AssertData>) -> (r: Vec<&AssertData>)
    ensures
        r@.len() == pre@.len(),
        forall|i: int| 0 <= i < pre@.len() ==> *(#[trigger] r@[i]) == pre@[i],
{
    let mut to: Vec<&AssertData> = Vec::new();
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len() && to@.len() == i,
            forall|j: int| 0 <= j < i ==> *(#[trigger] to@[j]) == pre@[j],
        decreases pre@.len() - i,
    {
        to.push(&pre[i]);
        i += 1;
    }
    to
}

// ---------------------------------------------------------------- The mark
fn mark_access(h: u64, a: &AccessRef<'_>) -> (r: u64) {
    let mut h = mark_affine(mix(mix(h, a.width), a.by as u64), a.at);
    let mut i: usize = 0;
    while i < a.bounds.len()
        decreases a.bounds@.len() - i,
    {
        h = mark_linear(h, &a.bounds[i]);
        i += 1;
    }
    let mut j: usize = 0;
    while j < a.guards.len()
        decreases a.guards@.len() - j,
    {
        h = mark_affine(h, &a.guards[j]);
        j += 1;
    }
    h
}

/// A number of the parameters' ranges, of the facts' own numbers and of the two accesses. The plans
/// of a start ask about the same two accesses with other ranges and other facts, so without these
/// all their questions would be in one list.
fn mark_of(ps: &Vec<Ivl>, pre: &Vec<&AssertData>, a: &AccessRef<'_>, b: &AccessRef<'_>) -> (r:
    u64) {
    let mut h = mix(0xcbf29ce484222325, pre.len() as u64);
    let mut i: usize = 0;
    while i < ps.len()
        decreases ps@.len() - i,
    {
        h = mix(mix(h, ps[i].0 as u64), ps[i].1 as u64);
        i += 1;
    }
    let mut j: usize = 0;
    while j < pre.len()
        decreases pre@.len() - j,
    {
        h =
        match pre[j] {
            AssertData::AllHold { bounds, conclusion, .. } => mark_first(
                mix(h, conclusion.linear.constant as u64),
                bounds,
            ),
            AssertData::Distinct { bounds, value, .. } => mark_first(
                mix(h, value.linear.constant as u64),
                bounds,
            ),
            _ => mix(h, 104),
        };
        j += 1;
    }
    mark_access(mark_access(h, a), b)
}

fn mark_first(h: u64, bounds: &Vec<LinearData>) -> (r: u64) {
    if bounds.is_empty() {
        h
    } else {
        mix(h, bounds[0].constant as u64)
    }
}

} // verus!
