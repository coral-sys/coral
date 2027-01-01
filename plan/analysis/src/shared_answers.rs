//! **The overlap rule's answers, shared by all who check the plans of one start**
//! (`SharedAnswers`). The same question comes once for each layer, each unit and each plan, and the
//! plans are checked by several threads. So the kept answers (`overlap::answered`) lie behind a
//! lock that nobody waits for: who finds it taken asks the rule itself. Nothing is said of what the
//! lock holds, and nothing has to be: that each kept yes is right is the kept answers' own
//! invariant.
use crate::overlap::answered::Answers;
use crate::overlap::*;
use crate::ranges::Ivl;
use coral_collections::try_lock::TryLock;
use coral_plan_ir::data::AssertData;
use vstd::prelude::*;
use vstd::rwlock::RwLockPredicate;

verus! {

/// Any answers may be kept.
pub struct AnyAnswers;

impl RwLockPredicate<Option<Answers>> for AnyAnswers {
    // verus-lint: allow(no-new-open-spec): true
    open spec fn inv(self, kept: Option<Answers>) -> bool {
        true
    }
}

/// The answers so far; none until the first question.
pub struct SharedAnswers {
    kept: TryLock<Option<Answers>, AnyAnswers>,
}

impl SharedAnswers {
    /// No question yet.
    #[allow(clippy::new_without_default, reason = "a start makes one, by name")]
    pub fn new() -> SharedAnswers {
        SharedAnswers { kept: TryLock::new(None, Ghost(AnyAnswers)) }
    }

    /// Whether one of the questions so far was given up (`Answers::given_up`), as far as the kept
    /// answers can be looked at now. Nothing rests on it: it is a word more in a refusal.
    pub fn given_up(&self) -> bool {
        match self.kept.try_take() {
            Some((kept, place)) => {
                let r = match &kept {
                    Some(answers) => answers.given_up(),
                    None => false,
                };
                place.put(kept);
                r
            },
            None => false,
        }
    }

    /// The answer of `overlap::check_meet_only`, kept or new.
    pub fn meet_only(
        &self,
        ps: &Vec<Ivl>,
        pre: &Vec<&AssertData>,
        x: (AccessRef<'_>, AccessRef<'_>),
        w: MeetingRef<'_>,
        steps: &mut u64,
    ) -> (r: bool)
        ensures
            r ==> meet_only(ps@, listed(pre@), x.0.den(), x.1.den(), w.den()),
    {
        match self.kept.try_take() {
            Some((kept, place)) => {
                let mut answers = match kept {
                    Some(answers) => answers,
                    None => Answers::new(),
                };
                let r = answers.meet_only(ps, pre, x, w, steps);
                place.put(Some(answers));
                r
            },
            None => check_meet_only(ps, pre, x.0, x.1, w, steps),
        }
    }
}

} // verus!
