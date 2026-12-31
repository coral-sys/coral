//! **Requests with draft tokens in a session on the CPU backend** ([`crate::cpu_session`]), for
//! tests: each row names three draft tokens behind its input, taken from the tokens that must come,
//! and one of them may be wrong. What is checked: each client hears those words and its end.
use crate::cpu_session::{Client, Live};
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::StepRule;

/// The draft tokens of a row.
const DRAFTS: usize = 3;

/// A request of a test.
#[derive(Clone)]
pub struct TestRequest {
    /// Its prompt.
    pub prompt: Vec<u32>,
    /// The tokens that a program apart from this one gives for it.
    pub want: Vec<u32>,
    /// The draft token at this place of each row is another token than the one that comes; those
    /// behind it are the right tokens again. `None`: all are right.
    pub wrong: Option<usize>,
}

/// Another token than `w`.
fn other(w: u32) -> u32 {
    if w == 0 {
        1
    } else {
        w - 1
    }
}

impl TestRequest {
    /// The draft tokens behind the last of the first `told` tokens. The last token of all is no
    /// step's input, so a request with one token left has no room for a draft token.
    fn draft_tokens(&self, told: usize) -> Vec<u32> {
        let rest = self.want.get(told..).filter(|_| told > 0).unwrap_or(&[]);
        let mut draft_tokens = rest[..rest.len().saturating_sub(1).min(DRAFTS)].to_vec();
        if let Some(w) = self.wrong.and_then(|j| draft_tokens.get_mut(j)) {
            *w = other(*w);
        }
        draft_tokens
    }
}

/// **Runs `asked` side by side to their ends**, prompts by `n` tokens a record, and gives the
/// records that it took. Fails if a client hears other tokens than its own.
pub fn drafted_rows<L: SessionLibrary, R: StepRule<L::Ops>>(
    live: &mut Live<'_, L, R>,
    asked: &[TestRequest],
    n: u32,
) -> usize {
    let mut cs: Vec<Client> = asked
        .iter()
        .map(|a| live.admit(&a.prompt, a.want.len() as u32))
        .collect();
    let mut heard = vec![(vec![], false); asked.len()];
    let mut records = 0;
    while cs.iter().any(|c| !c.over) {
        let going: Vec<usize> = (0..cs.len()).filter(|c| !cs[*c].over).collect();
        let mut rows = vec![];
        for i in &going {
            rows.push(live.row_with_drafts(&cs[*i], n, &asked[*i].draft_tokens(heard[*i].0.len())));
        }
        live.send(&mut cs, &going, &rows)
            .unwrap_or_else(|e| panic!("record {records}: {e}"));
        records += 1;
        for (c, (tokens, over)) in cs.iter_mut().zip(&mut heard).filter(|(_, (_, over))| !over) {
            let (more, end) = c.heard();
            tokens.extend(more);
            *over = end;
        }
    }
    for (a, heard) in asked.iter().zip(heard) {
        assert_eq!(
            heard,
            (a.want.clone(), true),
            "prompt {:?}, wrong at {:?}",
            a.prompt,
            a.wrong
        );
    }
    records
}
