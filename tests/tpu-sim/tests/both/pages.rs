//! **Pages that change hands**: requests that together want about twice the pages that the pool
//! has. So the server lets go what it kept of earlier ones, a page has the keys and values of one
//! request after those of another, and every word is still that of the separate program.
use super::{prompts, Model};
use coral_tpu_sim::chips::{said, EmittedPrograms};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::small::SmallModel;

/// The pages of the pool, and the positions of a page.
const POOL: [usize; 2] = [Model::PAGES as usize, Model::PAGE_ROWS as usize];

/// The number that a line of the server's counts gives for `name`.
fn count(lines: &[String], name: &str) -> usize {
    let from = format!(" {name}=");
    let found = lines.iter().find_map(|l| l.split_once(&*from));
    let digits = |c: &char| c.is_ascii_digit();
    let n: String = found.expect(name).1.chars().take_while(digits).collect();
    n.parse().expect(name)
}

/// All at once, and then once more, when the pool is full of the first round.
#[test]
fn requests_that_want_more_pages_than_there_are_have_their_words() {
    let [pages, page] = POOL;
    let all = prompts();
    // The last word of an answer takes no place.
    let want = all
        .iter()
        .map(|s| (s.prompt.len() + s.words.len() - 1).div_ceil(page));
    let want: usize = want.sum();
    assert!(want > 3 * pages / 2, "{want} pages");
    let server = start_for::<Model, EmittedPrograms>("pages").unwrap_or_else(|e| panic!("{e:#?}"));
    for _ in 0..2 {
        server.right(&all);
    }
    let (code, lines) = server.ended();
    assert_eq!(code, 0, "{lines:#?}");
    assert_eq!(said::<EmittedPrograms>().all(), Vec::<String>::new());
    println!("{lines:#?}");
    let let_go = count(&lines, "cache_pages_let_go");
    let held = count(&lines, "pages_held_most");
    assert!(
        let_go > pages,
        "{let_go} pages let go: each page more than once"
    );
    assert!(held > pages / 2, "{held} pages held at once");
}
