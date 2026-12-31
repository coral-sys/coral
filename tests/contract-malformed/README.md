# coral-test-contract-malformed

## Role
Small wrong kernel contracts, each beside an honest twin one edit away. A comparison of right contracts does not show that a refusal was lost; this does. Outside the claim: no server uses it.

`tests/recorded.txt` lists the texts that the macro before this one was recorded to refuse for their meaning or for a table of builds. `tests/texts` holds each of them in the form of today, or says in one line why that form has no words for it.

`tests/recorded_by_parts.txt` lists 41 more, which the crate of the parts asked of that macro; they are counted apart.

`tests/five` holds five malformed contracts that an earlier reader of contracts was asked, whole and as Rust.

## A text
`src/texts.rs` says the form of a file: `piece` for what several texts share, `text` for an honest contract and what it is asked at, `fault` for an edit of one that has to be refused, with words of the refusal, `cannot` for a recorded text without words, `right` for one that is no fault any more.

A fault counts as refused if its honest twin is taken, and if the refusal holds the words that the fault names. Words behind `rustc` are of an error of the compiler; words behind `form` are of the attributes, for a form that they have and that has no place there. An error of the attributes without the mark `form` never counts: it says that the text was not written in the language, not that the fault was seen.

Words behind `start FILE:` are of a fault that no contract can see, for it is built from its own row alone: the contract takes it, and the test of that name in this crate runs the start's own question on it, and it is refused. It is counted by itself.

A recorded text that can be written and says nothing wrong today is `right`, with its reason: it has to be taken. It is counted by itself, never among those that cannot be written.

A fault `beside/..` stands for no recorded text: it has to be refused, and is not counted.

## What it cannot see
- A fault that nobody recorded. A text that says a wrong thing in right words, two slots exchanged or a bound one too high, is taken: only a comparison with what the contract said before, or a reader, finds it.
- A later launch that reads by words whose bound it does not ask: the macro before this one took that too, for how far index words go is asked at the first launch alone.
- Whether a server starts with a contract, but for what `tests/five/a_start.rs` and `tests/two_rows.rs` ask.

## Trust
None: a test. No server links it, and nothing of the claim rests on it.

## Entry points
`cargo test -p coral-test-contract-malformed -- --nocapture`: a line `ROW` for each recorded text, and the counts.
