# coral-test-contract-answers

## Role
Says whether the kernel contracts still say what they said. `src/contracts.rs` lists every contract of each card and of the simulated device, each with one SHA-256 of all that it says at every row and at the ends of its sizes.
`src/offered.rs` has beside each how many sizes it offers to a catalog on a grid of some 40 numbers of rows, and one SHA-256 of them. `tests/pinned.rs` asks each contract and holds it against both, so an edit of a text, a part, a form or a builder names the contracts that it changes. Outside the claim: no server uses it.

**What a green test does not say:** what a contract says is asked at the ends of each size that a row and its builds take. Between them the test asks only whether a size is offered and can be built, at some 40 numbers of rows by 4 of requests with the most pages, and at the most rows and requests of the row itself where these are fewer than the most of its card. `contract-judge write` and `hold` ask 17 numbers of requests, and the least pages too. A size on neither grid is asked by nothing.

`contract-scaffold sync` writes the list from the contracts' sources and keeps the digests; it cannot run a contract. A new contract has none, and the test is red until it has. `contract-judge pin` writes `src/offered.rs` and `src/firsts.rs` whole: after a merge conflict in one take either side and pin again.
`src/firsts.rs` has where the search for a contract's sizes begins: the first size that each row takes, and the builds of its card's list that the contract never launches, since another one does. To find either, rows are built whole up to a hundred thousand times, so all tests but one begin at the list. **Whether a row has come to take a smaller size is asked by that one**: `the_search_finds_every_first_size` searches from the beginning, for every contract: a minute on four processors.
The contracts are held in four test files, `tests/pinned.rs` and `tests/pinned_h100_1.rs` to `_3.rs`, each in less than half a minute; `FILES` in `src/hold.rs` says which has which, and a test holds that each contract is in one.

## A contract that you change
Main's digests are what a change is judged by; no older tree is needed. All of this from `coral/`.
1. `cargo test -p coral-test-contract-answers` names each contract that says something else than its digest was made of. You meant one contract and it names three: the other two are the find.
2. Look at the places, for those alone. In a checkout of main: `cargo run -p coral-test-contract-answers --bin contract-judge -- write FILE H100/name`; in yours: `.. -- hold FILE H100/name`. It shows each place where the two part, as
  `contract.events[0].launches[0].args[3].Ptr.offset.linear.constant: today 32768, new 0`. The arguments, grid and build of a launch are what the card gets; the rest is what is claimed of it. A name is `H100/kv_write` or `kv_write`; without one it is every contract.
  Exit code 0: equal, 1: red, 2: nothing was judged.
  A line `offers N sizes, the list has M` is a size that a catalog gets no more, or gets now: `hold` names it.
3. It is what you meant: `.. -- pin` writes the new digests into the lists, and your request says for each contract what moved and why. A card's answer is about a contract by its digest: one that moved is asked anew.

A new contract has no digest until `pin`, and nothing to be held against: read what it says once, with `write`.

## What is asked
Every row, on both sides of each end of the sizes that the row and its builds take (`src/sizes.rs`), and sizes that no step has. A size that one side alone refuses is red, but for one: a size over the most of the card's table, which no plan may ask, may be refused by the new side alone and is counted.
Of an answer all is held: the contract; the names of its builds, operations, buffers and parameters, with their bytes and ranges; and what stands beside the declaration, as how an operation is done, copies, keys and formats (`src/beside.rs`). A contract alone names an
operation by its number, so two contracts can be equal while one computes another operation. The facts of an event are a set, so another order is equal.

Each row is asked once more, at the first and the last size that it takes, as a plan's proposal asks it: with numbers of its own for the counts, from 2^40 on, where a declaration counts from 0. It has to say the same by them, or no server with that contract starts.

One thing more is asked: at which numbers of rows and requests a row is offered to a catalog, which drops a size that is refused without a word (`src/offers.rs`). The list has a digest of a smaller grid (`PINNED`), `write` and `hold` ask the larger one (`WHOLE`). A size that the first tree could be built at, and that the second does not offer or cannot be built at, is red.

## What it cannot see
- Whether a contract is true of its kernel, or was right before.
- A fault that shows at no size that is asked.
- A refusal that was lost and that no size shows: a wrong text that is taken now. The texts that have to be refused have tests of their own.
- The digests of launches, which the card's own table holds, and the values of a row's constants, which catalogs read.

## Trust
None: plain Rust outside the claim. It reads what the contracts say through the same functions as a start (`coral_plan_schema::normal`, `coral_plan_kernel_declarations::kernel_of`).

## Entry points
`said` asks a contract, `digest_of` makes its digest, `judge` holds two trees' answers against each other (`src/lib.rs`); `contract-judge` is the program over them (`src/main.rs`).

## Controls
`tests/itself.rs`: a contract against itself is equal; each of its numbers changed by one is red at its own place, and so is each list and name; nothing compared is an error. `tests/pinned.rs`: a digest moves with each kind of thing that is said, and the sizes' own with one size lost in the middle, one that can be built no more and one that is new. `tests/proved_text.rs`: the text of `kv_write` that `coral-plan-contract-builders` proves whole says what the text of the card's crate says, at each row and size; each number of a row changed alone is seen, and each fact left out.
