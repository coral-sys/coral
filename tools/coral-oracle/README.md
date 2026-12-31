# coral-oracle

## Role

What a kernel's result should be, and how far it may be off, for the tools that test kernels. `oracle` gives the exact value of each operator in 64-bit numbers with a bound of its own error; `policy` is the one table of tolerances, a row an operator; `judge` holds an output's bytes to both, copies bit for bit and choices by their operator's own words; `mistakes` has a wrong reference function for each plain mistake that a kernel's inputs have to show.

A step inside a kernel that no output holds has no evidence of its own (`oracle::hidden`): it has its exact value, it may be rounded to its own format as often as its row of the table counts units, and that is carried to the stored result and allowed there. A step that an output holds a copy of, word for word, is judged as if it were stored itself. The rule is the same for every fused kernel.

An operator of a new model stands in its family's file (`oracle::family`): one row with its rule, its pinned meaning, its mistakes and its inputs.

The rule of an operator is text, with a digest. `policy/admitted.txt` holds beside each operator's digest what the judge admits over made numbers, so that code which admits other numbers under the same text is red (`policy/admitted_tests.rs`). It does not see everything: a choice and the FP8 quantizer, a step that no output holds, a card's own sums of FP8 numbers and the squares of a delta rule are not asked, nor other words and formats than its own; the head of the test has the whole list.

`questions` has the names of what a kernel is asked on a card, for the check that asks and the one that looks whether another step answered. That a question was left open is said; nobody judges it. `longest` finds the longest request that a step of a plan can have.

## Trust

Trusted to test, and proves nothing: plain Rust, no part of a server. A mistake here can pass a wrong kernel; the tests hold each operator to cases worked out by hand, the listed mistakes to their inputs, and the hidden steps to right kernels in f32 and with steps kept in bf16.

## Entry points

- `unit::judge`: a unit's operators, inputs and outputs at a few items in, an answer for each output out
- `oracle::{evaluate, judge_node, hidden::OverStored}`
- `oracle::family::{FamilyOperator, FamilyOp, FAMILIES}`: where a new operator goes
- `policy::rule`, `policy::mistakes::required`
- `judge::{ops::relation, Verdict}`
- `mistakes::LISTS`
- `questions::{question, index_word_questions, idle_entries, reached, mistake_names}`, `longest::{longest_in, most_rows, PageStore}`
- `inputs::of`, `inputs::unit::cases`: cases of numbers in which those mistakes show, for one operator or for a unit of several
