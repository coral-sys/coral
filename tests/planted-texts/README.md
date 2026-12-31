# coral-test-planted-texts

## Role
Plants faults into the texts of the kernel contracts and wants each of them refused for its own reason. That a contract says what it said before (`coral-test-contract-answers`) does not show that a wrong text of the same kernel would be
refused; this does. Outside the claim: no server uses it.

## A fault
Files `std/kernels/contract-parts/tests/planted/<card>/<folder>/<file>.faults.txt`, named as the file of the contract that they change. The form of a fault stands at `src/faults.rs`. The build lays each changed text into a module of its own, so
one compiler run holds them all. The test asks each at every row and size that the honest text answers.

A fault is refused if at least one row is refused with the words that it names, and no row is refused for another reason or taken with another meaning. A row that says what the honest text says is one that the fault does not touch.
With a line `none at 0 of REQS` it may be taken where that captured size is 0, for there it says its wrong thing of nothing; it still has to be refused at another size, and a line that no answer needs is an error.

## What it cannot see
- A fault that nobody planted.
- A change that rustc refuses: the build fails and names it, and such a fault has no place here.
- A fault in a table of builds.

## Trust
None: a test. No server links it, and nothing of the claim rests on it.

## Entry points
`cargo test -p coral-test-planted-texts`: every fault under `std/kernels/contract-parts/tests/planted`. With none planted it is red.
