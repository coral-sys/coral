# Rust SDK consumer

## Role

Build a lookup graph and a request in plain Rust, with `coral-sdk` as the only dependency.

## Trust

None: test code outside the claim. It proposes data and proves nothing.

## Entry points

The tests in [src/lib.rs](src/lib.rs). They also check that a graph refuses an input that is not there, and one operator under two kinds.
