# Kernel contract through the SDK

## Role

Declare a small kernel with `coral-sdk` as the only Coral dependency. Its contract requires at least one row, and Verus proves what that requirement means.

## Trust

The contract is its author's word about the kernel. Verus checks `at_least`, and neither the rest of the contract nor any code of a kernel. No device runs this one.

## Entry points

`at_least` in [src/lib.rs](src/lib.rs) is proved. `square_relu` in [contract/src/lib.rs](contract/src/lib.rs) is the contract, and its test reads the finished declaration.
