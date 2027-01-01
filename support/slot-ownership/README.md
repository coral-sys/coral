# coral-slot-ownership

## Role
Leases that carry the value. `SlotOwnership<V>` is one ghost authority for every region of a
session's memory (units of stores in device memory, and host places), for all its stores and transfers. A region has
one `Free` lease, or one `Writing` lease, or several `ReadShare` leases (`SlotLease`, named by a
`LeaseKey`, held in a `SlotLeases`), and the value `V` of the region lies in its lease. A launch
takes the value from the leases it is lent and gives the new one back at once (`lend`), in the
order of the step queue; one step clock serves all stores (`record_launch`, `mark_complete`).
Each launch appends a record of what it read and left; `lemma_read_from_last_writer` proves that
every record read, in each region, what the last record before it that wrote there left (or a
part of it), from an earlier launch. Work on another queue (a copy to or from the host) holds
leases in an `AsyncTransferPin`, not a clock of its own.

A region is an opaque handle (`SlotRegion`), one unit of a store or one host place today, so a range that splits and joins can
come later with no change to a caller.

## Trust
Verified with Verus (`#![forbid(unsafe_code)]`). Depends on vstd only, so `runtime/plugin` and
`std/memory/pools` can both use it. Nothing of it runs: every item is ghost and erased by a plain
build. `mark_complete` and the end of a transfer trust their caller to have seen the device
finish; the caller ties them to the device's completion evidence.

## Entry points
Modules: `value` (`SlotRegion`, `RegionValue`), `ownership` (`SlotOwnership`, `SlotLease`,
`SlotLeases`, `LeaseKey`, `LaunchRecord`, `read_from_last_writer`) and `transfer`
(`AsyncTransferPin`).

<!-- toolchain-pins: the toolchain table is put here at package and export time by coral/tools/publish.py from the pin files -->
