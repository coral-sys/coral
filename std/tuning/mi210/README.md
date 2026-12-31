# coral-tuning-mi210

## Role
What RCCL runs under in a group of MI210s of one node, as it was measured: the group sizes (`TUNED_WORLDS`) and the reviewed band tables (`TABLES`), each with what belongs to it.

It is a crate beside the card's pins (`std/devices/mi210`, which hand its constants on under their own names) since the program that writes the launch digests (`tools/contract-scaffold`) needs the tables too, and may
not use the pins: it writes files that they are compiled from.

## Trust
Reviewed constants. `std/devices/mi210/tests` holds them against the tuner's own test and the libraries' pins.

## Entry points
`TABLES`, `TUNED_WORLDS`, and the tables' texts by name
