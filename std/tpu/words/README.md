# coral-tpu-words

## Role

Shared definitions for TPU programs: element types and their widths, shapes, places in an array, and ghost types for what a compiled program takes and gives. It is a foundation: no server uses it, and Coral does not serve on TPUs. Only [coral-tpu-layout](../layout/README.md) depends on it.

## Trust

The crate holds definitions alone, so it proves nothing and trusts nothing. The ghost types in `arrays` say nothing of any library or chip by themselves.

## Entry points

- `shapes`: `Element`, `width`, `volume`, `inside`, `flat`, `unflat`
- `arrays`: `ArrayKind`, `ChipBytes`, `RanLists`, `Made`, `ArrayLayouts`, `layouts_match_host`
