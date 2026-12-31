## 5. Orthogonal composition

Each concern (memory permissions, layout translation, index tables, graph evaluation, plans, the kernels' declarations) has
one owner and one seam: a trait, a token type or a named lemma that other layers use. The rules:

1. **Use the seam, never the internals.** A layer reaches another concern only through its seam and never re-proves
   that concern's facts. Example: memory permissions take a launch's footprint from layout translation through its
   lemma, not by re-deriving the layout's index arithmetic.
2. **A seam names no instance of another concern.** Layout translation's theorem names no split form, region kind or
   kernel; memory permissions know no op; graph evaluation works over values, not bytes; a kernel test knows no proof.
3. **Concerns compose as a product.** A new split form touches layout translation only, a new rewrite the plan
   rules only, a new kernel its catalog and its lines on the list only. A change that must edit two concerns shows a wrong seam:
   fix the seam, not both sides.
4. **The solver sees statements, not proofs.** A seam's heavy definitions are closed or opaque outside their crate
   (rule `closed-by-default`), so a function's proof cost does not grow with the number of concerns.
