## 6. One representation, finished migrations

1. **One form per fact.** One type, one serializer, one codec per concern, and one source for each vocabulary,
   generated into every copy that needs it (generated files are regenerated, never merged by hand). Never two copies
   proved equal.
2. **One public name, one type** (rule `one-name-one-type`).
3. **A migration ends when the old form is gone from `main`.** A design never adds a third form.
4. **One doc per topic.** The architecture is `docs/architecture.d/README.md` with its pages; superseded docs are deleted (git keeps them).
