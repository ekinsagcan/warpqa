# Contributing to WarpQA

For a geometry problem, provide a minimal JSON input and the report you
expected. Synthetic points and matrices make fixes easier to reproduce and
let you omit private images. Include the coordinate direction and sizes of
both frames when reporting discrepancies.

For a change to an acceptance rule, add a fixture that distinguishes the
previous and expected behavior. Run the tests, lint, and type checks from
the README before sending a patch. New thresholds should describe their
units and how they behave at the limit.

Keep conversations focused on the technical issue and treat participants
with respect. Include any known limitations when you propose an algorithm
change.
