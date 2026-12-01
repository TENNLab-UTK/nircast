"""Compiler passes: pure functions on immutable IR, run in a fixed order.

- `import_`: NIR to `NodeGraph` (validate, elaborate, flatten, transcribe, break cycles).
- `recurrence`: inserts delays that break combinational cycles.
- `normalize`: `NodeGraph` to `PopulationGraph`.
"""
