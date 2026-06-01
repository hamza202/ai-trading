"""Automated, honest edge-research loop.

A search that stops when a target is hit is, by construction, a multiple-testing /
overfitting machine — exactly what DSR/PBO exist to detect. This package wraps an
orchestration + holdout-discipline layer around the already-trusted pieces
(``train_meta_model``, ``Backtester``, ``purged_cv``, ``overfitting``). It invents no
new ML maths and never duplicates the backtester or the training protocol.

Trust comes from four structural defences, not from convention:
  * a Lockbox the search physically cannot read (final out-of-sample confirmation),
  * a cumulative, persistent trial counter that lifts the DSR bar as the search widens,
  * a multi-criteria hard accept gate, and
  * the ability to emit an honest "NO EDGE FOUND" report.
"""
