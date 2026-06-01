---
name: feature-contract
description: Enforce the contract every feature must satisfy before entering the model in this trading system — causal, documented, registered, and justified by out-of-sample ablation. Use this skill WHENEVER adding, modifying, or proposing a feature, indicator, market-structure signal (BOS/CHOCH/FVG/order block/liquidity), volatility/regime/session variable, or any column that will feed the model. Trigger it even for "obvious" features — SMC concepts are hypotheses, not facts, and every feature must earn its place or be removed. Do not merge a new feature without running this contract.
---

# Feature Contract

This enforces `CLAUDE.md` rules 1, 3, 4, 6, and 7. Features are where edge is won or imagined. Treat each one as a hypothesis on trial, not a truth to add. Default to FEWER features.

## The contract — a feature is admissible only if ALL hold

1. **Causal.** Computable from data at the bar's close or earlier. Passes `leakage-audit` (run the scanner + the freeze test). No future bars, no global statistics, no repaint.
2. **Documented.** Carries a docstring/registry entry with the fields in the template below — including the *hypothesis* for why it should carry information about trade quality.
3. **Falsifiable and tested.** Has at least one unit test (correct values on a tiny fixture) and the freeze test (recompute on truncated vs full series → identical at bar t).
4. **Registered.** Listed in a single `feature_registry` (name, version, definition, lookback, owner, status) so the feature set is auditable and reproducible.
5. **Earns its place.** Improves out-of-sample performance in an ablation (WITH vs WITHOUT, via `backtest-protocol`). MDA permutation importance, not MDI/gain. If it doesn't help OOS, remove it — do not keep it "just in case".

## SMC features are hypotheses, not gospel

BOS, CHOCH, FVG, order blocks, liquidity sweeps have no standard algorithm and disputed empirical edge. Therefore:
- Make the definition **explicit and configurable** (what counts as a sweep? how many bars confirm a swing? what gap size is an FVG?). Two implementations give different results; pin yours down.
- Store zone-based features as ranges `(low, high)`, computed causally, with the confirmation lag applied.
- Expect many to fail the ablation. That is the system working, not failing.

## Stationarity

Raw price is non-stationary. Before feeding price-derived series to the model, prefer **fractional differentiation** (stationary while retaining memory) over naive returns where memory matters. Document the differentiation order.

## Feature documentation template

```python
# feature: <name>            version: <n>
# definition: <exact formula / rule, including all thresholds>
# lookback: <max bars of history this needs>   timeframe: <1h|4h|...>
# causal: yes  (shift/confirmation lag = <k> bars)
# hypothesis: <why this should carry information about whether a setup wins>
# leakage: passed scanner + freeze test on <date>
# ablation: OOS delta = <metric with vs without>  -> status: keep | drop | pending
```

## Workflow when adding a feature

1. Write the feature with explicit, configurable parameters.
2. Add unit test + freeze test.
3. Run `leakage-audit`.
4. Register it (status: pending).
5. Run the ablation via `backtest-protocol`; set status keep/drop based on OOS delta.
6. Report the hypothesis, the leakage result, and the ablation delta. Removing a feature is a valid, common outcome.
