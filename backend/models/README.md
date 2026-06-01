# models/ — deferred

Logistic-regression baseline -> XGBoost/LightGBM meta-label classifier ->
isotonic/Platt calibration. Empty until Phase 6. No model ships a confidence
number without passing the `calibration-check` skill.
