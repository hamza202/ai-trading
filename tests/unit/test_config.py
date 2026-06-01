from backend.utils.config import effective_costs, load_config


def test_loads_real_config():
    cfg, syms = load_config("config")
    assert "1h" in cfg.timeframes and "4h" in cfg.timeframes
    spec = syms.get()
    assert spec.name == "XAUUSD.s"
    assert spec.point == 0.01
    assert spec.contract_size == 100.0


def test_symbol_cost_override_merges_over_global():
    cfg, syms = load_config("config")
    eff = effective_costs(cfg, syms.get())
    # symbols.yaml overrides slippage_points to 5; global default is also 5 here.
    assert eff.slippage_points == 5
    # use_recorded_spread is a global-only field, preserved.
    assert eff.use_recorded_spread is True
