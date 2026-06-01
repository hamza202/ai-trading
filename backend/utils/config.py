"""Typed configuration loader.

Loads ``config/config.yaml`` and ``config/symbols.yaml`` into validated pydantic
models. Invalid or missing configuration fails fast. Nothing about the broker,
symbol, spread, or barrier sizes is hardcoded in source — it all comes from here.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator


# --------------------------------------------------------------------------- #
# config.yaml models
# --------------------------------------------------------------------------- #
class SessionWindow(BaseModel):
    start: str  # "HH:MM" UTC
    end: str    # "HH:MM" UTC


class TimeCfg(BaseModel):
    policy: str = "tz"  # auto | fixed | tz
    server_tz: str = "Etc/GMT-3"
    server_utc_offset_hours: int = 3
    sessions_utc: dict[str, SessionWindow] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_policy(self) -> TimeCfg:
        if self.policy not in {"auto", "fixed", "tz"}:
            raise ValueError(f"time.policy must be auto|fixed|tz, got {self.policy!r}")
        return self


class ValidationCfg(BaseModel):
    max_gap_multiple: float = 1.5
    weekend_gap_ok: bool = True
    drop_duplicates: bool = True


class VolCfg(BaseModel):
    method: str = "atr"  # atr | realized
    lookback: int = 14


class BarrierCfg(BaseModel):
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0
    max_hold_bars: int = 24


class LabelingCfg(BaseModel):
    vol: VolCfg = Field(default_factory=VolCfg)
    barriers: BarrierCfg = Field(default_factory=BarrierCfg)
    min_ret: float = 0.0


class CostsCfg(BaseModel):
    commission_per_lot: float = 0.0
    slippage_points: float = 5.0
    slippage_atr_frac: float = 0.0
    news_spread_mult: float = 1.0
    use_recorded_spread: bool = True
    fixed_spread_points: float = 20.0


class BacktestCfg(BaseModel):
    intrabar_fill: str = "sl_first"  # sl_first | tp_first
    initial_equity: float = 10000.0
    risk_per_trade: float = 0.01


class StorageCfg(BaseModel):
    root: str = "storage"


class Config(BaseModel):
    timeframes: list[str]
    time: TimeCfg = Field(default_factory=TimeCfg)
    validation: ValidationCfg = Field(default_factory=ValidationCfg)
    labeling: LabelingCfg = Field(default_factory=LabelingCfg)
    costs: CostsCfg = Field(default_factory=CostsCfg)
    backtest: BacktestCfg = Field(default_factory=BacktestCfg)
    storage: StorageCfg = Field(default_factory=StorageCfg)


# --------------------------------------------------------------------------- #
# symbols.yaml models
# --------------------------------------------------------------------------- #
class SymbolCosts(BaseModel):
    commission_per_lot: float | None = None
    slippage_points: float | None = None
    slippage_atr_frac: float | None = None
    news_spread_mult: float | None = None


class SymbolSpec(BaseModel):
    name: str | None = None
    discovery_patterns: list[str] = Field(default_factory=list)
    point: float
    digits: int = 2
    contract_size: float = 100.0
    tick_value: float = 1.0
    volume_min: float = 0.01
    volume_step: float = 0.01
    costs: SymbolCosts | None = None


class SymbolsConfig(BaseModel):
    default_symbol: str
    symbols: dict[str, SymbolSpec]

    @model_validator(mode="after")
    def _check_default(self) -> SymbolsConfig:
        if self.default_symbol not in self.symbols:
            raise ValueError(
                f"default_symbol {self.default_symbol!r} not in symbols {list(self.symbols)}"
            )
        return self

    def get(self, key: str | None = None) -> SymbolSpec:
        return self.symbols[key or self.default_symbol]


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_yaml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config file {path} did not parse to a mapping")
    return data


def load_config(config_dir: str | Path = "config") -> tuple[Config, SymbolsConfig]:
    """Load and validate both config files. Raises on any problem."""
    d = Path(config_dir)
    cfg = Config(**_read_yaml(d / "config.yaml"))
    syms = SymbolsConfig(**_read_yaml(d / "symbols.yaml"))
    return cfg, syms


@lru_cache(maxsize=1)
def get_config(config_dir: str = "config") -> tuple[Config, SymbolsConfig]:
    """Cached accessor for the default config location."""
    return load_config(config_dir)


def effective_costs(cfg: Config, symbol: SymbolSpec) -> CostsCfg:
    """Merge per-symbol cost overrides over the global cost defaults."""
    base = cfg.costs.model_copy(deep=True)
    if symbol.costs is None:
        return base
    for field in ("commission_per_lot", "slippage_points", "slippage_atr_frac", "news_spread_mult"):
        val = getattr(symbol.costs, field)
        if val is not None:
            setattr(base, field, val)
    return base
