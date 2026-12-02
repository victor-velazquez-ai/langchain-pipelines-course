"""Ledger pequeño: tokens reales, latencia y costo de proveedores API."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class CallUsage:
    label: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cached: bool = False
    cost_usd: float = 0.0
    metrics_narratable_as_api: bool = True


@dataclass
class UsageLedger:
    provider: str
    calls: list[CallUsage] = field(default_factory=list)

    def record(self, label: str, message: Any, latency_seconds: float, *, cached: bool = False) -> None:
        usage = getattr(message, "usage_metadata", None) or {}
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        cost = 0.0
        if self.provider in {"anthropic", "openai"} and not cached:
            cost = input_tokens * 0.10 / 1_000_000 + output_tokens * 0.50 / 1_000_000
        narratable = self.provider != "claude-sub"
        self.calls.append(
            CallUsage(
                label,
                input_tokens,
                output_tokens,
                latency_seconds,
                cached,
                cost,
                narratable,
            )
        )
        if self.total_cost_usd > float(os.getenv("RUN_BUDGET_USD", "0.10")):
            raise RuntimeError("La corrida excedió RUN_BUDGET_USD.")

    @property
    def total_cost_usd(self) -> float:
        return sum(call.cost_usd for call in self.calls)

    def as_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "calls": [asdict(call) for call in self.calls],
            "call_count": len(self.calls),
            "input_tokens": sum(call.input_tokens for call in self.calls if not call.cached),
            "output_tokens": sum(call.output_tokens for call in self.calls if not call.cached),
            "cost_usd": round(self.total_cost_usd, 8),
            "run_budget_usd": float(os.getenv("RUN_BUDGET_USD", "0.10")),
            "metrics_narratable_as_api": self.provider != "claude-sub",
            "metrics_note": (
                "Claude Code añade prompt, caché y transporte propios; no narrar estas cifras como API."
                if self.provider == "claude-sub"
                else None
            ),
        }
