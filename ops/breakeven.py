"""Self-host break-even: when is your own GPU cheaper than paying per token?

    python -m ops.breakeven --api-model gemini/gemini-3.1-flash-lite --tokens-per-s 60
    python -m ops.breakeven --gpu-usd-per-hour 0.35 --tokens-per-s 900      # a rented GPU

Self-hosting costs a fixed amount per hour whether you use it or not (power + hardware wear for
your own card, or the rental price). An API costs per token. Break-even is the monthly token
volume where the two are equal. Measure --tokens-per-s on your card (vLLM's /metrics or a
k6 run) instead of trusting the default.
"""

from __future__ import annotations

import argparse

from routing.pool import load_pool

HOURS_PER_MONTH = 730


def own_gpu_usd_per_hour(watts: float, usd_per_kwh: float, hardware_usd: float, life_months: float) -> float:
    """Electricity at full draw plus the card's price spread over its useful life."""
    return watts / 1000 * usd_per_kwh + hardware_usd / (life_months * HOURS_PER_MONTH)


def breakeven(gpu_usd_per_hour: float, api_usd_per_1m: float, tokens_per_s: float) -> dict:
    monthly_fixed = gpu_usd_per_hour * HOURS_PER_MONTH
    capacity = tokens_per_s * 3600 * HOURS_PER_MONTH  # tokens/month at 100% busy
    if api_usd_per_1m <= 0:
        return {"monthly_fixed_usd": monthly_fixed, "capacity_tokens_per_month": capacity,
                "breakeven_tokens_per_month": None, "note": "API is free: self-hosting never pays off on cost alone"}
    tokens = monthly_fixed / api_usd_per_1m * 1e6
    return {"monthly_fixed_usd": monthly_fixed, "capacity_tokens_per_month": capacity,
            "breakeven_tokens_per_month": tokens, "breakeven_utilisation": tokens / capacity if capacity else None,
            "self_host_usd_per_1m_at_full_load": monthly_fixed / capacity * 1e6 if capacity else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api-model", default="gemini/gemini-3.1-flash-lite", help="pool model to compare against")
    p.add_argument("--input-share", type=float, default=0.9,
                   help="share of tokens that are input (agents re-send the policy every turn, so ~0.9)")
    p.add_argument("--tokens-per-s", type=float, default=60.0, help="measured total throughput of your server")
    p.add_argument("--gpu-usd-per-hour", type=float, help="rental price; if unset, uses your own card below")
    p.add_argument("--watts", type=float, default=130.0, help="RTX 3050 laptop/desktop draw under load")
    p.add_argument("--usd-per-kwh", type=float, default=0.10)
    p.add_argument("--hardware-usd", type=float, default=0.0,
                   help="price of the card/machine if you'd buy it for this (0 = you already own it)")
    p.add_argument("--life-months", type=float, default=36.0)
    a = p.parse_args()

    m = load_pool()[a.api_model]
    api_per_1m = a.input_share * m.input_per_1m + (1 - a.input_share) * m.output_per_1m
    hourly = a.gpu_usd_per_hour if a.gpu_usd_per_hour is not None else own_gpu_usd_per_hour(
        a.watts, a.usd_per_kwh, a.hardware_usd, a.life_months)
    r = breakeven(hourly, api_per_1m, a.tokens_per_s)

    print(f"API {a.api_model}: ${api_per_1m:.3f} per 1M blended tokens (list price)")
    print(f"Self-host: ${hourly:.4f}/hour -> ${r['monthly_fixed_usd']:.2f}/month if left on")
    print(f"Capacity: {r['capacity_tokens_per_month'] / 1e6:,.0f}M tokens/month at {a.tokens_per_s:g} tok/s")
    if r["breakeven_tokens_per_month"] is None:
        print(r["note"])
        return
    print(f"Break-even: {r['breakeven_tokens_per_month'] / 1e6:,.1f}M tokens/month "
          f"({r['breakeven_utilisation']:.0%} of capacity)")
    if r["breakeven_utilisation"] > 1:
        print("-> Can't break even: the card can't serve enough tokens to beat the API price.")
    print(f"Self-host cost per 1M tokens at full load: ${r['self_host_usd_per_1m_at_full_load']:.3f}")
    print("Cost isn't the only reason: self-hosting also keeps data local and has no rate limits.")


if __name__ == "__main__":
    main()
