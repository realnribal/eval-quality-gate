"""Estimation des coûts (FinOps) à partir des compteurs de tokens."""

# Tarifs indicatifs en USD pour 1 million de tokens : (input_per_1m, output_per_1m)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "mock": (0.0, 0.0),
    "llama-3.1-8b": (0.05, 0.08),
    "llama-3.3-70b": (0.23, 0.40),
    "qwen2.5-72b": (0.35, 0.40),
    "mistral": (0.15, 0.30),
}
DEFAULT_PRICING_PER_1M: tuple[float, float] = (0.20, 0.40)


def get_model_pricing(model_name: str) -> tuple[float, float]:
    lower = model_name.lower()
    for key, pricing in MODEL_PRICING_PER_1M.items():
        if key in lower:
            return pricing
    return DEFAULT_PRICING_PER_1M


def estimate_cost_usd(model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
    in_price, out_price = get_model_pricing(model_name)
    cost = (prompt_tokens / 1_000_000) * in_price + (completion_tokens / 1_000_000) * out_price
    return round(cost, 6)
