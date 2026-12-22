"""LLM の単価（公式の価格表で確かめた値）"""

from dataclasses import dataclass
from datetime import date

_TOKENS_PER_PRICE_UNIT = 1_000_000
_AWS_PRICE_LIST_US_EAST_1 = (
    "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/"
    "us-east-1/index.json"
)


@dataclass(frozen=True)
class ModelPrice:
    """100 万トークンあたりの米ドルと、その出どころ"""

    input_usd: float
    output_usd: float
    source_url: str
    confirmed_on: date

    def cost_usd(self, *, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens * self.input_usd + output_tokens * self.output_usd
        ) / _TOKENS_PER_PRICE_UNIT


MODEL_PRICES: dict[str, ModelPrice] = {
    "us.amazon.nova-lite-v1:0": ModelPrice(
        input_usd=0.06,
        output_usd=0.24,
        source_url=_AWS_PRICE_LIST_US_EAST_1,
        confirmed_on=date(2026, 12, 22),
    ),
    "us.amazon.nova-micro-v1:0": ModelPrice(
        input_usd=0.035,
        output_usd=0.14,
        source_url=_AWS_PRICE_LIST_US_EAST_1,
        confirmed_on=date(2026, 12, 22),
    ),
}
