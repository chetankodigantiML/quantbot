from __future__ import annotations

import logging

from .config import alpaca_keys

log = logging.getLogger(__name__)


class PaperBroker:
    def __init__(self):
        from alpaca.trading.client import TradingClient
        key, secret = alpaca_keys()
        if not (key and secret):
            raise RuntimeError("Set ALPACA_API_KEY and ALPACA_SECRET_KEY (paper account) in .env")
        self.client = TradingClient(key, secret, paper=True)

    def account(self):
        return self.client.get_account()

    def positions(self) -> dict:
        return {p.symbol: p for p in self.client.get_all_positions()}

    def open_order_symbols(self) -> set[str]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest
        return {o.symbol for o in self.client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500))}

    def tradable(self, symbol: str) -> bool:
        try:
            a = self.client.get_asset(symbol)
            return bool(a.tradable)
        except Exception:
            return False

    def buy_notional(self, symbol: str, dollars: float):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        req = MarketOrderRequest(symbol=symbol, notional=round(dollars, 2), side=OrderSide.BUY,
                                 time_in_force=TimeInForce.DAY)
        return self.client.submit_order(req)

    def short_qty(self, symbol: str, qty: int):
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest
        return self.client.submit_order(MarketOrderRequest(symbol=symbol, qty=qty, side=OrderSide.SELL,
                                                           time_in_force=TimeInForce.DAY))

    def close(self, symbol: str):
        return self.client.close_position(symbol)
