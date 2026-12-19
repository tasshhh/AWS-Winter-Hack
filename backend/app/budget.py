"""A bounded time budget for one request.

AWS gives the API Lambda 29 seconds. A single assessment can need the railway provider, weather, a connecting
train, DynamoDB and cache locks one after another, so no single timeout is enough: the whole request has to stay
inside one budget. A request starts a budget with `scope()`; the steps that are optional (weather, the connecting
train) ask `allowance()` how long they may take and are skipped or cut short when the budget is nearly used up,
so an optional step can never push a valid railway prediction past the Lambda timeout.

The deadline lives in a ContextVar, so it follows the request through awaits and any tasks it starts, and a
nested scope can only shorten the deadline, never extend it.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
from typing import Optional

_deadline: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar("fog_request_deadline", default=None)


def _now() -> float:
    return asyncio.get_running_loop().time()


def remaining() -> Optional[float]:
    """Seconds left in the current request budget, or None when no budget is active."""
    deadline = _deadline.get()
    return None if deadline is None else deadline - _now()


@contextlib.contextmanager
def scope(total_s: float):
    """Start (or tighten) the budget for the code inside the `with` block."""
    proposed = _now() + total_s
    current = _deadline.get()
    token = _deadline.set(proposed if current is None else min(current, proposed))
    try:
        yield
    finally:
        _deadline.reset(token)


def allowance(cap_s: float, reserve_s: float = 1.0) -> float:
    """How long an optional step may run: at most `cap_s`, and never the last `reserve_s` of the budget (kept
    for finishing the response). 0 means there is no time left for it."""
    left = remaining()
    if left is None:
        return cap_s
    return max(0.0, min(cap_s, left - reserve_s))


class RequestBudgetMiddleware:
    """Pure ASGI middleware: gives every HTTP request one budget (below the 29 s Lambda timeout) and hard-stops it
    `grace_s` after that with a normal JSON error, instead of letting API Gateway answer with a non-JSON 503/504.
    Added BEFORE the CORS middleware, so the JSON error still carries the CORS headers."""

    def __init__(self, app, total_s: float, grace_s: float = 2.0):
        self.app, self.total_s, self.grace_s = app, total_s, grace_s

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def tracking_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        with scope_(self.total_s):
            try:
                await asyncio.wait_for(self.app(scope, receive, tracking_send), self.total_s + self.grace_s)
            except asyncio.TimeoutError:
                if started:
                    return  # the response had begun; nothing sensible can be added
                body = (b'{"error":{"code":"request_timeout","message":"Live railway information is temporarily '
                        b'unavailable. Please try again shortly."}}')
                await send({"type": "http.response.start", "status": 503,
                            "headers": [(b"content-type", b"application/json"),
                                        (b"content-length", str(len(body)).encode())]})
                await send({"type": "http.response.body", "body": body})


scope_ = scope  # the context manager above, under a name the class can use
