"""AWS Lambda entry point for the HTTP API (API Gateway -> Lambda). The same FastAPI app that runs locally."""
from __future__ import annotations

from mangum import Mangum

from .main import create_app

# lifespan="off": the app has no startup/shutdown hooks. Built lazily so import never needs credentials.
_handler = None


def handler(event, context):
    global _handler
    if _handler is None:
        _handler = Mangum(create_app(), lifespan="off")
    return _handler(event, context)
