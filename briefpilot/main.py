"""ASGI entry point: uvicorn briefpilot.main:app"""

from .api import create_app

app = create_app()
