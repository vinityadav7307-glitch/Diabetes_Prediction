"""Small ASGI middleware: request size limit and safe response headers.

Pure ASGI (not BaseHTTPMiddleware) so the body limit also applies to chunked
uploads that send no Content-Length header.
"""
import json

from starlette.datastructures import MutableHeaders

SECURITY_HEADERS = {
    "Cache-Control": "no-store",          # responses can contain health information
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class _BodyTooLarge(BaseException):
    """Derives from BaseException on purpose: FastAPI's body parser catches Exception and
    would turn this into a generic 400 before this middleware could answer 413."""


class SecurityMiddleware:
    def __init__(self, app, max_body_bytes: int = 64 * 1024):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        state = {"started": False}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                state["started"] = True
                headers = MutableHeaders(scope=message)
                for key, value in SECURITY_HEADERS.items():
                    headers[key] = value
            await send(message)

        declared = dict(scope.get("headers", [])).get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > self.max_body_bytes:
            await self._reject(send_wrapper)
            return

        received = 0

        async def receive_wrapper():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_bytes:
                    raise _BodyTooLarge
            return message

        try:
            await self.app(scope, receive_wrapper, send_wrapper)
        except _BodyTooLarge:
            if not state["started"]:
                await self._reject(send_wrapper)

    async def _reject(self, send):
        body = json.dumps({
            "error": "payload_too_large",
            "message": f"The request body must be at most {self.max_body_bytes} bytes."}).encode()
        await send({"type": "http.response.start", "status": 413, "headers": [
            (b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
