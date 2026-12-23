"""
Run a WSGI app (the Flask apps in silo_server.py and orchestrator.py) inside
AWS Lambda.

It understands the Lambda function URL / HTTP API event (payload format 2.0),
which is also what the orchestrator sends when it invokes a silo function
directly, and the older API Gateway REST event, so the same Flask code
answers whether it runs as a local process or a Lambda function.
"""
import base64
import io
import sys
from urllib.parse import unquote_to_bytes, urlencode

# Response types sent back as text; anything else is base64-encoded.
_TEXT_TYPES = ("text/", "application/json", "application/javascript", "application/xml", "image/svg+xml")


def event_to_environ(event: dict) -> dict:
    """Build a WSGI environ from a function URL (2.0) or API Gateway REST (1.0) event."""
    context = event.get("requestContext") or {}
    http = context.get("http") or {}
    method = (http.get("method") or event.get("httpMethod") or "GET").upper()
    path = event.get("rawPath") or http.get("path") or event.get("path") or "/"
    query = event.get("rawQueryString")
    if query is None:  # 1.0 events give the query as a dict
        query = urlencode(event.get("queryStringParameters") or {})

    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items() if v is not None}
    if event.get("cookies"):
        headers["cookie"] = "; ".join(event["cookies"])

    body = event.get("body") or ""
    body = base64.b64decode(body) if event.get("isBase64Encoded") else body.encode("utf-8")

    host = headers.get("host", "lambda")
    environ = {
        "REQUEST_METHOD": method,
        "SCRIPT_NAME": "",
        "PATH_INFO": unquote_to_bytes(path).decode("latin-1"),
        "QUERY_STRING": query,
        "SERVER_NAME": host.split(":")[0],
        "SERVER_PORT": headers.get("x-forwarded-port") or (host.split(":")[1] if ":" in host else "80"),
        "SERVER_PROTOCOL": "HTTP/1.1",
        "REMOTE_ADDR": http.get("sourceIp") or (context.get("identity") or {}).get("sourceIp") or "",
        "CONTENT_TYPE": headers.get("content-type", ""),
        "CONTENT_LENGTH": str(len(body)),
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": headers.get("x-forwarded-proto", "http"),
        "wsgi.input": io.BytesIO(body),
        "wsgi.errors": sys.stderr,
        "wsgi.multithread": False,
        "wsgi.multiprocess": False,
        "wsgi.run_once": False,
        "lambda.event": event,
    }
    for name, value in headers.items():
        if name in ("content-type", "content-length"):
            continue
        environ["HTTP_" + name.upper().replace("-", "_")] = value
    return environ


def handle(app, event: dict) -> dict:
    """Pass one Lambda event to a WSGI app and return the Lambda response."""
    status_headers = {}

    def start_response(status, response_headers, exc_info=None):
        status_headers["status"] = int(status.split(" ", 1)[0])
        status_headers["headers"] = response_headers
        return lambda data: chunks.append(data)  # the legacy write() callable

    chunks: list[bytes] = []
    result = app(event_to_environ(event), start_response)
    try:
        chunks.extend(result)
    finally:
        if hasattr(result, "close"):
            result.close()
    body = b"".join(chunks)

    headers, cookies = {}, []
    for name, value in status_headers.get("headers", []):
        if name.lower() == "set-cookie":
            cookies.append(value)
        elif name in headers:
            headers[name] += ", " + value
        else:
            headers[name] = value

    content_type = next((v for k, v in headers.items() if k.lower() == "content-type"), "")
    response = {"statusCode": status_headers.get("status", 500), "headers": headers}
    if cookies:
        response["cookies"] = cookies
    if content_type.startswith(_TEXT_TYPES):
        response.update(body=body.decode("utf-8"), isBase64Encoded=False)
    else:
        response.update(body=base64.b64encode(body).decode("ascii"), isBase64Encoded=True)
    return response


def make_event(method: str, path: str, body: str = "", headers: dict | None = None) -> dict:
    """A function-URL-style event, for invoking another function as if over HTTP."""
    return {
        "version": "2.0",
        "rawPath": path,
        "rawQueryString": "",
        "headers": {"host": "lambda", **(headers or {})},
        "requestContext": {"http": {"method": method, "path": path, "sourceIp": "127.0.0.1"}},
        "body": body,
        "isBase64Encoded": False,
    }
