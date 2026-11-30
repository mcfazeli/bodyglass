"""The local server answers only its own page: no DNS rebinding (Host) and no cross-site POSTs (Origin)."""
import http.client
import threading

from bodyglass import server


def req(port, method, path, host=None, origin=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    h = {"Host": host or f"127.0.0.1:{port}"}
    if origin:
        h["Origin"] = origin
    c.request(method, path, body=b'{"folder": "/nonexistent"}' if method == "POST" else None, headers=h)
    return c.getresponse().status


def test_host_and_origin_checks(tmp_path):
    httpd = server.serve(0, str(tmp_path))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        assert req(port, "GET", "/api/cases") == 200
        assert req(port, "GET", f"/api/cases", host=f"localhost:{port}") == 200
        assert req(port, "GET", "/api/cases", host="evil.example:80") == 403          # DNS rebinding
        assert req(port, "POST", "/api/open", origin="https://evil.example") == 403   # cross-site POST
        assert req(port, "POST", "/api/open", origin=f"http://127.0.0.1:{port}") == 400   # own page: reaches the handler
    finally:
        httpd.shutdown()


CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self' blob: data:; worker-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")


def headers(port, method, path, host=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request(method, path, body=b'{"folder": "/nonexistent"}' if method == "POST" else None,
              headers={"Host": host or f"127.0.0.1:{port}"})
    r = c.getresponse()
    r.read()
    return r.status, r


def test_every_response_refuses_framing_and_sniffing(tmp_path):
    """No other site may frame the viewer (clickjacking) and the full header set survives later edits."""
    httpd = server.serve(0, str(tmp_path))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        for method, path, host, code in (("GET", "/index.html", None, 200),     # static file
                                         ("GET", "/api/cases", None, 200),      # GET API
                                         ("POST", "/api/open", None, 400),      # POST API
                                         ("GET", "/api/cases", "evil.example:80", 403),
                                         ("GET", "/nope.js", None, 404)):
            st, r = headers(port, method, path, host)
            assert st == code, path
            assert r.getheader("Content-Security-Policy") == CSP, (method, path)
            assert r.getheader("X-Content-Type-Options") == "nosniff", (method, path)
            assert r.getheader("Referrer-Policy") == "no-referrer", (method, path)
    finally:
        httpd.shutdown()


def raw_post(port, body=b"", length=None, origin=None):
    """POST /api/export with a hand-written Content-Length (http.client won't send bad ones); returns status, JSON."""
    import json
    import socket
    head = ["POST /api/export HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
    if length is not None:
        head.append(f"Content-Length: {length}")
    if origin:
        head.append(f"Origin: {origin}")
    with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
        s.sendall(("\r\n".join(head) + "\r\n\r\n").encode() + body)
        resp = b""
        while chunk := s.recv(65536):
            resp += chunk
    status = int(resp.split(b" ", 2)[1])
    payload = resp.split(b"\r\n\r\n", 1)[1]
    return status, json.loads(payload) if payload.startswith(b"{") else None


def test_malformed_post_bodies_get_clear_errors(tmp_path):
    httpd = server.serve(0, str(tmp_path))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        for body in (b"{not json", b"\xff\xfe", b"[]", b'"x"', b"3", b"null"):   # invalid JSON / not an object
            st, j = raw_post(port, body, len(body))
            assert st == 400 and "JSON object" in j["error"], body
        for length in ("abc", "-1", "1.5"):
            st, j = raw_post(port, b"{}", length)
            assert st == 400 and "Content-Length" in j["error"], length
        # over the cap: refused from the headers alone; no body is sent, so a read would hang until the timeout
        st, j = raw_post(port, length=server.MAX_BODY + 1)
        assert st == 413 and "larger" in j["error"]
        # missing Content-Length is an empty body, i.e. {}: the endpoint's own error, as before
        assert raw_post(port) == (400, {"error": "case not found"})
        assert raw_post(port, b"{}", 2) == (400, {"error": "case not found"})   # the server kept serving
        # another site is refused first, whatever the body
        assert raw_post(port, b"[]", 2, origin="https://evil.example")[0] == 403
        assert raw_post(port, length="abc", origin="https://evil.example")[0] == 403
    finally:
        httpd.shutdown()
