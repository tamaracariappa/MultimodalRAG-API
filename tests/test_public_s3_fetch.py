"""fetch_public_url: the SSRF guard, the size caps (HEAD and streaming), redirects, upstream errors
and temp-file cleanup. Refusals are 400, transient failures 500. httpx.MockTransport answers
every request; no socket is opened."""

import httpx
import pytest

from app.errors import AppError
from app.storage.document_reader import fetch_public_url
from factories import make_settings

MIB = 1024 * 1024
URL = "https://bucket.s3.amazonaws.com/docs/My%20Report.pdf"
BODY = b"%PDF-1.4 body"


@pytest.fixture
def settings(upload_dir):
    return make_settings(upload_dir, s3_allowed_hosts=" s3.amazonaws.com , .cdn.example.org ", max_upload_mb=1)


class Server:
    """A MockTransport handler that records every request."""

    def __init__(self, *, head=None, get=None):
        self.requests = []
        self.head = head or (lambda request: httpx.Response(200, headers={"Content-Length": str(len(BODY))}))
        self.get = get or (lambda request: httpx.Response(200, content=BODY))

    def __call__(self, request):
        self.requests.append(request.method)
        return (self.head if request.method == "HEAD" else self.get)(request)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self))


def temp_files(upload_dir):
    tmp = upload_dir / ".tmp"
    return list(tmp.iterdir()) if tmp.exists() else []


def refused(code, url, upload_dir, settings, server):
    with pytest.raises(AppError) as caught:
        fetch_public_url(url, upload_dir, settings, http_client=server.client())
    assert caught.value.code == code
    assert caught.value.status_code == (500 if code == "fetch_failed" else 400)
    assert temp_files(upload_dir) == []  # nothing is left behind
    return caught.value


def test_downloads_the_object_and_names_it_from_the_url(settings, upload_dir):
    server = Server()
    path, filename = fetch_public_url(URL, upload_dir, settings, http_client=server.client())
    assert (filename, path.read_bytes(), path.parent) == ("My Report.pdf", BODY, upload_dir / ".tmp")
    assert server.requests == ["HEAD", "GET"]


@pytest.mark.parametrize(
    "url",
    [
        "http://bucket.s3.amazonaws.com/a.pdf",
        "file:///etc/passwd",
        "https://evil.example.com/a.pdf",
        "https://evils3.amazonaws.com/a.pdf",
        "https://user:secret@bucket.s3.amazonaws.com/a.pdf",
        "https://@bucket.s3.amazonaws.com/a.pdf",
        "https://169.254.169.254/latest/meta-data/",
        "https://[::1]/a.pdf",
        "https://localhost/a.pdf",
        "https://files.localhost/a.pdf",
        "https://printer.local/a.pdf",
        "https://intranet/a.pdf",
        "https://nas.lan/a.pdf",
        "https://bucket.s3.amazonaws.com/docs/",
        " https://bucket.s3.amazonaws.com/a.pdf",
        "https://bucket.s3.amazonaws.com/a.pdf\n",
        "https://bucket.s3.amazonaws.com/a\x00.pdf",
        "https://bucket.s3.amazonaws.com:99999/a.pdf",
        "https://[::1/a.pdf",
        "https:///a.pdf",
        "",
        "https://bucket.s3.amazonaws.com/" + "a" * 5000 + ".pdf",
    ],
    ids=[
        "http",
        "file-scheme",
        "disallowed-host",
        "suffix-without-dot",
        "userinfo",
        "empty-userinfo",
        "ipv4-literal",
        "ipv6-literal",
        "localhost",
        "localhost-subdomain",
        "mdns-name",
        "single-label",
        "private-lan-name",
        "no-file-name",
        "leading-space",
        "trailing-newline",
        "nul",
        "bad-port",
        "bad-ipv6",
        "no-host",
        "empty",
        "too-long",
    ],
)
def test_unsafe_urls_are_refused_before_any_request(settings, upload_dir, url):
    server = Server()
    refused("url_not_allowed", url, upload_dir, settings, server)
    assert server.requests == []


def test_a_space_in_the_file_name_is_allowed(settings, upload_dir):
    server = Server()
    path, filename = fetch_public_url("https://bucket.s3.amazonaws.com/my report.pdf", upload_dir, settings, http_client=server.client())
    assert (filename, path.read_bytes(), server.requests) == ("my report.pdf", BODY, ["HEAD", "GET"])


@pytest.mark.parametrize("allowed", ["", " , . "], ids=["unset", "only-separators"])
def test_an_empty_allowlist_refuses_every_url(upload_dir, allowed):
    settings = make_settings(upload_dir, s3_allowed_hosts=allowed)
    server = Server()
    error = refused("url_not_allowed", URL, upload_dir, settings, server)
    assert "S3_ALLOWED_HOSTS is empty" in error.detail
    assert server.requests == []


@pytest.mark.parametrize("url", ["https://cdn.example.org/a.png", "https://eu.cdn.example.org/a.png"])
def test_allowlist_entries_match_the_host_or_a_subdomain(settings, upload_dir, url):
    path, filename = fetch_public_url(url, upload_dir, settings, http_client=Server().client())
    assert (filename, path.read_bytes()) == ("a.png", BODY)


@pytest.mark.parametrize("method", ["HEAD", "GET"])
def test_redirects_are_never_followed(settings, upload_dir, method):
    redirect = {method.lower(): lambda request: httpx.Response(302, headers={"Location": "https://169.254.169.254/"})}
    server = Server(**redirect)
    refused("url_not_allowed", URL, upload_dir, settings, server)
    assert server.requests == (["HEAD"] if method == "HEAD" else ["HEAD", "GET"])


@pytest.mark.parametrize(("length", "code"), [("0", "empty_file"), (str(MIB + 1), "file_too_large")])
def test_head_rejects_empty_and_oversized_objects_before_downloading(settings, upload_dir, length, code):
    server = Server(head=lambda request: httpx.Response(200, headers={"Content-Length": length}))
    refused(code, URL, upload_dir, settings, server)
    assert server.requests == ["HEAD"]


def test_a_refused_head_leaves_the_decision_to_get(settings, upload_dir):
    server = Server(head=lambda request: httpx.Response(403))  # e.g. a URL signed for GET only
    path, _ = fetch_public_url(URL, upload_dir, settings, http_client=server.client())
    assert path.read_bytes() == BODY


def test_get_rejects_an_oversized_content_length(settings, upload_dir):
    def oversized(request):
        return httpx.Response(200, headers={"Content-Length": str(MIB + 1)}, content=b"x")

    refused("file_too_large", URL, upload_dir, settings, Server(head=lambda request: httpx.Response(405), get=oversized))


def test_the_cap_is_enforced_while_streaming_without_a_length(settings, upload_dir):
    def chunks():
        for _ in range(3):
            yield b"x" * (MIB // 2)

    server = Server(head=lambda request: httpx.Response(405), get=lambda request: httpx.Response(200, content=chunks()))
    refused("file_too_large", URL, upload_dir, settings, server)


@pytest.mark.parametrize("content", [b"", iter([])], ids=["length-zero", "chunked-empty"])
def test_an_empty_body_is_refused(settings, upload_dir, content):
    server = Server(head=lambda request: httpx.Response(405), get=lambda request: httpx.Response(200, content=content))
    refused("empty_file", URL, upload_dir, settings, server)


@pytest.mark.parametrize(
    ("status", "code", "http_status"),
    [
        (404, "file_unavailable", 400),
        (403, "file_unavailable", 400),
        (410, "file_unavailable", 400),
        (500, "fetch_failed", 500),
        (503, "fetch_failed", 500),
    ],
)
def test_broken_links_are_400_and_server_errors_500(settings, upload_dir, status, code, http_status):
    error = refused(code, URL, upload_dir, settings, Server(get=lambda request: httpx.Response(status)))
    assert error.status_code == http_status


@pytest.mark.parametrize(
    "failure",
    [httpx.ConnectTimeout, httpx.ConnectError, httpx.ReadTimeout],
    ids=["connect-timeout", "dns-or-refused", "read-timeout"],
)
def test_transport_failures_are_transient(settings, upload_dir, failure):
    def unreachable(request):
        raise failure("unreachable", request=request)

    error = refused("fetch_failed", URL, upload_dir, settings, Server(get=unreachable))
    assert isinstance(error.__cause__, failure)


def test_a_failure_mid_stream_removes_the_partial_file(settings, upload_dir):
    def chunks():
        yield b"%PDF-1.4 partial"
        raise httpx.ReadError("connection reset")

    refused("fetch_failed", URL, upload_dir, settings, Server(get=lambda request: httpx.Response(200, content=chunks())))


def test_without_a_client_one_is_made_and_closed(settings, upload_dir, monkeypatch):
    made = []
    real_client = httpx.Client

    def factory(**kwargs):
        made.append(real_client(transport=httpx.MockTransport(Server()), **kwargs))
        return made[-1]

    monkeypatch.setattr(httpx, "Client", factory)
    path, _ = fetch_public_url(URL, upload_dir, settings)
    assert path.read_bytes() == BODY
    assert made[0].is_closed
