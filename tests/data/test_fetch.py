"""Downloads (resume, integrity), manual downloads, and the data source plugins."""

import hashlib
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from eranshahr import plugins
from eranshahr.data import (
    DataPaths,
    DataSource,
    ManualDownloadRequired,
    RemoteFile,
    available_sources,
    get_source,
)
from eranshahr.data.source import FetchError, IntegrityError, download
from eranshahr.data.sources import Hyde35

PAYLOAD = bytes(range(256)) * 64  # 16 KiB


class _Server:
    def __init__(self) -> None:
        self.ranges: list[str | None] = []
        self.honour_range = True
        self.cut: int | None = None  # close after this many body bytes
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                outer.ranges.append(rng)
                start = 0
                if rng and outer.honour_range:
                    start = int(rng.split("=")[1].split("-")[0])
                    self.send_response(206)
                    self.send_header(
                        "Content-Range", f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}"
                    )
                else:
                    self.send_response(200)
                body = PAYLOAD[start:]
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body if outer.cut is None else body[: outer.cut])
                if outer.cut is not None:
                    self.close_connection = True

            def log_message(self, *args: object) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/file.bin"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server() -> Iterator[_Server]:
    srv = _Server()
    try:
        yield srv
    finally:
        srv.close()


def test_download_checks_size_and_sha256(server: _Server, tmp_path: Path) -> None:
    sha = hashlib.sha256(PAYLOAD).hexdigest()
    remote = RemoteFile(server.url, "file.bin", size=len(PAYLOAD), sha256=sha)
    path = download(remote, tmp_path / "file.bin")
    assert path.read_bytes() == PAYLOAD
    assert not (tmp_path / "file.bin.part").exists()
    # present and complete: kept without a request
    n = len(server.ranges)
    download(remote, tmp_path / "file.bin")
    assert len(server.ranges) == n
    bad = RemoteFile(server.url, "bad.bin", sha256="0" * 64)
    with pytest.raises(IntegrityError, match="sha256"):
        download(bad, tmp_path / "bad.bin")
    assert not (tmp_path / "bad.bin").exists()
    assert not (tmp_path / "bad.bin.part").exists()


def test_download_resumes_a_partial_file(server: _Server, tmp_path: Path) -> None:
    part = tmp_path / "file.bin.part"
    part.write_bytes(PAYLOAD[:5000])
    remote = RemoteFile(server.url, "file.bin", size=len(PAYLOAD))
    download(remote, tmp_path / "file.bin")
    assert server.ranges[-1] == "bytes=5000-"
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD


def test_download_restarts_when_the_server_ignores_ranges(server: _Server, tmp_path: Path) -> None:
    server.honour_range = False
    (tmp_path / "file.bin.part").write_bytes(b"garbage")
    download(RemoteFile(server.url, "file.bin", size=len(PAYLOAD)), tmp_path / "file.bin")
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD


def test_download_keeps_a_short_transfer_as_partial(server: _Server, tmp_path: Path) -> None:
    # No declared size (CHELSA): a connection closed early must not pass as complete.
    server.cut = 6000
    remote = RemoteFile(server.url, "file.bin")
    with pytest.raises(FetchError, match="6000 of 16384"):
        download(remote, tmp_path / "file.bin")
    assert not (tmp_path / "file.bin").exists()
    assert (tmp_path / "file.bin.part").read_bytes() == PAYLOAD[:6000]
    server.cut = None
    download(remote, tmp_path / "file.bin")
    assert server.ranges[-1] == "bytes=6000-"
    assert (tmp_path / "file.bin").read_bytes() == PAYLOAD


def test_remote_file_names_stay_inside_the_raw_directory() -> None:
    with pytest.raises(ValueError, match="filename"):
        RemoteFile("http://x", "../escape.tif")
    with pytest.raises(ValueError, match="filename"):
        RemoteFile("http://x", "/abs.tif")


def test_missing_hyde_files_explain_the_manual_download(tmp_path: Path) -> None:
    paths = DataPaths.under(tmp_path)
    src = Hyde35("lower")
    with pytest.raises(ManualDownloadRequired) as info:
        src.extract(paths, "population_density", (40, 30, 45, 35), [200, 300])
    message = str(info.value)
    assert "https://doi.org/10.24416/UU01-F45D44" in message
    assert str(tmp_path / "raw" / "hyde35" / "lower") in message
    assert "population_density.nc" in message
    assert "'lower'" in message
    assert info.value.missing == ("population_density.nc",)
    with pytest.raises(ManualDownloadRequired):
        src.fetch(paths)  # nothing to download: fetch checks presence
    assert isinstance(info.value, FileNotFoundError)


def test_builtin_sources_are_plugins() -> None:
    assert set(available_sources()) >= {
        "chelsa",
        "etopo",
        "grwl",
        "hyde35",
        "hydrorivers",
        "naturalearth",
        "pleiades",
        "reba2016",
    }
    for name in available_sources():
        src = get_source(name)
        assert isinstance(src, DataSource)
        assert src.id == name
        assert src.version
        assert src.licence.attribution
    info = {i.name: i for i in plugins.describe(plugins.DATASOURCES)}
    assert info["hyde35"].reference == "eranshahr.data.sources.hyde:Hyde35"


def test_a_plugin_source_and_a_wrong_one() -> None:
    with plugins.registered(plugins.DATASOURCES, "mine", lambda: Hyde35("upper")):
        src = get_source("mine")
        assert isinstance(src, Hyde35)
        assert src.variant == "upper"
    with (
        plugins.registered(plugins.DATASOURCES, "bogus", object),
        pytest.raises(TypeError, match="bogus"),
    ):
        get_source("bogus")
