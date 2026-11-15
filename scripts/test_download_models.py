import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
import importlib.util
from pathlib import Path
from threading import Thread
import pytest

spec = importlib.util.spec_from_file_location('download_models', Path(__file__).with_name('download_models.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def entry(name, data):
    return {'name': name, 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def test_download_assemble_verify_and_skip_without_network(tmp_path):
    remote = tmp_path / 'remote'
    remote.mkdir()
    parts = [b'first model chunk', b'second model chunk']
    assets = [entry(f'part{i}', data) for i, data in enumerate(parts)]
    for asset, data in zip(assets, parts):
        (remote / asset['name']).write_bytes(data)
    whole = b''.join(parts)
    model = {**entry('unused', whole), 'path': 'models/model.bin', 'assets': assets}
    manifest = {'repository': 'example/test', 'release': 'test', 'files': [model]}
    server = ThreadingHTTPServer(('127.0.0.1', 0), partial(SimpleHTTPRequestHandler, directory=str(remote)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    root = tmp_path / 'checkout'
    try:
        module.install(manifest, root, base_url=f'http://127.0.0.1:{server.server_port}')
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
    assert (root / model['path']).read_bytes() == whole
    module.install(manifest, root, verify_only=True)
    module.install(manifest, root, base_url='http://127.0.0.1:1')
    (root / model['path']).write_bytes(b'corrupted')
    with pytest.raises(ValueError, match='Missing or invalid'):
        module.install(manifest, root, verify_only=True)


def test_checksum_mismatch_and_path_escape_are_rejected(tmp_path):
    bad = tmp_path / 'bad'
    bad.write_bytes(b'bad')
    assert not module.valid(bad, entry('bad', b'expected'))
    with pytest.raises(ValueError, match='Unsafe'):
        module.safe_path(tmp_path, '../outside')


def test_bad_download_never_replaces_a_model(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(module, 'urlopen', lambda *args, **kwargs: io.BytesIO(b'corrupt'))
    with pytest.raises(ValueError, match='mismatch'):
        module.fetch_asset('http://localhost', entry('model', b'correct'), tmp_path)
    assert not (tmp_path / 'model').exists()
