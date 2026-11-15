"""Fetch pinned model assets from this repository's GitHub Release (stdlib only)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def valid(path, spec):
    if not path.is_file() or path.stat().st_size != spec['size']:
        return False
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest() == spec['sha256']


def safe_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError(f'Unsafe asset path: {relative}')
    return path


def fetch_asset(base_url, spec, cache):
    name = spec['name']
    if Path(name).name != name:
        raise ValueError('Asset name must be a basename')
    path = cache / name
    if valid(path, spec):
        return path
    partial = path.with_name(path.name + '.partial')
    print(f'Downloading {name} ({spec["size"] / 1e6:.1f} MB)', flush=True)
    request = Request(base_url.rstrip('/') + '/' + name, headers={'User-Agent': 'beliberda-model-setup'})
    with urlopen(request, timeout=120) as source, partial.open('wb') as target:
        shutil.copyfileobj(source, target, length=1024 * 1024)
    if not valid(partial, spec):
        raise ValueError(f'Size or SHA-256 mismatch: {name}')
    partial.replace(path)
    return path


def install(manifest, root, *, verify_only=False, base_url=None):
    root = Path(root).resolve()
    base_url = base_url or (f'https://github.com/{manifest["repository"]}/releases/download/{manifest["release"]}')
    cache = root / '.downloads'
    if not verify_only:
        cache.mkdir(parents=True, exist_ok=True)
    for spec in manifest['files']:
        destination = safe_path(root, spec['path'])
        if valid(destination, spec):
            print(f'OK: {spec["path"]}', flush=True)
            continue
        if verify_only:
            raise ValueError(f'Missing or invalid model: {spec["path"]}; run make models')
        assets = [fetch_asset(base_url, asset, cache) for asset in spec['assets']]
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + '.partial')
        with temporary.open('wb') as output:
            for asset in assets:
                with asset.open('rb') as source:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
        if not valid(temporary, spec):
            raise ValueError(f'Assembled model SHA-256 mismatch: {spec["path"]}')
        temporary.replace(destination)
        for asset in assets:
            asset.unlink()
        print(f'Installed: {spec["path"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'deploy/model-assets.json').read_text())
    install(manifest, args.root, verify_only=args.verify_only)


if __name__ == '__main__':
    main()
