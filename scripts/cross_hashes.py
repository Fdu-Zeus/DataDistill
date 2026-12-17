"""Confirm the two train vs dev Xet collisions. No payload is saved or executed."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

import requests


BASE = 'https://huggingface.co/buckets/AdithyaSK/jupyter-agent-kaggle-all/resolve/'
GROUPS = {
    '10bd711c74c79fe20213bdc3d10a544efd603b1d64e91d9644d8d769e3610578': (
        918960,
        {'train': ['janiobachmann__bank-marketing-dataset/bank.csv'],
         'eval_verified': ['rouseguy__bankbalanced/bank.csv']}),
    '54cb2157970c379f2f0da7b59e4198b083898903f24ff1f32af77c3c7c8901ad': (
        125204,
        {'train': ['jiuzhang__ninechapter-breastcancer/breastCancer.csv',
                   'sarahvch__breast-cancer-wisconsin-prognostic-data-set/data 2.csv'],
         'eval_verified': ['uciml__breast-cancer-wisconsin-data/data.csv',
                           'yuqing01__breast-cancer/breast-cancer.csv']}),
}


def check(path, size):
    url = BASE + quote(path, safe='/')
    with requests.Session() as s:
        s.trust_env = False
        proxy = requests.utils.get_environ_proxies(url).get('https')
        if proxy and not urlsplit(proxy).username and not urlsplit(proxy).password:
            s.proxies['https'] = proxy
        for _ in range(6):
            parts = urlsplit(url)
            host = parts.hostname or ''
            if (parts.scheme != 'https' or parts.username or parts.password
                    or not (host == 'huggingface.co' or host.endswith(('.huggingface.co', '.hf.co')))):
                raise ValueError('Unexpected host')
            s.cookies.clear()
            with s.get(url, stream=True, allow_redirects=False, timeout=(8, 14)) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers['Location'])
                    continue
                if r.status_code != 200:
                    raise RuntimeError(f'HTTP {r.status_code}')
                raw = r.raw.read(size + 1, decode_content=True)
                if len(raw) != size:
                    raise ValueError('Size changed')
                return sha256(raw).hexdigest()
    raise ValueError('Redirect limit')


def compute(entry):
    group, size, split, path = entry
    for attempt in range(3):
        try:
            digest = check(path, size)
            return dict(xetHash=group, size_bytes=size, split=split, path=path, sha256=digest)
        except (requests.RequestException, RuntimeError, OSError) as exc:
            if attempt == 2:
                raise RuntimeError(f'{path}: {type(exc).__name__}') from None


def main():
    meta = json.loads(Path('bucket_metadata.json').read_bytes())['bucket_metadata']
    entries = [(g, size, sp, p) for g, (size, members) in GROUPS.items()
               for sp, paths in members.items() for p in paths]
    for g, size, _, p in entries:
        if meta[p]['size'] != size or meta[p]['xetHash'] != g:
            raise ValueError('Bucket manifest mismatch')
    with ThreadPoolExecutor(max_workers=6) as pool:
        files = list(pool.map(compute, entries))
    matches = {g: len({f['sha256'] for f in files if f['xetHash'] == g}) == 1 for g in GROUPS}
    return dict(base_url=BASE, files=files, groups_sha256_match=matches,
                total_bytes=sum(f['size_bytes'] for f in files), all_match=all(matches.values()))


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))
