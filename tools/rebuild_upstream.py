"""Check and extract only pinned source files from local upstream ZIPs."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

HERE = Path(__file__).resolve().parents[1]
OPENENV = 'OpenEnv-00b0ed50fe62a115e7ac6177a0419d2b05faa5f1/'
TRL = 'trl-89c004d654083c4df565d0bb6200c5a31dcf4d60/'


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--openenv', type=Path, required=True, help='OpenEnv commit ZIP')
    p.add_argument('--trl', type=Path, required=True, help='TRL commit ZIP')
    p.add_argument('--out', type=Path, help='new directory for the upstream/ tree. Omit to verify only')
    args = p.parse_args()
    files = json.loads((HERE / 'manifests/source_files.json').read_bytes())
    data = {}
    with ZipFile(args.openenv) as o, ZipFile(args.trl) as t:
        for name, digest in files.items():
            sub = PurePosixPath(name).relative_to('upstream')
            key = sub.as_posix()
            if '..' in sub.parts or '\\' in key or ':' in key or key in data:
                raise ValueError(name)
            if key.startswith('envs/data_analysis_env/'):
                archive, member = o, OPENENV + key
            elif key.startswith(TRL):
                archive, member = t, key
            else:
                raise ValueError(name)
            if archive.getinfo(member).file_size > 16 * 1024 * 1024:
                raise ValueError(member)
            b = archive.read(member)
            if hashlib.sha256(b).hexdigest() != digest:
                raise ValueError('SHA-256 mismatch: ' + key)
            data[key] = b
    print('Verified', len(data), 'upstream files')
    if args.out:
        args.out.mkdir(exist_ok=False, parents=True)
        data['envs/LICENSE'] = (HERE / 'upstream/envs/LICENSE').read_bytes()
        for name, buf in data.items():
            dest = args.out / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open('xb') as f:
                f.write(buf)
        print('Extracted pinned subset and OpenEnv license to', args.out)


if __name__ == '__main__':
    run()
