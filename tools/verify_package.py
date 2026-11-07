#!/usr/bin/env python3
"""Verify that the files in this package reproduce the identities of the evaluated TOWER submissions.

Usage:
    python3 tools/verify_package.py --root tree [--root hf_download]

Each --root is a directory laid out like our server root (/nvme4/tower-challenge-training).
Code lives in tree/ (this git repository); weights are downloaded from the Hugging Face repo
into a second root with the same relative paths (or into tree/ itself).

For every submission in SUBMISSIONS.json the script
  1. recomputes each backend's identity from the artifact list frozen in its manifest,
  2. checks the sha256 of every artifact file against that list,
  3. recomputes the dispatcher identity (= the model_revision the official site recorded).
Only the Python standard library is used.
"""
import argparse, hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def canon_sha(obj):
    return 'sha256:' + hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


class Roots:
    def __init__(self, roots):
        self.roots = roots

    def find(self, rel):
        for r in self.roots:
            p = os.path.join(r, rel)
            if os.path.isfile(p):
                return p
        return None


def check_artifacts(roots, manifest_rel, manifest, resolve, report):
    ok = True
    for a in manifest['artifacts']:
        if 'sha256' not in a or a['path'].startswith(('setting:', 'inference_setting:')):
            continue  # settings are hashed values, not files
        rel = resolve(a['path'])
        p = roots.find(rel) if rel else None
        if p is None:
            report.append(f'  MISSING   {a["path"]} -> {rel}')
            ok = False
        elif file_sha(p) != a['sha256']:
            report.append(f'  SHA DIFF  {a["path"]} -> {rel}')
            ok = False
    return ok


def verify_backend(roots, b, report):
    mrel = b['manifest']
    mp = roots.find(mrel)
    if mp is None:
        report.append(f'  MISSING manifest {mrel}')
        return None
    m = json.load(open(mp))
    ident = canon_sha(m['artifacts'])
    good = ident == m['artifact_identity']
    shim_dir = os.path.dirname(os.path.dirname(mrel))

    def resolve(path):
        if path.startswith('bundle/'):
            return os.path.join(b['bundle'], path[len('bundle/'):])
        if path.startswith('shim/'):
            return os.path.join(shim_dir, path[len('shim/'):])
        if path.startswith('adapter/'):
            return os.path.join('closed_loop_20261012', path[len('adapter/'):])
        return path.lstrip('/')

    files_ok = check_artifacts(roots, mrel, m, resolve, report)
    report.append(f'  backend {b["name"]:<28} identity {"OK " if good else "BAD"} {m["artifact_identity"][:23]}  files {"OK" if files_ok else "FAIL"}')
    return m['artifact_identity'] if (good and files_ok) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', action='append', required=True)
    ap.add_argument('--submissions', default=os.path.join(HERE, '..', 'SUBMISSIONS.json'))
    args = ap.parse_args()
    roots = Roots([os.path.abspath(r) for r in args.root])
    subs = json.load(open(args.submissions))
    all_ok = True
    for s in subs['submissions']:
        report = [f'{s["model_name"]}  (submission {s["submission_id"]})']
        if s['kind'] == 'single':  # MT3a2: one manifest, identity over its artifact list
            mp = roots.find(s['manifest'])
            m = json.load(open(mp))
            ident = canon_sha(m['artifacts'])
            files_ok = check_artifacts(roots, s['manifest'], m, lambda p: p.lstrip('/'), report)
            ok = ident == m['artifact_identity'] == s['model_revision'] and files_ok
            report.append(f'  identity recomputed {ident}')
        else:  # dispatcher over per-variant backends
            dm = json.load(open(roots.find(s['dispatch_manifest'])))
            backend_ids = {}
            for b in s['backends']:
                backend_ids[b['name']] = verify_backend(roots, b, report)
            listed = {v['artifact_identity'] for v in dm['backends'].values()}
            verified = {i for i in backend_ids.values() if i}
            ident = canon_sha(dm['backends'])
            ok = (ident == dm['artifact_identity'] == s['model_revision']) and listed <= verified
            if not listed <= verified:
                report.append(f'  backends listed by the dispatcher but not verified: {sorted(listed - verified)}')
            report.append(f'  dispatcher identity recomputed {ident}')
        report.append(f'  official model_revision       {s["model_revision"]}')
        report.append('  RESULT ' + ('PASS' if ok else 'FAIL'))
        all_ok &= ok
        print('\n'.join(report) + '\n')
    print('ALL PASS' if all_ok else 'SOME CHECKS FAILED')
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
