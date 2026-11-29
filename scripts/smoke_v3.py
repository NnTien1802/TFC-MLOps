#!/usr/bin/env python3
"""Dependency-free smoke test of TF-C V3's real HTTP endpoints."""
import argparse
import json
import math
import sys
from urllib import request, error


def check(base):
    class NoRedirect(request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = request.build_opener(NoRedirect)
    try:
        opener.open(base + '/', timeout=20)
        raise AssertionError('GET / should redirect to /ui/')
    except error.HTTPError as exc:
        assert exc.code == 307, f'GET /: expected 307; got {exc.code}'
        assert exc.headers.get('Location') == '/ui/', 'Bad redirect target'
    print('GET / -> 307 /ui/: PASS')

    with request.urlopen(base + '/health', timeout=20) as r:
        assert r.status == 200
        health = json.load(r)
    assert health.get('model_loaded') is True
    print('GET /health: PASS')

    with request.urlopen(base + '/model-info', timeout=20) as r:
        info = json.load(r)
    assert info.get('num_classes') == 8 and info.get('input_length') == 206
    print('GET /model-info: PASS')

    with request.urlopen(base + '/ui/', timeout=20) as r:
        html = r.read().decode('utf-8', errors='replace')
    assert 'Gesture' in html and '<html' in html.lower()
    print('GET /ui/: PASS')

    body = json.dumps({'samples': [0.0] * 206}).encode('utf-8')
    req = request.Request(base + '/predict', data=body, headers={'Content-Type': 'application/json'}, method='POST')
    with request.urlopen(req, timeout=35) as r:
        assert r.status == 200
        pred = json.load(r)
    p = pred.get('probabilities')
    assert isinstance(pred.get('class_id'), int) and 0 <= pred['class_id'] < 8
    assert isinstance(p, list) and len(p) == 8
    assert all(isinstance(x, (int, float)) and math.isfinite(x) and 0 <= x <= 1 for x in p)
    assert abs(sum(p) - 1.0) < 0.001
    print('POST /predict (206 zeros, functional smoke only): PASS')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', required=True)
    args = parser.parse_args()
    try:
        check(args.url.rstrip('/'))
    except Exception as exc:
        print('SMOKE FAIL:', repr(exc), file=sys.stderr)
        sys.exit(1)
