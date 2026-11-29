#!/usr/bin/env python3
"""Trigger Render deploy hook with an explicit image tag (never prints secrets)."""
import argparse
import os
import sys
from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
from urllib.request import Request, urlopen


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', required=True)
    args = p.parse_args()
    hook = os.environ.get('RENDER_DEPLOY_HOOK_URL', '')
    if not hook:
        raise RuntimeError('RENDER_DEPLOY_HOOK_URL GitHub Secret is not set')
    parsed = urlsplit(hook)
    if parsed.scheme != 'https' or parsed.hostname != 'api.render.com':
        raise ValueError('Render deploy hook must use https://api.render.com')
    if not args.image.startswith('docker.io/ngoctien1802/tfc-mlops:v3-gesture-v2-'):
        raise ValueError('Only versioned Gesture V2 images may be deployed')
    params = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k != 'imgURL']
    params.append(('imgURL', args.image))
    deploy_url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(params), parsed.fragment))
    req = Request(deploy_url, method='POST')
    with urlopen(req, timeout=45) as resp:
        if resp.status not in (200, 202):
            raise RuntimeError(f'Unexpected Render response {resp.status}')
        print(f'Render deploy triggered, HTTP {resp.status}; image={args.image}')
        print('Check Render Events/Logs and live /predict to confirm deployment.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Never include a token-bearing URL in the exception message.
        print('DEPLOY FAILED:', type(exc).__name__, file=sys.stderr)
        sys.exit(1)
