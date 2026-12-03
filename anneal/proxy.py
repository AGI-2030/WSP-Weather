"""Per-run LLM proxy (runs OUTSIDE the jail, one per session).

Listens on a Unix socket (<run_dir>/llm.sock, mode 0600) that is bind-mounted into the jail. Forwards only
POST /v1/messages and /v1/messages/count_tokens to the gateway (--upstream), replacing
whatever key the client sent with the real virtual key read from --key-file. The jail
never sees the real key. Enforces a model allowlist and a per-run request cap, and logs one JSON line per
request (model, status, token usage parsed from the response or stream, and the cost the gateway reports in
its x-litellm-response-cost header) to <run_dir>/llm_usage.jsonl.
Raw request/response bodies are not stored here; the agent transcript (stream-json) is the primary record.
"""
import argparse
import asyncio
import json
import os
import time
from pathlib import Path

UPSTREAM_HOST, UPSTREAM_PORT = '127.0.0.1', 14000          # replaced by --upstream
ALLOWED_PATHS = ('/v1/messages', '/v1/messages/count_tokens')
OUTAGE_WAIT = int(__import__('os').environ.get('PROXY_OUTAGE_WAIT', 3 * 3600))  # hold requests while the tunnel is down


async def read_head(reader):
    head = await reader.readuntil(b'\r\n\r\n')
    lines = head.decode('latin-1').split('\r\n')
    method, path, version = lines[0].split(' ', 2)
    headers = []
    for ln in lines[1:]:
        if ln:
            k, v = ln.split(':', 1)
            headers.append((k.strip(), v.strip()))
    return method, path, version, headers


def hget(headers, name):
    for k, v in headers:
        if k.lower() == name.lower():
            return v
    return None


async def read_body(reader, headers):
    te = (hget(headers, 'transfer-encoding') or '').lower()
    if 'chunked' in te:
        out = b''
        while True:
            size = int((await reader.readline()).strip().split(b';')[0], 16)
            if size == 0:
                await reader.readline()
                return out
            out += await reader.readexactly(size)
            await reader.readline()
    n = int(hget(headers, 'content-length') or 0)
    return await reader.readexactly(n) if n else b''


def simple_response(writer, code, msg):
    body = json.dumps({'type': 'error', 'error': {'type': 'harness_proxy', 'message': msg}}).encode()
    writer.write(f'HTTP/1.1 {code} X\r\ncontent-type: application/json\r\ncontent-length: {len(body)}\r\n'
                 f'connection: close\r\n\r\n'.encode() + body)


class Proxy:
    def __init__(self, run_dir, models, max_requests, key_file):
        self.run = Path(run_dir)
        self.key = Path(key_file).read_text().strip()
        self.models = set(models)
        self.max_requests = max_requests
        self.n = 0
        self.usage = self.run / 'llm_usage.jsonl'

    def log(self, row):
        with self.usage.open('a') as f:
            f.write(json.dumps(row) + '\n')

    async def handle(self, reader, writer):
        try:
            method, path, version, headers = await read_head(reader)
            body = await read_body(reader, headers)
            base_path = path.split('?', 1)[0]
            if method != 'POST' or base_path not in ALLOWED_PATHS:
                simple_response(writer, 404, f'only POST {ALLOWED_PATHS} are forwarded')
                return
            try:
                req = json.loads(body or b'{}')
            except json.JSONDecodeError:
                simple_response(writer, 400, 'bad json')
                return
            model = req.get('model')
            if model not in self.models:
                self.log({'t': time.time(), 'path': base_path, 'model': model, 'status': 'refused_model'})
                simple_response(writer, 403, f'model {model!r} not allowed in this run; allowed: {sorted(self.models)}')
                return
            # D4: refuse server-side web tools (they would reach the internet from Anthropic's side, bypassing the jail)
            web = [t.get('type') or t.get('name') for t in (req.get('tools') or [])
                   if str(t.get('type', '')).startswith(('web_search', 'web_fetch')) or t.get('name') in ('web_search', 'web_fetch')]
            if web:
                self.log({'t': time.time(), 'path': base_path, 'model': model, 'status': 'refused_web_tool', 'tools': web})
                simple_response(writer, 403, f'server-side web tools are not allowed in this run: {web}')
                return
            if base_path == '/v1/messages':
                self.n += 1
                if self.n > self.max_requests:
                    simple_response(writer, 429, 'per-run request cap reached')
                    return
            fwd = [(k, v) for k, v in headers if k.lower() not in
                   ('x-api-key', 'authorization', 'host', 'content-length', 'transfer-encoding', 'connection')]
            fwd += [('x-api-key', self.key), ('host', f'{UPSTREAM_HOST}:{UPSTREAM_PORT}'),
                    ('content-length', str(len(body))), ('connection', 'close')]
            t0 = time.time()
            # The tunnel to the gateway can drop for minutes (an hour-long outage once killed a session on its
            # first 502). Hold the request and keep retrying the connection for up to OUTAGE_WAIT seconds instead of
            # failing immediately; the agent just sees a slow response.
            ur = uw = None
            waited = 0.
            while True:
                try:
                    ur, uw = await asyncio.open_connection(UPSTREAM_HOST, UPSTREAM_PORT)
                    break
                except OSError:
                    if waited >= OUTAGE_WAIT:
                        raise
                    if waited == 0:
                        self.log({'t': time.time(), 'path': base_path, 'model': model, 'status': 'upstream_down_waiting'})
                    await asyncio.sleep(15)
                    waited += 15
            if waited:
                self.log({'t': time.time(), 'path': base_path, 'model': model, 'status': 'upstream_back', 'waited_s': waited})
            uw.write(f'POST {path} HTTP/1.1\r\n'.encode() + ''.join(f'{k}: {v}\r\n' for k, v in fwd).encode()
                     + b'\r\n' + body)
            await uw.drain()
            status, usage, tail, cost, head = None, {}, b'', None, b''
            while True:
                chunk = await ur.read(65536)
                if not chunk:
                    break
                if status is None:
                    try:
                        status = int(chunk.split(b' ', 2)[1])
                    except Exception:
                        status = -1
                if cost is None and len(head) < 65536:
                    head += chunk
                    if b'\r\n\r\n' in head:
                        for ln in head.split(b'\r\n\r\n', 1)[0].split(b'\r\n'):
                            if ln.lower().startswith(b'x-litellm-response-cost:'):
                                try:
                                    cost = float(ln.split(b':', 1)[1].strip())
                                except ValueError:
                                    pass
                        cost = cost if cost is not None else -1.0
                tail = (tail + chunk)[-200000:]
                writer.write(chunk)
                await writer.drain()
            uw.close()
            text = tail.decode('utf-8', 'replace')
            for key in ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'):
                vals = [int(x.split(':')[1]) for x in __import__('re').findall(rf'"{key}":\s*\d+', text)]
                if vals:
                    usage[key] = max(vals)
            self.log({'t': t0, 'sec': round(time.time() - t0, 2), 'path': base_path, 'model': model,
                      'stream': bool(req.get('stream')), 'status': status, 'usage': usage, 'n': self.n,
                      'cost': cost if cost is not None and cost >= 0 else None})
        except Exception as e:  # never leak the key in errors
            try:
                simple_response(writer, 502, f'proxy error: {type(e).__name__}')
            except Exception:
                pass
        finally:
            try:
                await writer.drain()
                writer.close()
            except Exception:
                pass


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--models', required=True, help='comma-separated allowlist')
    ap.add_argument('--max-requests', type=int, default=5000)
    ap.add_argument('--upstream', required=True, help='http://host:port of the gateway')
    ap.add_argument('--key-file', required=True)
    a = ap.parse_args()
    global UPSTREAM_HOST, UPSTREAM_PORT
    hp = a.upstream.split('//', 1)[-1].rstrip('/')
    UPSTREAM_HOST, UPSTREAM_PORT = hp.rsplit(':', 1)[0], int(hp.rsplit(':', 1)[1])
    sock = Path(a.run_dir) / 'llm.sock'
    if sock.exists():
        sock.unlink()
    p = Proxy(a.run_dir, a.models.split(','), a.max_requests, a.key_file)
    old = os.umask(0o177)
    server = await asyncio.start_unix_server(p.handle, path=str(sock))
    os.umask(old)
    os.chmod(sock, 0o600)
    (Path(a.run_dir) / 'llm_proxy.ready').write_text(str(os.getpid()))
    async with server:
        await server.serve_forever()


if __name__ == '__main__':
    asyncio.run(main())
