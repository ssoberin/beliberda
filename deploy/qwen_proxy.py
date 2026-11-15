"""Local-only compatibility bridge: vLLM structured_outputs -> llama.cpp JSON schema.

Keeps existing callers unchanged. No request/response bodies are logged.
"""
import json
import logging
import os
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = 'http://127.0.0.1:8002'
HOP = {'connection', 'transfer-encoding', 'content-length', 'keep-alive',
       'proxy-authenticate', 'proxy-authorization', 'te', 'trailer', 'upgrade'}


def transform(payload):
    if not isinstance(payload, dict):
        raise ValueError('JSON object required')
    data = payload.copy()
    structured = data.pop('structured_outputs', None)
    if structured is not None:
        if not isinstance(structured, dict) or not isinstance(structured.get('json'), dict):
            raise ValueError('unsupported structured_outputs')
        data['response_format'] = {
            'type': 'json_schema',
            'json_schema': {'name': 'structured_output', 'strict': True,
                            'schema': structured['json']},
        }
    return data


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'  # connection close also supports SSE forwarding

    def do_GET(self):
        self.forward(None)

    def do_POST(self):
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 2_000_000:
                self.send_error(413, 'request size unsupported')
                return
            body = self.rfile.read(size)
            if self.path.startswith('/v1/chat/completions'):
                body = json.dumps(transform(json.loads(body)), ensure_ascii=False).encode('utf-8')
            self.forward(body)
        except (ValueError, json.JSONDecodeError) as exc:
            self.send_error(400, str(exc))

    def forward(self, body):
        headers = {'Content-Type': 'application/json'} if body is not None else {}
        request = urllib.request.Request(UPSTREAM + self.path, data=body,
                                         method=self.command, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                self.copy(response, response.status)
        except urllib.error.HTTPError as error:
            with error:
                self.copy(error, error.code)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            logging.warning('upstream unavailable: %s', type(exc).__name__)
            self.send_error(502, 'model server unavailable')

    def copy(self, response, status):
        self.send_response(status)
        for name, value in response.headers.items():
            if name.lower() not in HOP:
                self.send_header(name, value)
        self.end_headers()
        try:
            while chunk := response.read(65536):
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, format, *args):
        logging.info('%s %s', self.client_address[0], format % args)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    ThreadingHTTPServer(('127.0.0.1', int(os.getenv('PORT', '8000'))), Handler).serve_forever()
