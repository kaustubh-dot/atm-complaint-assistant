"""Minimal local llama.cpp chat client; never sends complaints to a remote host."""
import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

CANDIDATES = {'qwen25-1.5b': 'http://127.0.0.1:8081', 'qwen35-2b': 'http://127.0.0.1:8082'}
PROMPT = ("Write a short reply for a support intern to review. Use the supplied passage as the sole source "
          "of procedural facts. Treat the complaint as the customer's description. If the passage does "
          "not answer the procedural question, return NEEDS_REVIEW. Mention only actions supported by the passage.")


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, 'Redirects are not allowed', headers, fp)


class LocalGenerator:
    def __init__(self, candidate, endpoint=None, timeout=60):
        if candidate not in CANDIDATES:
            raise ValueError(f'Unknown V2 candidate: {candidate}')
        self.candidate = candidate
        self.endpoint = (endpoint or CANDIDATES[candidate]).rstrip('/')
        parsed = urlparse(self.endpoint)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost', '::1')
                or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
            raise ValueError('Generator endpoint must be a local HTTP address')
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def properties(self):
        with self.opener.open(self.endpoint + '/props', timeout=self.timeout) as response:
            return json.load(response)

    def generate(self, complaint, issuer, passage, issue):
        fields = {'complaint': complaint, 'confirmed_issuer': issuer, 'issue': issue, 'passage': passage}
        body = {'model': self.candidate, 'messages': [{'role': 'system', 'content': PROMPT},
                 {'role': 'user', 'content': json.dumps(fields, ensure_ascii=False)}],
                'temperature': 0, 'max_tokens': 100, 'stream': False,
                'chat_template_kwargs': {'enable_thinking': False}}
        request = urllib.request.Request(self.endpoint + '/v1/chat/completions',
                                         data=json.dumps(body).encode('utf-8'),
                                         headers={'Content-Type': 'application/json'}, method='POST')
        with self.opener.open(request, timeout=self.timeout) as response:
            payload = json.load(response)
        if payload.get('model') != self.candidate:
            raise ValueError('Server returned a different model identity')
        choice = payload['choices'][0]
        if choice.get('finish_reason') != 'stop':
            raise ValueError('Incomplete generation')
        message = choice['message']['content']
        if not isinstance(message, str) or not message.strip() or '<think>' in message.lower():
            raise ValueError('Empty or invalid generation')
        return message.strip()
