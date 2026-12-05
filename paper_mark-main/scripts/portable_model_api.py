"""Provider allowlist for the portable grading command."""

import base64
import json
import os
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from grading_common import ROOT

DOUBAO = 'doubao-seed-2-1-lite-260915'
GLM = 'glm-5.3-flash'
OCR = 'glm-ocr'
ARK_URL = 'https://ark.cn-beijing.volces.com/api/v3/chat/completions'
GLM_BASE = 'https://open.bigmodel.cn/api/paas/v4'
TEMPORARY = {408, 429, 500, 502, 503, 504}


def key_for(name):
    variable = 'ARK_API_KEY' if name == 'doubao' else 'ZHIPU_API_KEY'
    if value := os.getenv(variable):
        return value
    local = ROOT / '.env'
    if local.is_file():
        for line in local.read_text(encoding='utf-8').splitlines():
            key, separator, value = line.partition('=')
            if separator and key.strip() == variable:
                return value.strip().strip("\"'")
    return ''


def image_url(path):
    data = Path(path).read_bytes()
    mime = 'image/png' if data.startswith(b'\x89PNG\r\n\x1a\n') else 'image/jpeg'
    return f'data:{mime};base64,' + base64.b64encode(data).decode('ascii')


def request(endpoint, body, credential, timeout):
    if not credential:
        return {'error': 'missing_key'}
    req = Request(endpoint, json.dumps(body).encode(),
                  {'Authorization': f'Bearer {credential}', 'Content-Type': 'application/json'})
    for attempt in range(3):
        try:
            with urlopen(req, timeout=timeout) as response:
                payload = json.load(response)
            if body['model'] == OCR:
                return {'text': payload['md_results'], 'usage': payload.get('usage'), 'model': OCR}
            choice = payload['choices'][0]
            return {'text': choice['message'].get('content'), 'finish_reason': choice['finish_reason'],
                    'usage': payload.get('usage'), 'model': payload.get('model')}
        except HTTPError as error:
            try:
                code = json.load(error).get('error', {}).get('code')
            except (ValueError, AttributeError):
                code = None
            result = {'error': f'HTTP {error.code}', 'code': code}
            if error.code not in TEMPORARY:
                return result
        except (AttributeError, KeyError, IndexError, TypeError, URLError, TimeoutError, ValueError) as error:
            result = {'error': type(error).__name__}
        if attempt < 2:
            sleep(2 ** attempt)
    return result


def glm_text(prompt, key, budget):
    body = {'model': GLM, 'messages': [{'role': 'user', 'content': prompt}],
            'max_tokens': budget, 'thinking': {'type': 'enabled'}, 'reasoning_effort': 'low'}
    return request(GLM_BASE + '/chat/completions', body, key, 90)


def glm_image(images, prompt, key, budget):
    content = [{'type': 'image_url', 'image_url': {'url': image_url(image)}} for image in images]
    content.append({'type': 'text', 'text': prompt})
    body = {'model': GLM, 'messages': [{'role': 'user', 'content': content}],
            'max_tokens': budget, 'thinking': {'type': 'enabled'}, 'reasoning_effort': 'low'}
    return request(GLM_BASE + '/chat/completions', body, key, 55)


def ark(images, prompt, key, budget):
    content = [{'type': 'image_url', 'image_url': {'url': image_url(image)}} for image in images]
    content.append({'type': 'text', 'text': prompt})
    body = {'model': DOUBAO, 'messages': [{'role': 'user', 'content': content}],
            'thinking': {'type': 'disabled'}, 'max_tokens': budget}
    return request(ARK_URL, body, key, 55)


def ocr(image, key):
    return request(GLM_BASE + '/layout_parsing', {'model': OCR, 'file': image_url(image)}, key, 55)


def usage_cost(rows, input_price, output_price, cached_input_price=None):
    usages = [row['usage'] for row in rows if row.get('usage')]
    inp = sum(u['prompt_tokens'] for u in usages)
    out = sum(u['completion_tokens'] for u in usages)
    cached = sum((u.get('prompt_tokens_details') or {}).get('cached_tokens') or 0 for u in usages)
    discount = input_price if cached_input_price is None else cached_input_price
    yuan = round(((inp - cached) * input_price + out * output_price + cached * discount) / 1e6, 6)
    return {'requests': len(usages), 'prompt_tokens': inp, 'completion_tokens': out,
            'cached_tokens': cached, 'yuan': yuan}
