"""Words in and out: the tokenizer, and the way a conversation is written out for Phaethon (Qwen3's format).

    <|im_start|>system
    ...what Phaethon is, and the tools it has...<|im_end|>
    <|im_start|>user
    What's 18% of $84.50?<|im_end|>
    <|im_start|>assistant
    <tool_call>
    {"name": "calc", "arguments": {"program": "84.50 * 18/100"}}
    </tool_call><|im_end|>
    <|im_start|>user
    <tool_response>
    15.21
    </tool_response><|im_end|>
    <|im_start|>assistant
    18% of $84.50 is $15.21.<|im_end|>

hyperion-model-training writes its training conversations with this same render(), so what Phaethon learned
on and what it reads here are written exactly the same way.
"""
import json
import re

END_TOKENS = ('<|im_end|>', '<|endoftext|>')
SPECIAL = ('<|endoftext|>', '<|im_start|>', '<|im_end|>', '<think>', '</think>', '<tool_call>', '</tool_call>',
           '<tool_response>', '</tool_response>')


class Tokenizer:
    """Qwen3's own tokenizer (tokenizer.json), through Hugging Face's `tokenizers` (pip install tokenizers)."""

    def __init__(self, path):
        try:
            from tokenizers import Tokenizer as _T
        except ImportError:
            raise SystemExit('Phaethon needs the tokenizers package once: python3 -m pip install tokenizers') from None
        self.t = _T.from_file(path)

    def encode(self, text):
        return self.t.encode(text, add_special_tokens=False).ids

    def decode(self, ids):
        return self.t.decode(list(ids), skip_special_tokens=False)

    def token(self, text):
        return self.t.token_to_id(text)


class ByteTokenizer:
    """A stand-in for the tests: one token per byte, and the special tokens after them."""

    def __init__(self):
        self.special = {t: 256 + i for i, t in enumerate(SPECIAL)}
        self.back = {i: t for t, i in self.special.items()}
        self.vocab = 256 + len(SPECIAL)
        self._split = re.compile('(' + '|'.join(re.escape(t) for t in SPECIAL) + ')')

    def encode(self, text):
        out = []
        for part in self._split.split(text):
            if part in self.special:
                out.append(self.special[part])
            elif part:
                out.extend(part.encode('utf-8'))
        return out

    def decode(self, ids):
        out, buf = [], bytearray()
        for i in ids:
            if i in self.back:
                out.append(buf.decode('utf-8', 'replace'))
                buf = bytearray()
                out.append(self.back[i])
            else:
                buf.append(int(i) % 256)
        out.append(buf.decode('utf-8', 'replace'))
        return ''.join(out)

    def token(self, text):
        return self.special.get(text)


TOOL_INTRO = ('# Tools\n\nYou may call one or more functions to assist with the user query.\n\n'
              'You are provided with function signatures within <tools></tools> XML tags:\n<tools>')
TOOL_OUTRO = ('\n</tools>\n\nFor each function call, return a json object with function name and arguments within '
              '<tool_call></tool_call> XML tags:\n<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>')


def _json(x):
    return json.dumps(x, ensure_ascii=False)


def turn(m, reasoning=True):
    """An assistant message as Phaethon writes it: its thinking (if any, and if wanted), what it says, its tool calls."""
    text = m.get('content') or ''
    if reasoning and m.get('reasoning'):
        text = '<think>\n' + m['reasoning'].strip('\n') + '\n</think>\n\n' + text.lstrip('\n')
    for k, call in enumerate(m.get('tool_calls') or []):
        if k or text:
            text += '\n'
        text += '<tool_call>\n' + _json({'name': call['name'], 'arguments': call['arguments']}) + '\n</tool_call>'
    return text


def training_pairs(messages, tools=None, think=False):
    """What Phaethon should learn from a conversation: for each of its turns, (everything before it, written out
    exactly as it will be when Phaethon is answering, and what it should write then, ending in <|im_end|>).
    So training sees exactly what answering sees, round by round."""
    out = []
    for i, m in enumerate(messages):
        if m['role'] == 'assistant':
            out.append((render(messages[:i], tools, think, prompt=True), turn(m, think) + '<|im_end|>'))
    return out


def render(messages, tools=None, think=False, prompt=True):
    """The conversation as Phaethon reads it. messages: [{'role': system|user|assistant|tool, 'content': ...,
    and for an assistant that called tools, 'tool_calls': [{'name', 'arguments'}]; 'reasoning' for its thinking}].
    prompt: end with the start of Phaethon's turn (and, without think, an empty thinking block)."""
    out = []
    msgs = list(messages)
    if tools:
        sys_text = msgs[0]['content'] + '\n\n' if msgs and msgs[0]['role'] == 'system' else ''
        out.append('<|im_start|>system\n' + sys_text + TOOL_INTRO + ''.join('\n' + _json(t) for t in tools) + TOOL_OUTRO + '<|im_end|>\n')
        if msgs and msgs[0]['role'] == 'system':
            msgs = msgs[1:]
    elif msgs and msgs[0]['role'] == 'system':
        out.append('<|im_start|>system\n' + msgs[0]['content'] + '<|im_end|>\n')
        msgs = msgs[1:]
    last_user = max([i for i, m in enumerate(msgs) if m['role'] == 'user'] + [-1])
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m['role'] == 'user':
            out.append('<|im_start|>user\n' + m['content'] + '<|im_end|>\n')
        elif m['role'] == 'assistant':
            out.append('<|im_start|>assistant\n' + turn(m, i > last_user) + '<|im_end|>\n')
        elif m['role'] == 'tool':
            part = '<|im_start|>user'
            while i < len(msgs) and msgs[i]['role'] == 'tool':
                part += '\n<tool_response>\n' + msgs[i]['content'] + '\n</tool_response>'
                i += 1
            out.append(part + '<|im_end|>\n')
            continue
        i += 1
    if prompt:
        out.append('<|im_start|>assistant\n' + ('' if think else '<think>\n\n</think>\n\n'))
    return ''.join(out)


CALL = re.compile(r'<tool_call>\s*(.*?)\s*</tool_call>', re.S)
THINK = re.compile(r'^\s*<think>(.*?)</think>\s*', re.S)


def parse(text):
    """What Phaethon wrote, split up: (its thinking, what it said, the tools it called, any it got wrong)."""
    reasoning = ''
    m = THINK.match(text)
    if m:
        reasoning, text = m.group(1).strip(), text[m.end():]
    calls, bad = [], []
    for raw in CALL.findall(text):
        try:
            c = json.loads(raw)
            if not isinstance(c, dict) or 'name' not in c:
                raise ValueError
            calls.append({'name': str(c['name']), 'arguments': c.get('arguments') or {}})
        except ValueError:
            bad.append(raw)
    said = CALL.sub('', text).strip()
    return reasoning, said, calls, bad
