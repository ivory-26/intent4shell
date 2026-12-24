"""Minimal YAML 1.2 subset loader for contracts/openapi.yaml (stdlib only)."""
from __future__ import annotations

import re

class YamlError(ValueError):
    """Raised when input is outside the supported YAML subset."""

_B = " \t\n[{,:"
_INT = re.compile(r"[-+]?[0-9]+\Z")
_FLT = re.compile(
    r"[-+]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?\Z|[-+]?[0-9]+[eE][-+]?[0-9]+\Z"
)
_ESC = {
    "n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\", "/": "/", "b": "\b",
    "f": "\f", "0": "\0", "a": "\a", "v": "\v", " ": " ", "e": "\x1b",
    "N": "\x85", "_": "\xa0", "L": "\u2028", "P": "\u2029",
}

def _quoted_end(s: str, i: int) -> int:
    q = s[i]
    i += 1
    while i < len(s):
        ch = s[i]
        if q == '"' and ch == "\\":
            i += 2
            continue
        if ch == q:
            if q == "'" and i + 1 < len(s) and s[i + 1] == "'":
                i += 2
                continue
            return i + 1
        i += 1
    return -1

def _strip_comment(s: str) -> str:
    i = 0
    while i < len(s):
        ch = s[i]
        if ch in "\"'" and (i == 0 or s[i - 1] in _B):
            j = _quoted_end(s, i)
            if j < 0:
                break
            i = j
            continue
        if ch == "#" and (i == 0 or s[i - 1] in " \t"):
            return s[:i].rstrip()
        i += 1
    return s.rstrip()

def _find_mapping_colon(s: str) -> int:
    i = 0
    depth = 0
    while i < len(s):
        ch = s[i]
        if ch in "\"'" and (i == 0 or s[i - 1] in _B):
            j = _quoted_end(s, i)
            if j < 0:
                return -1
            i = j
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0 and (i + 1 == len(s) or s[i + 1] in " \t"):
            return i
        i += 1
    return -1

def _flow_depth(s: str) -> int:
    i = 0
    depth = 0
    while i < len(s):
        ch = s[i]
        if ch in "\"'" and (i == 0 or s[i - 1] in _B):
            j = _quoted_end(s, i)
            if j < 0:
                break
            i = j
            continue
        if ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        i += 1
    return depth

def _read_quoted(s: str, i: int):
    q = s[i]
    i += 1
    out = []
    while i < len(s):
        ch = s[i]
        i += 1
        if q == '"':
            if ch == "\\":
                if i >= len(s):
                    raise YamlError("unterminated escape in double-quoted string")
                e = s[i]
                i += 1
                if e in _ESC:
                    out.append(_ESC[e])
                elif e in "xuU":
                    n = {"x": 2, "u": 4, "U": 8}[e]
                    hx = s[i:i + n]
                    if len(hx) != n:
                        raise YamlError(f"short unicode escape: \\{e}{hx}")
                    try:
                        out.append(chr(int(hx, 16)))
                    except ValueError as exc:
                        raise YamlError(f"bad unicode escape: \\{e}{hx}") from exc
                    i += n
                else:
                    out.append(e)
            elif ch == '"':
                return "".join(out), i
            else:
                out.append(ch)
        elif ch == "'":
            if i < len(s) and s[i] == "'":
                out.append("'")
                i += 1
            else:
                return "".join(out), i
        else:
            out.append(ch)
    raise YamlError("unterminated quoted string")

def _plain_scalar(s: str):
    s = s.strip()
    low = s.lower()
    if s == "" or low in ("null", "~"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT.match(s):
        return int(s)
    if _FLT.match(s):
        return float(s)
    if low == ".nan":
        return float("nan")
    if low in (".inf", "+.inf"):
        return float("inf")
    if low == "-.inf":
        return float("-inf")
    return s

def _block_header(rest: str):
    if not rest or rest[0] not in "|>":
        return None
    tail = rest[1:]
    if not re.fullmatch(r"[0-9+-]{0,2}", tail):
        return None
    ind = chomp = ""
    for c in tail:
        if c.isdigit() and not ind:
            ind = c
        elif c in "+-" and not chomp:
            chomp = c
        else:
            return None
    return rest[0], ind, chomp

class _Flow:
    def __init__(self, text: str):
        self.s = text
        self.i = 0

    def _ws(self):
        while self.i < len(self.s) and self.s[self.i] in " \t\n\r":
            self.i += 1

    def _peek(self):
        return self.s[self.i] if self.i < len(self.s) else ""

    def parse(self):
        self._ws()
        if self.i >= len(self.s):
            return None
        value = self._value()
        self._ws()
        if self.i != len(self.s):
            raise YamlError(f"trailing content in flow value: {self.s[self.i:]!r}")
        return value

    def _value(self):
        self._ws()
        ch = self._peek()
        if ch == "":
            return None
        if ch == "[":
            return self._seq()
        if ch == "{":
            return self._mapping()
        if ch in "\"'":
            val, self.i = _read_quoted(self.s, self.i)
            return val
        start = self.i
        while self.i < len(self.s) and self.s[self.i] not in ",]}":
            self.i += 1
        return _plain_scalar(self.s[start:self.i])

    def _seq(self):
        self.i += 1
        out = []
        self._ws()
        if self._peek() == "]":
            self.i += 1
            return out
        while True:
            self._ws()
            if self._peek() == "]":
                self.i += 1
                break
            out.append(self._value())
            self._ws()
            ch = self._peek()
            if ch == ",":
                self.i += 1
            elif ch == "]":
                self.i += 1
                break
            else:
                raise YamlError(f"expected ',' or ']' in flow sequence at {self.i}")
        return out

    def _mapping(self):
        self.i += 1
        out = {}
        self._ws()
        if self._peek() == "}":
            self.i += 1
            return out
        while True:
            self._ws()
            if self._peek() == "}":
                self.i += 1
                break
            ch = self._peek()
            if ch in "\"'":
                key, self.i = _read_quoted(self.s, self.i)
            else:
                start = self.i
                while self.i < len(self.s) and self.s[self.i] not in ":,}":
                    self.i += 1
                key = self.s[start:self.i].strip()
                if key == "":
                    raise YamlError(f"empty key in flow mapping at {self.i}")
            self._ws()
            if self._peek() != ":":
                raise YamlError(f"expected ':' after key {key!r} in flow mapping")
            self.i += 1
            self._ws()
            val = None if self._peek() in (",", "}") else self._value()
            out[key] = val
            self._ws()
            ch = self._peek()
            if ch == ",":
                self.i += 1
            elif ch == "}":
                self.i += 1
                break
            else:
                raise YamlError(f"expected ',' or '}}' in flow mapping at {self.i}")
        return out

class _BlockParser:
    def __init__(self, text: str):
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if text.startswith("\ufeff"):
            text = text[1:]
        self.raw = text.split("\n")
        self.lines = []  # (indent, content, raw_index)
        for idx, raw in enumerate(self.raw):
            body = raw.lstrip(" \t")
            if body == "":
                continue
            lead = raw[:len(raw) - len(body)]
            if "\t" in lead:
                raise YamlError(f"line {idx + 1}: tab indentation is not supported")
            content = _strip_comment(body)
            if content == "" or (lead == "" and content in ("---", "...")):
                continue
            self.lines.append((len(lead), content, idx))
        self.idx = 0

    def _inline(self, text: str):
        text = text.strip()
        if text == "":
            return None
        if text[0] in "\"'":
            val, end = _read_quoted(text, 0)
            if text[end:].strip() != "":
                raise YamlError(f"unexpected text after quoted string: {text[end:]!r}")
            return val
        if text[0] in "[{":
            return _Flow(text).parse()
        return _plain_scalar(text)

    def _flow_text(self, first: str) -> str:
        parts = [first]
        while _flow_depth(" ".join(parts)) > 0 and self.idx < len(self.lines):
            parts.append(self.lines[self.idx][1])
            self.idx += 1
        return " ".join(parts)

    def _key(self, raw_key: str, raw_index: int) -> str:
        if raw_key == "":
            raise YamlError(f"line {raw_index + 1}: empty mapping key")
        if raw_key[0] in "\"'":
            val, end = _read_quoted(raw_key, 0)
            if raw_key[end:].strip() != "":
                raise YamlError(f"line {raw_index + 1}: invalid quoted key {raw_key!r}")
            return val
        if raw_key[0] in "[{":
            raise YamlError(f"line {raw_index + 1}: complex mapping keys are unsupported")
        return raw_key

    def _block_scalar(self, parent: int, header: str, header_raw: int) -> str:
        style, ind_str, chomp = _block_header(header)
        explicit = int(ind_str) if ind_str else None
        collected = []
        last_raw = header_raw
        block_indent = None
        r = header_raw + 1
        while r < len(self.raw):
            line = self.raw[r]
            if line.strip(" \t") == "":
                collected.append(line)
                last_raw = r
                r += 1
                continue
            lead = line[:len(line) - len(line.lstrip(" \t"))]
            if "\t" in lead:
                raise YamlError(f"line {r + 1}: tab indentation is not supported")
            if len(lead) <= parent:
                break
            if block_indent is None:
                block_indent = parent + explicit if explicit else len(lead)
            collected.append(line)
            last_raw = r
            r += 1
        if block_indent is None:
            block_indent = parent + (explicit or 1)
        parts = [
            "" if line.strip(" \t") == "" or len(line) <= block_indent
            else line[block_indent:]
            for line in collected
        ]
        trailing = 0
        while parts and parts[-1] == "":
            parts.pop()
            trailing += 1
        if style == "|":
            body = "\n".join(parts)
        else:
            out = []
            blank = True
            for part in parts:
                if part == "":
                    out.append("\n")
                    blank = True
                else:
                    if not blank:
                        out.append(" ")
                    elif out and not out[-1].endswith("\n"):
                        out.append("\n")
                    out.append(part)
                    blank = False
            body = "".join(out)
        if body:
            if chomp == "+":
                body += "\n" * (trailing + 1)
            elif chomp != "-":
                body += "\n"
        elif chomp == "+":
            body = "\n" * trailing
        while self.idx < len(self.lines) and self.lines[self.idx][2] <= last_raw:
            self.idx += 1
        return body

    def _map_value(self, key_indent: int, rest: str, header_raw: int):
        if rest == "":
            if self.idx < len(self.lines):
                nxt_indent, nxt_content, _ = self.lines[self.idx]
                if nxt_indent > key_indent:
                    return self.parse_node(nxt_indent)
                if nxt_indent == key_indent and (
                    nxt_content == "-" or nxt_content.startswith("- ")
                ):
                    return self.parse_seq(nxt_indent)
            return None
        if _block_header(rest) is not None:
            return self._block_scalar(key_indent, rest, header_raw)
        if rest[0] in "[{":
            return _Flow(self._flow_text(rest)).parse()
        return self._inline(rest)

    def _map_into(self, out: dict, indent: int):
        while self.idx < len(self.lines):
            line_indent, content, raw_index = self.lines[self.idx]
            if line_indent != indent or content == "-" or content.startswith("- "):
                break
            colon = _find_mapping_colon(content)
            if colon < 0:
                raise YamlError(f"line {raw_index + 1}: expected 'key: value', got {content!r}")
            key = self._key(content[:colon].strip(), raw_index)
            rest = content[colon + 1:].strip()
            self.idx += 1
            if key in out:
                raise YamlError(f"line {raw_index + 1}: duplicate mapping key {key!r}")
            out[key] = self._map_value(indent, rest, raw_index)
        return out

    def _compact_map(self, indent: int, first_text: str, raw_index: int) -> dict:
        out = {}
        colon = _find_mapping_colon(first_text)
        key = self._key(first_text[:colon].strip(), raw_index)
        out[key] = self._map_value(indent, first_text[colon + 1:].strip(), raw_index)
        self._map_into(out, indent)
        return out

    def parse_seq(self, indent: int) -> list:
        out = []
        while self.idx < len(self.lines):
            line_indent, content, raw_index = self.lines[self.idx]
            if line_indent != indent or not (content == "-" or content.startswith("- ")):
                break
            if content == "-":
                self.idx += 1
                if self.idx < len(self.lines) and self.lines[self.idx][0] > indent:
                    out.append(self.parse_node(self.lines[self.idx][0]))
                else:
                    out.append(None)
                continue
            after = content[1:]
            spaces = len(after) - len(after.lstrip(" "))
            item_indent = indent + 1 + spaces
            item_text = after[spaces:]
            self.idx += 1
            colon = _find_mapping_colon(item_text)
            if colon >= 0 and item_text[0] not in "[{":
                out.append(self._compact_map(item_indent, item_text, raw_index))
            elif _block_header(item_text) is not None:
                out.append(self._block_scalar(indent, item_text, raw_index))
            elif item_text[0] in "[{":
                out.append(_Flow(self._flow_text(item_text)).parse())
            else:
                out.append(self._inline(item_text))
        return out

    def parse_map(self, indent: int) -> dict:
        return self._map_into({}, indent)

    def parse_node(self, indent: int):
        if self.idx >= len(self.lines):
            return None
        line_indent, content, _ = self.lines[self.idx]
        if line_indent < indent:
            return None
        if content == "-" or content.startswith("- "):
            return self.parse_seq(indent)
        return self.parse_map(indent)

def load_yaml(text: str):
    """Parse a YAML document written in the supported subset."""
    parser = _BlockParser(text)
    if not parser.lines:
        return None
    doc = parser.parse_node(parser.lines[0][0])
    if parser.idx < len(parser.lines):
        _, content, raw_index = parser.lines[parser.idx]
        raise YamlError(
            f"line {raw_index + 1}: unexpected indentation or content {content!r}"
        )
    return doc



