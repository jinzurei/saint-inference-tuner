"""Minimal TOML reader for pyproject.toml on Python 3.9 and 3.10.

tomllib is in the standard library from Python 3.11. The runtime package does
not parse TOML; only tests read pyproject.toml. This reader covers the tables,
strings, arrays and inline tables used by that file.
"""
from __future__ import annotations

try:
    import tomllib as _tomllib
except ImportError:  # Python 3.9 and 3.10
    _tomllib = None


def load(fp):
    if _tomllib is not None:
        return _tomllib.load(fp)
    raw = fp.read()
    if isinstance(raw, bytes):
        text = raw.decode("utf-8")
    else:
        text = raw
    return loads(text)


def loads(text):
    data = {}
    current = data
    index = 0
    length = len(text)
    while index < length:
        while index < length and text[index] in " \t\r\n":
            index += 1
        if index >= length:
            break
        if text[index] == "#":
            while index < length and text[index] != "\n":
                index += 1
            continue
        if text[index] == "[":
            end = text.find("]", index)
            if end < 0:
                raise ValueError("unclosed table header")
            header = text[index + 1:end].strip()
            current = data
            for part in header.split("."):
                current = current.setdefault(part, {})
            index = end + 1
            continue
        eq = text.find("=", index)
        if eq < 0:
            raise ValueError("expected key = value")
        key = text[index:eq].strip()
        index = eq + 1
        value, index = _parse_value(text, index)
        current[key] = value
    return data


def _parse_value(text, index):
    length = len(text)
    while index < length and text[index] in " \t":
        index += 1
    if index >= length:
        raise ValueError("missing value")
    char = text[index]
    if char in "\"'":
        return _parse_string(text, index)
    if char == "[":
        return _parse_array(text, index)
    if char == "{":
        return _parse_inline_table(text, index)
    end = index
    while end < length and text[end] not in " \t\r\n#,]}":
        end += 1
    token = text[index:end]
    if token == "true":
        return True, end
    if token == "false":
        return False, end
    try:
        if any(mark in token for mark in ".eE"):
            return float(token), end
        return int(token), end
    except ValueError:
        return token, end


def _parse_string(text, index):
    quote = text[index]
    index += 1
    chars = []
    length = len(text)
    while index < length:
        char = text[index]
        if char == "\\":
            nxt = text[index + 1]
            chars.append({"n": "\n", "t": "\t", "r": "\r", "\\": "\\", quote: quote}.get(nxt, nxt))
            index += 2
            continue
        if char == quote:
            return "".join(chars), index + 1
        chars.append(char)
        index += 1
    raise ValueError("unclosed string")


def _parse_array(text, index):
    index += 1
    items = []
    length = len(text)
    while True:
        while index < length and text[index] in " \t\r\n":
            index += 1
        if index < length and text[index] == "#":
            while index < length and text[index] != "\n":
                index += 1
            continue
        if index < length and text[index] == "]":
            return items, index + 1
        value, index = _parse_value(text, index)
        items.append(value)
        while index < length and text[index] in " \t\r\n":
            index += 1
        if index < length and text[index] == ",":
            index += 1
            continue
        if index < length and text[index] == "]":
            return items, index + 1
        raise ValueError("expected comma or end of array")


def _parse_inline_table(text, index):
    index += 1
    table = {}
    length = len(text)
    while True:
        while index < length and text[index] in " \t\r\n":
            index += 1
        if index < length and text[index] == "}":
            return table, index + 1
        eq = text.find("=", index)
        if eq < 0:
            raise ValueError("expected key = value in inline table")
        key = text[index:eq].strip()
        index = eq + 1
        value, index = _parse_value(text, index)
        table[key] = value
        while index < length and text[index] in " \t\r\n":
            index += 1
        if index < length and text[index] == ",":
            index += 1
            continue
        if index < length and text[index] == "}":
            return table, index + 1
        raise ValueError("expected comma or end of inline table")
