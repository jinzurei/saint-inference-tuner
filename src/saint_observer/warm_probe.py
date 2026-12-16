"""Loopback listen check for the warm-pair router (item 27).

Read only. Connects to each configured loopback port and closes the
connection. It never sends a request, never starts or stops a server, and
never changes a setting.

Nothing under the project directories and nothing derived from measurements is
ever deleted here, and no scratch this module creates is cleaned up either.
"""
from saint_observer.warm_router import validate_config, _check_url

def _host_port(url):
    """Return (host, port) for a validated loopback http url."""
    rest = url[len("http://"):]
    slash = rest.find("/")
    authority = rest if slash == -1 else rest[:slash]
    if authority.startswith("["):
        close = authority.find("]")
        host = authority[1:close]
        tail = authority[close + 1:]
        port = int(tail[1:]) if tail.startswith(":") and tail[1:].isdigit() else 80
        return host, port
    host, colon, port = authority.partition(":")
    return host, int(port) if colon and port.isdigit() else 80


def probe_listening(url, timeout=0.4):
    """Return True when a loopback TCP connect succeeds. Never sends a request."""
    import socket
    _check_url(url, "probe")
    host, port = _host_port(url)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def probe_pair(cfg, timeout=0.4):
    """Check whether each warm server is listening on its loopback port.

    Read only. Opens a TCP connection and closes it. Does not send an HTTP
    request, start a server, or change a setting.
    """
    cfg = validate_config(cfg)
    short = cfg["short"]
    long_ = cfg["long"]
    short_up = probe_listening(short["url"], timeout=timeout)
    long_up = probe_listening(long_["url"], timeout=timeout)
    healthy = {short["name"]: short_up, long_["name"]: long_up}
    lines = [
        "warm-pair listen check (loopback TCP only, no request forwarded):",
        "why it helps: it tells you whether the short-draft and long-draft servers are actually up, so routing advice is not pointed at a placeholder port.",
        "pros: you can see which warm server can take a request before you send one, and Saint only checks the local port without starting a server or changing a setting.",
        "cons: listening only means something accepted a local connection. It does not prove that server is the short-draft or long-draft model, and it does not measure speed or output identity.",
        "%s %s: %s" % (short["name"], short["url"], "listening" if short_up else "not listening"),
        "%s %s: %s" % (long_["name"], long_["url"], "listening" if long_up else "not listening"),
    ]
    if not short_up and not long_up:
        lines.append(
            "Neither warm server is listening, so this check cannot confirm the pair. "
            "The built-in ports 8081 and 8082 are placeholders until both servers are up. "
            "Saint does not start them."
        )
    elif short_up and long_up:
        lines.append("Both warm servers are listening.")
    else:
        lines.append("Only one warm server is listening, so routing falls back to the one that is up.")
    return healthy, "\n".join(lines)
