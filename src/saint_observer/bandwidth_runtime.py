"""In-process runtime bandwidth-pooling self-check (advice only, no speed claim).

This is the runtime counterpart of the bandwidth-pool planner: instead of
roofline bounds it actually runs, in pure Python standard-library code, the
two offloading schemes for the experts of a small mixture-of-experts model
whose expert weight rows are pinned in this process:

Scheme 1 "stream": the offloaded expert weight rows are copied across the
link (counted as moved bytes) and the matrix-vector product is computed on
the near side with the streamed copy.

Scheme 2 "ship activations": the offloaded experts are computed where their
weight rows stay pinned; only the activation vector crosses the link to the
pinned side and only the partial sum crosses back (both counted as moved
bytes). No weight bytes move.

Both schemes run the identical deterministic top-k routing and accumulate
every dot product in the same column order, so for the same inputs they
must produce the exactly equal numeric result. The self-check verifies that
equality and reports the bytes moved by each scheme. It never touches the
GPU, never starts an engine, never claims a measured speedup, and it reads
or changes no model weights. Pinning is simulated in-process by holding
immutable row tuples for the whole run; no OS-level mlock is performed.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import random
import sys

from . import oslayer

DEFAULT_DTYPE_BYTES = 2

BANDWIDTH_RUNTIME_LAY = {
    "why": (
        "It compares two ways to move expert work so you can see which "
        "scheme would move fewer bytes in a small routed example."
    ),
    "pros": (
        "Both schemes use the same inputs and routing, and the report checks "
        "equal results while counting weight or activation bytes."
    ),
    "cons": (
        "The model and link are simulated in process; the counts are not a "
        "measurement of real PCIe traffic or of any real engine gain."
    ),
    "technical": (
        "A deterministic top-k route runs over immutable in-memory rows. "
        "The stream path counts copied weight bytes; the activation path "
        "counts activation and partial-sum bytes."
    ),
}


def _check_positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("%s must be a positive integer, got %r" % (name, value))
    return value


def _check_dtype_bytes(dtype_bytes):
    if not isinstance(dtype_bytes, int) or isinstance(dtype_bytes, bool) \
            or dtype_bytes < 1:
        raise ValueError("dtype_bytes must be a positive integer, got %r"
                         % (dtype_bytes,))
    return dtype_bytes


class PinnedExpertStore:
    """Expert weight rows pinned in this process for the whole run.

    Rows are immutable tuples of numbers held by reference; nothing in the
    runtime ever copies them on the pinned side, so scheme 2 reads them in
    place. This simulates pinning; it performs no OS-level memory locking.
    """

    def __init__(self, layers, dtype_bytes=DEFAULT_DTYPE_BYTES):
        self.dtype_bytes = _check_dtype_bytes(dtype_bytes)
        layers = list(layers)
        for layer_index, experts in enumerate(layers):
            rows = []
            for expert in experts:
                expert_rows = []
                for row in expert:
                    row = tuple(row)
                    if not row:
                        raise ValueError(
                            "expert row at layer %d must not be empty"
                            % layer_index)
                    for value in row:
                        if isinstance(value, bool) \
                                or not isinstance(value, (int, float)):
                            raise ValueError(
                                "weight at layer %d must be a number, got %r"
                                % (layer_index, value))
                    expert_rows.append(row)
                rows.append(tuple(expert_rows))
            layers[layer_index] = tuple(rows)
        self.layers = tuple(layers)

    @property
    def pinned_bytes(self):
        """Bytes held by the pinned rows (resident, never counted as moved)."""
        total = 0
        for experts in self.layers:
            for rows in experts:
                for row in rows:
                    total += len(row) * self.dtype_bytes
        return total

    def layer(self, layer_index):
        return self.layers[layer_index]


def matvec(rows, activations):
    """Reference matrix-vector product; deterministic accumulation order."""
    activations = list(activations)
    result = []
    for row_index, row in enumerate(rows):
        if len(row) != len(activations):
            raise ValueError("row %d length does not match activation length"
                             % row_index)
        total = 0
        for column, weight in enumerate(row):
            total += weight * activations[column]
        result.append(total)
    return result


def route(router_row, top_k):
    """Deterministic top-k expert indices by router score, ties by index."""
    router_row = list(router_row)
    k = _check_positive_int("top_k", top_k)
    if k > len(router_row):
        raise ValueError("top_k %d exceeds the expert count %d"
                         % (k, len(router_row)))
    order = sorted(range(len(router_row)),
                   key=lambda index: (-router_row[index], index))
    return order[:k]


def run_scheme_stream(store, router, activations, top_k):
    """Scheme 1: stream offloaded expert weight rows across the link.

    For every layer, the top-k experts' rows are copied across the link
    (each copied row counts len(row) * dtype_bytes moved) and each copied
    matrix multiplies the activation. Returns (layer outputs, bytes moved).
    """
    activations = list(activations)
    moved = 0
    outputs = []
    for layer_index, router_row in enumerate(router):
        experts = store.layer(layer_index)
        if len(router_row) != len(experts):
            raise ValueError("router row %d length does not match the expert "
                             "count" % layer_index)
        active = route(router_row, top_k)
        combined = []
        for expert_index in active:
            streamed = []
            for row in experts[expert_index]:
                copy = tuple(row)
                moved += len(copy) * store.dtype_bytes
                streamed.append(copy)
            expert_out = matvec(streamed, activations)
            combined = expert_out if not combined else \
                [a + b for a, b in zip(combined, expert_out)]
        outputs.append(combined)
        activations = combined
    return outputs, moved


def run_scheme_ship_activations(store, router, activations, top_k):
    """Scheme 2: compute offloaded experts where the rows stay pinned.

    For every layer, the activation crosses the link to the pinned side
    (len(activations) * dtype_bytes moved), each top-k expert is computed
    against its pinned rows in place (no weight bytes move), and the
    combined partial sum crosses back (len(sum) * dtype_bytes moved).
    Returns (layer outputs, bytes moved).
    """
    activations = list(activations)
    moved = 0
    outputs = []
    for layer_index, router_row in enumerate(router):
        experts = store.layer(layer_index)
        if len(router_row) != len(experts):
            raise ValueError("router row %d length does not match the expert "
                             "count" % layer_index)
        active = route(router_row, top_k)
        moved += len(activations) * store.dtype_bytes
        combined = []
        for expert_index in active:
            expert_out = matvec(experts[expert_index], activations)
            combined = expert_out if not combined else \
                [a + b for a, b in zip(combined, expert_out)]
        moved += len(combined) * store.dtype_bytes
        outputs.append(combined)
        activations = combined
    return outputs, moved


def build_demo_model(n_layers=3, n_experts=4, top_k=2, in_features=8,
                     out_features=8, seed=1234,
                     dtype_bytes=DEFAULT_DTYPE_BYTES):
    """A deterministic small MoE model and one token activation.

    Weights are small integers so the two float paths stay exactly equal.
    Returns (PinnedExpertStore, router rows, activation); every expert is
    out_features x in_features and layer outputs feed the next layer, so
    for a chained model pass out_features == in_features.
    """
    n_layers = _check_positive_int("n_layers", n_layers)
    n_experts = _check_positive_int("n_experts", n_experts)
    in_features = _check_positive_int("in_features", in_features)
    out_features = _check_positive_int("out_features", out_features)
    rng = random.Random(seed)
    layers = []
    for _layer in range(n_layers):
        experts = []
        for _expert in range(n_experts):
            rows = []
            for _row in range(out_features):
                rows.append(tuple(rng.randint(-3, 3)
                                  for _ in range(in_features)))
            experts.append(tuple(rows))
        layers.append(tuple(experts))
    router = [tuple(rng.randint(-5, 5) for _ in range(n_experts))
              for _ in range(n_layers)]
    activations = [rng.randint(-4, 4) for _ in range(in_features)]
    store = PinnedExpertStore(layers, dtype_bytes=dtype_bytes)
    return store, router, activations


def self_check(n_layers=3, n_experts=4, top_k=2, in_features=8,
               out_features=8, dtype_bytes=DEFAULT_DTYPE_BYTES, seed=1234):
    """Run both schemes on the built-in demo model and compare everything.

    Returns a report dict: whether the outputs match exactly, the final
    layer output, bytes moved per scheme, the pinned resident bytes, and
    how many expert rows each scheme evaluated. It never touches the GPU,
    never starts an engine and never claims a measured speedup.
    """
    store, router, activations = build_demo_model(
        n_layers, n_experts, top_k, in_features, out_features, seed,
        dtype_bytes=dtype_bytes)
    out_stream, bytes_stream = run_scheme_stream(store, router, activations,
                                                 top_k)
    out_ship, bytes_ship = run_scheme_ship_activations(store, router,
                                                       activations, top_k)
    matched = out_stream == out_ship
    return {
        "matched": matched,
        "final_output_stream": list(out_stream[-1]),
        "final_output_ship": list(out_ship[-1]),
        "layers": n_layers,
        "n_experts": n_experts,
        "top_k": top_k,
        "active_expert_evals": n_layers * top_k,
        "bytes_stream": bytes_stream,
        "bytes_ship_activations": bytes_ship,
        "pinned_bytes": store.pinned_bytes,
        "dtype_bytes": store.dtype_bytes,
        "advice_only": True,
    }


def os_explanation(sensor):
    """Explain this Python-only runtime self-check on the detected OS."""
    detected = (oslayer.detected_os_phrase(sensor)
                if isinstance(sensor, dict) else oslayer.UNKNOWN_PHRASE)
    lines = [detected]
    lines.extend((
        "Linux: same Python standard-library arithmetic in process; "
        "no native kernel, no engine, no GPU call.",
        "Windows: same Python standard-library arithmetic in process; "
        "no native kernel, no engine, no GPU call.",
        "macOS: same Python standard-library arithmetic in process; "
        "no native kernel, no engine, no GPU call.",
    ))
    return "\n".join(lines)


def render_text(report):
    """Plain multi-line text version of the runtime self-check report."""
    return "\n".join([
        "Why it helps: " + BANDWIDTH_RUNTIME_LAY["why"],
        "Pros: " + BANDWIDTH_RUNTIME_LAY["pros"],
        "Cons: " + BANDWIDTH_RUNTIME_LAY["cons"],
        "Technical details: " + BANDWIDTH_RUNTIME_LAY["technical"],
        "Scheme 1 (stream offloaded expert weights) and scheme 2 (ship "
        "activations and partial sums) results match: %s"
        % ("YES" if report["matched"] else "NO"),
        "final output (scheme 1): %s" % report["final_output_stream"],
        "final output (scheme 2): %s" % report["final_output_ship"],
        "bytes moved, scheme 1 stream weights: %d"
        % report["bytes_stream"],
        "bytes moved, scheme 2 ship activations: %d"
        % report["bytes_ship_activations"],
        "pinned resident expert bytes (moved by neither scheme): %d"
        % report["pinned_bytes"],
        "layers: %d, experts per layer: %d, active per layer: %d, "
        "expert evaluations: %d, dtype bytes: %d"
        % (report["layers"], report["n_experts"], report["top_k"],
           report["active_expert_evals"], report["dtype_bytes"]),
        "Read-only self-check: no model weights were read or changed, "
        "no engine was started, the GPU was not touched, and no speedup "
        "is claimed.",
    ])


def cmd_bandwidth_runtime(os_sensor=None, out=None):
    """Run the built-in two-scheme self-check and print its per-feature OS notes."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    report = self_check()
    stream = out if out is not None else sys.stdout
    print(render_text(report), file=stream)
    print(os_explanation(sensor), file=stream)
    return 0 if report["matched"] else 1
