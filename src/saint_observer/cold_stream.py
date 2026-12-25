"""In-process cold-expert streaming self-check (no engine, no speed claim).

saint-tuner cold-experts is an advice-only GGUF planner: it reads a model
header and sizes an expert cache, but it never streams expert slices. This
module is a small runtime proof of the streaming step itself, using only the
Python standard library on a synthetic expert table built in this process:

The cold tier holds every expert's weight rows packed as contiguous bytes,
as an SSD-resident slice file would. The resident tier holds the same rows
as immutable in-memory tuples. For a routed token, deterministic top-k
routing picks the active experts of each layer; the streaming path reads
only those experts' byte slices from the cold buffer, unpacks them and
computes the expert output, while the reference path computes the same
matrix-vector product from the rows already held in memory.

Both paths accumulate every dot product in the same column order, so their
outputs must match exactly. The self-check reports bytes streamed, experts
touched and whether the results matched. It starts no engine, touches no
GPU, reads or edits no model weights, and claims no measured speedup.

Delete-nothing rule (verbatim): "nothing under the project directories
and nothing derived from measurements is ever deleted, and self-created
scratch is not deleted either. Leave it in place and let /tmp reap itself
on reboot. The rule stays absolute with zero cleanup actions."
"""
import json
import random
import struct
import sys

from . import oslayer

DEFAULT_PACK_CODE = "f"
COLD_STREAM_LAY = {
    "why": (
        "It checks the basic idea of reading only routed cold experts instead "
        "of loading every expert for each token."
    ),
    "pros": (
        "It verifies exact output agreement with resident rows and reports "
        "which experts and how many bytes the selected route touched."
    ),
    "cons": (
        "The cold tier is a synthetic byte buffer, not an SSD or a real "
        "inference engine; this is not measured streaming performance."
    ),
    "technical": (
        "Top-k routing selects expert slices in a packed per-layer byte table. "
        "The selected slices are unpacked and compared with the same "
        "matrix-vector operations over resident tuples."
    ),
}
PACK_CODES = {
    "f": ("float32", 4, "f"),
    "d": ("float64", 8, "d"),
    "i": ("int32", 4, "i"),
}


def _check_positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError("%s must be a positive integer, got %r" % (name, value))
    return value


def _pack_spec(pack_code):
    try:
        label, dtype_bytes, fmt = PACK_CODES[pack_code]
    except (KeyError, TypeError):
        raise ValueError("unsupported pack_code %r (choose from %s)"
                         % (pack_code, ", ".join(sorted(PACK_CODES))))
    return label, dtype_bytes, fmt


def _check_integer_values(rows, pack_code):
    if pack_code != "i":
        return
    for row in rows:
        for value in row:
            if int(value) != value or not (-(2 ** 31) <= value < 2 ** 31):
                raise ValueError("int32 expert weights must be 32-bit integers")


class SyntheticExpertTable:
    """A small synthetic MoE expert table with a cold byte tier and a resident tier.

    The cold tier stores each expert as packed contiguous bytes; the resident
    tier stores the same numbers as immutable row tuples. Nothing here opens
    a file or locks memory.
    """

    def __init__(self, layers, pack_code=DEFAULT_PACK_CODE):
        _label, dtype_bytes, fmt = _pack_spec(pack_code)
        self.pack_code = pack_code
        self.dtype_bytes = dtype_bytes
        self._fmt = "<%d%s"
        self._code = fmt
        resident = []
        cold_blobs = []
        cold_index = []
        for layer_index, experts in enumerate(list(layers)):
            res_layer = []
            blob = bytearray()
            idx_layer = []
            for expert_index, expert in enumerate(experts):
                rows = tuple(tuple(row) for row in expert)
                if not rows or not rows[0]:
                    raise ValueError("expert %d at layer %d must not be empty"
                                     % (expert_index, layer_index))
                width = len(rows[0])
                for row in rows:
                    if len(row) != width:
                        raise ValueError("ragged expert rows at layer %d expert %d"
                                         % (layer_index, expert_index))
                    for value in row:
                        if isinstance(value, bool) \
                                or not isinstance(value, (int, float)):
                            raise ValueError("expert weight must be a number, got %r"
                                             % (value,))
                _check_integer_values(rows, pack_code)
                flat = [value for row in rows for value in row]
                packed = struct.pack(self._fmt % (len(flat), fmt), *flat)
                res_layer.append(rows)
                idx_layer.append((len(blob), len(rows), width))
                blob.extend(packed)
            resident.append(tuple(res_layer))
            cold_blobs.append(bytes(blob))
            cold_index.append(tuple(idx_layer))
        self._resident = tuple(resident)
        self._cold_blobs = tuple(cold_blobs)
        self._cold_index = tuple(cold_index)

    @property
    def n_layers(self):
        return len(self._resident)

    @property
    def table_bytes(self):
        return sum(len(blob) for blob in self._cold_blobs)

    @property
    def resident_bytes(self):
        return sum(self.expert_count(layer) * self.expert_shape(layer, 0)[0]
                   * self.expert_shape(layer, 0)[1] * self.dtype_bytes
                   for layer in range(self.n_layers))

    def expert_count(self, layer_index):
        return len(self._resident[layer_index])

    def expert_shape(self, layer_index, expert_index):
        _offset, n_rows, width = self._cold_index[layer_index][expert_index]
        return n_rows, width

    def resident_expert(self, layer_index, expert_index):
        return self._resident[layer_index][expert_index]

    def stream_expert_rows(self, layer_index, expert_index):
        """Copy one expert's packed byte slice out of the cold tier and unpack it.

        Returns (rows, byte_count). Only the selected expert's slice is read.
        """
        offset, n_rows, width = self._cold_index[layer_index][expert_index]
        nbytes = n_rows * width * self.dtype_bytes
        chunk = self._cold_blobs[layer_index][offset:offset + nbytes]
        values = struct.unpack(self._fmt % (nbytes // self.dtype_bytes,
                                            self._code), chunk)
        rows = tuple(tuple(values[r * width:(r + 1) * width])
                     for r in range(n_rows))
        return rows, len(chunk)


def matvec(rows, activations):
    """Matrix-vector product with a fixed column accumulation order."""
    activations = list(activations)
    out = []
    for row_index, row in enumerate(rows):
        if len(row) != len(activations):
            raise ValueError("row %d length does not match activation length"
                             % row_index)
        total = 0
        for column, weight in enumerate(row):
            total += weight * activations[column]
        out.append(total)
    return out


def route(router_row, top_k):
    """Deterministic top-k expert indices by router score, ties by index."""
    router_row = list(router_row)
    k = _check_positive_int("top_k", top_k)
    if k > len(router_row):
        raise ValueError("top_k %d exceeds the expert count %d"
                         % (k, len(router_row)))
    return sorted(range(len(router_row)),
                  key=lambda index: (-router_row[index], index))[:k]


def run_streamed(table, router, activations, top_k):
    """Route the token and compute each layer's output from streamed cold slices.

    Returns (layer_outputs, bytes_streamed, experts_touched).
    """
    activations = list(activations)
    bytes_streamed = 0
    experts_touched = 0
    outputs = []
    for layer_index, router_row in enumerate(router):
        if len(router_row) != table.expert_count(layer_index):
            raise ValueError("router row %d length does not match the expert count"
                             % layer_index)
        active = route(router_row, top_k)
        combined = []
        for expert_index in active:
            rows, count = table.stream_expert_rows(layer_index, expert_index)
            bytes_streamed += count
            experts_touched += 1
            expert_out = matvec(rows, activations)
            combined = expert_out if not combined else \
                [a + b for a, b in zip(combined, expert_out)]
        outputs.append(combined)
        activations = combined
    return outputs, bytes_streamed, experts_touched


def run_in_memory(table, router, activations, top_k):
    """Route the same token and compute from the resident in-memory rows.

    Returns (layer_outputs, experts_touched).
    """
    activations = list(activations)
    experts_touched = 0
    outputs = []
    for layer_index, router_row in enumerate(router):
        if len(router_row) != table.expert_count(layer_index):
            raise ValueError("router row %d length does not match the expert count"
                             % layer_index)
        active = route(router_row, top_k)
        combined = []
        for expert_index in active:
            experts_touched += 1
            expert_out = matvec(table.resident_expert(layer_index, expert_index),
                                activations)
            combined = expert_out if not combined else \
                [a + b for a, b in zip(combined, expert_out)]
        outputs.append(combined)
        activations = combined
    return outputs, experts_touched


def build_demo_table(n_layers=3, n_experts=4, top_k=2, in_features=8,
                     out_features=8, seed=1234, pack_code=DEFAULT_PACK_CODE):
    """Build a deterministic small synthetic expert table, router and token.

    Weights and activations are small integers so float32/float64 packing
    round-trips exactly. Returns (table, router_rows, activations).
    """
    _label, _size, _fmt = _pack_spec(pack_code)
    n_layers = _check_positive_int("n_layers", n_layers)
    n_experts = _check_positive_int("n_experts", n_experts)
    in_features = _check_positive_int("in_features", in_features)
    out_features = _check_positive_int("out_features", out_features)
    _check_positive_int("top_k", top_k)
    if top_k > n_experts:
        raise ValueError("top_k %d exceeds the expert count %d" % (top_k, n_experts))
    rng = random.Random(seed)
    layers = []
    for _layer in range(n_layers):
        experts = []
        for _expert in range(n_experts):
            rows = [tuple(rng.randint(-3, 3) for _ in range(in_features))
                    for _row in range(out_features)]
            experts.append(rows)
        layers.append(experts)
    router = [tuple(rng.randint(-5, 5) for _ in range(n_experts))
              for _layer in range(n_layers)]
    activations = [rng.randint(-4, 4) for _ in range(in_features)]
    return SyntheticExpertTable(layers, pack_code=pack_code), router, activations


def self_check(n_layers=3, n_experts=4, top_k=2, in_features=8,
               out_features=8, seed=1234, pack_code=DEFAULT_PACK_CODE):
    """Stream routed expert slices and compare against resident in-memory rows."""
    dtype_label, _size, _fmt = _pack_spec(pack_code)
    table, router, activations = build_demo_table(
        n_layers, n_experts, top_k, in_features, out_features, seed, pack_code)
    out_stream, bytes_streamed, touched_stream = run_streamed(
        table, router, activations, top_k)
    out_memory, touched_memory = run_in_memory(table, router, activations, top_k)
    matched = out_stream == out_memory and touched_stream == touched_memory
    active_indices = [route(row, top_k) for row in router]
    return {
        "matched": matched,
        "bytes_streamed": bytes_streamed,
        "experts_touched": touched_stream,
        "experts_touched_in_memory": touched_memory,
        "active_experts_per_layer": active_indices,
        "final_output_streamed": list(out_stream[-1]),
        "final_output_in_memory": list(out_memory[-1]),
        "layers": n_layers,
        "n_experts": n_experts,
        "top_k": top_k,
        "table_bytes": table.table_bytes,
        "resident_bytes": table.resident_bytes,
        "dtype": dtype_label,
        "dtype_bytes": table.dtype_bytes,
        "advice_only": True,
        "engine_started": False,
        "gpu_touched": False,
        "weights_edited": False,
        "speedup_claimed": False,
    }


def os_explanation(sensor):
    """Per-feature OS lines: detected OS, Linux/Windows/macOS differences, unknown."""
    detected = (oslayer.detected_os_phrase(sensor)
                if isinstance(sensor, dict) else oslayer.UNKNOWN_PHRASE)
    lines = [detected]
    lines.extend((
        "Linux: runs the same in-process Python standard-library struct "
        "slice unpacking and float arithmetic; it performs no direct I/O, "
        "no mmap, no engine call and no GPU call.",
        "Windows: runs the same in-process Python standard-library struct "
        "slice unpacking and float arithmetic; it does not use Windows "
        "file caching or overlapped I/O, and starts no engine.",
        "macOS: runs the same in-process Python standard-library struct "
        "slice unpacking and float arithmetic; it does not use Metal or "
        "unified-memory mappings, and starts no engine.",
    ))
    return "\n".join(lines)


def render_text(report):
    """Plain multi-line text version of the cold-expert streaming report."""
    return "\n".join([
        "Cold-expert streaming self-check (in-process synthetic expert table)",
        "Why it helps: " + COLD_STREAM_LAY["why"],
        "Pros: " + COLD_STREAM_LAY["pros"],
        "Cons: " + COLD_STREAM_LAY["cons"],
        "Technical details: " + COLD_STREAM_LAY["technical"],
        "streamed and in-memory expert outputs match exactly: %s"
        % ("YES" if report["matched"] else "NO"),
        "bytes streamed: %d of %d synthetic expert table bytes (%s)"
        % (report["bytes_streamed"], report["table_bytes"], report["dtype"]),
        "experts touched: %d (%d per layer across %d layers; table has %d "
        "experts per layer)" % (report["experts_touched"], report["top_k"],
                                report["layers"], report["n_experts"]),
        "active experts per layer: %s" % report["active_experts_per_layer"],
        "final output (streamed): %s" % report["final_output_streamed"],
        "final output (in memory): %s" % report["final_output_in_memory"],
        "Read-only self-check: no model weights were read or edited, no "
        "engine was started, the GPU was not touched, and no speedup is "
        "claimed. This is not an engine integration.",
    ])


def render_json(report, sensor=None):
    """JSON version of the report, with detected OS and per-feature OS notes."""
    data = dict(report)
    data["explanation"] = dict(COLD_STREAM_LAY)
    if isinstance(sensor, dict):
        data["os"] = sensor.get("os", "unknown")
        data["os_notes"] = os_explanation(sensor).splitlines()
    return json.dumps(data, indent=2, sort_keys=True)


def cmd_cold_stream(os_sensor=None, as_json=False, out=None):
    """Run the built-in cold-stream self-check and print its OS explanation.

    Exit code: 0 when streamed and in-memory results match exactly, 1 when
    they differ.
    """
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    report = self_check()
    stream = out if out is not None else sys.stdout
    print(render_json(report, sensor) if as_json
          else render_text(report) + "\n" + os_explanation(sensor),
          file=stream)
    return 0 if report["matched"] else 1
