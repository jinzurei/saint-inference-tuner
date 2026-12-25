"""Packed ternary weight helpers and a read-only standard-library self-check."""
from dataclasses import dataclass
import sys

from . import oslayer


@dataclass(frozen=True)
class PackedTernaryWeights:
    """Two-bit packed ternary values, four values per byte."""

    data: bytes
    length: int


_VALUE_TO_CODE = {-1: 2, 0: 0, 1: 1}
_CODE_TO_VALUE = (0, 1, -1, None)

TERNARY_KERNEL_LAY = {
    "why": (
        "Ternary weights use only -1, 0 and +1, which can reduce weight "
        "storage and replace multiply operations with simpler additions."
    ),
    "pros": (
        "This check proves the packed representation returns the same values "
        "as a straightforward reference calculation for its test inputs."
    ),
    "cons": (
        "It is a Python CPU self-check, not an optimized native kernel, an "
        "engine integration, or evidence that a model was trained for ternary weights."
    ),
    "technical": (
        "Four ternary values are stored in one byte using two-bit codes. "
        "The self-check unpacks those codes and uses add/subtract arithmetic "
        "to compare against the unpacked matrix-vector reference."
    ),
}

TERNARY_LAY = {
    "what": (
        "Ternary kernels store each model weight as -1, 0, or +1 in two bits. "
        "Smaller weights mean less memory traffic, and multiplying by -1, 0 or "
        "+1 becomes an add, skip or subtract."
    ),
    "pros": (
        "Cuts weight storage to roughly a quarter of Q4 and about an eighth of "
        "16-bit weights, reduces memory bandwidth pressure, and replaces most "
        "multiplies with simple integer additions."
    ),
    "cons": (
        "A model must be trained or converted for ternary weights; stock GGUF "
        "weights are not ternary, and a packed format is slower than SIMD "
        "kernels unless the engine has a native packed ternary path."
    ),
    "who": (
        "People exploring low-bit model formats on CPUs or small GPUs who want "
        "to verify packed ternary arithmetic before trying a native engine."
    ),
}

TERNARY_TECHNICAL = (
    "Technical: four ternary values pack into one byte (two bits per weight). "
    "The dot product sum(w_i * x_i) for w_i in {-1, 0, +1} reduces to "
    "sum(x_i for w_i == 1) minus sum(x_i for w_i == -1), skipping zeros. "
    "This self-check packs rows and multiplies integer and float vectors, "
    "comparing the result element for element against an unpacked reference."
)


def pack_weights(weights):
    """Pack an iterable of -1, 0, and +1 values into a compact immutable form."""
    values = tuple(weights)
    packed = bytearray((len(values) + 3) // 4)
    for index, value in enumerate(values):
        if isinstance(value, bool) or value not in (-1, 0, 1):
            raise ValueError(
                "ternary weight at index %d must be -1, 0, or +1" % index)
        try:
            code = _VALUE_TO_CODE[value]
        except (KeyError, TypeError):
            raise ValueError(
                "ternary weight at index %d must be -1, 0, or +1" % index)
        packed[index // 4] |= code << ((index % 4) * 2)
    return PackedTernaryWeights(bytes(packed), len(values))


def unpack_weights(packed):
    """Unpack a PackedTernaryWeights object to its exact ternary value list."""
    if not isinstance(packed, PackedTernaryWeights):
        raise TypeError("packed weights must be a PackedTernaryWeights value")
    if packed.length < 0 or len(packed.data) != (packed.length + 3) // 4:
        raise ValueError("packed ternary data has an invalid length")
    values = []
    for index in range(packed.length):
        code = (packed.data[index // 4] >> ((index % 4) * 2)) & 3
        value = _CODE_TO_VALUE[code]
        if value is None:
            raise ValueError("packed ternary data contains a reserved value")
        values.append(value)
    return values


def matvec_reference(activations, rows):
    """Calculate a reference matrix-vector product from unpacked ternary rows."""
    result = []
    for row_index, row in enumerate(rows):
        if len(row) != len(activations):
            raise ValueError("row %d length does not match activation length"
                             % row_index)
        for column, weight in enumerate(row):
            if weight not in (-1, 0, 1):
                raise ValueError(
                    "ternary weight at row %d, index %d must be -1, 0, or +1"
                    % (row_index, column))
        result.append(sum(activation * weight
                          for activation, weight in zip(activations, row)))
    return result


def matvec_packed(activations, rows):
    """Multiply a packed ternary matrix by activations using only add/subtract."""
    result = []
    for row_index, packed_row in enumerate(rows):
        row = unpack_weights(packed_row)
        if len(row) != len(activations):
            raise ValueError("row %d length does not match activation length"
                             % row_index)
        total = 0
        for activation, code in zip(activations, row):
            if code == 1:
                total += activation
            elif code == -1:
                total -= activation
        result.append(total)
    return result


def self_check():
    """Return whether packed arithmetic matches the reference on integer/float inputs."""
    matrix = ((1, 0, -1, 1), (-1, 1, 0, -1), (0, 0, 1, -1))
    cases = (([3, -2, 5, 4], "integer"),
             ([0.5, -1.25, 2.0, 3.5], "float"))
    results = []
    for activations, label in cases:
        reference = matvec_reference(activations, matrix)
        packed = matvec_packed(activations,
                               [pack_weights(row) for row in matrix])
        results.append((label, packed, reference, packed == reference))
    return all(match for _label, _packed, _reference, match in results), results


def os_explanation(sensor):
    """Explain this Python-only self-check on the detected operating system."""
    os_name = sensor.get("os", "unknown") if isinstance(sensor, dict) else "unknown"
    detected = (oslayer.detected_os_phrase(sensor)
                if os_name in ("linux", "windows", "macos")
                else oslayer.UNKNOWN_PHRASE)
    lines = [detected]
    lines.extend((
        "Linux: same Python standard-library packing and arithmetic; no native kernel or engine.",
        "Windows: same Python standard-library packing and arithmetic; no native kernel or engine.",
        "macOS: same Python standard-library packing and arithmetic; no native kernel or engine.",
    ))
    if os_name not in ("linux", "windows", "macos"):
        lines.append(
            "The native ternary-kernel support is unconfirmed, so Saint will "
            "not recommend enabling one."
        )
    return "\n".join(lines)


def cmd_ternary_kernel(os_sensor=None, out=None):
    """Run the built-in read-only self-check and print its per-feature OS notes."""
    sensor = os_sensor if os_sensor is not None else oslayer.detect()
    matched, results = self_check()
    stream = out if out is not None else sys.stdout
    print("Why it helps: %s" % TERNARY_KERNEL_LAY["why"], file=stream)
    print("Pros: %s" % TERNARY_KERNEL_LAY["pros"], file=stream)
    print("Cons: %s" % TERNARY_KERNEL_LAY["cons"], file=stream)
    print("Technical details: %s" % TERNARY_KERNEL_LAY["technical"], file=stream)
    print("Kernel status: packed Python reference self-check only; no native "
          "kernel is integrated into an inference engine.", file=stream)
    print("Packed and reference results match: %s" % ("YES" if matched else "NO"),
          file=stream)
    for label, packed, reference, _match in results:
        print("%s activations: packed=%s reference=%s" %
              (label, packed, reference), file=stream)
    print("Read-only self-check: no model weights were read or changed, "
          "and no engine was started.", file=stream)
    print("what: " + TERNARY_LAY["what"], file=stream)
    print(TERNARY_TECHNICAL, file=stream)
    print("pros: " + TERNARY_LAY["pros"], file=stream)
    print("cons: " + TERNARY_LAY["cons"], file=stream)
    print("who: " + TERNARY_LAY["who"], file=stream)
    print(os_explanation(sensor), file=stream)
    return 0 if matched else 1
