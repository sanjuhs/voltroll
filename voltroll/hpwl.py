"""Exact, unweighted HPWL for batched integer placements on fixed connectivity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# At most 2 * (2**33 - 2) DBU per net after adding two int32 coordinates.
# This bound keeps the sum over every net in signed int64.
_MAX_NETS = 2**29
_THRESHOLD = 16

_CUDA = r"""
extern "C" __global__
void hpwl(const int2 *__restrict__ xy, int cells,
          const int *__restrict__ net_offsets, const int *__restrict__ pin_cells,
          const int2 *__restrict__ delta, const int *__restrict__ order,
          int small, int nets, int batches, long long *__restrict__ out) {
    // One thread per short net. Start large nets on a warp boundary.
    unsigned long long tid = 1ull * blockIdx.x * blockDim.x + threadIdx.x;
    unsigned split = (unsigned(small) + 31u) & ~31u;
    bool large = tid >= split;
    unsigned slot = large ? small + (tid - split) / 32u : tid;
    if (slot >= nets || (!large && slot >= small)) return;
    int net = order[slot];
    unsigned begin = net_offsets[net], end = net_offsets[net+1];
    unsigned stride = large ? 32u : 1u;
    unsigned lane = large ? tid & 31u : 0u;
    for (long long b = blockIdx.y; b < batches; b += gridDim.y) {
        long long lx = 1LL << 34, ly = lx, hx = -lx, hy = -lx;
        for (unsigned p = begin + lane; p < end; p += stride) {
            int2 base = xy[b*cells + pin_cells[p]], shift = delta[p];
            long long x = (long long)base.x + shift.x;
            long long y = (long long)base.y + shift.y;
            lx = min(lx, x); ly = min(ly, y);
            hx = max(hx, x); hy = max(hy, y);
        }
        if (large) {
            #pragma unroll
            for (int k = 16; k; k >>= 1) {
                lx = min(lx, __shfl_down_sync(0xffffffffu, lx, k));
                ly = min(ly, __shfl_down_sync(0xffffffffu, ly, k));
                hx = max(hx, __shfl_down_sync(0xffffffffu, hx, k));
                hy = max(hy, __shfl_down_sync(0xffffffffu, hy, k));
            }
        }
        if (!lane) out[b*nets + net] = (hx - lx) + (hy - ly);
    }
}
"""


def _int32(array):
    a = np.asarray(array)
    if (
        not a.size
        or a.dtype.kind not in "iu"
        or int(a.min()) < -(2**31)
        or int(a.max()) >= 2**31
    ):
        raise ValueError("Expected nonempty signed 32-bit representable integers")
    return np.ascontiguousarray(a, dtype=np.int32)


class Netlist:
    """CSR connectivity, with optional pin positions relative to cell origins."""

    def __init__(self, net_offsets, pin_cells, pin_offsets=None):
        offsets = _int32(net_offsets)
        pins = _int32(pin_cells)
        if (
            pins.ndim != 1
            or pins.min() < 0
            or offsets.ndim != 1
            or not 2 <= len(offsets) <= _MAX_NETS + 1
            or offsets[0] != 0
            or offsets[-1] != len(pins)
            or np.any(offsets[1:] <= offsets[:-1])
        ):
            raise ValueError(
                "Expected one or more pins per net, consecutive CSR offsets and nonnegative cell indices"
            )
        delta = (
            np.zeros((len(pins), 2), dtype=np.int32)
            if pin_offsets is None
            else _int32(pin_offsets)
        )
        if delta.shape != (len(pins), 2):
            raise ValueError("Expected two coordinate offsets per pin")
        self.offsets, self.pins, self.delta = offsets.copy(), pins.copy(), delta.copy()
        for a in (self.offsets, self.pins, self.delta):
            a.flags.writeable = False
        self.nets = len(offsets) - 1
        self.max_cell = int(pins.max())

    def coordinates(self, placements):
        xy = _int32(placements)
        if (
            xy.ndim != 3
            or xy.shape[2] != 2
            or xy.shape[1] <= self.max_cell
            or max(xy.shape) >= 2**31
        ):
            raise ValueError(
                "Expected (placements, cells, 2) covering all referenced cells"
            )
        return xy


def cpu_hpwl(netlist: Netlist, placements):
    """Compute [placement, net] in int64 using NumPy segmented reductions."""
    xy = netlist.coordinates(placements)
    starts = netlist.offsets[:-1]
    result = np.empty((len(xy), netlist.nets), dtype=np.int64)
    # Keep scratch proportional to one placement, even for large batches.
    for i, cells in enumerate(xy):
        pins = np.add(cells[netlist.pins], netlist.delta, dtype=np.int64)
        span = np.maximum.reduceat(pins, starts) - np.minimum.reduceat(pins, starts)
        result[i] = span[:, 0] + span[:, 1]
    return result


class CUDAHPWL:
    """Upload fixed connectivity once, then score many placement batches."""

    def __init__(self, netlist: Netlist, device_index=0):
        import cupy as cp

        if not 0 <= device_index < cp.cuda.runtime.getDeviceCount():
            raise ValueError(f"No CUDA device with index {device_index}")
        self.netlist = netlist
        self.device = cp.cuda.Device(device_index)
        large = np.diff(netlist.offsets) > _THRESHOLD
        self.small = int((~large).sum())
        order = np.concatenate((np.flatnonzero(~large), np.flatnonzero(large))).astype(
            np.int32
        )
        with self.device:
            name = cp.cuda.runtime.getDeviceProperties(device_index)["name"]
            self.name = name.decode() if isinstance(name, bytes) else str(name)
            self.kernel = cp.RawKernel(_CUDA, "hpwl")
            self.kernel.compile()
            self.data = tuple(
                cp.asarray(a)
                for a in (netlist.offsets, netlist.pins, netlist.delta, order)
            )
            cp.cuda.get_current_stream().synchronize()

    def __call__(self, placements):
        import cupy as cp

        xy = self.netlist.coordinates(placements)
        nets = self.netlist.nets
        threads = ((self.small + 31) // 32) * 32 + (nets - self.small) * 32
        with self.device:
            inputs = cp.asarray(xy)
            out = cp.empty((len(xy), nets), dtype=cp.int64)
            self.kernel(
                ((threads + 127) // 128, min(65535, len(xy))),
                (128,),
                (
                    inputs,
                    np.int32(xy.shape[1]),
                    *self.data,
                    np.int32(self.small),
                    np.int32(nets),
                    np.int32(len(xy)),
                    out,
                ),
            )
            return out.get()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.verify and args.backend != "cuda":
        parser.error("Use --verify with --backend cuda")
    with np.load(args.archive, allow_pickle=False) as data:
        netlist = Netlist(
            data["net_offsets"], data["pin_cells"], data.get("pin_offsets")
        )
        xy = data["placements"]
    if args.backend == "cpu":
        spans = cpu_hpwl(netlist, xy)
    else:
        spans = CUDAHPWL(netlist, args.device)(xy)
        if args.verify:
            np.testing.assert_array_equal(spans, cpu_hpwl(netlist, xy))
    print(
        json.dumps(
            {
                "backend": args.backend,
                "nets": netlist.nets,
                "hpwl_dbu": spans.sum(axis=1).tolist(),
            }
        )
    )


if __name__ == "__main__":
    main()
