#!/usr/bin/env python3
"""Phase 0.1 of docs/hip-roadmap.md: weight bytes one M=1 decode step of Qwen4 reads, from the YQK4 tensor table.

Expert tensors (a leading dimension of n_experts) count k_routed/n_experts of their bytes; everything else counts in
full except the token embedding (one row) and tensors that are not used in decode (vision, PLE tables live on the
host). Prints groups and the roofline at a given bandwidth."""
import json, re, struct, sys
from collections import defaultdict

path = sys.argv[1]
bw = float(sys.argv[2]) if len(sys.argv) > 2 else 640e9
with open(path, "rb") as f:
    magic, ver, jlen, doff, dsz = struct.unpack("<4sIQQQ", f.read(32))
    root = json.loads(f.read(jlen))
meta, tensors = root["model"], root["tensors"]
cfg = {k: meta.get(k) for k in ("num_experts", "n_experts", "num_experts_per_tok", "n_routed", "top_k", "vocab_size", "hidden_size")}
ne = meta.get("num_experts") or meta.get("n_experts") or 256
k = meta.get("num_experts_per_tok") or meta.get("top_k") or 8
groups, full = defaultdict(float), defaultdict(float)
for t in tensors:
    n, b, sh = t["name"], t["bytes"], t["shape"]
    g = re.sub(r"^L\d+\.", "L*.", n)

    full[g] += b
    if "embed" in n and "ple" not in n.lower():
        b = b / max(sh[0], 1)                       # one row
    elif ".moe.w" in n and sh and sh[0] == ne:
        b = b * k / ne                              # routed experts: k of n
    groups[g] += b
tot = sum(groups.values())
print("meta:", {k2: v for k2, v in cfg.items() if v is not None})
print("file tensors: %.2f GiB" % (sum(full.values()) / 2**30))
for g, b in sorted(groups.items(), key=lambda x: -x[1])[:40]:
    print("%10.1f MB  %5.1f%%  %s  (file %.1f MB)" % (b / 1e6, 100 * b / tot, g, full[g] / 1e6))
print("bytes per M=1 step: %.3f GB -> %.2f ms at %.0f GB/s -> %.0f tok/s ceiling" % (tot / 1e9, tot / bw * 1e3, bw / 1e9, bw / tot))
