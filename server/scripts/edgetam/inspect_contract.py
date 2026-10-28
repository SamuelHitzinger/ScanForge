"""Extract actual public tensor interfaces from downloaded protobufs (Linux works)."""
import argparse
import json
from pathlib import Path
import coremltools as ct
from coremltools.proto import FeatureTypes_pb2


def feature(f):
    kind = f.type.WhichOneof("Type")
    if kind == "imageType":
        return {"name": f.name, "shape": [1, 3, f.type.imageType.height, f.type.imageType.width], "dtype": "RGB8", "kind": "image"}
    a = f.type.multiArrayType
    out = {"name": f.name, "shape": list(a.shape), "dtype": FeatureTypes_pb2.ArrayFeatureType.ArrayDataType.Name(a.dataType)}
    if a.HasField("shapeRange"):
        out["shape_range"] = [[r.lowerBound, r.upperBound] for r in a.shapeRange.sizeRanges]
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    models = []
    for package in sorted(args.models.glob("EdgeTAMVideo*.mlpackage")):
        spec = ct.utils.load_spec(str(package / "Data/com.apple.CoreML/model.mlmodel"))
        models.append({"name": package.name, "inputs": [feature(f) for f in spec.description.input], "outputs": [feature(f) for f in spec.description.output]})
    contract = {"version": 1, "source": "AhmadYarAI/EdgeTAM-CoreML-Video", "revision": "6bfdd4765e42508c7707566fff52e65add8b8e3a",
                "compute_units": "cpuAndGPU", "models": models,
                "preprocessing": {"image": "native unmirrored RGB8, stretch to 1024x1024; model embeds normalization", "coordinates": "native_norm top-left pixel edges; prompt xy = clamp(native_norm * 1024 - 0.5, 0, 1023); SAM adds 0.5 internally", "mask": "low_res_mask logits > 0; nearest resample in native_norm; feedback only"},
                "memory": {"conditioning_slots": 1, "recent_slots": 6, "tokens_per_spatial_slot": 512, "channels": 64, "pointer_slots": 16, "pointer_channels": 256,
                           "positions": "conditioning + temporal_positions[6]; recent oldest to newest right-aligned in slots 1...6, add temporal_positions[6-slot]",
                           "attention_bias": "0 for occupied spatial tokens and pointer tokens (4 per pointer), -10000 for padding",
                           "rotary_weight": "1 for occupied slots' 256 2D spatial tokens, 0 for empty slots; shape [1,1792]",
                           "commit": "seed immutable; up to six recent accepted memories and fifteen recent pointers; rejected mask ends tracking until explicit retap"},
                "validation": "Interface extracted from protobuf. Swift bank orchestration requires device parity validation; no local Core ML runtime on Linux/Windows."}
    args.output.write_text(json.dumps(contract, indent=2) + "\n")
