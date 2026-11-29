#!/usr/bin/env python3
"""Print per-operation preferred devices from Core ML's compute plan."""

import argparse
from pathlib import Path

import coremltools as ct
from coremltools.models.compute_plan import MLComputePlan
from coremltools.models.utils import compile_model


def device_name(device):
    return type(device).__name__.removeprefix("ML").removesuffix("ComputeDevice")


def operations(block):
    for op in block.operations:
        yield op
        for nested in op.blocks:
            yield from operations(nested)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--compile-to", type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    compiled = (str(args.model) if args.model.suffix == ".mlmodelc" else
                compile_model(str(args.model), str(args.compile_to) if args.compile_to else None))
    units = ct.ComputeUnit.CPU_ONLY if args.cpu_only else ct.ComputeUnit.CPU_AND_NE
    plan = MLComputePlan.load_from_path(compiled, units)
    print("function\toperator\toutputs\tpreferred\tsupported")
    for name, function in sorted(plan.model_structure.program.functions.items()):
        for op in operations(function.block):
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            outputs = ",".join(value.name for value in op.outputs)
            preferred = device_name(usage.preferred_compute_device) if usage else ""
            supported = ",".join(map(device_name, usage.supported_compute_devices)) if usage else ""
            print(f"{name}\t{op.operator_name}\t{outputs}\t{preferred}\t{supported}")


if __name__ == "__main__":
    main()
