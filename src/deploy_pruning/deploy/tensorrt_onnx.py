"""ONNX export -> TensorRT engine (FP16/INT8), cuda-python backend (no pycuda)."""
from __future__ import annotations
import os, subprocess
from typing import Iterable, Optional
import numpy as np
import torch
import torch.nn as nn


def export_onnx(model, sample, path, dynamic_tokens=False, opset=18):
    model = model.eval().cpu(); sample = sample.cpu()
    dynamic_axes = {"input": {0: "batch"}, "output": {0: "batch"}} if dynamic_tokens else None
    torch.onnx.export(model, sample, path, input_names=["input"], output_names=["output"],
                      opset_version=opset, dynamic_axes=dynamic_axes, do_constant_folding=True,
                      dynamo=False)
    # Force weights inline (no external .onnx.data sidecar) so TensorRT can parse
    # the file from any working directory.
    import onnx
    m = onnx.load(path, load_external_data=True)
    onnx.save_model(m, path, save_as_external_data=False)
    return path


def _trt():
    import tensorrt as trt
    return trt


def _cudart():
    from cuda.bindings import runtime as cudart
    return cudart


def _ck(err, msg=""):
    """Check a cudart return code (first element of the returned tuple)."""
    cudart = _cudart()
    if isinstance(err, (tuple, list)):
        err = err[0]
    if int(err) != 0:
        raise RuntimeError(f"CUDA error {int(err)} {msg}")


def make_int8_calibrator(calib_batches, cache_file):
    trt = _trt(); cudart = _cudart()
    batches = [b.contiguous().cpu().numpy().astype(np.float32) for b in calib_batches]

    class _Calib(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.idx = 0
            self.dptr = None
            self.cache_file = cache_file

        def get_batch_size(self):
            return int(batches[0].shape[0]) if batches else 1

        def get_batch(self, names):
            if self.idx >= len(batches):
                return None
            arr = np.ascontiguousarray(batches[self.idx])
            if self.dptr is None:
                err, self.dptr = cudart.cudaMalloc(arr.nbytes); _ck(err, "calib malloc")
            r = cudart.cudaMemcpy(self.dptr, arr.ctypes.data, arr.nbytes,
                                  cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)
            _ck(r, "calib memcpy")
            self.idx += 1
            return [int(self.dptr)]

        def read_calibration_cache(self):
            if os.path.exists(self.cache_file):
                with open(self.cache_file, "rb") as f: return f.read()
            return None

        def write_calibration_cache(self, cache):
            with open(self.cache_file, "wb") as f: f.write(cache)

    return _Calib()


def build_engine_api(onnx_path, engine_path, precision="fp16",
                     calib_batches=None, calib_cache="calib.cache", workspace_mb=4096):
    trt = _trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError("ONNX parse failed: " + "\n".join(errs))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb << 20)
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        if calib_batches is None:
            raise ValueError("INT8 requires calib_batches")
        config.int8_calibrator = make_int8_calibrator(calib_batches, calib_cache)
    elif precision != "fp32":
        raise ValueError(f"precision must be fp32|fp16|int8, got {precision}")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build returned None")
    with open(engine_path, "wb") as f:
        f.write(serialized)
    return engine_path


class TRTRunner:
    def __init__(self, engine_path):
        self.trt = _trt(); self.cudart = _cudart()
        logger = self.trt.Logger(self.trt.Logger.WARNING)
        with open(engine_path, "rb") as f, self.trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        err, self.stream = self.cudart.cudaStreamCreate(); _ck(err, "stream")

    def _io(self, arr):
        cudart = self.cudart
        in_name = self.engine.get_tensor_name(0)
        out_name = self.engine.get_tensor_name(self.engine.num_io_tensors - 1)
        self.context.set_input_shape(in_name, arr.shape)
        out_shape = tuple(self.context.get_tensor_shape(out_name))
        h_out = np.empty(out_shape, dtype=np.float32)
        err, d_in = cudart.cudaMalloc(arr.nbytes); _ck(err, "d_in")
        err, d_out = cudart.cudaMalloc(h_out.nbytes); _ck(err, "d_out")
        self.context.set_tensor_address(in_name, int(d_in))
        self.context.set_tensor_address(out_name, int(d_out))
        return d_in, d_out, h_out

    def latency_ms(self, sample, warmup=30, iters=200):
        cudart = self.cudart
        arr = np.ascontiguousarray(sample.contiguous().cpu().numpy().astype(np.float32))
        d_in, d_out, h_out = self._io(arr)
        H2D = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice
        def run_once():
            cudart.cudaMemcpyAsync(d_in, arr.ctypes.data, arr.nbytes, H2D, self.stream)
            self.context.execute_async_v3(int(self.stream))
            cudart.cudaStreamSynchronize(self.stream)
        for _ in range(warmup): run_once()
        err, start = cudart.cudaEventCreate(); _ck(err)
        err, end = cudart.cudaEventCreate(); _ck(err)
        times = []
        for _ in range(iters):
            cudart.cudaMemcpyAsync(d_in, arr.ctypes.data, arr.nbytes, H2D, self.stream)
            cudart.cudaEventRecord(start, self.stream)
            self.context.execute_async_v3(int(self.stream))
            cudart.cudaEventRecord(end, self.stream)
            cudart.cudaEventSynchronize(end)
            err, ms = cudart.cudaEventElapsedTime(start, end); _ck(err)
            times.append(float(ms))
        times.sort()
        cudart.cudaFree(d_in); cudart.cudaFree(d_out)
        return {"median_ms": times[len(times)//2], "min_ms": times[0],
                "p95_ms": times[int(0.95*len(times))-1], "iters": iters, "batch": int(arr.shape[0])}


def verify_int8_layers(engine_path):
    trt = _trt()
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
        engine = rt.deserialize_cuda_engine(f.read())
    insp = engine.create_engine_inspector()
    import json
    try:
        data = json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON))
        layers = data.get("Layers", [])
    except Exception:
        layers = []
    prec = {}
    for ly in layers:
        p = ly.get("Precision", "UNKNOWN") if isinstance(ly, dict) else "UNKNOWN"
        prec[p] = prec.get(p, 0) + 1
    return {"layer_precision_counts": prec, "n_layers": len(layers)}
