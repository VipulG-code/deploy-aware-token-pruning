#!/usr/bin/env python3
"""
FP16 Lottery — full experiment battery.
Characterises non-deterministic Tensor-core fusion failure in TensorRT
for token-pruned ViTs. Runs unattended, saves JSON, prints summary.

Runs:
  DECISIVE : unpruned n_keep=196, N builds  -> Option 1 vs 2
  EXP_A    : n_keep=128, 30 builds          -> base rate + CI
  EXP_B    : several token counts, 10 builds -> token-count generality
  EXP_C    : DeiT-Small, 10 builds           -> model generality
  EXP_D    : mitigation tests                -> does a setting fix it?

Each build: fresh model -> ONNX -> TRT engine (FP16) -> time median.
'slow' = median > threshold (default 8ms for vit_base @ n=128 batch4).
We record every median so thresholds can be re-derived offline.

USAGE (run each phase separately so you can stop/inspect):
  python lottery_battery.py --phase decisive --out results/lottery_decisive.json
  python lottery_battery.py --phase A        --out results/lottery_A.json
  python lottery_battery.py --phase B        --out results/lottery_B.json
  python lottery_battery.py --phase C        --out results/lottery_C.json
  python lottery_battery.py --phase D        --out results/lottery_D.json
Or all at once:
  python lottery_battery.py --phase all --out results/lottery_all.json
"""
import argparse, os, sys, json, statistics, gc
sys.path.insert(0, "src")
import numpy as np, torch, tensorrt as trt
from deploy_pruning.models import build as M
from deploy_pruning.pruning import pruners
from deploy_pruning.deploy import tensorrt_onnx as T
from cuda.bindings import runtime as cudart

WORK = "engines/lottery"; os.makedirs(WORK, exist_ok=True)

def make_model(model_name, ckpt, n_keep, total, player, prot):
    m = M.build_model(model_name, num_classes=100, pretrained=True)
    if ckpt: m = M.load_finetuned(m, ckpt)
    R = total - n_keep
    if R > 0: m = pruners.apply_single_layer_prune(m, player, R, prot)
    return m

def build_engine(model, sample, tag, opt_level=None, strongly_typed=False):
    onnx = f"{WORK}/{tag}.onnx"; eng = f"{WORK}/{tag}.engine"
    if os.path.exists(eng): os.remove(eng)
    T.export_onnx(model, sample, onnx)
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    if strongly_typed and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    with open(onnx,"rb") as f: parser.parse(f.read())
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4096<<20)
    if not strongly_typed:
        config.set_flag(trt.BuilderFlag.FP16)
    if opt_level is not None and hasattr(config, "builder_optimization_level"):
        config.builder_optimization_level = opt_level
    ser = builder.build_serialized_network(network, config)
    with open(eng,"wb") as f: f.write(ser)
    return eng

def time_engine(eng, sample, warmup=50, iters=300):
    r = T.TRTRunner(eng)
    arr = sample.contiguous().cpu().numpy().astype(np.float32)
    inn=r.engine.get_tensor_name(0); outn=r.engine.get_tensor_name(r.engine.num_io_tensors-1)
    r.context.set_input_shape(inn, arr.shape)
    osh=tuple(r.context.get_tensor_shape(outn)); hout=np.empty(osh,dtype=np.float32)
    e,d_in=cudart.cudaMalloc(arr.nbytes); e,d_out=cudart.cudaMalloc(hout.nbytes)
    r.context.set_tensor_address(inn,int(d_in)); r.context.set_tensor_address(outn,int(d_out))
    H2D=cudart.cudaMemcpyKind.cudaMemcpyHostToDevice; e,st=cudart.cudaStreamCreate()
    for _ in range(warmup):
        cudart.cudaMemcpyAsync(d_in,arr.ctypes.data,arr.nbytes,H2D,st)
        r.context.execute_async_v3(int(st)); cudart.cudaStreamSynchronize(st)
    e,ev0=cudart.cudaEventCreate(); e,ev1=cudart.cudaEventCreate(); ts=[]
    for _ in range(iters):
        cudart.cudaMemcpyAsync(d_in,arr.ctypes.data,arr.nbytes,H2D,st)
        cudart.cudaEventRecord(ev0,st); r.context.execute_async_v3(int(st))
        cudart.cudaEventRecord(ev1,st); cudart.cudaEventSynchronize(ev1)
        e,ms=cudart.cudaEventElapsedTime(ev0,ev1); ts.append(float(ms))
    cudart.cudaFree(d_in); cudart.cudaFree(d_out); ts.sort()
    sz = os.path.getsize(eng)/1e6
    return ts[len(ts)//2], sz

def gemm_precision(eng):
    """Return (n_fp32_gemm, n_fp16_gemm) via engine inspector."""
    logger=trt.Logger(trt.Logger.ERROR)
    with open(eng,"rb") as f, trt.Runtime(logger) as rt:
        engine=rt.deserialize_cuda_engine(f.read())
    insp=engine.create_engine_inspector()
    try:
        layers=json.loads(insp.get_engine_information(trt.LayerInformationFormat.JSON)).get("Layers",[])
    except Exception:
        return None, None
    fp32=fp16=0
    for ly in layers:
        if isinstance(ly,dict) and ly.get("LayerType")=="gemm":
            t=str(ly.get("TacticName","")).lower()
            if "f32f32" in t or "ffma" in t: fp32+=1
            elif "hmma" in t or "f16" in t or "imma" in t: fp16+=1
    return fp32, fp16

def run_builds(model_name, ckpt, n_keep, n_builds, batch, thresh,
               opt_level=None, strongly_typed=False, label=""):
    img=M.img_size_for(model_name); prot=M.special_token_count(model_name)
    total=M.num_patch_tokens(model_name,img)+prot
    sample=torch.randn(batch,3,img,img)
    meds=[]; slow=0; recs=[]
    for i in range(n_builds):
        m=make_model(model_name,ckpt,n_keep,total,3,prot)
        eng=build_engine(m,sample,f"{label}_n{n_keep}_{i}",opt_level,strongly_typed)
        med,sz=time_engine(eng,sample)
        is_slow = med>thresh
        if is_slow: slow+=1
        # only inspect gemm precision on first slow + first fast to save time
        gp=None
        if (is_slow and slow==1) or (not is_slow and (i-slow)==0):
            gp=gemm_precision(eng)
        recs.append({"build":i,"median_ms":round(med,3),"size_mb":round(sz,0),
                     "slow":is_slow,"gemm_fp32_fp16":gp})
        print(f"    [{label} n={n_keep}] build {i+1}/{n_builds}: {med:.2f}ms "
              f"{'SLOW' if is_slow else 'fast'} ({sz:.0f}MB)")
        os.remove(eng)  # save disk
        del m; gc.collect(); torch.cuda.empty_cache()
    rate=slow/n_builds
    return {"model":model_name,"n_keep":n_keep,"batch":batch,"n_builds":n_builds,
            "threshold_ms":thresh,"slow_count":slow,"slow_rate":rate,
            "median_ms_all":[r["median_ms"] for r in recs],
            "fast_median":statistics.median([r["median_ms"] for r in recs if not r["slow"]]) if slow<n_builds else None,
            "slow_median":statistics.median([r["median_ms"] for r in recs if r["slow"]]) if slow>0 else None,
            "builds":recs}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--phase",required=True,
                    choices=["decisive","A","B","C","D","all"])
    ap.add_argument("--out",required=True)
    ap.add_argument("--vit-ckpt",default="ckpt/vit_base_in100.pth")
    ap.add_argument("--deit-ckpt",default="ckpt/deit_small_in100.pth")
    args=ap.parse_args()
    R={}

    if args.phase in ("decisive","all"):
        print("\n### DECISIVE: unpruned ViT-Base n=196, 10 builds ###")
        R["decisive"]=run_builds("vit_base",args.vit_ckpt,196,10,4,8.0,label="dec")

    if args.phase in ("A","all"):
        print("\n### EXP A: base rate, ViT-Base n=128, 30 builds ###")
        R["A"]=run_builds("vit_base",args.vit_ckpt,128,30,4,8.0,label="A")

    if args.phase in ("B","all"):
        print("\n### EXP B: token-count generality, 10 builds each ###")
        R["B"]={}
        for n in [196,160,128,96,64]:
            R["B"][str(n)]=run_builds("vit_base",args.vit_ckpt,n,10,4,8.0,label="B")

    if args.phase in ("C","all"):
        print("\n### EXP C: DeiT-Small n=128, 10 builds ###")
        R["C"]=run_builds("deit_small",args.deit_ckpt,128,10,4,6.0,label="C")

    if args.phase in ("D","all"):
        print("\n### EXP D: mitigations, ViT-Base n=128, 10 builds each ###")
        R["D"]={}
        print("  D1: builder_optimization_level=5")
        R["D"]["opt5"]=run_builds("vit_base",args.vit_ckpt,128,10,4,8.0,opt_level=5,label="D1")
        print("  D2: strongly-typed network")
        R["D"]["strongly_typed"]=run_builds("vit_base",args.vit_ckpt,128,10,4,8.0,strongly_typed=True,label="D2")

    os.makedirs(os.path.dirname(args.out) or ".",exist_ok=True)
    json.dump(R,open(args.out,"w"),indent=2)
    print(f"\nWrote {args.out}")

    # summary
    print("\n"+"="*55+"\nSUMMARY\n"+"="*55)
    def show(tag,d):
        if not d: return
        print(f"{tag}: {d['slow_count']}/{d['n_builds']} slow "
              f"({d['slow_rate']*100:.0f}%)  fast={d['fast_median']}ms slow={d['slow_median']}ms")
    if "decisive" in R:
        show("DECISIVE unpruned n=196",R["decisive"])
        if R["decisive"]["slow_count"]>0:
            print("  => unpruned model ALSO shows lottery => OPTION 2 (general ViT finding)")
        else:
            print("  => unpruned model is deterministic => OPTION 1 (pruning-specific)")
    if "A" in R: show("A base-rate n=128",R["A"])
    if "B" in R:
        for n,d in R["B"].items(): show(f"B n={n}",d)
    if "C" in R:
        show("C DeiT-Small n=128",R["C"])
        print("  => "+("DeiT ALSO affected => general" if R["C"]["slow_count"]>0
                       else "DeiT deterministic => ViT-Base-specific / scale interaction"))
    if "D" in R:
        for k,d in R["D"].items(): show(f"D {k}",d)
        for k,d in R["D"].items():
            if d["slow_count"]==0: print(f"  => {k} ELIMINATES the lottery (candidate fix)")

if __name__=="__main__": main()
