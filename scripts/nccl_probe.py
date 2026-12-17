"""P0 correctness and bounded latency probe. No model, no training."""
import time,datetime,os,torch,torch.distributed as d,json,statistics
r=int(os.environ['LOCAL_RANK'])
t0=time.monotonic()
torch.cuda.set_device(r)
print("cuda_ready",r,round(time.monotonic()-t0,2))
d.init_process_group('nccl',timeout=datetime.timedelta(seconds=240))
try:
    n=d.get_world_size()
    assert n==8
    free,total=torch.cuda.mem_get_info()
    out=dict(rank=r,name=torch.cuda.get_device_name(r),free=free,total=total,torch=torch.__version__,
             cuda=torch.version.cuda,nccl=torch.cuda.nccl.version(),bf16=torch.cuda.is_bf16_supported())
    assert out['bf16']
    for count in (1,2**23):
        x=torch.empty(count,device='cuda',dtype=torch.bfloat16)
        times=[]
        for _ in range(6):
            x.fill_(r+1);torch.cuda.synchronize()
            t=time.perf_counter();d.all_reduce(x);torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-t))
            assert (x==36).all().item()
        out[str(count*2)+'_bytes_median_ms']=statistics.median(times[1:])
    shard=torch.full((2**19,),float(r),device='cuda',dtype=torch.bfloat16)
    full=torch.empty(shard.numel()*n,device='cuda',dtype=shard.dtype)
    d.all_gather_into_tensor(full,shard)
    assert all((a==i).all().item() for i,a in enumerate(full.chunk(n)))
    d.reduce_scatter_tensor(shard,full)
    assert (shard==n*r).all().item()
    out.update(peak=torch.cuda.max_memory_allocated(),result='PASS')
    print(json.dumps(out),flush=True)
finally:
    d.destroy_process_group()
