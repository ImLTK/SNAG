"""Fail before preprocessing if the RTX 4090 or CUDA operators are unavailable."""
def check():
    import json,sys,torch,mmcv
    assert torch.cuda.is_available(), 'CUDA required'
    assert torch.cuda.device_count()==1, 'Expose one GPU using CUDA_VISIBLE_DEVICES=0'
    assert 'RTX 4090' in torch.cuda.get_device_name(), 'Production run requires RTX 4090'
    from mmcv.ops import point_sample, MultiScaleDeformableAttention
    x=torch.randn(1,1,8,8,device='cuda',requires_grad=True)
    point_sample(x,torch.rand(1,16,2,device='cuda')).sum().backward()
    attention=MultiScaleDeformableAttention(embed_dims=32,num_heads=4,num_levels=1,num_points=4,batch_first=True).cuda()
    q=torch.randn(1,4,32,device='cuda',requires_grad=True)
    attention(q,value=q,reference_points=torch.rand(1,4,1,2,device='cuda'),
       spatial_shapes=torch.tensor([[2,2]],device='cuda'),level_start_index=torch.tensor([0],device='cuda')).sum().backward()
    torch.cuda.synchronize()
    print(json.dumps({'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
       'mmcv':mmcv.__version__,'gpu':torch.cuda.get_device_name(),'capability':torch.cuda.get_device_capability(),
       'compiled_cuda_forward_backward':'passed'},indent=2))
if __name__=='__main__': check()
