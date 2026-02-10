from typing import Optional, Tuple, Any
import torch
from torch import distributed as dist
from fla.ops.common.chunk_h import chunk_bwd_dh_fn, chunk_fwd_h_fn
from fla.ops.gla.chunk import (
    chunk_fwd_intra_gated_gk_fn, chunk_fwd_o_gated_gk_fn,
    chunk_gla_bwd_dv_fn, chunk_gla_bwd_dA_fn,
    chunk_gla_bwd_dqk_intra_fn, chunk_gla_bwd_dqkg_fn
)
from fla.ops.utils import chunk_local_cumsum
from fla.utils import contiguous

from megatron.core.parallel_state import (
    get_context_parallel_rank,
    get_context_parallel_world_size,
    get_context_parallel_group,
    get_context_parallel_global_ranks,
    get_tensor_model_parallel_world_size,
)
def get_context_parallel_global_rank() :
    rank = get_context_parallel_rank()
    return dist.get_global_rank(group=get_context_parallel_group(), group_rank=rank)
def get_context_parallel_send_rank():
    rank = get_context_parallel_rank()
    global_rank = dist.get_global_rank(group=get_context_parallel_group(), group_rank=rank)
    world_size = get_context_parallel_world_size()
    tp_step = get_tensor_model_parallel_world_size()
    return global_rank - tp_step if rank > 0 else None 

def get_context_parallel_recv_rank():
    rank = get_context_parallel_rank()
    global_rank = dist.get_global_rank(group=get_context_parallel_group(), group_rank=rank)
    world_size = get_context_parallel_world_size()
    tp_step = get_tensor_model_parallel_world_size()
    return global_rank + tp_step if rank < world_size - 1 else None

class ChunkGLAP2PSerialFunction(torch.autograd.Function):
    @staticmethod
    @contiguous
    def forward(ctx, q : torch.Tensor, 
                k : torch.Tensor, 
                v : torch.Tensor, 
                g : torch.Tensor, 
                scale : int, 
                recurrent_state : torch.Tensor,
                d_recurrent_state : torch.Tensor,
                sp_group : dist.ProcessGroup,):

        current_idx = get_context_parallel_rank()
        send_idx = get_context_parallel_send_rank()
        recv_idx = get_context_parallel_recv_rank() 
        recurrent_state.zero_()
        sp_group = get_context_parallel_group()
        print(f"{get_context_parallel_global_rank()=}, reached barrier, {sp_group=} {get_context_parallel_global_ranks()=}", flush=True)
        dist.barrier(group=sp_group)
        
        print(f"{get_context_parallel_global_rank()=}, after barrier, {sp_group=} {get_context_parallel_global_ranks()=}", flush=True)

        BT = 64
        g_cumsum = chunk_local_cumsum(g, BT=BT)
    
        if current_idx > 0 and send_idx is not None:
            dist.recv(recurrent_state, src=send_idx, group=sp_group)
        
        recurrent_state_ = recurrent_state.clone()

        h, new_recurrent_state = chunk_fwd_h_fn(
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            BT=BT,
            h0=recurrent_state,        # TODO: wrong
            output_final_state=True,
            states_in_fp32=False
        )
        if current_idx < get_context_parallel_world_size() - 1 and recv_idx is not None:
            dist.send(new_recurrent_state, dst=recv_idx, group=sp_group)
        # the intra A is kept in fp32
        # the computation has very marginal effect on the entire throughput
        A = chunk_fwd_intra_gated_gk_fn(q, k, g_cumsum, scale, BT)
        o = chunk_fwd_o_gated_gk_fn(q, v, g_cumsum, A, h, BT, scale)
        # recompute g_cumsum in bwd pass
        if g.dtype != torch.float32:
            g_cumsum = None
        else:
            g = None
        ctx.save_for_backward(q, k, v, g, g_cumsum, recurrent_state_, A, d_recurrent_state)
        ctx.BT = BT
        ctx.scale = scale
        ctx.sp_group = sp_group
        ctx.current_idx = current_idx
        ctx.send_idx = send_idx
        ctx.recv_idx = recv_idx
        # print(f"{current_idx=}, {send_idx=}, {recv_idx=}  forward done", flush=True)
        assert not torch.isnan(new_recurrent_state).any(), f"NaN is detected in new_recurrent_state {get_context_parallel_global_rank()}"
        assert not torch.isnan(recurrent_state).any(), f"NaN is detected in recurrent_state {get_context_parallel_global_rank()}"
        assert not torch.isnan(o).any(), f"NaN is detected in o {get_context_parallel_global_rank()}"
        assert not torch.isnan(new_recurrent_state).any(), f"NaN is detected in new_recurrent_state {get_context_parallel_global_rank()}"
        assert not torch.isnan(A).any(), f"NaN is detected in A {get_context_parallel_global_rank()}"
        return o

    @staticmethod
    @contiguous
    def backward(ctx, do):
        q, k, v, g, g_cumsum, recurrent_state, A, d_recurrent_state = ctx.saved_tensors
        BT = ctx.BT
        scale = ctx.scale
        sp_group = ctx.sp_group
        current_idx = ctx.current_idx
        recv_idx = ctx.send_idx
        send_idx = ctx.recv_idx
        
        # print(f"{current_idx=}, {send_idx=}, {recv_idx=}  start backward", flush=True)
        if g_cumsum is None:
            g_cumsum = chunk_local_cumsum(g, BT=BT)
        
        h, _ = chunk_fwd_h_fn(
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            BT=BT,
            h0=recurrent_state,   # TODO: wrong
            output_final_state=False,
            states_in_fp32=True
        )
        d_recurrent_state.zero_()
        if current_idx < get_context_parallel_world_size() - 1 and send_idx is not None:
            dist.recv(d_recurrent_state, src=send_idx, group=sp_group)
        
        dh, d_new_recurrent_state = chunk_bwd_dh_fn(
            q=q,
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            do=do,
            h0=recurrent_state,        #TODO: wrong
            dht=d_recurrent_state,
            BT=BT,
            scale=scale,
            states_in_fp32=True     #TODO: should be True
        )

        if current_idx > 0 and recv_idx is not None:
            dist.send(d_new_recurrent_state, dst=recv_idx, group=sp_group)

        dv = chunk_gla_bwd_dv_fn(k=k, g_cumsum=g_cumsum, A=A, do=do, dh=dh, BT=BT, scale=scale)
        # dq dk in fp32
        dA = chunk_gla_bwd_dA_fn(v=v, do=do, BT=BT, scale=scale)
        dq, dk = chunk_gla_bwd_dqk_intra_fn(q=q, k=k, g_cumsum=g_cumsum, dA=dA, BT=BT)
        dq, dk, dg = chunk_gla_bwd_dqkg_fn(
            q=q,
            k=k,
            v=v,
            h=h,
            g_cumsum=g_cumsum,
            do=do,
            dh=dh,
            dq=dq,
            dk=dk,
            BT=BT,
            scale=scale
        )

        # print(f"{current_idx=}, {send_idx=}, {recv_idx=}  backward done")
        return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g.dtype), None, None, None, None

def chunk_gla_p2p_serial(q : torch.Tensor,
                         k : torch.Tensor,
                         v : torch.Tensor,
                         g : torch.Tensor,
                         sp_group : dist.ProcessGroup,
                         recurrent_state : Optional[torch.Tensor] = None,
                         d_recurrent_state : Optional[torch.Tensor] = None,
                         scale : Optional[int] = None,
                         ) -> torch.Tensor:
    # q, k, v, g = [torch.randn(2, 14, 128, 128, dtype=q.dtype, device=q.device) for _ in range(4)]
    if scale is None:
        scale = q.shape[-1] ** -0.5
    B, H, L, K, V = *k.shape, v.shape[-1]
    if recurrent_state is None:
        recurrent_state = k.new_empty(B, H, K, V, dtype=k.dtype)
    if d_recurrent_state is None:
        d_recurrent_state = k.new_empty(B, H, K, V, dtype=k.dtype)
    
    # print(f"{q.shape=}, {k.shape=}, {v.shape=}, {g.shape=}, {recurrent_state.shape=}, {d_recurrent_state.shape=}, {sp_group=}")
    o :torch.Tensor =  ChunkGLAP2PSerialFunction.apply(q, k, v, g, scale, recurrent_state, d_recurrent_state, sp_group)
    # from fla.ops.gla.chunk import ChunkGLAFunction
    # o, _ = ChunkGLAFunction.apply(q, k, v, g, scale, recurrent_state, False)
    # o = torch.randn(2, 14, 1024, 128, dtype=q.dtype, device=q.device)
    rank = get_context_parallel_rank()
    global_rank = dist.get_global_rank(group=sp_group, group_rank=rank)
    print(f"{global_rank=}, {o.shape=}, {torch.any(torch.isnan(o))=}", flush=True)
    return o

def p2p_serial_linear_attn(q : torch.Tensor,
                        k : torch.Tensor,
                        v : torch.Tensor,
                        gk : torch.Tensor,
                        num_heads : int,
                        sp_group ,
                        mode : str,
                        last_state = None,
                        use_cache : Optional[bool] = False,
                        ) :
    """
    Point to point sertial linear attention.
    Args:
        q : (torch.Tensor)
        Query tensor of shape (b, h, l, d)
        k : (torch.Tensor)
        Key tensor of shape (b, h, l, d)
        v : (torch.Tensor)
        Value tensor of shape (b, h, l, d)
        gk : (torch.Tensor)
        gate tensor of shape (b, h, l, d)
        num_heads : (int)
        number of attention heads per split
        sp_group : (list)
        group of sequence parallelism
        mode : (str)
        compute mode for linear attention
    """
    if mode == "chunk":
        return chunk_gla_p2p_serial(q, k, v, gk, sp_group)
    else :
        raise ValueError(f"{mode} not supported yet.")

