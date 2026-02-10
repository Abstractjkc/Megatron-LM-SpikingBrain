import torch
import triton
import torch.distributed as dist
from einops import rearrange
from typing import Optional, Tuple
from fla.ops.utils import chunk_local_cumsum
from fla.ops.common.chunk_h import chunk_bwd_dh_fn, chunk_fwd_h_fn # 迁移接口变化
from fla.utils import contiguous 
from fla.ops.gla.chunk import (  # 迁移接口变化
    # chunk_gla_fwd_intra_gk,
    # chunk_gla_fwd_o_gk,
    chunk_fwd_intra_gated_gk_fn,
    chunk_fwd_o_gated_gk_fn,
    chunk_gla_bwd_dv_fn,
    chunk_gla_bwd_dA_fn,
    chunk_gla_bwd_dqk_intra_fn,
    chunk_gla_bwd_dqkg_fn,
    # prepare_varlen_inputs,
)
from megatron.core.parallel_state import (
    get_context_parallel_group,
    get_context_parallel_rank,
    get_context_parallel_world_size,
)

#orignal implementation assumes that the input is not in head_first format
#we adjust the implementation to support head_first format
# TODO: modefiy h, ht format to be in head_first format
def all_gather_fwd(h, ht, g_cumsum, BT):
    rank = get_context_parallel_rank()
    world_size = get_context_parallel_world_size()
    cp_group = get_context_parallel_group()
    # no extra state for first state
    # if rank == 0:
    #     return h.clone(), ht.clone()

    g_cumsum_fp32 = g_cumsum.to(torch.float32).clone()

    B, H, D, _ = ht.shape
    states_tensor = torch.empty((B, H, D, D, world_size), dtype=torch.torch.float32).to(ht)
    state_list = [chunk.contiguous() for chunk in torch.chunk(states_tensor, chunks=world_size, dim=-1)]
    dist.all_gather(tensor_list=state_list, tensor=ht.clone().contiguous(), group=cp_group)

    g_tmp = rearrange(g_cumsum_fp32, 'b h (l c) d -> b l c h d', c=BT)
    current_factor = torch.exp(g_tmp.cumsum(dim=1)[:, :, -1]) # b NT h d
    factor_tensor = torch.empty((B, H, D, 1, world_size), dtype=torch.float32).to(g_cumsum_fp32)
    factor_list = [chunk.contiguous() for chunk in torch.chunk(factor_tensor, chunks=world_size, dim=-1)]
    dist.all_gather(tensor_list=factor_list, tensor=current_factor[:, -1].clone().contiguous(), group=cp_group)

    # Prefix Sum for all states
    # rank > 0
    tmp = torch.zeros((B, H, D, D, 1), dtype=torch.float32).to(g_cumsum_fp32)
    for state, factor in zip(state_list[:rank], factor_list[:rank]):
        state = state.to(torch.float32)
        tmp = tmp * factor + state
    last_state = tmp.squeeze(-1) # b h d d

    h_fp32 = h.to(torch.float32).clone() # b h NT d d
    h_fp32[:, 0, :, :, :] = h_fp32[:, 0, :, :, :] + last_state
    #[b, nt - 1, h, d, d] = [b, nt - 1, h, d, d] + [b, 1, h, d, d] * [b, nt - 1, h, d, 1]
    h_fp32[:, 1:, :, :, :] = h_fp32[:, 1:, :, :, :] + last_state.unsqueeze(1) * current_factor[:, :-1].unsqueeze(-1)
    ht_fp32 = ht.to(torch.float32) + last_state * current_factor[:, -1].unsqueeze(-1)
    
    # [b, h, d, d] + [b, h, d, d]
    # h_fp32[:, :, 0, :, :] = h_fp32[:,  :, 0, :, :] + last_state
    # # [b, h, nt -1, d, d] + [b, h, 1, d, d] * [b, h, nt - 1, d, 1]
    # h_fp32[:, :, 1:, :, :] = h_fp32[:, :, 1:, :, :] + last_state.unsqueeze(2) * current_factor[:, :-1].unsqueeze(-1).permute((0, 2, 1, 3, 4))
    # # [b, h, d, d] = [b, h, d, d] + [b, h, d, d] * [b, h, d, 1]
    # ht_fp32 = ht.to(torch.float32) + last_state * current_factor[:, -1].unsqueeze(-1)


    return h_fp32.to(h), ht_fp32.to(ht)

def all_gather_bwd(dh, dh0, g_cumsum, BT):
    rank = get_context_parallel_rank()
    world_size = get_context_parallel_world_size()
    cp_group = get_context_parallel_group()

    # if rank == (world_size - 1):
    #     return dh.clone(), dh0.clone()

    g_cumsum_fp32 = g_cumsum.to(torch.float32).clone()

    B, H, D, _ = dh0.shape
    states_tensor = torch.empty((B, H, D, D, world_size), dtype=torch.float32).to(dh0)
    state_list = [chunk.contiguous() for chunk in torch.chunk(states_tensor, chunks=world_size, dim=-1)]
    dist.all_gather(tensor_list=state_list, tensor=dh0.clone().contiguous(), group=cp_group)

    g_tmp = rearrange(g_cumsum_fp32, 'b h (l c) d -> b l c h d', c=BT)
    current_factor = torch.exp(g_tmp.flip(dims=(1,)).cumsum(dim=1)[:, :, -1]).flip(dims=(1,)) # [b, nt, h, d]
    factor_tensor = torch.empty((B, H, D, 1, world_size), dtype=torch.float32).to(g_cumsum_fp32)
    factor_list = [chunk.contiguous() for chunk in torch.chunk(factor_tensor, chunks=world_size, dim=-1)]
    dist.all_gather(tensor_list=factor_list, tensor=current_factor[:, 0].clone().contiguous(), group=cp_group)

    # rank > 0

    tmp = torch.zeros((B, H, D, D, 1), dtype=torch.float32).to(g_cumsum_fp32)
    for state, factor in zip(list(reversed(state_list))[:world_size - rank - 1], list(reversed(factor_list))[:world_size - rank - 1]):
        state = state.to(torch.float32)
        tmp = tmp * factor + state

    last_state = tmp.squeeze(-1) # b h d d

    dh_fp32 = dh.to(torch.float32).clone()
    dh_fp32[:, -1, :, :, :] = dh_fp32[:, -1, :, :, :] + last_state
    dh_fp32[:, :-1, :, :, :] = dh_fp32[:, :-1, :, :, :] + last_state.unsqueeze(1) * current_factor[:,1:].unsqueeze(-1)
    dh0_fp32 = dh0.to(torch.float32) + last_state * current_factor[:, 0].unsqueeze(-1)


    # dh_fp32[:, :, -1, :, :] = dh_fp32[:, :, -1, :, :] + last_state
    # dh_fp32[:, :, :-1, :, :] = dh_fp32[:, :, :-1, :, :] + last_state.unsqueeze(2) * current_factor[:,1:].unsqueeze(-1).permute((0, 2, 1, 3, 4))
    # dh0_fp32 = dh0.to(torch.float32) + last_state * current_factor[:, 0].unsqueeze(-1)


    return dh_fp32.to(dh), dh0_fp32.to(dh0)


def chunk_gla_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_cumsum: Optional[torch.Tensor],
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    offsets: Optional[torch.LongTensor] = None,
    indices: Optional[torch.LongTensor] = None,
    head_first: bool = True,
    chunk_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    T = q.shape[2] if head_first else q.shape[1]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    if g_cumsum is None:
        g_cumsum = chunk_local_cumsum(g, BT) #offsets=offsets, head_first=head_first)

    h, ht = chunk_fwd_h_fn(
        k=k,
        v=v,
        g=None,
        gk=g_cumsum,
        gv=None,
        h0=None, # here the h0 is computed independently
        output_final_state=output_final_state,
        states_in_fp32=False,
        # offsets=offsets,
        # indices=indices,    
        # head_first=head_first,
        BT=BT
    )

    # [b, h, nt*d, d] -> [b, h, nt, d, d]
    h = rearrange(h, 'b h (l c) d -> b l h c d', l = (T + BT - 1) // BT).contiguous()
    h, ht = all_gather_fwd(h, ht, g_cumsum, BT)
    
    #[b, h, nt, d, d] -> [b, h, nt*d, d]
    h = rearrange(h, 'b l h c d -> b h (l c) d' ).contiguous()

    # if dist.get_rank() == 0:
    #     import pdb
    #     pdb.set_trace()
    # dist.barrier()

    # the intra A is kept in fp32
    # the computation has very marginal effect on the entire throughput
    A = chunk_fwd_intra_gated_gk_fn(
        q=q,
        k=k,
        g=g_cumsum,
        scale=scale,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT
    )
    o = chunk_fwd_o_gated_gk_fn(
        q=q,
        v=v,
        g_cumsum=g_cumsum,
        A=A,
        h=h,
        scale=scale,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT
    )
    return g_cumsum, A, h, ht, o


def chunk_gla_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    g_cumsum: Optional[torch.Tensor],
    scale: float,
    initial_state: torch.Tensor,
    h: torch.Tensor,
    A: torch.Tensor,
    do: torch.Tensor,
    dht: torch.Tensor,
    offsets: Optional[torch.LongTensor] = None,
    indices: Optional[torch.LongTensor] = None,
    head_first: bool = True,
    chunk_size: int = 64
):
    T = q.shape[2] if head_first else q.shape[1]
    BT = min(chunk_size, max(16, triton.next_power_of_2(T)))
    if g_cumsum is None:
        g_cumsum = chunk_local_cumsum(g, BT) #  offsets=offsets, head_first=head_first)

    if h is None:
        h, _ = chunk_fwd_h_fn(
            k=k,
            v=v,
            g=None,
            gk=g_cumsum,
            gv=None,
            h0=initial_state,
            output_final_state=False,
            # offsets=offsets,
            # indices=indices,
            # head_first=head_first,
            BT=BT,
            states_in_fp32=True
        )
    dh, dh0 = chunk_bwd_dh_fn(
        q=q,
        k=k,
        v=v,
        g=None,
        gk=g_cumsum,
        gv=None,
        do=do,
        h0=initial_state,
        dht=None, # we make it up at allgather step
        scale=scale,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT,
        states_in_fp32=True
    )

   
    dh = rearrange(dh, 'b h (l c) d -> b l h c d', l = (T + BT - 1) // BT)
    dh, dh0 = all_gather_bwd(dh, dh0, g_cumsum, BT)

    dh = rearrange(dh, 'b l h c d -> b h (l c) d')
    dv = chunk_gla_bwd_dv_fn(
        k=k,
        g_cumsum=g_cumsum,
        A=A,
        do=do,
        dh=dh,
        scale=scale,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT
    )

    # dq dk in fp32
    dA = chunk_gla_bwd_dA_fn(
        v=v,
        do=do,
        scale=scale,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT
    )
    dq, dk = chunk_gla_bwd_dqk_intra_fn(
        q=q,
        k=k,
        g_cumsum=g_cumsum,
        dA=dA,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT
    )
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
        scale=scale,
        # offsets=offsets,
        # indices=indices,
        # head_first=head_first,
        BT=BT
    )
    return dq, dk, dv, dg, dh0

class ChunkGLAFunction(torch.autograd.Function):

    @staticmethod
    @contiguous
    def forward(
        ctx,
        q,
        k,
        v,
        g,
        scale,
        initial_state,
        output_final_state,
        offsets,
        head_first
    ):
        T = q.shape[2] if head_first else q.shape[1]
        chunk_size = min(64, max(16, triton.next_power_of_2(T)))
        
        K = q.shape[-1]

        # 2-d indices denoting the offsets of chunks in each sequence
        # for example, if the passed `offsets` is [0, 100, 356] and `chunk_size` is 64,
        # then there are 2 and 4 chunks in the 1st and 2nd sequences respectively, and `indices` will be
        # [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [1, 3]]
        # indices = prepare_varlen_inputs(offsets, chunk_size) if offsets is not None else None
        g_cumsum, A, h, ht, o = chunk_gla_fwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_cumsum=None,
            scale=scale,
            initial_state=initial_state,
            output_final_state=output_final_state,
            # offsets=offsets,
            # indices=indices,
            # head_first=head_first,
            chunk_size=chunk_size
        )
        # recompute g_cumsum in bwd pass
        if g.dtype != torch.float:
            g_cumsum = None
        else:
            g = None
        # h = rearrange(h, 'b h (l dk) dv -> b h l dk dv', l = (T + chunk_size - 1) // chunk_size)
        ctx.save_for_backward(q, k, v, g, g_cumsum, h[:, :, :K,  :].clone().detach(), A)
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        # ctx.offsets = offsets
        # ctx.indices = indices
        # ctx.head_first = head_first
        return o, ht

    @staticmethod
    @contiguous
    def backward(ctx, do, dht):
        q, k, v, g, g_cumsum, initial_state, A = ctx.saved_tensors
        # chunk_size, scale, offsets, indices, head_first = ctx.chunk_size, ctx.scale, ctx.offsets, ctx.indices, ctx.head_first
        chunk_size, scale = ctx.chunk_size, ctx.scale
        dq, dk, dv, dg, dh0 = chunk_gla_bwd(
            q=q,
            k=k,
            v=v,
            g=g,
            g_cumsum=g_cumsum,
            scale=scale,
            h=None,
            A=A,
            initial_state=initial_state,
            do=do,
            dht=dht,
            # offsets=offsets,
            # indices=indices,
            # head_first=head_first,
            chunk_size=chunk_size
        )

        return dq.to(q), dk.to(k), dv.to(v), dg, None, None, None, None, None


def chunk_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: Optional[int] = None,
    initial_state: torch.Tensor = None,
    output_final_state: bool = False,
    offsets: Optional[torch.LongTensor] = None,
    head_first: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""
    Args:
        q (torch.Tensor):
            queries of shape `[B, H, T, K]` if `head_first=True` else `[B, T, H, K]`.
        k (torch.Tensor):
            keys of shape `[B, H, T, K]` if `head_first=True` else `[B, T, H, K]`.
        v (torch.Tensor):
            values of shape `[B, H, T, V]` if `head_first=True` else `[B, T, H, V]`.
        g (torch.Tensor):
            Forget gates of shape `[B, H, T, K]` if `head_first=True` else `[B, T, H, K]` applied to keys.
        scale (Optional[int]):
            Scale factor for the attention scores.
            If not provided, it will default to `1 / sqrt(K)`. Default: `None`.
        initial_state (Optional[torch.Tensor]):
            Initial state of shape `[N, H, K, V]` for `N` input sequences.
            For equal-length input sequences, `N` equals the batch size `B`.
            Default: `None`.
        output_final_state (Optional[bool]):
            Whether to output the final state of shape `[N, H, K, V]`. Default: `False`.
        offsets (Optional[torch.LongTensor]):
            Offsets of shape `[N+1]` defining the bos/eos positions of `N` variable-length sequences in the batch.
            For example,
            if `offsets` is `[0, 1, 3, 6, 10, 15]`, there are `N=5` sequences with lengths 1, 2, 3, 4 and 5 respectively.
            If provided, the inputs are concatenated and the batch size `B` is expected to be 1.
            Default: `None`.
        head_first (Optional[bool]):
            Whether the inputs are in the head-first format, which is not supported for variable-length inputs.
            Default: `True`.

    Returns:
        o (torch.Tensor):
            Outputs of shape `[B, H, T, V]` if `head_first=True` else `[B, T, H, V]`.
        final_state (torch.Tensor):
            Final state of shape `[N, H, K, V]` if `output_final_state=True` else `None`.

    Examples::
        >>> import torch
        >>> import torch.nn.functional as F
        >>> from einops import rearrange
        >>> from fla.ops.gla import chunk_gla
        # inputs with equal lengths
        >>> B, T, H, K, V = 4, 2048, 4, 512, 512
        >>> q = torch.randn(B, T, H, K, device='cuda')
        >>> k = torch.randn(B, T, H, K, device='cuda')
        >>> v = torch.randn(B, T, H, V, device='cuda')
        >>> g = F.logsigmoid(torch.randn(B, T, H, K, device='cuda'))
        >>> h0 = torch.randn(B, H, K, V, device='cuda')
        >>> o, ht = chunk_gla(q, k, v, g,
                              initial_state=h0,
                              output_final_state=True,
                              head_first=False)
        # for variable-length inputs, the batch size `B` is expected to be 1 and `offsets` is required
        >>> q, k, v, g = map(lambda x: rearrange(x, 'b t h d -> 1 (b t) h d'), (q, k, v, g))
        # for a batch with 4 sequences, offsets with 5 start/end positions are expected
        >>> offsets = q.new_tensor([0, 2048, 4096, 6144, 8192], dtype=torch.long)
        >>> o_var, ht_var = chunk_gla(q, k, v, g,
                                      initial_state=h0,
                                      output_final_state=True,
                                      offsets=offsets,
                                      head_first=False)
        >>> assert o.allclose(o_var.view(o.shape))
        >>> assert ht.allclose(ht_var)
    """
    if offsets is not None:
        if q.shape[0] != 1:
            raise ValueError(f"The batch size is expected to be 1 rather than {q.shape[0]} when using `offsets`."
                             f"Please flatten variable-length inputs before processing.")
        if head_first:
            raise RuntimeError("Sequences with variable lengths are not supported for head-first mode")
        if initial_state is not None and initial_state.shape[0] != len(offsets) - 1:
            raise ValueError(f"The number of initial states is expected to be equal to the number of input sequences, "
                             f"i.e., {len(offsets) - 1} rather than {initial_state.shape[0]}.")
    if scale is None:
        scale = q.shape[-1] ** -0.5
    o, final_state = ChunkGLAFunction.apply(q, k, v, g, scale, initial_state, output_final_state, offsets, head_first)
    return o, final_state

def lasp2_gla(q, k, v, g, scale = None):
    output, final_states = chunk_gla(
        q=q,
        k=k,
        v=v,
        g=g,
        initial_state=None,
        output_final_state=True,
        head_first=True,
        scale=scale,
    )

    return output