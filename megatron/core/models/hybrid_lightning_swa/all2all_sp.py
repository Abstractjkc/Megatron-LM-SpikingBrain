from typing import Optional
import torch
import torch.distributed as dist
from torch.nn import functional as F
from fla.ops.gla import chunk_gla, fused_chunk_gla, fused_recurrent_gla

from flash_attn.flash_attn_interface import _flash_attn_forward
from flash_attn.flash_attn_interface import _flash_attn_backward
from flash_attn.flash_attn_interface import flash_attn_func

def _all_to_all(input_, world_size, group, scatter_dim, gather_dim):
    input_list = [t.contiguous() for t in torch.tensor_split(input_, world_size, scatter_dim)]
    output_list = [torch.empty_like(input_list[0]) for _ in range(world_size)]
    dist.all_to_all(output_list, input_list, group=group)
    return torch.cat(output_list, dim=gather_dim).contiguous()


def _all_to_all_single(
    input_, seq_world_size, group, scatter_dim, gather_dim
):
    inp_shape = list(input_.shape)
    inp_shape[scatter_dim] = inp_shape[scatter_dim] // seq_world_size
    if scatter_dim < 2:
        input_t = input_.reshape([seq_world_size, inp_shape[scatter_dim]] + inp_shape[scatter_dim + 1 :]).contiguous()
    else:
        input_t = (
            input_.reshape([-1, seq_world_size, inp_shape[scatter_dim]] + inp_shape[scatter_dim + 1 :])
            .transpose(0, 1)
            .contiguous()
        )

    output = torch.empty_like(input_t)
    dist.all_to_all_single(output, input_t, group=group)

    if scatter_dim < 2:
        output = output.transpose(0, 1).contiguous()

    return output.reshape(
        inp_shape[:gather_dim]
        + [
            inp_shape[gather_dim] * seq_world_size,
        ]
        + inp_shape[gather_dim + 1 :]
    ).contiguous()



class _AllToAll(torch.autograd.Function):
    """All-to-all communication.

    Args:
        input_: input matrix
        process_group: communication group
        scatter_dim: scatter dimension
        gather_dim: gather dimension
    """

    @staticmethod
    def forward(ctx, input_, process_group, scatter_dim, gather_dim):
        ctx.process_group = process_group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        world_size = dist.get_world_size(process_group)
        bsz = input_.shape[0]

        # using all_to_all_single when batch size is 1
        if bsz == 1:
            return _all_to_all_single(
                input_,
                world_size,
                process_group,
                scatter_dim,
                gather_dim,
            )
        else:
            return _all_to_all(
                input_,
                world_size,
                process_group,
                scatter_dim,
                gather_dim,
            )

    @staticmethod
    def backward(ctx, grad_output):
        process_group = ctx.process_group
        scatter_dim = ctx.gather_dim
        gather_dim = ctx.scatter_dim
        world_size = dist.get_world_size(process_group)
        bsz = grad_output.shape[0]

        if bsz == 1:
            return_grad = _all_to_all_single(
                grad_output,
                world_size,
                process_group,
                scatter_dim,
                gather_dim,
            )
        else:
            return_grad = _all_to_all(
                grad_output,
                world_size,
                process_group,
                scatter_dim,
                gather_dim,
            )

        return (return_grad, None, None, None)

def all_to_all_comm(input_, process_group=None, scatter_dim=2, gather_dim=1):
    return _AllToAll.apply(input_, process_group, scatter_dim, gather_dim)



def all2all_linear_attn(q : torch.Tensor,
                        k : torch.Tensor,
                        v : torch.Tensor,
                        gk : torch.Tensor,
                        num_heads : int,
                        sp_group ,
                        mode : str,
                        last_state = None,
                        use_cache : Optional[bool] = False,
                        scale : Optional[int] = None,
                        ) :
    # [b, h, l, d] -> [b, l, h, d]
    q, k, v, gk = [x.transpose(1, 2) for x in [q, k, v, gk]]
    q, k, v, gk = [F.pad(x, pad=(0,0,0,32-num_heads), value=0.) for x in [q, k, v, gk]]
    # [b, l, h, d] -> [b, l * cp, h / cp, d]
    q, k, v, gk = [
        all_to_all_comm(x, process_group=sp_group, scatter_dim=2, gather_dim=1)
        for x in [q, k, v, gk]
    ]
    # [b, l * cp, h / cp, d] -> [b, h / cp, l * cp, d]
    q, k, v, gk = [x.transpose(1, 2) for x in [q, k, v, gk]]

    recurrent_state = last_state['recurrent_state'] if last_state is not None else None
    if mode == 'fused_recurrent':
        o, recurrent_state = fused_recurrent_gla(q, k, v, gk, initial_state=recurrent_state, output_final_state=use_cache, scale=scale)
    elif mode == 'fused_chunk':
        o, recurrent_state = fused_chunk_gla(q, k, v, gk, initial_state=recurrent_state, output_final_state=use_cache, scale=scale)
    elif mode == 'chunk':
        o, recurrent_state = chunk_gla(q, k, v, gk, initial_state=recurrent_state, output_final_state=use_cache, scale=scale)
    else:
        raise NotImplementedError(f"Not supported mode `{mode}`.")
    
    o = o.transpose(1, 2)
    o = all_to_all_comm(o, process_group=sp_group, scatter_dim=1, gather_dim=2)
    o = o[:,:,:num_heads,:]
    o = o.transpose(1, 2)
    return o, recurrent_state


def all2all_attn(q : torch.Tensor,
            k : torch.Tensor,
            v : torch.Tensor,
            num_heads : int,
            sp_group ,
            dropout_p : float = 0.0,
            softmax_scale : Optional[float] = None,
            window_size   = (-1, -1),
            alibi_slopes = None,
            return_attn_probs : bool = False,
            deterministic : bool = False,
            ) :
    # [b, h, l, d] -> [b, l, h, d]
    q, k, v = [x.transpose(1, 2) for x in [q, k, v]]
    q, k, v = [F.pad(x, pad=(0,0,0,32-num_heads), value=0.) for x in [q, k, v]]
    # [b, l, h, d] -> [b, l * cp, h / cp, d]
    q, k, v  = [
        all_to_all_comm(x, process_group=sp_group, scatter_dim=2, gather_dim=1)
        for x in [q, k, v ]
    ]
    # [b, l * cp, h / cp, d] -> [b, h / cp, l * cp, d]
    q, k, v = [x.transpose(1, 2) for x in [q, k, v]]
    o = flash_attn_func(
        q, k, v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=window_size,
        return_attn_probs=return_attn_probs,
        deterministic=deterministic,
        alibi_slopes=alibi_slopes,
    )
    o = o.transpose(1, 2)
    o = all_to_all_comm(o, process_group=sp_group, scatter_dim=1, gather_dim=2)
    o = o[:,:,:num_heads,:]
    o = o.transpose(1, 2)
    return o

