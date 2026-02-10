# Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
""" Helpers for converting a dense model to a MoE model in runtime """
import re
from typing import Tuple, Optional, Any, Callable
from megatron.core import mpu
from megatron.training import get_args
from megatron.core import parallel_state
DEBUG=True
def _debug_rank_0(msg : str, print_rank : int = 0) :
    import os
    rank = int(os.environ['LOCAL_RANK'])
    if DEBUG and rank == print_rank :
        print(msg, flush=True)
def _get_keys_endswith(model, suffix):
    """
    Retrieve keys from the model that end with a specified suffix.
    """
    return [k for k in model if k.endswith(suffix)]

def _get_layer_offset() -> int :
    """
        get layer offset in current rank, decide whether the mlp layer is dense or not 
        reference transformer_layer.py
    """
    args = get_args()
    pipeline_rank = parallel_state.get_pipeline_model_parallel_rank()

    num_layers_per_pipeline_rank = (
        args.num_layers // parallel_state.get_pipeline_model_parallel_world_size()
    )

    if parallel_state.get_virtual_pipeline_model_parallel_world_size() is not None:
        vp_rank = parallel_state.get_virtual_pipeline_model_parallel_rank()
        vp_size = parallel_state.get_virtual_pipeline_model_parallel_world_size()

        total_num_layers = args.num_layers
        num_layers_per_virtual_rank = num_layers_per_pipeline_rank // vp_size
        total_virtual_chunks = total_num_layers // vp_size
        offset = vp_rank * total_virtual_chunks + (pipeline_rank * num_layers_per_virtual_rank)

    else:
        # Each stage gets a contiguous set of layers.
        if parallel_state.get_pipeline_model_parallel_world_size() > 1:
                # offset = pipeline_rank * num_layers_per_pipeline_rank
            if args.pipline_num_layers_list is not None:
                #offset = sum(args.pipline_num_layers_list[:mpu.get_pipeline_model_parallel_rank()])
                offset = sum(args.pipline_num_layers_list[:parallel_state.get_pipeline_model_parallel_rank()])
            else:
                offset = pipeline_rank * num_layers_per_pipeline_rank
        else:
            offset = 0

    return offset


def _skip_dense_layer_filter(filter_func : Callable[[int], bool]) -> Callable[[list], list] :
    """
        return a function that filter the dense layers at the begining of transformer block 
        
        note this test is passed only when _get_layer_offset()  return value is 0
        >>> skip_first_three = lambda x: x < 3 
        >>> skip_eight_and_ten = lambda x: x == 8 or x == 10
        >>> skip_both = lambda x : skip_first_three(x) or skip_eight_and_ten(x)
        >>> skip_func = _skip_dense_layer_filter(lambda x: x < 3)
        >>> keys = ["decoder.layers.0.mlp", "modules.decoder.layers.2.layer_norm", "decoder.layers.3.mlp.experts", "abcf"]
        >>> skip_func(keys)
        ['decoder.layers.3.mlp.experts']
        >>> keys = ["decoder.layers.{}.mlp".format(i) for i in range(10)]
        >>> skip_func = _skip_dense_layer_filter(skip_both)
        >>> skip_func(keys)
        ['decoder.layers.3.mlp', 'decoder.layers.4.mlp', 'decoder.layers.5.mlp', 'decoder.layers.6.mlp', 'decoder.layers.7.mlp', 'decoder.layers.9.mlp']
    """

    layer_pattern = re.compile(r"decoder\.layers\.(\d+)\.*")
    def skip_dense(keys : list) -> list :
        new_keys = []
        for key in keys :
            match_res = layer_pattern.match(key)
            if match_res is None :
                continue
            try :
                layer_number = int(match_res.group(1)) + _get_layer_offset()
            except IndexError :
                layer_number = -1
            # we will skip dense layers when filter_func return True
            if filter_func(layer_number) :
                continue
            new_keys.append(key)
        return new_keys
    return skip_dense

def _get_scaling_factor(num_experts : int,
                        num_shared_experts : int,
                        num_topk : int,
                        num_virtual_group : int = 1) :
    """
        from the paper 
        Upcycling Large Language Models into Mixture of Experts(https://arxiv.org/abs/2410.07524)
        get scaling factor when upcycling dense model to moe model,
        we don't apply the fine-grained experts, so the default value of num_virtual_group = 1
        we should take num_shared_experts into account, which causes the formula to differ from the orignal paper

        # >>> _get_scaling_factor(8, 4, 2)
        # 2.0
        # >>> _get_scaling_factor(12, 1, 2)
        # 1.912931182772389
    """
    # routed_factor = (num_experts * (num_virtual_group ** 2) / num_topk) 
    routed_factor = num_topk / (num_experts * (num_virtual_group**2)) 
    shared_factor = num_shared_experts
    scaling_factor = (1 / (shared_factor + routed_factor)) ** (1 / 3)
    return scaling_factor
def _get_first_moe_layer_idx(skip_list : list) -> int :
    """
        the mex of the sorted list is the first moe layer index 

        >>> _get_first_moe_layer_idx([0, 1, 2, 4])
        3
        >>> _get_first_moe_layer_idx([0, 1, 2, 3])
        4
    """
    for i in range(len(skip_list)) :
        if skip_list[i] != i :
            return i
    return len(skip_list) + 1
def _get_moe_config() :
    args = get_args()
    assert args.num_experts is not None, "num_experts cannot be None when upcycling to MoE model"
    num_experts = args.num_experts
    num_shared_experts =args.num_shared_experts if args.num_shared_experts is not None else 0
    moe_router_topk = args.moe_router_topk if args.moe_router_topk is not None else 2
    return num_experts, num_shared_experts, moe_router_topk
def _covert_to_moe_state_dict(state_dict, moe_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function takes the state dictionary of a dense model and modifies it to fit the
    structure required by a Mixture of Experts model. It handles the necessary
    transformations for weights and biases specific to the MoE architecture.

    Args:
        state_dict (dict): The dense model's state_dict.
        moe_model (nn.Module): The MoE model instance from which to get the submodule
                               and state_dict, must be a model without FP16 and/or
                               DDP wrapper.

    Returns:
        dict: The converted MoE model state_dict, ready for use in the MoE architecture.
    """

    args = get_args()
    # num_skip = int(args.first_k_dense_replace) if args.first_k_dense_replace is not None else 0
    # skip_list = args.dense_layers if args.dense_layers is not None else []
    skip_list = moe_model.config.dense_layers
    assert skip_list is not None, "dense layers should be set in the model config"
    skip_list = [i - 1 for i in skip_list]
    # first_moe_layer_idx = _get_first_moe_layer_idx(skip_list)
    first_moe_layer_idx = 5     # very tricky, we need to set the first_moe_layer_idx to 5
    mlp = moe_model.get_submodule('decoder.layers.{}.mlp'.format(first_moe_layer_idx))

    moe_state_dict = moe_model.state_dict()
    new_state_dict = state_dict

    mlp_lm_weight_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.layer_norm_weight')
    mlp_lm_bias_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.layer_norm_bias')
    mlp_fc1_weight_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.weight')
    mlp_fc2_weight_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc2.weight')
    mlp_fc1_bias_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1.bias')
    mlp_fc2_bias_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc2.bias')
    mlp_fc1_extra_state_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc1._extra_state')
    mlp_fc2_extra_state_keys = _get_keys_endswith(new_state_dict, 'mlp.linear_fc2._extra_state')

        

    #skip dense layers
    filter_pred = lambda x : x in skip_list
    filter_func = _skip_dense_layer_filter(filter_pred)    
    mlp_lm_weight_keys = filter_func(mlp_lm_weight_keys)
    mlp_lm_bias_keys =  filter_func(mlp_lm_bias_keys)
    mlp_fc1_weight_keys = filter_func(mlp_fc1_weight_keys)
    mlp_fc2_weight_keys = filter_func(mlp_fc2_weight_keys)
    mlp_fc1_bias_keys = filter_func(mlp_fc1_bias_keys)
    mlp_fc2_bias_keys = filter_func(mlp_fc2_bias_keys)
    mlp_fc1_extra_state_keys = filter_func(mlp_fc1_extra_state_keys)
    mlp_fc2_extra_state_keys = filter_func(mlp_fc2_extra_state_keys)


    num_experts, num_shared_experts, num_topk = _get_moe_config()

    scaling_factor = _get_scaling_factor(num_experts, num_shared_experts, num_topk)
        
    for key in mlp_lm_weight_keys:
        params = new_state_dict.pop(key)
        new_key = key.replace('mlp.linear_fc1.layer_norm_weight', 'pre_mlp_layernorm.weight')
        new_state_dict[new_key] = params

    for key in mlp_lm_bias_keys:
        params = new_state_dict.pop(key)
        new_key = key.replace('mlp.linear_fc1.layer_norm_bias', 'pre_mlp_layernorm.bias')
        new_state_dict[new_key] = params

    for mlp_weight_key in mlp_fc1_weight_keys:
        router_key = mlp_weight_key.replace('mlp.linear_fc1.weight', 'mlp.router.weight')
        new_state_dict[router_key] = moe_state_dict[router_key].data.data.clone()

    # add shared experts weights
    # TODO: only add fc1 fc2 weight now, likely to add bias and extra states in the future
    for mlp_weight_key in mlp_fc1_weight_keys :
        params = new_state_dict[mlp_weight_key]
        shared_mlp_weight_key = mlp_weight_key.replace('mlp.linear_fc1.weight', 'mlp.shared_experts.linear_fc1.weight')
        new_state_dict[shared_mlp_weight_key] = scaling_factor * params
    
    for mlp_weight_key in mlp_fc2_weight_keys :
        params = new_state_dict[mlp_weight_key]
        shared_mlp_weight_key = mlp_weight_key.replace('mlp.linear_fc2.weight', 'mlp.shared_experts.linear_fc2.weight')
        new_state_dict[shared_mlp_weight_key] = scaling_factor * params
    
    use_te_grouped_gemm = 'decoder.layers.{}.mlp.experts.linear_fc1.weight0'.format(first_moe_layer_idx) in moe_state_dict

    if mlp.config.moe_grouped_gemm and use_te_grouped_gemm:
        for mlp_weight_key in mlp_fc1_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            for expert_i in range(mlp.num_local_experts):
                new_key = mlp_weight_key.replace(
                    'mlp.linear_fc1.weight', f'mlp.experts.linear_fc1.weight{expert_i}'
                )
                new_state_dict[new_key] = scaling_factor * weight_tensor.clone()

        for mlp_weight_key in mlp_fc2_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            for expert_i in range(mlp.num_local_experts):
                new_key = mlp_weight_key.replace(
                    'mlp.linear_fc2.weight', f'mlp.experts.linear_fc2.weight{expert_i}'
                )
                new_state_dict[new_key] = scaling_factor * weight_tensor.clone()

        for extra_state_key in mlp_fc1_extra_state_keys:
            new_state_dict.pop(extra_state_key)
            new_key = extra_state_key.replace(
                'mlp.linear_fc1._extra_state', 'mlp.experts.linear_fc1._extra_state'
            )
            new_state_dict[new_key] = None

        for extra_state_key in mlp_fc2_extra_state_keys:
            new_state_dict.pop(extra_state_key)
            new_key = extra_state_key.replace(
                'mlp.linear_fc2._extra_state', 'mlp.experts.linear_fc2._extra_state'
            )
            new_state_dict[new_key] = None

    elif mlp.config.moe_grouped_gemm:
        for mlp_weight_key in mlp_fc1_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            shape = weight_tensor.shape
            weight_tensor = weight_tensor.repeat(mlp.num_local_experts, 1, 1)
            weight_tensor = weight_tensor.permute(0, 2, 1).reshape(
                shape[1], mlp.num_local_experts * shape[0]
            )
            new_key = mlp_weight_key.replace('mlp.linear_fc1.weight', 'mlp.experts.weight1')
            new_state_dict[new_key] = scaling_factor * weight_tensor

        for mlp_weight_key in mlp_fc2_weight_keys:
            weight_tensor = new_state_dict.pop(mlp_weight_key)
            shape = weight_tensor.shape
            weight_tensor = weight_tensor.repeat(mlp.num_local_experts, 1, 1)
            weight_tensor = weight_tensor.permute(0, 2, 1).reshape(
                mlp.num_local_experts * shape[1], shape[0]
            )
            new_key = mlp_weight_key.replace('mlp.linear_fc2.weight', 'mlp.experts.weight2')
            new_state_dict[new_key] = scaling_factor * weight_tensor

    else:

        def covert_to_experts(keys):
            for key in keys:
                params = new_state_dict.pop(key)
                new_key_format_str = key.replace('mlp', 'mlp.experts.local_experts.{}')
                for expert_i in range(mlp.num_local_experts):
                    new_key = new_key_format_str.format(expert_i)
                    if hasattr(params, 'clone'):
                        new_state_dict[new_key] = scaling_factor * params.clone()
                    else:
                        # set extra_state to None for now
                        new_state_dict[new_key] = None

        covert_to_experts(mlp_fc1_weight_keys)
        covert_to_experts(mlp_fc2_weight_keys)
        covert_to_experts(mlp_fc1_bias_keys)
        covert_to_experts(mlp_fc2_bias_keys)
        covert_to_experts(mlp_fc1_extra_state_keys)
        covert_to_experts(mlp_fc2_extra_state_keys)

    return new_state_dict


def upcycle_state_dict(moe_model, dense_model):
    """
    Convert a dense model's state_dict to a MoE model's state_dict.

    This function facilitates the conversion of the state_dict from a dense model to
    a MoE model, ensuring that the parameters are correctly mapped for each model.

    Args:
        moe_model (nn.Module): The MoE model, must be a model without FP16 and/or DDP wrapper.
        dense_model (nn.Module): The dense model instance.

    Returns:
        dict: A dictionary containing the converted state_dict for the MoE model.
    """

    state_dict = {}
    if len(moe_model) == 1:
        assert len(dense_model) == 1
        state_dict['model'] = _covert_to_moe_state_dict(dense_model[0].state_dict(), moe_model[0])
    else:
        assert len(moe_model) == len(dense_model)
        for i in range(len(moe_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            state_dict['model%d' % i] = _covert_to_moe_state_dict(
                dense_model[i].state_dict(), moe_model[i]
            )
    return state_dict


def load_and_upcycle_model(
    load_dense_ckpt_func, moe_model, dense_model, strict=True, load_args=(), load_kwargs={}
):
    """
    Load a dense model checkpoint and convert it to a MoE model.

    This function loads a checkpoint for a dense model and converts it to the MoE model format,
    allowing for the integration of the dense model's parameters into the MoE architecture.

    Args:
        load_dense_ckpt_func (callable): The function to load the dense model checkpoint.
        moe_model (nn.Module): The MoE model instance.
        dense_model (nn.Module): The dense model instance.
        strict (bool): Whether to strictly load the state dictionary (default is True).
        load_args (tuple): Positional arguments to pass to the loading function.
        load_kwargs (dict): Keyword arguments to pass to the loading function.
    """
    args = get_args()
    num_experts = args.num_experts
    args.num_experts = None
    expert_model_parallel_size = args.expert_model_parallel_size
    args.expert_model_parallel_size = 1
    # breakpoint()
    iteration, num_floating_point_operations_so_far = load_dense_ckpt_func(
        *load_args, **load_kwargs
    )
    args.num_experts = num_experts
    args.expert_model_parallel_size = expert_model_parallel_size
    state_dict = upcycle_state_dict(moe_model, dense_model)

    if len(moe_model) == 1:
        moe_model[0].load_state_dict(state_dict['model'], strict=strict)
    else:
        for i in range(len(moe_model)):
            mpu.set_virtual_pipeline_model_parallel_rank(i)
            moe_model[i].load_state_dict(state_dict['model%d' % i], strict=strict)

    return iteration, num_floating_point_operations_so_far
