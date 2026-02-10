import math

import torch
from torch import Tensor
from torch import nn
from torch.nn import functional as F
from megatron.core import InferenceParams, parallel_state, tensor_parallel
from megatron.core.fusions.fused_softmax import FusedScaleMaskSoftmax
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.utils import attention_mask_func
from megatron.core.utils import divide
from megatron.training import get_args
from megatron.core.models.common.embeddings.rotary_pos_embedding import apply_rotary_pos_emb
# from megatron.core.models.common.embeddings.rotary_pos_embedding_fuse import RotaryEmbedding as RotaryEmbedding_Fuse
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.parallel_state import (
    get_data_parallel_group,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_tensor_model_parallel_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_pipeline_model_parallel_rank,
    get_pipeline_model_parallel_world_size,
)
from fla.modules import ShortConvolution
from fla.modules.activations import swish
from fla.ops.gla import chunk_gla, fused_chunk_gla, fused_recurrent_gla
# from .norms import RMSNorm

# from megatron.core.transformer.custom_layers.norm import Norm

# from megatron.legacy.model import RMSNorm

from megatron.core.transformer.custom_layers.transformer_engine import TENorm
RMSNorm = TENorm
from .hybrid_lightning_swa_config import HybirdLightningTransformerConfig
from .all2all_sp import all2all_linear_attn, all2all_attn
# from .p2p_sp import p2p_serial_linear_attn
from .allgather_sp import lasp2_gla
from typing import Optional, Any, Tuple
SplitAlongDim = None
try:
    from einops import rearrange
except ImportError:
    rearrange = None

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)    



class HybridLightningAttention(MegatronModule) :
    def __init__(self,
                config: HybirdLightningTransformerConfig,  
                layer_number: int,
                attn_mask_type: AttnMaskType = AttnMaskType.padding,
                attention_type: str = "gla",
                # use_short_conv = False,
                # conv_size = 4,
                # conv_bias = False,
                norm_eps: float = 1e-5,
                gate_logit_normalizer: int = 16,
                gate_low_rank_dim: int = 16,
                ) :

        super().__init__(config=config)
        args = get_args()
        self.config = config
        self.layer_number = layer_number
        self.attn_mask_type = attn_mask_type
        self.attention_type = attention_type

        # For normal attention without groups, num_query_groups == num_attention_heads,
        # so these two will be the same
        # assert self.config.num_attention_heads == self.config.num_query_groups, "GLA only supports MHA"
        self.query_projection_size = self.config.kv_channels * self.config.num_attention_heads
        self.kv_projection_size = self.config.kv_channels * self.config.num_query_groups

        self.use_short_conv = self.config.use_short_conv
        self.conv_size = self.config.conv_size
        self.conv_bias = self.config.conv_bias
        
        # TODO: linear attn compute mode 
        self.mode  = self.config.mode

        self.cp_comm_type = self.config.cp_comm_type
        self.cp_groups = parallel_state.get_context_parallel_group()
        self.cp_global_ranks = parallel_state.get_context_parallel_global_ranks()
        self.args = get_args()
        # Per attention head and per partition values.
        world_size = parallel_state.get_tensor_model_parallel_world_size()
        self.hidden_size_per_attention_head = divide(
            self.query_projection_size, self.config.num_attention_heads
        )
        self.num_attention_heads_per_partition = divide(self.config.num_attention_heads, world_size)
        self.num_query_groups_per_partition = divide(self.config.num_query_groups, world_size)

        #TODO : fill in the rest of the code
        
        self.core_attn = None
        
        self.checkpoint_core_attention = self.config.recompute_granularity == 'selective'

        #TODO adjutst to GLA linear projection
        self.linear_proj = RowParallelLinear(
            self.query_projection_size,
            self.config.hidden_size,
            config=self.config,
            init_method=self.config.output_layer_init_method,
            bias=self.config.add_bias_linear,
            input_is_parallel=True,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name='proj',
        )

        self.linear_qkv = ColumnParallelLinear(
            self.config.hidden_size,
            self.query_projection_size + 2 * self.kv_projection_size,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.config.add_bias_linear or self.config.add_qkv_bias,
            skip_bias_add=False,
            is_expert=False,
            tp_comm_buffer_name='qkv',
        )

        self.output_gate = ColumnParallelLinear(
            self.config.hidden_size,
            self.query_projection_size,
            config=self.config,
            init_method=self.config.init_method,
            gather_output=False,
            bias=self.config.add_bias_linear,
            skip_bias_add=True,
            is_expert=False,
            tp_comm_buffer_name='output_gate',
        )
        # slope_tensor
        
        num_layers_per_pp = self.config.num_layers // get_pipeline_model_parallel_world_size()
        self.actual_layer_number = self.layer_number + get_pipeline_model_parallel_rank() * num_layers_per_pp

        slope_rate = HybridLightningAttention.build_slope_tensor(self.config.num_attention_heads)
        if self.config.num_layers <= 1:
            self.slope_rate = slope_rate * (1 + 1e-5)
        else:
            self.slope_rate = slope_rate * (1 - (self.actual_layer_number - 1) /
                                            (self.config.num_layers - 1) + 1e-5)
        #TODO: tp_rank
        self.tp_rank = get_tensor_model_parallel_rank()
        self.tp_slope = self.slope_rate[self.tp_rank * 
                                        self.num_attention_heads_per_partition:(self.tp_rank + 1) *
                                        self.num_attention_heads_per_partition].contiguous()

        self.feature_map = nn.ReLU()
        #TODO: import RMSNorm module  adjust hidden_size
        # self.g_norm = RMSNorm(config = self.config, hidden_size=self.hidden_size_per_attention_head, eps=self.config.norm_eps) 
        # self.g_norm = RMSNorm(self.query_projection_size, 
        #                       eps = self.config.layernorm_epsilon,
        #                     #   no_persist_layer_norm=not self.config.persist_layer_norm,
        #                       sequence_parallel= self.config.sequence_parallel,)
        #                     #   apply_layernorm_1p=args.apply_layernorm_1p)
        self.g_norm = TENorm(config, self.query_projection_size, config.layernorm_epsilon)
        if self.use_short_conv :
            self.conv_size = self.config.conv_size
            #TODO: ensure the hidden_size is correct
            self.q_conv1d = ShortConvolution(self.hidden_size_per_attention_head * self.num_attention_heads_per_partition, self.conv_size, self.conv_bias, activation='silu')
            self.k_conv1d = ShortConvolution(self.hidden_size_per_attention_head * self.num_query_groups_per_partition, self.conv_size, self.conv_bias, activation='silu')
            self.v_conv1d = ShortConvolution(self.hidden_size_per_attention_head * self.num_query_groups_per_partition,  self.conv_size, self.conv_bias, activation='silu')
        
        if self.config.sliding_window_size is not None :
            self.use_swa = True
            self.sliding_window = self.config.sliding_window_size
        else :
            self.use_swa = False
            self.sliding_window = None
        #TODO:initalize weights
        self.apply(self._initialize_weights)
        #TODO:add core attn impl

        # DEBUG
        if self.actual_layer_number in self.config.swa_layer_list :
            print(f"Layer {self.actual_layer_number} is a swa layer, sliding window size: {self.sliding_window}")
        else :
            print(f"Layer {self.actual_layer_number} is a lightning layer")

    def _initialize_weights(self, module: nn.Module):
        if getattr(module, "_is_hf_initialized", False):
            return
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=2 ** -2.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        module._is_hf_initialized = True

    def _checkpointed_attention_forward(
        self,
        query,
        key,
        value,
        attention_mask,
        rotary_pos_emb=None,
        attn_mask_type=None,
        packed_seq_params=None,
    ):
        """Forward method with selective activation checkpointing."""

        def custom_forward(*inputs):
            query = inputs[0]
            key = inputs[1]
            value = inputs[2]
            attention_mask = inputs[3]
            attn_mask_type = inputs[5]
            attn_mask_type = AttnMaskType(attn_mask_type.item())
            output_ = self.core_attention(
                query,
                key,
                value,
                attention_mask,
                attn_mask_type=attn_mask_type,
                packed_seq_params=packed_seq_params,
            )
            return output_

        if attn_mask_type is None:
            attn_mask_type = self.attn_mask_type
        attn_mask_type = torch.tensor([attn_mask_type.value], dtype=torch.int)
        hidden_states = tensor_parallel.checkpoint(
            custom_forward,
            False,
            query,
            key,
            value,
            attention_mask,
            rotary_pos_emb,
            attn_mask_type,
        )

        return hidden_states


    def _allocate_memory(self, inference_max_sequence_length, batch_size, dtype):
        """Allocate memory to store kv cache during inference."""

        return torch.empty(
            inference_max_sequence_length,
            batch_size,
            self.num_query_groups_per_partition,
            self.hidden_size_per_attention_head,
            dtype=dtype,
            device=torch.cuda.current_device(),
        )

    def _adjust_key_value_for_inference(self, inference_params, key, value, rotary_pos_emb):
        """
        Saves the generated key and value tensors to the end of the buffers in inference_params.
        Returns the full size keys and values from the provided inference_params, as well as
        adjusted rotary_pos_emb.

        Returns a tuple: (key, value, rotary_pos_emb)

        """
        attn_mask_type = self.attn_mask_type
        if inference_params is None:
            return key, value, rotary_pos_emb, attn_mask_type

        # =================================================
        # Pre-allocate memory for key-values for inference.
        # =================================================
        is_first_step = False
        if self.layer_number not in inference_params.key_value_memory_dict:
            inf_max_seq_length = inference_params.max_sequence_length
            inf_max_batch_size = inference_params.max_batch_size
            inference_key_memory = self._allocate_memory(
                inf_max_seq_length, inf_max_batch_size, key.dtype
            )
            inference_value_memory = self._allocate_memory(
                inf_max_seq_length, inf_max_batch_size, value.dtype
            )
            inference_params.key_value_memory_dict[self.layer_number] = (
                inference_key_memory,
                inference_value_memory,
            )
            is_first_step = True
        else:
            # Get the pre-allocated buffers for this layer
            inference_key_memory, inference_value_memory = inference_params.key_value_memory_dict[
                self.layer_number
            ]
            attn_mask_type = AttnMaskType.no_mask

        batch_start = inference_params.batch_size_offset
        batch_end = batch_start + key.size(1)
        assert batch_end <= inference_key_memory.size(1)
        sequence_start = inference_params.sequence_len_offset
        sequence_end = sequence_start + key.size(0)
        assert sequence_end <= inference_key_memory.size(0)
        # Copy key and values.
        inference_key_memory[sequence_start:sequence_end, batch_start:batch_end, ...] = key
        inference_value_memory[sequence_start:sequence_end, batch_start:batch_end, ...] = value
        key = inference_key_memory[:sequence_end, batch_start:batch_end, ...]
        value = inference_value_memory[:sequence_end, batch_start:batch_end, ...]

        # adjust the key rotary positional embedding
        if rotary_pos_emb is not None and self.args.use_rotary_emb_implement == 'apex':
            q_pos_emb, k_pos_emb = rotary_pos_emb
            # need to cross check this condition during inference
            # if not set_inference_key_value_memory:
            if not is_first_step:
                # In inference, we compute one token at a time.
                # Select the correct positional embedding
                # (only the last token in the sequence)
                q_pos_emb = q_pos_emb[sequence_end - 1 : sequence_end]
            else:
                # In the first forward pass of inference,
                # we use the entire provided prefix.
                # q_pos_emb here has the rope embeddings of the entire
                # prefix + to-be-generated output so
                # we slice to just the prefix.
                q_pos_emb = q_pos_emb[:sequence_end, :, :, :]
            k_pos_emb = k_pos_emb[:sequence_end, :, :, :]
            rotary_pos_emb = (q_pos_emb, k_pos_emb)

        return key, value, rotary_pos_emb, attn_mask_type

    def run_realtime_tests(self):
        """Performs a consistency check.

        This function makes sure that tensors across devices are the same during an experiment.
        This is often not guaranteed to be so because of silent hardware failures (eg, memory
        corruption loading a checkpoint, network traffic corruption encountered during data transmission).

        (TODO) In the future, more tensors should be checked across the training run and
        checked every X iterations. This is left for future work. Equality of tensors is probably not
        required; transmitting hashes is sufficient."""

        if self.config.qk_layernorm:
            # check that all tensor parallel and data parallel ranks have the same
            # Q & K layernorm parameters.
            rank = get_data_parallel_rank()
            inputs = torch.stack(
                [
                    self.q_layernorm.weight.data,
                    self.q_layernorm.bias.data,
                    self.k_layernorm.weight.data,
                    self.k_layernorm.bias.data,
                ]
            )
            dp_list = [torch.empty_like(inputs) for _ in range(get_data_parallel_world_size())]
            dp_list[rank] = inputs
            torch.distributed.all_gather(dp_list, inputs, group=get_data_parallel_group())

            def _compare(srcs, tgts, names, parallelism):
                assert len(srcs) == len(tgts) == len(names)
                for src, tgt, name in zip(srcs, tgts, names):
                    assert torch.all(
                        src == tgt
                    ), f"Discrepancy between {name} in {parallelism} ranks {i} and {rank}. Diff: {torch.norm(src - tgt)}"

            for i, dp in enumerate(dp_list):
                q_w, q_b, k_w, k_b = torch.unbind(dp)
                _compare(
                    [q_w, q_b, k_w, k_b],
                    [
                        self.q_layernorm.weight.data,
                        self.q_layernorm.bias.data,
                        self.k_layernorm.weight.data,
                        self.k_layernorm.bias.data,
                    ],
                    ["q_w", "q_b", "k_w", "k_b"],
                    "DP",
                )

            rank = get_tensor_model_parallel_rank()
            tp_list = [
                torch.empty_like(inputs) for _ in range(get_tensor_model_parallel_world_size())
            ]
            tp_list[rank] = inputs
            torch.distributed.all_gather(tp_list, inputs, group=get_tensor_model_parallel_group())

            for i, tp in enumerate(tp_list):
                q_w, q_b, k_w, k_b = torch.unbind(tp)
                _compare(
                    [q_w, q_b, k_w, k_b],
                    [
                        self.q_layernorm.weight.data,
                        self.q_layernorm.bias.data,
                        self.k_layernorm.weight.data,
                        self.k_layernorm.bias.data,
                    ],
                    ["q_w", "q_b", "k_w", "k_b"],
                    "TP",
                )

    def get_query_key_value_tensors(self, hidden_states, 
                                    attention_mask : Optional[torch.Tensor] = None,
                                    past_key_values : Optional[InferenceParams] = None,
                                    key_value_states=None):
        """
        Derives `query`, `key` and `value` tensors from `hidden_states`.
        """
        # Attention heads [sq, b, h] --> [sq, b, ng * (np/ng + 2) * hn)]
        mixed_qkv, _ = self.linear_qkv(hidden_states)

        # [sq, b, hp] --> [sq, b, ng, (np/ng + 2) * hn]
        new_tensor_shape = mixed_qkv.size()[:-1] + (
            self.num_query_groups_per_partition,
            (
                (self.num_attention_heads_per_partition // self.num_query_groups_per_partition + 2)
                * self.hidden_size_per_attention_head
            ),
        )
        mixed_qkv = mixed_qkv.view(*new_tensor_shape)

        split_arg_list = [
            (
                self.num_attention_heads_per_partition
                // self.num_query_groups_per_partition
                * self.hidden_size_per_attention_head
            ),
            self.hidden_size_per_attention_head,
            self.hidden_size_per_attention_head,
        ]

        if SplitAlongDim is not None:

            # [sq, b, ng, (np/ng + 2) * hn] --> [sq, b, ng, np/ng * hn], [sq, b, ng, hn], [sq, b, ng, hn]
            (query, key, value) = SplitAlongDim(mixed_qkv, 3, split_arg_list,)
        else:

            # [sq, b, ng, (np/ng + 2) * hn] --> [sq, b, ng, np/ng * hn], [sq, b, ng, hn], [sq, b, ng, hn]
            (query, key, value) = torch.split(mixed_qkv, split_arg_list, dim=3,)

        # [sq, b, ng, np/ng * hn] -> [sq, b, np, hn]
        query = query.reshape(query.size(0), query.size(1), -1, self.hidden_size_per_attention_head)

        # shortconv for q, k, v
        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]
        if self.use_short_conv :
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']

            # [sq, b, np, hn] -> [b, sq, np * hn]
            query = query.transpose(0, 1).reshape(query.size(0), query.size(1), -1)
            query : torch.Tensor = self.q_conv1d(query, attention_mask,conv_state_q)
            # [b, sq, np * hn] -> [sq, b, np, hn]
            query = query.reshape(query.size(0), query.size(1), -1, self.hidden_size_per_attention_head).transpose(0, 1)


            # [sq, b, ng, hn] -> [b, sq, ng * hn]
            key = key.transpose(0, 1).reshape(key.size(0), key.size(1), -1)
            key : torch.Tensor = self.k_conv1d(key, attention_mask,conv_state_k)
            # [b, sq, ng * hn] -> [sq, b, ng, hn]
            key = key.reshape(key.size(0), key.size(1), -1, self.hidden_size_per_attention_head).transpose(0, 1)

            # [sq, b, ng, hn] -> [b, sq, ng * hn]
            value = value.transpose(0, 1).reshape(value.size(0), value.size(1), -1)
            value : torch.Tensor = self.v_conv1d(value, attention_mask,conv_state_v)
            if attention_mask is not None :
                value = value.mul_(attention_mask.unsqueeze(-1))
            # [b, sq, ng * hn] -> [sq, b, ng, hn]
            value = value.reshape(value.size(0), value.size(1), -1, self.hidden_size_per_attention_head).transpose(0, 1)

        # if self.q_layernorm is not None:
        #     query = self.q_layernorm(query)

        # if self.k_layernorm is not None:
        #     key = self.k_layernorm(key)

        if self.config.test_mode:
            self.run_realtime_tests()

        return query, key, value

    def lightning_attention(self,
                            query : Tensor,
                            key : Tensor,
                            value : Tensor,
                            attention_mask : Optional[Tensor] = None,
                            past_key_values : Optional[InferenceParams] = None,
                            use_cache: Optional[bool] = False,
                            **kwargs) -> Tensor:
        mode = 'fused_recurrent' if query.shape[1] == 1 else self.mode

        query = torch.nn.functional.silu(query)
        key = torch.nn.functional.silu(key)
        value = torch.nn.functional.silu(value)

        query = rearrange(query, 'l b h d -> b h l d')
        key = rearrange(key, 'l b h d -> b h l d')
        value = rearrange(value, 'l b h d -> b h l d')
        self.num_key_value_groups = self.config.num_attention_heads // self.config.num_query_groups

        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)


        B, H, L, D = query.shape
        gk = -self.tp_slope.unsqueeze(0).repeat(B, 1, L, D).to(query)

        last_state = None
        if past_key_values is not None and len(past_key_values) > self.layer_idx:
            last_state = past_key_values[self.layer_idx]
        
        o, recurrent_state = None, None
        if self.config.context_parallel_size > 1 :
            if self.cp_comm_type == 'a2a' :
                o, recurrent_state = all2all_linear_attn(query,
                                                         key,
                                                         value,
                                                         gk,
                                                         self.num_attention_heads_per_partition,
                                                         self.cp_groups,
                                                         mode,
                                                         last_state=last_state,
                                                         use_cache= use_cache,
                                                         scale = 1.0)
            elif self.cp_comm_type == 'all-gather' :
                o = lasp2_gla(query, key, value, gk, scale = 1.0)
            else :
                raise NotImplementedError(f"Not supported {self.cp_comm_type} yet")
        else :
            recurrent_state = last_state['recurrent_state'] if last_state is not None else None
            if mode == 'fused_recurrent':
                o, recurrent_state = fused_recurrent_gla(query, key, value, gk, initial_state=recurrent_state, output_final_state=use_cache, scale = 1.0)
            elif mode == 'fused_chunk':
                o, recurrent_state = fused_chunk_gla(query, key, value, gk, initial_state=recurrent_state, output_final_state=use_cache, scale = 1.0)
            elif mode == 'chunk':
                o, recurrent_state = chunk_gla(query, key, value, gk, initial_state=recurrent_state, output_final_state=use_cache, scale = 1.0)
            else:
                raise NotImplementedError(f"Not supported mode `{mode}`.")
            
        if past_key_values is not None:
            conv_state_q, conv_state_k, conv_state_v = None, None, None
            if last_state is not None:
                conv_state_q, conv_state_k, conv_state_v = last_state['conv_state']
            conv_state = (conv_state_q, conv_state_k, conv_state_v) if self.use_short_conv else None,
            past_key_values.update(
                recurrent_state=recurrent_state,
                conv_state=conv_state,
                layer_idx=self.layer_idx,
                offset=query.shape[2]
            )

        o = rearrange(o, 'b h l d -> l b (h d)')
        o = self.g_norm(o)
        return o

    def swa_attention(self,
                query : Tensor,
                key : Tensor,
                value : Tensor,
                attention_mask : Optional[Tensor] = None,
                past_key_values : Optional[InferenceParams] = None,
                use_cache: Optional[bool] = False,
                inference_params: Optional[InferenceParams] = None,
                packed_seq_params: Optional[PackedSeqParams] = None,
                rotary_pos_emb: Optional[Tensor] = None,
                **kwargs) -> Tensor:
        """SWA attention function for GLA."""
        assert past_key_values is None, "Meta-SWA: decoding is not implemented yet."
        assert inference_params is None, "Meta-SWA: decoding is not implemented yet."
        assert packed_seq_params is None, "Meta-SWA: decoding is not implemented yet."
        # For self attention we just duplicate the rotary_pos_emb if it isn't already
        if rotary_pos_emb is not None and not isinstance(rotary_pos_emb, tuple):
            rotary_pos_emb = (rotary_pos_emb,) * 2

        # ===================================================
        # Adjust key, value, and rotary_pos_emb for inference
        # ===================================================
        key, value, rotary_pos_emb, attn_mask_type = self._adjust_key_value_for_inference(
            inference_params, key, value, rotary_pos_emb
        )

        if packed_seq_params is not None:
            query = query.squeeze(1)
            key = key.squeeze(1)
            value = value.squeeze(1)

        # ================================================
        # relative positional embedding (rotary embedding)
        # ================================================
        if rotary_pos_emb is not None:
            q_pos_emb, k_pos_emb = rotary_pos_emb

            if packed_seq_params is not None:
                cu_seqlens_q = packed_seq_params.cu_seqlens_q
                cu_seqlens_kv = packed_seq_params.cu_seqlens_kv
            else:
                cu_seqlens_q = cu_seqlens_kv = None
            query = apply_rotary_pos_emb(
                query, q_pos_emb, config=self.config, cu_seqlens=cu_seqlens_q,
            )
            key = apply_rotary_pos_emb(
                key, k_pos_emb, config=self.config, cu_seqlens=cu_seqlens_kv,
            )
        query = rearrange(query, 'l b h d -> b h l d')
        key = rearrange(key, 'l b h d -> b h l d')
        value = rearrange(value, 'l b h d -> b h l d')
        self.num_key_value_groups = self.config.num_attention_heads // self.config.num_query_groups

        key = repeat_kv(key, self.num_key_value_groups)
        value = repeat_kv(value, self.num_key_value_groups)


        #all2all flash attn
        window_size = (self.sliding_window, 0) if self.use_swa else (-1, -1)
        attention_dropout = 0.0
        o = all2all_attn(
            query,
            key,
            value,
            num_heads = self.num_attention_heads_per_partition,
            sp_group=self.cp_groups,
            softmax_scale=key.shape[-1] ** (-0.5),
            window_size=window_size,
            dropout_p=attention_dropout,
        )
        o = rearrange(o, 'b h l d -> l b (h d)')
        return o


    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[InferenceParams] = None,
        use_cache: Optional[bool] = False,
        output_attentions: Optional[bool] = False,
        # sp_params: Optional[dict] = None,
        # key_value_states=None,
        inference_params=None,
        # rotary_pos_emb=None,
        # rotary_pos_cos=None,
        # rotary_pos_sin=None,
        # attention_bias=None,
        packed_seq_params=None,
        rotary_pos_emb = None,
        # sequence_len_offset=None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:

        mode = 'fused_recurrent' if hidden_states.shape[1] == 1 else self.mode
        # hidden_states [sq, b, h]  attn_mask [sq, b]
        # q,  : [sq, b, np, hn]  
        # k, v : [sq, b, ng, hn]
        (query, key, value) = self.get_query_key_value_tensors(hidden_states, attention_mask, past_key_values= past_key_values)

        # x -> gk : [sq, b, h] -> [sq, b, ng * hn]
        if self.actual_layer_number in self.config.swa_layer_list :
            o = self.swa_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
                inference_params=inference_params,
                packed_seq_params=packed_seq_params,
                rotary_pos_emb=rotary_pos_emb,
            )
            # print(f"layer {self.layer_number},  o shape : {o.shape}")
        else :
            o = self.lightning_attention(
                query,
                key,
                value,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=use_cache,
            )
            gate, _ = self.output_gate(hidden_states)
            o = F.sigmoid(gate) * o
            o = o.to(hidden_states.dtype)
            # print(f"layer {self.layer_number},  o shape : {o.shape}")

        o, bias = self.linear_proj(o)
        return o, bias

    @staticmethod    
    def build_slope_tensor(n_attention_heads):

        def get_slopes(n):

            def get_slopes_power_of_2(n):
                start = 2**(-(2**-(math.log2(n) - 3)))
                ratio = start
                return [start * ratio**i for i in range(n)]

            if math.log2(n).is_integer():
                return get_slopes_power_of_2(n)
            else:
                closest_power_of_2 = 2**math.floor(math.log2(n))
                return (get_slopes_power_of_2(closest_power_of_2) + get_slopes(
                    2 * closest_power_of_2)[0::2][:n - closest_power_of_2])

        slopes = torch.tensor(get_slopes(n_attention_heads),
                              dtype=torch.float32).reshape(
                                  n_attention_heads, 1, 1)
        return slopes
    