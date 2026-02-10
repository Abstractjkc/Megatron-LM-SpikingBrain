
from dataclasses import dataclass
from megatron.core.transformer.transformer_config import TransformerConfig


@dataclass
class HybirdLightningTransformerConfig(TransformerConfig) :
    use_short_conv: bool = False
    """shortconv for qkv"""

    conv_size : int = 4
    "convsize for shortconv"

    conv_bias : bool = False
    "conv_bias for shortconv"

    mode : str = "chunk"
    "compute mode for linear attention (chunk, fused_chunk, fused_recurrent)"

    norm_eps : float = 1e-5
    "RMSNorm eps value"

    cp_comm_type : str = "a2a"
    "context parallelism communication type (a2a, p2p, all-gather)"

    gate_low_rank_dim : int = 16
    "gate projection low rank dim"


    enable_shared_expert: bool = False


    num_shared_experts: int = None

    moe_layer_freq: int = None

    first_k_dense_replace : int = None

    sliding_window_size : int = None

    swa_layer_freq : int = None

    swa_layer_list : list = None

    def __post_init__(self):
        super().__post_init__()
        if self.moe_shared_expert_intermediate_size is None \
            and self.enable_shared_expert and self.num_shared_experts is not None:
            self.moe_shared_expert_intermediate_size = self.ffn_hidden_size * self.num_shared_experts

        assert self.swa_layer_freq is not None or self.swa_layer_list is not None, \
            "swa_layer_freq and swa_layer_list must be set at the least one of them."
        assert self.swa_layer_freq is None or self.swa_layer_list is None, \
            "swa_layer_freq and swa_layer_list cannot be set at the same time." 
        
        if self.swa_layer_freq is not None:
            self.swa_layer_list = [i for i in range(1, self.num_layers + 1) if (i) % self.swa_layer_freq == 0]
        

        assert all([layer <= self.num_layers for layer in self.swa_layer_list]), \
            f"All swa layers must be less than num_layers, but got swa_layer_list={self.swa_layer_list} and num_layers={self.num_layers}."
    