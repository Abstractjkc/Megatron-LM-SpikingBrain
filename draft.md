# Spiking Brain 7B 

1. 添加 Spiking Brain 1 7B 的 model
2. 按照原有 config 跑 实验
3. 测算 A100 卡下的 mfu

## Environment Setup

基于 megatron docker 镜像，添加如下依赖
```
triton==3.0.0
datasets==3.3.0
transformers
flash-linear-attention==0.1.0
```

`flash-linear-attention` 需调整 `Bitnet` 注册时 `exist_ok=True`


测试环境是否正常：

```bash
python -c "import triton;import fla;print(fla.__version__)"
```