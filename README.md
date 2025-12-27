# NMT Project

## Environment Setup

### Option A (Conda, recommended)
```bash
conda create -n nmt python=3.10 -y
conda activate nmt

# PyTorch (choose the CUDA version that matches your machine)
# Example (CUDA 12.1):
conda install -y pytorch torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia

pip install -U sentencepiece sacrebleu tqdm numpy
pip install -U transformers safetensors protobuf   # for mT5 inference
```

### Quick check
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import sentencepiece as spm; print('sentencepiece ok')"
```

## One-click Inference

### Transformer (beam search)
```bash
python -u inference.py   --model_type transformer   --ckpt runs/tx_rel_ln/best.pt   --spm_src spm/src.model --spm_tgt spm/tgt.model   --beam 4 --max_len 64   --input "今天的天气很好，我们去图书馆学习。"   --verbose
```

### RNN (greedy)
```bash
python -u inference.py   --model_type rnn   --ckpt runs/rnn_gru_add_tf1/best.pt   --spm_src spm/src.model --spm_tgt spm/tgt.model   --beam 1 --max_len 64   --input "今天的天气很好，我们去图书馆学习。"   --verbose
```

### mT5 (beam search)
```bash
python infer_mt5.py   --model_dir runs/mt5_small_ft   --input "今天的天气很好，我们去图书馆学习。"   --beam 4 --max_new_tokens 64   --use_safetensors   --verbose
```

### Tips (if slow)
- Use GPU explicitly (if available): add `--device cuda:0` to `inference.py`
- Reduce decoding cost: smaller `--beam` and/or smaller `--max_len`
