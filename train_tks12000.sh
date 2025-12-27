source /mnt/afs/250010237/miniconda3/bin/activate
conda activate nmt
cd /mnt/afs/250010237/HW/NLP/repo
# python train_transformer.py \
#   --train_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/train_clean.jsonl" --valid_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/valid_clean.jsonl" \
#   --spm_src /mnt/afs/250010237/HW/NLP/repo/spm/src.model --spm_tgt /mnt/afs/250010237/HW/NLP/repo/spm/tgt.model \
#   --pos_encoding absolute --norm layernorm \
#   --d_model 512 --n_heads 8 --n_layers 6 \
#   --max_tokens 24000 --warmup_steps 4000 --lr 1.0 --amp bf16 \
#   --save_dir runs/tx_abs_ln

python train_transformer.py \
  --train_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/train_clean.jsonl" --valid_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/valid_clean.jsonl" \
  --spm_src /mnt/afs/250010237/HW/NLP/repo/spm/src.model --spm_tgt /mnt/afs/250010237/HW/NLP/repo/spm/tgt.model \
  --pos_encoding absolute --norm layernorm \
  --d_model 512 --n_heads 8 --n_layers 6 --d_ff 2048 \
  --dropout 0.1 --label_smoothing 0.1 \
  --max_len 160 --max_tokens 12000 \
  --warmup_steps 3000 --lr 1.5 \
  --epochs 100 --amp bf16 \
  --save_dir runs/tx_abs_tks12000_fast