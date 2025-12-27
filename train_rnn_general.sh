source /mnt/afs/250010237/miniconda3/bin/activate
conda activate nmt
cd /mnt/afs/250010237/HW/NLP/repo

# python train_rnn.py \
#   --train_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/train_clean.jsonl" --valid_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/valid_clean.jsonl" \
#   --spm_src /mnt/afs/250010237/HW/NLP/repo/spm/src.model --spm_tgt /mnt/afs/250010237/HW/NLP/repo/spm/tgt.model \
#   --rnn_type gru --attn additive --teacher_forcing 1.0 \
#   --max_len 256 --max_tokens 16000 --lr 5e-4 --epochs 80 --amp bf16 \
#   --eval_beam 4 --eval_max_len 128 \
#   --save_dir runs/rnn_gru_add_tf1

python train_rnn.py \
  --train_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/train_clean.jsonl" --valid_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/valid_clean.jsonl" \
  --spm_src /mnt/afs/250010237/HW/NLP/repo/spm/src.model --spm_tgt /mnt/afs/250010237/HW/NLP/repo/spm/tgt.model \
  --rnn_type gru --attn general --teacher_forcing 1.0 \
  --max_len 256 --max_tokens 16000 --lr 5e-4 --epochs 40 --amp bf16 \
  --eval_beam 4 --eval_max_len 128 \
  --save_dir runs/rnn_gru_general_tf1
