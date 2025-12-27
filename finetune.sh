source /mnt/afs/250010237/miniconda3/bin/activate
conda activate nmt
cd /mnt/afs/250010237/HW/NLP/repo

export HF_HOME=/mnt/afs/250010237/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export MODELSCOPE_CACHE=/mnt/afs/250010237/ms_cache
export MS_CACHE_HOME=/mnt/afs/250010237/ms_cache


export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

torchrun --standalone --nproc_per_node=1 finetune_mt5_bleu_fix.py \
  --train_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/train_clean.jsonl" --valid_jsonl "/mnt/afs/250010237/HW/NLP/repo/data/valid_clean.jsonl" \
  --model_name google/mt5-small \
  --revision refs/pr/15 \
  --use_safetensors \
  --output_dir runs/mt5_small_ft \
  --batch_size 16 --lr 3e-5 --epochs 5 \
  --max_source_len 128 --max_target_len 128 \
  --eval_beam 4 --eval_max_new_tokens 128 \
  --bf16 --gradient_checkpointing
