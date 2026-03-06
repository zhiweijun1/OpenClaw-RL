"""
GRPO-CR: Group Relative Policy Optimization with Clip-higher and Reward shaping
=================================================================================
基座模型 : Qwen/Qwen3-4B  (LoRA 微调, bfloat16)
奖励模型 : RLHFlow/ArmoRM-Llama3-8B-v0.1  (冻结, 只做推理, 只跑在 rank 0)
算法     : GRPO-CR 手写 (Clip-higher + 过长惩罚, 无 Token-level 聚合)
分布式   : 4x A800 80GB, DDP + gradient accumulation
数据     : Anthropic/hh-rlhf

核心设计决策:
  1. 用 apply_chat_template 处理 context 和 response，保证格式与模型训练一致
  2. context 和 response 拼成完整序列后统一右 padding，不分开 padding
  3. ctx_lens 记录每条样本精确的 context token 数，用于构建 resp_token_mask
  4. ArmoRM 接收 response+feedback，输出连续分数，batch 内百分位数离散化成 {-1,0,+1}
  5. GRPO-CR loss = surrogate(clip-higher) + KL penalty + overlong penalty

运行:
    torchrun --nproc_per_node=4 grpo_cr_train.py

AutoDL 镜像加速:
    HF_ENDPOINT=https://hf-mirror.com torchrun --nproc_per_node=4 grpo_cr_train.py

依赖:
    pip install torch transformers peft datasets accelerate
"""

import os
import json
import logging
import warnings
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import load_dataset

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][rank%(process)d][%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================
# 1. 配置
# ============================================================

@dataclass
class Config:
    # ---------- 模型 ----------
    policy_model  : str = "Qwen/Qwen3-4B"
    reward_model  : str = "RLHFlow/ArmoRM-Llama3-8B-v0.1"

    # ---------- LoRA ----------
    lora_r              : int       = 16
    lora_alpha          : int       = 32        # 通常 2 * r
    lora_dropout        : float     = 0.05
    lora_target_modules : List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )

    # ---------- 数据 ----------
    dataset_name      : str = "Anthropic/hh-rlhf"
    train_size        : int = 20000
    val_size          : int = 500
    max_context_turns : int = 4         # context 最多取几轮（不足则全取）
    max_context_len   : int = 512       # context tokenize 最大长度
    max_response_len  : int = 512       # response tokenize 最大长度
    max_reward_len    : int = 1024      # 送给 ArmoRM 的最大长度

    # ---------- GRPO-CR 超参 ----------
    eps_low  : float = 0.2              # clip 下界偏移
    eps_high : float = 0.28             # clip 上界偏移（clip-higher，比 eps_low 更宽）
    beta_kl  : float = 0.01             # KL 惩罚系数
    L_max    : int   = 512              # 过长惩罚最大长度
    L_cache  : int   = 100             # 过长惩罚过渡区

    # ---------- 训练 ----------
    num_steps     : int   = 2000
    batch_size    : int   = 2           # 每张卡；4 卡 total=8
    grad_accum    : int   = 8           # 梯度累积，等效 total batch=64
    lr            : float = 5e-5
    weight_decay  : float = 0.01
    warmup_ratio  : float = 0.05
    max_grad_norm : float = 1.0
    dtype         : str   = "bfloat16"

    # ---------- 保存 ----------
    output_dir  : str = "./output_grpo_cr"
    log_every   : int = 10
    save_every  : int = 200
    seed        : int = 42


# ============================================================
# 2. 数据处理
# ============================================================

def parse_conversation(raw: str) -> List[Dict[str, str]]:
    """
    解析 HH-RLHF 原始字符串 -> turn 列表。

    原始格式：
        \\n\\nHuman: 问题\\n\\nAssistant: 回答\\n\\nHuman: 追问

    返回结构化列表：
        [{'role': 'user',      'content': '问题'},
         {'role': 'assistant', 'content': '回答'},
         {'role': 'user',      'content': '追问'}]
    """
    turns = []
    for seg in raw.split("\n\n"):
        seg = seg.strip()
        if seg.startswith("Human:"):
            content = seg[len("Human:"):].strip()
            if content:
                turns.append({"role": "user", "content": content})
        elif seg.startswith("Assistant:"):
            content = seg[len("Assistant:"):].strip()
            if content:
                turns.append({"role": "assistant", "content": content})
    return turns


def extract_triples(turns: List[Dict], max_context_turns: int) -> List[Dict]:
    """
    从 turn 列表提取三元组，保留结构化 turns。

    每个三元组包含:
      - context_turns : List[Dict]，结构化的上文 turns（最多 max_context_turns 轮）
      - response      : str，assistant 的回复文本
      - feedback      : str，response 后紧跟的 user turn（ArmoRM 用）

    不在这里做 chat template，推迟到 collate_fn，
    这样可以在 tokenize 时精确知道 context 占多少个 token。
    """
    triples = []
    for i, turn in enumerate(turns):
        if turn["role"] == "assistant" and i + 1 < len(turns):
            if turns[i + 1]["role"] == "user":
                context_turns = turns[:i]
                if len(context_turns) > max_context_turns:
                    context_turns = context_turns[-max_context_turns:]
                triples.append({
                    "context_turns" : context_turns,
                    "response"      : turn["content"],
                    "feedback"      : turns[i + 1]["content"],
                })
    return triples


def load_triples(config: Config) -> Tuple[List[Dict], List[Dict]]:
    """加载 HH-RLHF 并解析成三元组。"""
    logger.info("加载数据集...")
    raw_train = load_dataset(config.dataset_name, split=f"train[:{config.train_size}]")
    raw_val   = load_dataset(config.dataset_name, split=f"test[:{config.val_size}]")

    def _parse(raw, name):
        triples, errors = [], 0
        for sample in raw:
            try:
                turns = parse_conversation(sample["chosen"])
                triples.extend(extract_triples(turns, config.max_context_turns))
            except Exception:
                errors += 1
        logger.info(f"  {name}: {len(triples)} 个三元组，{errors} 个解析错误")
        return triples

    return _parse(raw_train, "train"), _parse(raw_val, "val")


class TripleDataset(Dataset):
    def __init__(self, triples: List[Dict]):
        self.data = triples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def make_collate_fn(tokenizer, config: Config):
    """
    返回一个 collate_fn，把一个 batch 的三元组转成模型输入的 tensors。

    核心设计：
      1. 用 apply_chat_template 分别生成:
           - ctx_text  : 只含 context turns，末尾加 generation_prompt
                         （即 <|im_start|>assistant\\n），表示 assistant 即将说话
           - full_text : context turns + assistant response，完整对话
      2. 分别 tokenize ctx_text 和 full_text，得到精确的 ctx_len
      3. response 的 token 就是 full_ids[ctx_len:]
      4. 对 full 序列统一做右 padding，不对 ctx 单独 padding
         这样序列结构是干净的：
           样本1: [c0, c1, c2, r0, r1, r2, PAD, PAD]
           样本2: [c0, c1, c2, c3, r0, r1, r2,  r3 ]

    返回:
      {
        "full_ids"  : (B, max_total)  右padding
        "full_mask" : (B, max_total)
        "ctx_lens"  : List[int]       每条样本精确的 context token 数
        "responses" : List[str]       原始文本，ArmoRM 用
        "feedbacks" : List[str]       原始文本，ArmoRM 用
      }
    """
    pad_id = tokenizer.pad_token_id

    def collate(batch: List[Dict]) -> Dict:
        full_ids_list  = []
        full_mask_list = []
        ctx_lens       = []

        for item in batch:
            context_turns = item["context_turns"]
            response      = item["response"]

            # ── context: 套模板，加 generation_prompt ──────────────
            # add_generation_prompt=True 在末尾追加 <|im_start|>assistant\n
            # 表示模型即将以 assistant 身份开始生成
            ctx_text = tokenizer.apply_chat_template(
                context_turns,
                tokenize              = False,
                add_generation_prompt = True,
            )

            # ── full: context + response，完整一轮对话 ─────────────
            full_messages = context_turns + [{"role": "assistant", "content": response}]
            full_text = tokenizer.apply_chat_template(
                full_messages,
                tokenize              = False,
                add_generation_prompt = False,
            )

            # ── tokenize，不 padding，先拿到精确长度 ──────────────
            ctx_len  = len(tokenizer(ctx_text,  add_special_tokens=False)["input_ids"])
            full_enc = tokenizer(full_text, add_special_tokens=False)

            full_ids  = full_enc["input_ids"]
            full_mask = full_enc["attention_mask"]  # 单条样本无 padding，全为 1

            # ── 截断，优先保留 context，截掉过长的 response 尾部 ───
            max_total = config.max_context_len + config.max_response_len
            full_ids  = full_ids[:max_total]
            full_mask = full_mask[:max_total]
            ctx_len   = min(ctx_len, len(full_ids))  # 防止 ctx 本身就超长

            full_ids_list.append(torch.tensor(full_ids,  dtype=torch.long))
            full_mask_list.append(torch.tensor(full_mask, dtype=torch.long))
            ctx_lens.append(ctx_len)

        # ── 统一右 padding ─────────────────────────────────────────
        max_len = max(t.size(0) for t in full_ids_list)
        padded_ids  = []
        padded_mask = []
        for ids, mask in zip(full_ids_list, full_mask_list):
            pad_len = max_len - ids.size(0)
            padded_ids.append(F.pad(ids,   (0, pad_len), value=pad_id))
            padded_mask.append(F.pad(mask, (0, pad_len), value=0))

        return {
            "full_ids"  : torch.stack(padded_ids),    # (B, max_total)
            "full_mask" : torch.stack(padded_mask),   # (B, max_total)
            "ctx_lens"  : ctx_lens,                   # List[int]
            "responses" : [item["response"] for item in batch],
            "feedbacks" : [item["feedback"]  for item in batch],
        }

    return collate


# ============================================================
# 3. ArmoRM 奖励模型封装
# ============================================================

class ArmoRMScorer:
    """
    封装 ArmoRM 作为奖励源。

    接收 response + feedback，输出离散奖励 {-1, 0, +1}。

    显存策略：
      ArmoRM 是 8B 模型，占约 16GB。
      只在 rank 0 上加载，打分完通过 dist.broadcast 发给所有卡。
      其他卡不加载 ArmoRM，把显存留给 policy + ref_policy。
    """

    def __init__(self, model_name: str, device: torch.device):
        logger.info(f"加载 ArmoRM: {model_name}...")
        self.device    = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            torch_dtype       = torch.bfloat16,
            trust_remote_code = True,
        ).to(device)
        self.model.eval()

        for p in self.model.parameters():
            p.requires_grad = False

        logger.info("ArmoRM 加载完成")

    @torch.no_grad()
    def score_and_discretize(
        self,
        responses        : List[str],
        feedbacks        : List[str],
        max_length       : int   = 1024,
        low_percentile   : float = 33.0,
        high_percentile  : float = 67.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        对一个 batch 的 (response, feedback) 打分，返回离散奖励。

        离散化策略：batch 内百分位数划分三档
          分数 <= 33% 分位  -> -1（较差）
          33% < 分数 <= 67% ->  0（中等）
          分数 > 67% 分位   -> +1（较好）

        Returns:
            discrete : (B,) long tensor，值域 {-1, 0, +1}
            scores   : (B,) float tensor，原始连续分数（用于日志）
        """
        messages_list = [
            [
                {"role": "assistant", "content": resp},
                {"role": "user",      "content": fb},
            ]
            for resp, fb in zip(responses, feedbacks)
        ]

        texts = [
            self.tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            for msgs in messages_list
        ]

        enc = self.tokenizer(
            texts,
            return_tensors = "pt",
            padding        = True,
            truncation     = True,
            max_length     = max_length,
        ).to(self.device)

        scores = self.model(**enc).logits.squeeze(-1).float()

        lo = float(np.percentile(scores.cpu().numpy(), low_percentile))
        hi = float(np.percentile(scores.cpu().numpy(), high_percentile))

        discrete = torch.where(
            scores <= lo,
            torch.tensor(-1, device=self.device),
            torch.where(
                scores >= hi,
                torch.tensor(1, device=self.device),
                torch.tensor(0, device=self.device),
            )
        ).long()

        return discrete, scores


# ============================================================
# 4. Log Probs 计算
# ============================================================

def get_response_log_probs(
    model     : nn.Module,
    full_ids  : torch.Tensor,   # (B, T)
    full_mask : torch.Tensor,   # (B, T)
    ctx_lens  : List[int],      # 每条样本 context 精确占多少 token
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    在给定 context 的条件下，计算 response 每个 token 的 log prob。

    序列结构示意（B=1，ctx_len=3，resp_len=4，末尾1个PAD）：

      full_ids:  [c0, c1, c2, r0, r1, r2, r3, PAD]
      full_mask: [ 1,  1,  1,  1,  1,  1,  1,  0 ]

      next-token prediction 错位后：
      input:     [c0, c1, c2, r0, r1, r2, r3 ]
      target:    [c1, c2, r0, r1, r2, r3, PAD]
                         ↑
                  ctx_len-1=2 开始是 response 的 target

      resp_token_mask:
                 [ 0,  0,  1,  1,  1,  1,  0 ]
                                          ↑ target 是 PAD，mask=0

    Returns:
        log_probs       : (B, T-1)
        resp_token_mask : (B, T-1)
    """
    B, T = full_ids.size()

    # ── next-token prediction 错位 ──────────────────────────────
    input_ids_in = full_ids[:, :-1]    # (B, T-1)
    target_ids   = full_ids[:, 1:]     # (B, T-1)
    input_mask   = full_mask[:, :-1]   # (B, T-1)

    # ── 前向传播 ────────────────────────────────────────────────
    outputs       = model(input_ids=input_ids_in, attention_mask=input_mask)
    logits        = outputs.logits                      # (B, T-1, V)
    log_probs_all = F.log_softmax(logits, dim=-1)       # (B, T-1, V)

    # ── 取目标 token 的 log prob ─────────────────────────────────
    log_probs = log_probs_all.gather(
        dim   = 2,
        index = target_ids.unsqueeze(-1),               # (B, T-1, 1)
    ).squeeze(-1)                                       # (B, T-1)

    # ── 构建 resp_token_mask ─────────────────────────────────────
    # 每条样本用自己精确的 ctx_len，不受 batch 内其他样本 padding 影响
    #
    # 对齐关系（ctx_len=3 为例）：
    #   full_ids:  [c0, c1, c2, r0, r1, r2, r3, PAD]   索引 0~7
    #   target:    [c1, c2, r0, r1, r2, r3, PAD]        索引 0~6
    #
    #   resp_token_mask[i, ctx_len-1]  = 1.0
    #     → target 位置 2 对应 r0，context 最后一位预测 r0
    #   resp_token_mask[i, ctx_len:]   = full_mask[i, ctx_len+1:]
    #     → target 位置 3 开始对应 r1,r2,r3,PAD
    #     → full_mask[i, 4:] = [1,1,1,0]，PAD 位置自然是 0
    resp_token_mask = torch.zeros(B, T - 1,
                                  dtype=torch.float32, device=full_ids.device)
    for i, ctx_len in enumerate(ctx_lens):
        resp_token_mask[i, ctx_len - 1]  = 1.0
        resp_token_mask[i, ctx_len:]     = full_mask[i, ctx_len + 1:].float()

    return log_probs, resp_token_mask


# ============================================================
# 5. GRPO-CR 损失函数
# ============================================================

def compute_grpo_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """
    组内相对优势归一化：A_i = (r_i - mean(r)) / std(r)

    std ≈ 0 说明 batch 内所有回复质量一样（无区分度），
    返回全零避免无意义的参数更新。
    """
    r    = rewards.float()
    mean = r.mean()
    std  = r.std()
    if std < 1e-8:
        return torch.zeros_like(r)
    return (r - mean) / std


def overlong_penalty(length: int, L_max: int = 512, L_cache: int = 100) -> float:
    """
    过长惩罚函数，返回值域 [-1, 0]：

      length <= L_max - L_cache : 0.0        （安全区，无惩罚）
      L_max - L_cache < length <= L_max      （过渡区，线性衰减）
      length > L_max            : -1.0       （超长区，最大惩罚）
    """
    safe = L_max - L_cache
    if length <= safe:
        return 0.0
    elif length <= L_max:
        return (safe - length) / L_cache
    else:
        return -1.0


def grpo_tcr_loss(
    log_probs_new    : torch.Tensor,   # (B, T) 新策略 log probs
    log_probs_ref    : torch.Tensor,   # (B, T) 参考策略 log probs
    advantages       : torch.Tensor,   # (B,)   组内相对优势
    response_lengths : torch.Tensor,   # (B,)   response 真实 token 数
    resp_token_mask  : torch.Tensor,   # (B, T) response 有效 token mask
    eps_low  : float = 0.2,
    eps_high : float = 0.28,
    beta_kl  : float = 0.01,
    L_max    : int   = 512,
    L_cache  : int   = 100,
) -> Tuple[torch.Tensor, Dict]:
    """
    GRPO-CR 损失函数（Clip-higher + Reward shaping，无 Token-level 聚合）。

    L_total = L_surrogate + L_kl + L_length

    ── L_surrogate（clip-higher surrogate loss）─────────────────────
    ratio_t = π_new(a_t|s) / π_ref(a_t|s)

    clip-higher 的不对称设计：
      正优势（好回复）时上界更宽（1 + eps_high = 1.28）
        → 鼓励对好回复做更大幅度的概率提升
      负优势（差回复）时下界保守（1 - eps_low = 0.8）
        → 对差回复的惩罚幅度受限，防止策略崩塌

    ── L_kl（KL 散度惩罚）───────────────────────────────────────────
    近似 KL(π_new ‖ π_ref) = E[log π_new - log π_ref]

    ── L_length（过长惩罚）──────────────────────────────────────────
    惩罚生成过长的 response，鼓励简洁回复
    """

    # ── 策略比值 ────────────────────────────────────────────────────
    ratio = torch.exp(log_probs_new - log_probs_ref)     # (B, T)

    # ── 优势值广播到 token 级别 ──────────────────────────────────────
    adv = advantages.unsqueeze(-1)                       # (B, 1) -> 广播到 (B, T)

    # ── clip-higher surrogate ────────────────────────────────────────
    obj_unclipped = ratio * adv                          # (B, T)
    ratio_clipped = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
    obj_clipped   = ratio_clipped * adv                  # (B, T)

    surrogate = torch.min(obj_unclipped, obj_clipped)    # (B, T)

    n_valid        = resp_token_mask.sum().clamp(min=1)
    surrogate_loss = -(surrogate * resp_token_mask).sum() / n_valid

    # ── KL 散度惩罚 ──────────────────────────────────────────────────
    kl      = ((log_probs_new - log_probs_ref) * resp_token_mask).sum() / n_valid
    kl_loss = beta_kl * kl

    # ── 过长惩罚 ─────────────────────────────────────────────────────
    penalties = torch.tensor(
        [overlong_penalty(int(l), L_max, L_cache) for l in response_lengths],
        dtype  = torch.float32,
        device = log_probs_new.device,
    )
    length_loss = -penalties.mean()

    # ── 总 loss ──────────────────────────────────────────────────────
    total = surrogate_loss + kl_loss + length_loss

    metrics = {
        "loss"          : total.item(),
        "surrogate"     : surrogate_loss.item(),
        "kl"            : kl.item(),
        "length_penalty": penalties.mean().item(),
        "mean_advantage": advantages.mean().item(),
        "mean_ratio"    : ratio[resp_token_mask.bool()].mean().item()
                          if resp_token_mask.any() else 0.0,
    }

    return total, metrics


# ============================================================
# 6. DDP 工具
# ============================================================

def setup_ddp() -> Tuple[int, torch.device]:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    logger.info(
        f"DDP ready | rank={dist.get_rank()}/{dist.get_world_size()} | device={device}"
    )
    return local_rank, device


def cleanup_ddp():
    dist.destroy_process_group()


def is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


# ============================================================
# 7. 构建 Policy 和 Ref Policy
# ============================================================

def build_models(config: Config, device: torch.device):
    """
    加载 Qwen3-4B，套上 LoRA 适配器得到 policy，
    同时保留一份冻结的原始权重作为 ref_policy。

    policy    : Qwen3-4B + LoRA，只有 LoRA 参数可训练
    ref_policy: 原始 Qwen3-4B，全部冻结，只用于计算 KL 散度
    tokenizer : Qwen3 的 tokenizer，padding_side='right'
    """
    dtype = torch.bfloat16 if config.dtype == "bfloat16" else torch.float16

    # ── tokenizer ───────────────────────────────────────────────
    logger.info(f"加载 tokenizer: {config.policy_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        config.policy_model, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 训练时统一右 padding，序列结构为 [context, response, PAD, PAD]
    tokenizer.padding_side = "right"

    # ── policy（base + LoRA）────────────────────────────────────
    logger.info(f"加载 base model: {config.policy_model}")
    base = AutoModelForCausalLM.from_pretrained(
        config.policy_model,
        torch_dtype       = dtype,
        trust_remote_code = True,
        device_map        = None,
    )
    base.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    lora_cfg = LoraConfig(
        task_type       = TaskType.CAUSAL_LM,
        r               = config.lora_r,
        lora_alpha      = config.lora_alpha,
        lora_dropout    = config.lora_dropout,
        target_modules  = config.lora_target_modules,
        bias            = "none",
    )
    policy = get_peft_model(base, lora_cfg).to(device)

    if is_main():
        policy.print_trainable_parameters()

    # ── ref_policy（原始权重，全部冻结）─────────────────────────
    logger.info("加载 ref_policy（冻结）...")
    ref_policy = AutoModelForCausalLM.from_pretrained(
        config.policy_model,
        torch_dtype       = dtype,
        trust_remote_code = True,
        device_map        = None,
    ).to(device)

    for p in ref_policy.parameters():
        p.requires_grad = False
    ref_policy.eval()

    return policy, ref_policy, tokenizer


# ============================================================
# 8. 主训练循环
# ============================================================

def train(config: Config):
    """
    GRPO-CR 主训练函数。

    每一步的完整流程：
      1. 从数据集采样一个 batch 的三元组
      2. ArmoRM 打分（只在 rank 0 运行），broadcast 到所有卡
      3. 计算 GRPO 组内相对优势
      4. 把 context + response 拼接成 full 序列，一次前向传播计算 log_probs
         （只取 response 部分的 log_probs，context 只充当条件）
      5. ref_policy 计算同样的 log_probs（不参与梯度）
      6. 计算 GRPO-CR loss
      7. 反向传播 + 梯度累积 + 更新 LoRA 参数
    """

    # ── 初始化 ────────────────────────────────────────────────────
    local_rank, device = setup_ddp()
    torch.manual_seed(config.seed + dist.get_rank())
    os.makedirs(config.output_dir, exist_ok=True)

    # ── 数据 ──────────────────────────────────────────────────────
    if is_main():
        logger.info("解析数据集...")
    train_triples, _ = load_triples(config)

    dataset = TripleDataset(train_triples)
    sampler = DistributedSampler(dataset, shuffle=True, seed=config.seed)

    # ── 模型（先 build，collate_fn 需要 tokenizer）────────────────
    policy, ref_policy, tokenizer = build_models(config, device)

    loader = DataLoader(
        dataset,
        batch_size  = config.batch_size,
        sampler     = sampler,
        collate_fn  = make_collate_fn(tokenizer, config),
        drop_last   = True,
        num_workers = 2,
        pin_memory  = True,
    )

    policy_ddp = DDP(policy, device_ids=[local_rank], find_unused_parameters=False)

    # ArmoRM 只在 rank 0 加载
    armo = None
    if is_main():
        armo = ArmoRMScorer(config.reward_model, device)

    # ── 优化器 ────────────────────────────────────────────────────
    trainable = [p for p in policy_ddp.parameters() if p.requires_grad]

    if is_main():
        n_train = sum(p.numel() for p in trainable)
        n_total = sum(p.numel() for p in policy_ddp.parameters())
        logger.info(f"可训练参数: {n_train:,} / {n_total:,} ({100*n_train/n_total:.2f}%)")

    optimizer = torch.optim.AdamW(
        trainable,
        lr           = config.lr,
        weight_decay = config.weight_decay,
        betas        = (0.9, 0.95),
        eps          = 1e-8,
    )
    warmup_steps = int(config.num_steps * config.warmup_ratio)
    scheduler    = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps   = warmup_steps,
        num_training_steps = config.num_steps,
    )

    # ── 训练循环 ──────────────────────────────────────────────────
    policy_ddp.train()
    history   = {"loss": [], "kl": [], "reward": [], "lr": []}
    data_iter = iter(loader)
    step      = 0
    optimizer.zero_grad()

    if is_main():
        logger.info(
            f"开始训练 | steps={config.num_steps} | "
            f"batch/card={config.batch_size} | "
            f"grad_accum={config.grad_accum} | "
            f"等效 total_batch="
            f"{config.batch_size * dist.get_world_size() * config.grad_accum}"
        )

    while step < config.num_steps:

        # 取 batch
        try:
            batch = next(data_iter)
        except StopIteration:
            sampler.set_epoch(step)
            data_iter = iter(loader)
            batch = next(data_iter)

        # collate_fn 已经处理好了，直接取
        full_ids  = batch["full_ids"].to(device)    # (B, T)
        full_mask = batch["full_mask"].to(device)   # (B, T)
        ctx_lens  = batch["ctx_lens"]               # List[int]，留在 CPU
        responses = batch["responses"]              # List[str]
        feedbacks = batch["feedbacks"]              # List[str]
        B         = full_ids.size(0)

        # response 真实 token 数 = full_mask 中 ctx_len 之后的 1 的个数
        response_lengths = torch.tensor(
            [full_mask[i, ctx_lens[i]:].sum().item() for i in range(B)],
            dtype  = torch.float32,
            device = device,
        )   # (B,)

        # ── Step A: ArmoRM 打分 ───────────────────────────────────
        rewards_buf = torch.zeros(B, dtype=torch.float32, device=device)

        if is_main() and armo is not None:
            discrete, scores = armo.score_and_discretize(
                responses  = responses,
                feedbacks  = feedbacks,
                max_length = config.max_reward_len,
            )
            rewards_buf.copy_(discrete.float())
            logger.debug(f"  scores: {scores.tolist()}")

        dist.broadcast(rewards_buf, src=0)
        rewards = rewards_buf.long()   # (B,) 值域 {-1, 0, +1}

        # ── Step B: GRPO 组内相对优势 ─────────────────────────────
        advantages = compute_grpo_advantages(rewards)   # (B,)

        # ── Step C: 新策略的 log_probs ────────────────────────────
        log_probs_new, resp_token_mask = get_response_log_probs(
            model     = policy_ddp,
            full_ids  = full_ids,
            full_mask = full_mask,
            ctx_lens  = ctx_lens,
        )
        # log_probs_new  : (B, T-1)
        # resp_token_mask: (B, T-1)，response 有效 token 为 1

        # ── Step D: 参考策略的 log_probs（不参与梯度）────────────
        with torch.no_grad():
            log_probs_ref, _ = get_response_log_probs(
                model     = ref_policy,
                full_ids  = full_ids,
                full_mask = full_mask,
                ctx_lens  = ctx_lens,
            )

        # ── Step E: GRPO-CR loss ──────────────────────────────────
        loss, lm = grpo_tcr_loss(
            log_probs_new    = log_probs_new,
            log_probs_ref    = log_probs_ref,
            advantages       = advantages,
            response_lengths = response_lengths,
            resp_token_mask  = resp_token_mask,
            eps_low          = config.eps_low,
            eps_high         = config.eps_high,
            beta_kl          = config.beta_kl,
            L_max            = config.L_max,
            L_cache          = config.L_cache,
        )

        # 梯度累积
        (loss / config.grad_accum).backward()

        # ── Step F: 每 grad_accum 步更新一次 ─────────────────────
        if (step + 1) % config.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        # ── 记录指标 ──────────────────────────────────────────────
        history["loss"].append(lm["loss"])
        history["kl"].append(lm["kl"])
        history["reward"].append(rewards.float().mean().item())
        history["lr"].append(scheduler.get_last_lr()[0])

        # ── 日志 ──────────────────────────────────────────────────
        if is_main() and (step + 1) % config.log_every == 0:
            w = config.log_every
            logger.info(
                f"step {step+1:>5}/{config.num_steps} | "
                f"loss={np.mean(history['loss'][-w:]):.4f} | "
                f"kl={np.mean(history['kl'][-w:]):.5f} | "
                f"reward={np.mean(history['reward'][-w:]):.3f} | "
                f"lr={history['lr'][-1]:.2e} | "
                f"surr={lm['surrogate']:.4f} | "
                f"len_pen={lm['length_penalty']:.4f} | "
                f"ratio={lm['mean_ratio']:.4f}"
            )

        # ── 保存 checkpoint ───────────────────────────────────────
        if is_main() and (step + 1) % config.save_every == 0:
            ckpt_dir = os.path.join(config.output_dir, f"step_{step+1}")
            policy_ddp.module.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            with open(os.path.join(ckpt_dir, "metrics.json"), "w") as f:
                json.dump(history, f, indent=2)
            logger.info(f"  checkpoint 已保存: {ckpt_dir}")

        step += 1

    # ── 保存最终模型 ──────────────────────────────────────────────
    if is_main():
        final_dir = os.path.join(config.output_dir, "final")
        policy_ddp.module.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        with open(os.path.join(config.output_dir, "metrics_full.json"), "w") as f:
            json.dump(history, f, indent=2)
        logger.info(f"训练完成，LoRA 权重已保存: {final_dir}")

    cleanup_ddp()
    return history


# ============================================================
# 9. 推理
# ============================================================

@torch.no_grad()
def inference(
    base_model_name : str,
    lora_path       : str,
    prompt          : str,
    max_new_tokens  : int   = 256,
    temperature     : float = 0.7,
    top_p           : float = 0.9,
    device          : torch.device = torch.device("cuda"),
) -> str:
    """
    加载训练好的 LoRA 权重，合并进 base model 后生成回复。

    merge_and_unload 把 LoRA 的 ΔW = BA 加回原始权重 W，
    推理速度和原始 Qwen3-4B 完全一样，无额外开销。
    """
    tokenizer = AutoTokenizer.from_pretrained(lora_path, trust_remote_code=True)
    base      = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=torch.bfloat16, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, lora_path)
    model = model.merge_and_unload().to(device).eval()

    inputs  = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens = max_new_tokens,
        do_sample      = True,
        temperature    = temperature,
        top_p          = top_p,
        pad_token_id   = tokenizer.eos_token_id,
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response   = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print(f"\nPrompt  :\n{prompt}")
    print(f"\nResponse:\n{response}")
    return response


# ============================================================
# 10. 入口
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["train", "inference"], default="train"
    )
    parser.add_argument(
        "--prompt", type=str,
        default="Human: What is reinforcement learning from human feedback?\n\nAssistant:"
    )
    parser.add_argument(
        "--lora_path", type=str, default="./output_grpo_cr/final"
    )
    args = parser.parse_args()

    cfg = Config()

    if args.mode == "train":
        train(cfg)
    else:
        inference(
            base_model_name = cfg.policy_model,
            lora_path       = args.lora_path,
            prompt          = args.prompt,
        )
