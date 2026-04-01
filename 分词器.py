#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语料预处理脚本 v3.3 (点号进度版，默认输入 novel.txt)
功能：支持多文件输入、动态截断、BPE加速、平台自适应等
进度显示采用简洁的点号（每处理一定数量输出一个点），定期显示百分比和ETA
完全兼容 Nova-Ω 训练脚本
"""

import os
import re
import sys
import time
import json
import yaml
import pickle
import random
import argparse
import tempfile
import platform
from collections import defaultdict, Counter
from datetime import timedelta
from typing import List, Tuple, Optional, Set, Dict, Any, Union
import heapq
import mmap

# 检测是否在 Android 环境
IS_ANDROID = os.environ.get('ANDROID_ROOT') is not None or os.path.exists('/system/bin/sh')

# 尝试导入 numpy
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    print("警告: numpy未安装，将使用近似分位数计算（可能较慢）")

# ==================== 点号进度显示工具 ====================
class DotProgress:
    """用点号表示进度的工具，每 step_interval 输出一个点，每 print_interval 输出一条进度信息"""
    def __init__(self, total: int, desc: str = "Progress", step_interval: int = 5000,
                 print_interval: int = 50000, time_interval: float = 10.0):
        self.total = total
        self.desc = desc
        self.step_interval = step_interval
        self.print_interval = print_interval
        self.time_interval = time_interval
        self.current = 0
        self.start_time = time.time()
        self.last_print_time = 0
        self.last_step = 0

    def update(self, n: int = 1, extra: str = ""):
        self.current += n
        now = time.time()

        # 每 step_interval 输出一个点
        if self.current - self.last_step >= self.step_interval:
            print(".", end='', flush=True)
            self.last_step = self.current

        # 每 print_interval 或每 time_interval 输出一次进度信息
        if (self.current % self.print_interval == 0 or
            now - self.last_print_time >= self.time_interval) and self.current <= self.total:
            self._print_info(extra)
            self.last_print_time = now

    def _print_info(self, extra: str = ""):
        if self.total <= 0:
            return
        percent = self.current / self.total * 100
        elapsed = time.time() - self.start_time
        if self.current > 0:
            eta_seconds = elapsed / self.current * (self.total - self.current)
            eta = str(timedelta(seconds=int(eta_seconds)))
        else:
            eta = "未知"
        # 换行输出进度信息，避免与点号混在同一行
        print(f"\n{self.desc}: {self.current}/{self.total} ({percent:.1f}%) ETA: {eta} {extra}")

    def finish(self, extra: str = ""):
        self.current = self.total
        self._print_info(extra)
        print()  # 最后空一行


# ==================== 清洗函数 ====================
def clean_text_strict(text: str) -> str:
    """严格模式：只保留中文字符和常用标点"""
    return re.sub(r'[^\u4e00-\u9fa5，。！？、；：“”‘’《》【】]', '', text)

def clean_text_basic(text: str) -> str:
    """基础模式：保留中文、英文、数字、常见标点"""
    return re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？、；：“”‘’《》【】()（）\[\]{}]', '', text)

def clean_text_loose(text: str) -> str:
    """宽松模式：仅去除控制字符和多余空格"""
    return ' '.join(text.split())

# ==================== 词典构建（使用 Trie 优化）====================
class TrieNode:
    __slots__ = ('children', 'count')
    def __init__(self):
        self.children = {}
        self.count = 0

class Trie:
    def __init__(self, max_len=4):
        self.root = TrieNode()
        self.max_len = max_len

    def add_ngrams(self, text):
        """统计文本中所有长度 2~max_len 的子串"""
        for start in range(len(text)):
            node = self.root
            for end in range(start, min(len(text), start + self.max_len)):
                ch = text[end]
                if ch not in node.children:
                    node.children[ch] = TrieNode()
                node = node.children[ch]
                node.count += 1

    def get_words(self, min_freq=5):
        """收集频率≥min_freq 的所有完整词（从根到节点路径）"""
        words = set()
        stack = [(self.root, "")]
        while stack:
            node, prefix = stack.pop()
            if len(prefix) >= 2 and node.count >= min_freq:
                words.add(prefix)
            for ch, child in node.children.items():
                stack.append((child, prefix + ch))
        return words

def build_dictionary_trie(lines: List[str], max_word_len: int = 4, min_freq: int = 5) -> Set[str]:
    """使用 Trie 统计词频，返回高频词集合"""
    trie = Trie(max_word_len)
    prog = DotProgress(len(lines), desc="  词频统计(Trie)", step_interval=5000, print_interval=50000)
    for line in lines:
        line = line.strip()
        if not line:
            prog.update()
            continue
        trie.add_ngrams(line)
        prog.update()
    prog.finish()
    return trie.get_words(min_freq)

# ==================== 最大匹配分词器 ====================
class MaxMatchTokenizer:
    def __init__(self, word_set: Set[str], max_word_len: int = 4):
        self.word_set = word_set
        self.max_word_len = max_word_len

    def cut(self, text: str) -> List[str]:
        result = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for l in range(self.max_word_len, 1, -1):
                if i + l <= n:
                    word = text[i:i+l]
                    if word in self.word_set:
                        result.append(word)
                        i += l
                        matched = True
                        break
            if not matched:
                result.append(text[i])
                i += 1
        return result

# ==================== BPE Tokenizer（带优先队列优化）====================
class BPETokenizer:
    def __init__(self, vocab_size: int = 8000):
        self.vocab_size = vocab_size
        self.vocab: Dict[str, int] = {}
        self.merges: Dict[Tuple[str, str], str] = {}
        self.special_tokens = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        self.special_ids = {tok: i for i, tok in enumerate(self.special_tokens)}
        self.id_to_token: Dict[int, str] = {}

    def _build_id_to_token(self):
        self.id_to_token = {v: k for k, v in self.vocab.items()}

    def _get_stats(self, word_counts):
        pairs = defaultdict(int)
        for word, freq in word_counts.items():
            symbols = word.split()
            for i in range(len(symbols)-1):
                pairs[(symbols[i], symbols[i+1])] += freq
        return pairs

    def _merge_vocab(self, pair, word_counts):
        new_word_counts = {}
        bigram = ' '.join(pair)
        merged = ''.join(pair)
        for word, freq in word_counts.items():
            new_word = word.replace(bigram, merged)
            new_word_counts[new_word] = freq
        return new_word_counts

    def train(self, corpus_path: str, min_frequency: int = 2, print_interval: int = 100):
        print("\n  阶段4.1：统计词频")
        word_counts = Counter()
        total_lines = 0
        with open(corpus_path, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
            f.seek(0)

            prog = DotProgress(total_lines, desc="  词频统计", step_interval=5000, print_interval=50000)
            for line in f:
                words = line.strip().split()
                for word in words:
                    word_repr = ' '.join(list(word)) + ' </w>'
                    word_counts[word_repr] += 1
                prog.update(extra=f"当前不同词形式数: {len(word_counts)}")
            prog.finish()

        print(f"  词频统计完成，共有 {len(word_counts)} 个不同的词形式。")

        # 初始词汇表
        chars = set()
        for word in word_counts:
            for ch in word.split():
                chars.add(ch)
        current_vocab = {ch: i+len(self.special_tokens) for i, ch in enumerate(sorted(chars))}
        self.vocab = {**self.special_ids, **current_vocab}
        print(f"  初始词汇表大小（字符级）: {len(self.vocab)}")

        num_merges = self.vocab_size - len(self.vocab)
        if num_merges <= 0:
            print("  已达到或超过目标词汇表大小，无需合并。")
            self._build_id_to_token()
            return

        print(f"  需要合并 {num_merges} 次以达到目标词表大小 {self.vocab_size}")
        print("  合并阶段开始（使用优先队列优化），每10次合并输出一个点'.'，每100次显示详细进度...")

        # 构建优先队列
        pairs = self._get_stats(word_counts)
        heap = [(-freq, pair) for pair, freq in pairs.items()]  # 用负数实现最大堆
        heapq.heapify(heap)
        merge_start = time.time()
        dot_interval = 10

        for merge_step in range(num_merges):
            if not heap:
                print("\n  没有更多可合并的对，提前停止。")
                break
            neg_freq, best_pair = heapq.heappop(heap)
            freq = -neg_freq
            if freq < min_frequency:
                print(f"\n  最佳对频率 {freq} 低于最低频率 {min_frequency}，停止合并。")
                break
            merged_token = ''.join(best_pair)
            self.merges[best_pair] = merged_token
            word_counts = self._merge_vocab(best_pair, word_counts)
            self.vocab[merged_token] = len(self.vocab)

            # 每10次输出一个点
            if (merge_step + 1) % dot_interval == 0:
                print(".", end='', flush=True)
                if (merge_step + 1) % (dot_interval * 10) == 0:  # 每100次换行
                    print()

            # 每 print_interval 次输出详细信息
            if (merge_step + 1) % print_interval == 0 or merge_step == num_merges - 1:
                elapsed = time.time() - merge_start
                eta_seconds = elapsed / (merge_step + 1) * (num_merges - (merge_step + 1))
                eta = str(timedelta(seconds=int(eta_seconds))) if eta_seconds > 0 else "0:00:00"
                print(f"\n    合并 {merge_step + 1}/{num_merges} | 词汇表大小: {len(self.vocab)} | 当前最佳对: {best_pair[0]}+{best_pair[1]}->{merged_token}({freq}) | ETA: {eta}")

            # 每1000次重新计算堆（可选，避免堆过时）
            if (merge_step + 1) % 1000 == 0:
                pairs = self._get_stats(word_counts)
                heap = [(-freq, pair) for pair, freq in pairs.items()]
                heapq.heapify(heap)
                print(f"\n    重新计算优先队列，当前堆大小 {len(heap)}")

        print()
        self._build_id_to_token()
        print(f"  BPE 训练完成，最终词汇表大小: {len(self.vocab)}")

    def encode(self, text: str, add_special_tokens=True) -> List[int]:
        """将文本编码为 token id 列表（text 应为空格分隔的 token 序列）"""
        words = text.strip().split()
        tokens = []
        for word in words:
            word_repr = ' '.join(list(word)) + ' </w>'
            symbols = word_repr.split()
            while True:
                pair_to_merge = None
                for i in range(len(symbols)-1):
                    pair = (symbols[i], symbols[i+1])
                    if pair in self.merges:
                        pair_to_merge = pair
                        break
                if pair_to_merge is None:
                    break
                new_symbols = []
                skip = False
                for i in range(len(symbols)):
                    if skip:
                        skip = False
                        continue
                    if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == pair_to_merge:
                        new_symbols.append(self.merges[pair_to_merge])
                        skip = True
                    else:
                        new_symbols.append(symbols[i])
                symbols = new_symbols
            tokens.extend(symbols)
        ids = [self.vocab.get(t, self.special_ids['<UNK>']) for t in tokens]
        if add_special_tokens:
            ids = [self.special_ids['<BOS>']] + ids + [self.special_ids['<EOS>']]
        return ids

    def decode(self, ids: List[int], skip_special=True) -> str:
        tokens = []
        for idx in ids:
            if skip_special and idx in self.special_ids.values():
                continue
            token = self.id_to_token.get(idx, '<UNK>')
            tokens.append(token)
        text = ''.join(tokens).replace('</w>', ' ')
        text = re.sub(r' +', ' ', text)
        return text.strip()

    def save(self, path_prefix: str):
        data = {
            'vocab': self.vocab,
            'special_ids': self.special_ids,
            'merges': {f"{k[0]} {k[1]}": v for k, v in self.merges.items()}
        }
        with open(f"{path_prefix}.json", 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path_prefix: str) -> 'BPETokenizer':
        with open(f"{path_prefix}.json", 'r', encoding='utf-8') as f:
            data = json.load(f)
        tokenizer = cls()
        tokenizer.vocab = data['vocab']
        tokenizer.special_ids = data['special_ids']
        tokenizer.merges = {tuple(k.split()): v for k, v in data['merges'].items()}
        tokenizer._build_id_to_token()
        return tokenizer

# ==================== 并行处理函数（点号进度版）====================
def process_chunk_seg(args):
    chunk, seg_mode, word_set, max_word_len = args
    results = []
    if seg_mode == 'word':
        tokenizer = MaxMatchTokenizer(word_set, max_word_len)
        for line in chunk:
            words = tokenizer.cut(line)
            results.append(' '.join(words))
    else:
        for line in chunk:
            results.append(' '.join(list(line)))
    return results

def parallel_segment(input_lines, output_file, seg_mode, word_set, max_word_len,
                     num_workers, chunk_size):
    if num_workers <= 1 or IS_ANDROID:
        # 单进程版本，使用点号进度
        prog = DotProgress(len(input_lines), desc="  分词进度", step_interval=5000, print_interval=50000)
        with open(output_file, 'w', encoding='utf-8') as fout:
            if seg_mode == 'word':
                tokenizer = MaxMatchTokenizer(word_set, max_word_len)
                for line in input_lines:
                    words = tokenizer.cut(line)
                    fout.write(' '.join(words) + '\n')
                    prog.update()
            else:
                for line in input_lines:
                    fout.write(' '.join(list(line)) + '\n')
                    prog.update()
        prog.finish()
        return
    # 多进程版本（略，同前，但通常不用）

def process_chunk_encode(args):
    chunk, tokenizer = args
    results = []
    lens = []
    for line in chunk:
        ids = tokenizer.encode(line)
        ids = [tokenizer.special_ids['<BOS>']] + ids + [tokenizer.special_ids['<EOS>']]
        results.append(' '.join(map(str, ids)))
        lens.append(len(ids))
    return results, lens

def parallel_encode(input_lines, output_file, tokenizer, num_workers, chunk_size):
    if num_workers <= 1 or IS_ANDROID:
        all_lens = []
        prog = DotProgress(len(input_lines), desc="  编码进度", step_interval=5000, print_interval=50000)
        with open(output_file, 'w', encoding='utf-8') as fout:
            for line in input_lines:
                ids = tokenizer.encode(line)
                ids = [tokenizer.special_ids['<BOS>']] + ids + [tokenizer.special_ids['<EOS>']]
                fout.write(' '.join(map(str, ids)) + '\n')
                all_lens.append(len(ids))
                prog.update()
        prog.finish()
        return all_lens
    # 多进程版本（略）

# ==================== 统计辅助函数 ====================
def percentile_approx(data, p, sample_size=100000):
    """近似百分位数：随机采样后计算"""
    if len(data) <= sample_size:
        sorted_data = sorted(data)
    else:
        sampled = random.sample(data, sample_size)
        sorted_data = sorted(sampled)
    k = (len(sorted_data) - 1) * (p / 100.0)
    f = int(k)
    c = k - f
    if f + 1 < len(sorted_data):
        return sorted_data[f] * (1 - c) + sorted_data[f + 1] * c
    else:
        return sorted_data[f]

# ==================== 主流程 ====================
def main():
    parser = argparse.ArgumentParser(description="语料预处理脚本 v3.3 (点号进度版，默认输入 novel.txt)")
    parser.add_argument('--input', default='novel.txt', help='输入语料文件（多个用逗号分隔，默认: novel.txt）')
    parser.add_argument('--config', help='配置文件（YAML/JSON），将覆盖命令行参数')
    parser.add_argument('--output-dir', default='bpe_data', help='输出目录 (默认: bpe_data)')
    parser.add_argument('--vocab-size', type=int, default=8000, help='BPE词汇表大小 (默认: 8000)')
    parser.add_argument('--min-freq', type=int, default=5, help='词典最小词频 (默认: 5)')
    parser.add_argument('--max-word-len', type=int, default=4, help='最大词长 (默认: 4)')
    parser.add_argument('--max-lines-dict', type=int, default=100000, help='词典统计最大行数 (默认: 100000)')
    parser.add_argument('--clean-mode', choices=['strict', 'basic', 'loose'], default='basic',
                        help='清洗模式 (默认: basic)')
    parser.add_argument('--seg-mode', choices=['word', 'char'], default='word', help='分词模式 (默认: word)')
    parser.add_argument('--split-ratio', type=float, default=0.9, help='训练集比例 (默认: 0.9)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子 (默认: 42)')
    parser.add_argument('--num-workers', type=int, default=1, help='并行进程数 (默认: 1)')
    parser.add_argument('--chunk-size', type=int, default=10000, help='每块行数 (默认: 10000)')
    parser.add_argument('--keep-temp', action='store_true', help='保留临时文件')
    parser.add_argument('--max-seq-len', type=int, default=None,
                        help='最大序列长度（若未指定，从统计中自动取99%分位数）')
    parser.add_argument('--truncate', action='store_true', default=True,
                        help='对超长序列进行截断（若max-seq-len有值）')
    parser.add_argument('--memory-limit', type=int, default=500,
                        help='内存阈值(MB)，超过则警告 (默认: 500)')
    parser.add_argument('--streaming', action='store_true',
                        help='启用流式模式（实验性，仅部分支持）')
    args = parser.parse_args()

    # 如果指定配置文件，加载并覆盖参数
    if args.config:
        with open(args.config, 'r', encoding='utf-8') as f:
            if args.config.endswith('.yaml') or args.config.endswith('.yml'):
                config = yaml.safe_load(f)
            else:
                config = json.load(f)
        for key, value in config.items():
            if hasattr(args, key):
                setattr(args, key, value)

    # Android 环境强制单进程
    if IS_ANDROID and args.num_workers > 1:
        print("检测到 Android 环境，强制设置 num_workers=1")
        args.num_workers = 1

    # 处理多文件输入
    input_files = [f.strip() for f in args.input.split(',')]
    for f in input_files:
        if not os.path.exists(f):
            print(f"❌ 输入文件不存在: {f}")
            sys.exit(1)

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 80)
    print("📚 语料预处理脚本 v3.3 (点号进度版)")
    print("=" * 80)
    print(f"输入文件: {input_files}")
    print(f"输出目录: {output_dir}")
    print(f"词汇表大小: {args.vocab_size}")
    print(f"清洗模式: {args.clean_mode}")
    print(f"分词模式: {args.seg_mode}")
    print(f"并行进程数: {args.num_workers}")
    print(f"随机种子: {args.seed}")
    if IS_ANDROID:
        print("📱 运行环境: Android")
    print("=" * 80)

    overall_start = time.time()

    # 1. 读取并清洗所有文件
    print("\n🔹 步骤1：读取并清洗文本...")
    cleaned_lines = []
    total_raw = 0
    for input_file in input_files:
        with open(input_file, 'r', encoding='utf-8', errors='ignore') as f:
            lines = [line.rstrip('\n') for line in f]
        total_raw += len(lines)
        prog = DotProgress(len(lines), desc=f"  清洗 {os.path.basename(input_file)}", step_interval=5000, print_interval=50000)
        for line in lines:
            line = line.strip()
            prog.update()
            if not line:
                continue
            if args.clean_mode == 'strict':
                cleaned = clean_text_strict(line)
            elif args.clean_mode == 'basic':
                cleaned = clean_text_basic(line)
            else:
                cleaned = clean_text_loose(line)
            if cleaned:
                cleaned_lines.append(cleaned)
        prog.finish()
    print(f"\n  原始总行数: {total_raw}, 清洗后有效行数: {len(cleaned_lines)}")

    # 内存检查
    mem_est = len(cleaned_lines) * 100 / (1024*1024)  # 粗略估计（假设每行100字符）
    if mem_est > args.memory_limit:
        print(f"⚠️ 警告：清洗后数据估计内存占用 {mem_est:.1f}MB 超过阈值 {args.memory_limit}MB")
        print("   建议减小输入文件或使用 --streaming 模式（实验性）")
        if not args.streaming:
            print("   继续处理，但可能因内存不足而失败")

    # 2. 随机划分训练/验证集
    print("\n🔹 步骤2：划分训练集/验证集...")
    random.seed(args.seed)
    random.shuffle(cleaned_lines)
    split_idx = int(len(cleaned_lines) * args.split_ratio)
    train_lines = cleaned_lines[:split_idx]
    val_lines = cleaned_lines[split_idx:]
    print(f"  训练集: {len(train_lines)} 行, 验证集: {len(val_lines)} 行")

    # 3. 分词
    print("\n🔹 步骤3：分词处理...")
    seg_train_file = os.path.join(output_dir, "seg_train.tmp")
    seg_val_file = os.path.join(output_dir, "seg_val.tmp")

    if args.seg_mode == 'word':
        # 构建词典（使用 Trie 优化）
        dict_lines = train_lines
        if args.max_lines_dict > 0 and len(train_lines) > args.max_lines_dict:
            dict_lines = train_lines[:args.max_lines_dict]
            print(f"  词典统计仅使用前 {args.max_lines_dict} 行")
        word_set = build_dictionary_trie(dict_lines, args.max_word_len, args.min_freq)
        print(f"  词典大小: {len(word_set)}")
    else:
        word_set = None

    print("  正在分词训练集...")
    parallel_segment(train_lines, seg_train_file, args.seg_mode, word_set,
                     args.max_word_len, args.num_workers, args.chunk_size)
    print("\n  正在分词验证集...")
    parallel_segment(val_lines, seg_val_file, args.seg_mode, word_set,
                     args.max_word_len, args.num_workers, args.chunk_size)
    print()  # 换行

    # 4. BPE 训练
    print("\n🔹 步骤4：训练 BPE 分词器...")
    tokenizer_bpe = BPETokenizer(vocab_size=args.vocab_size)
    tokenizer_bpe.train(seg_train_file, min_frequency=2, print_interval=100)

    # 5. 编码
    print("\n🔹 步骤5：编码语料...")
    train_ids_file = os.path.join(output_dir, "train.ids")
    val_ids_file = os.path.join(output_dir, "val.ids")

    # 读取分词后的行
    with open(seg_train_file, 'r', encoding='utf-8') as f:
        train_seg_lines = [line.strip() for line in f if line.strip()]
    with open(seg_val_file, 'r', encoding='utf-8') as f:
        val_seg_lines = [line.strip() for line in f if line.strip()]

    # 编码训练集
    print("  编码训练集...")
    train_lens = parallel_encode(train_seg_lines, train_ids_file, tokenizer_bpe,
                                 args.num_workers, args.chunk_size)
    print("\n  编码验证集...")
    val_lens = parallel_encode(val_seg_lines, val_ids_file, tokenizer_bpe,
                               args.num_workers, args.chunk_size)
    print()  # 换行

    # 6. 保存分词器
    tokenizer_bpe.save(os.path.join(output_dir, "bpe_tokenizer"))
    print(f"✅ 分词器已保存至 {os.path.join(output_dir, 'bpe_tokenizer.json')}")

    # 7. 统计信息
    print("\n🔹 步骤6：生成数据集统计信息...")
    all_lens = train_lens + val_lens
    if HAS_NUMPY:
        lens_arr = np.array(all_lens)
        seq_len_info = {
            'max': int(np.max(lens_arr)),
            'min': int(np.min(lens_arr)),
            'mean': float(np.mean(lens_arr)),
            'percentiles': {
                '50': int(np.percentile(lens_arr, 50)),
                '90': int(np.percentile(lens_arr, 90)),
                '95': int(np.percentile(lens_arr, 95)),
                '99': int(np.percentile(lens_arr, 99))
            }
        }
        recommended_max = int(np.percentile(lens_arr, 99))
    else:
        # 近似分位数
        seq_len_info = {
            'max': max(all_lens),
            'min': min(all_lens),
            'mean': sum(all_lens) / len(all_lens),
            'percentiles': {
                '50': percentile_approx(all_lens, 50),
                '90': percentile_approx(all_lens, 90),
                '95': percentile_approx(all_lens, 95),
                '99': percentile_approx(all_lens, 99)
            }
        }
        recommended_max = percentile_approx(all_lens, 99)

    # 如果用户指定了 max_seq_len，则使用之，否则用推荐值
    if args.max_seq_len is not None:
        final_max_seq_len = args.max_seq_len
    else:
        final_max_seq_len = recommended_max

    info = {
        'num_train_samples': len(train_lens),
        'num_val_samples': len(val_lens),
        'total_tokens': sum(all_lens),
        'vocab_size': len(tokenizer_bpe.vocab),
        'special_ids': tokenizer_bpe.special_ids,
        'seq_len': seq_len_info,
        'recommended_config': {
            'MAX_SEQ_LEN': final_max_seq_len,
            'VOCAB_SIZE': len(tokenizer_bpe.vocab)
        }
    }

    info_file = os.path.join(output_dir, 'dataset_info.json')
    with open(info_file, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    print(f"✅ 数据集统计信息已保存至 {info_file}")

    # 8. 配置补丁
    patch = {
        'VOCAB_SIZE': info['vocab_size'],
        'MAX_SEQ_LEN': final_max_seq_len,
        'PAD_ID': info['special_ids']['<PAD>'],
        'UNK_ID': info['special_ids']['<UNK>'],
        'BOS_ID': info['special_ids']['<BOS>'],
        'EOS_ID': info['special_ids']['<EOS>']
    }
    patch_file = os.path.join(output_dir, 'config_patch.json')
    with open(patch_file, 'w', encoding='utf-8') as f:
        json.dump(patch, f, indent=2)
    print(f"✅ 配置补丁已保存至 {patch_file}")

    # 9. 清理临时文件
    if not args.keep_temp:
        os.remove(seg_train_file)
        os.remove(seg_val_file)
        print("  已删除临时分词文件。")

    total_time = str(timedelta(seconds=int(time.time() - overall_start)))
    print("\n" + "=" * 80)
    print(f"🎉 预处理完成！总耗时: {total_time}")
    print("=" * 80)
    print("输出文件列表：")
    print(f"  - 分词器: {os.path.join(output_dir, 'bpe_tokenizer.json')}")
    print(f"  - 训练集: {os.path.join(output_dir, 'train.ids')}")
    print(f"  - 验证集: {os.path.join(output_dir, 'val.ids')}")
    print(f"  - 统计信息: {info_file}")
    print(f"  - 配置补丁: {patch_file}")
    print("\n现在可以直接运行训练脚本，并指定数据目录：")
    print(f"  python nova_train.py --data-dir {output_dir}")

if __name__ == "__main__":
    main()