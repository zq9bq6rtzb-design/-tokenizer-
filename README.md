# -tokenizer-
原始文本预处理：使用内置分词器生成训练数据
2. 数据准备
- 原始文本预处理：使用内置分词器生成训练数据
  ```bash
  # 生成训练数据（自动清洗、分词、编码）
  python tokenizer/分词器.py --input ./raw_text.txt --output ./bpe_data/train.ids