# 轻量级RAG知识库问答系统
基于SentenceTransformer+FAISS+Gradio实现的检索增强生成（RAG）问答系统，支持多语言文本向量化、向量检索和可视化交互。

## 功能特点
1. 自动构建知识库向量库（FAISS索引）
2. 多语言文本向量化（paraphrase-multilingual-MiniLM-L12-v2模型）
3. Gradio可视化交互界面，支持实时问答
4. 内置系统评估功能，可量化回答效果

## 快速开始
### 1. 安装依赖
```bash
pip install -r requirements.txt