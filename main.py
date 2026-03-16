import os
import re
import numpy as np
import pandas as pd
import faiss
import gradio as gr
from sentence_transformers import SentenceTransformer

# ========================== 全局配置 ==========================
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'  # 国内镜像源加速模型下载

# ========================== 1. 知识库构建函数 ==========================
def load_knowledge_base(file_path='knowledge_base.csv'):
    """加载知识库，文件不存在则创建示例知识库"""
    if not os.path.exists(file_path):
        data = {
            'id': [1, 2, 3, 4, 5],
            'content': [
                'RAG系统是一种结合检索和生成的问答系统，可以提升回答的准确性。',
                '向量检索使用FAISS库可以实现高效的相似度搜索，支持百万级向量检索。',
                'SentenceTransformer可以将文本转换为768维的向量表示。',
                '知识库需要将文档分割成合适的块，通常每块256-512个token。',
                '检索增强生成(RAG)结合了检索系统和生成模型的优势。'
            ]
        }
        df = pd.DataFrame(data)
        df.to_csv(file_path, index=False, encoding='utf-8')
        print(f"✅ 已创建示例知识库: {file_path}")
    else:
        df = pd.read_csv(file_path, encoding='utf-8')
        print(f"✅ 已加载知识库: {file_path}, 共{len(df)}条记录")
    return df

# ========================== 2. 向量化模型初始化 ==========================
def init_embedding_model(model_name='paraphrase-multilingual-MiniLM-L12-v2'):
    """初始化Sentence-BERT向量化模型"""
    try:
        print(f"正在加载向量模型: {model_name}")
        model = SentenceTransformer(model_name)
        print(f"✅ 向量模型加载成功，向量维度: {model.get_sentence_embedding_dimension()}")
        return model
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None

# ========================== 3. 构建向量数据库 ==========================
def build_vector_db(df, model):
    """将知识库文本向量化并构建FAISS索引"""
    if df is None or model is None:
        print("❌ 知识库或模型为空")
        return None, df
    
    texts = df['content'].tolist()
    print("正在生成向量...")
    embeddings = model.encode(texts, show_progress_bar=True)
    embeddings = np.array(embeddings).astype('float32')
    
    # 构建FAISS L2索引
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    
    print(f"✅ 向量库构建完成，共{index.ntotal}个向量，维度{dimension}")
    df['embedding'] = list(embeddings)
    return index, df

# ========================== 4. 检索函数 ==========================
def retrieve_relevant_text(query, model, index, df, top_k=3):
    """检索与查询最相关的文本，返回带相似度的结果"""
    if model is None or index is None or df is None:
        print("❌ 检索组件未初始化")
        return []
    
    # 查询向量化
    query_embedding = model.encode([query])
    query_embedding = np.array(query_embedding).astype('float32')
    
    # FAISS检索并转换相似度
    distances, indices = index.search(query_embedding, top_k)
    results = []
    for i, idx in enumerate(indices[0]):
        if 0 <= idx < len(df):
            similarity = 1 / (1 + distances[0][i])  # L2距离转相似度
            results.append({
                'id': df.iloc[idx]['id'],
                'content': df.iloc[idx]['content'],
                'similarity': round(similarity, 4)
            })
    return results

# ========================== 5. 生成回答函数 ==========================
def generate_answer(query, retrieved_texts):
    """基于检索结果生成规则化回答"""
    if not retrieved_texts:
        return "未找到相关信息", "无检索结果"
    
    # 构建上下文和Prompt
    context = "\n".join([f"- {item['content']}" for item in retrieved_texts])
    prompt = f"""基于以下知识库内容回答问题。

知识库内容：
{context}

问题：{query}

回答："""
    
    # 规则生成回答
    if "RAG" in query or "检索" in query:
        answer = "RAG系统通过检索相关文档来增强生成模型的回答质量，减少大模型幻觉问题。"
    elif "向量" in query or "FAISS" in query:
        answer = "FAISS是高效的向量检索库，支持L2距离和余弦相似度搜索，可处理百万级向量数据。"
    elif "token" in query or "分割" in query:
        answer = "知识库文档建议分割为256-512个token的文本块，平衡检索精度和效率。"
    else:
        answer = f"根据知识库，{retrieved_texts[0]['content']}"
    
    return answer, prompt

# ========================== 6. RAG系统初始化 ==========================
# 全局变量
df_knowledge = None
embedding_model = None
vector_index = None

def init_rag_system():
    """初始化整个RAG系统"""
    global df_knowledge, embedding_model, vector_index
    
    print("=" * 50)
    print("开始初始化RAG系统...")
    print("=" * 50)
    
    # 1. 加载知识库
    df_knowledge = load_knowledge_base()
    # 2. 初始化向量模型
    embedding_model = init_embedding_model()
    # 3. 构建向量库
    vector_index, df_knowledge = build_vector_db(df_knowledge, embedding_model)
    
    print("=" * 50)
    print("🎉 RAG系统初始化完成！")
    print("=" * 50)
    return df_knowledge, embedding_model, vector_index

# ========================== 7. RAG完整流程 ==========================
def rag_pipeline(query):
    """RAG主流程：检索→生成→整理输出"""
    global df_knowledge, embedding_model, vector_index
    
    if not query or query.strip() == "":
        return "⚠️ 请输入有效的问题！"
    
    # 检索相关文本
    retrieved_texts = retrieve_relevant_text(query, embedding_model, vector_index, df_knowledge)
    # 生成回答
    answer, prompt = generate_answer(query, retrieved_texts)
    
    # 整理输出格式
    retrieved_info = "\n".join([
        f"【相似度 {item['similarity']}】{item['content']}" 
        for item in retrieved_texts
    ])
    
    final_output = f"""### 回答结果
{answer}

### 检索到的相关知识库内容
{retrieved_info}

### 核心Prompt（提示词）
{prompt}"""
    return final_output

# ========================== 8. 系统评估函数 ==========================
def evaluate_rag_system(test_cases, output_path="evaluation_report.csv"):
    """评估RAG系统关键词匹配率"""
    if embedding_model is None or vector_index is None or df_knowledge is None:
        print("❌ 评估失败：系统组件未初始化")
        return pd.DataFrame()
    
    evaluation_results = []
    for case in test_cases:
        query = case["query"]
        expected = case["expected"]
        
        # 执行检索+生成
        retrieved_texts = retrieve_relevant_text(query, embedding_model, vector_index, df_knowledge)
        answer, _ = generate_answer(query, retrieved_texts)
        
        # 关键词匹配率计算（中文适配）
        expected_clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", expected)
        answer_clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", "", answer)
        
        expected_keywords = set(list(expected_clean)) if expected_clean else set()
        answer_keywords = set(list(answer_clean)) if answer_clean else set()
        
        match_count = len(expected_keywords & answer_keywords)
        total_count = len(expected_keywords) if len(expected_keywords) > 0 else 1
        match_ratio = round(match_count / total_count, 4)
        max_similarity = max([item["similarity"] for item in retrieved_texts]) if retrieved_texts else 0.0
        
        evaluation_results.append({
            "query": query,
            "expected_answer": expected,
            "actual_answer": answer,
            "match_ratio": match_ratio,
            "max_retrieval_similarity": max_similarity
        })
    
    # 保存评估报告
    df_eval = pd.DataFrame(evaluation_results)
    df_eval.to_csv(output_path, index=False, encoding="utf-8")
    avg_match_ratio = df_eval["match_ratio"].mean()
    
    print(f"\n✅ 评估完成！")
    print(f"📊 平均关键词匹配率：{avg_match_ratio:.4f}")
    print(f"💾 评估报告已保存至：{output_path}")
    return df_eval

# ========================== 9. Gradio可视化界面 ==========================
def build_gradio_demo():
    """搭建Gradio交互界面"""
    def predict(query):
        """Gradio交互函数"""
        if not query or query.strip() == "":
            return "⚠️ 请输入有效的问题！"
        try:
            return rag_pipeline(query)
        except Exception as e:
            return f"❌ 回答生成失败：{str(e)}"
    
    # 构建界面
    with gr.Blocks(title="轻量级RAG知识库问答系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 📚 轻量级RAG知识库问答系统
        ### 基于FAISS向量检索 + SentenceTransformer向量化
        #### 支持问题：RAG系统、向量检索、FAISS、知识库构建等相关内容
        """)
        
        # 输入输出组件
        query_input = gr.Textbox(
            label="💡 请输入你的问题",
            placeholder="例如：什么是RAG系统？FAISS库有什么作用？",
            lines=2,
            max_lines=5
        )
        submit_btn = gr.Button("🔍 提交查询", variant="primary")
        answer_output = gr.Textbox(label="📝 回答结果", lines=10, max_lines=20)
        
        # 绑定事件
        submit_btn.click(fn=predict, inputs=query_input, outputs=answer_output)
        
        # 示例问题按钮
        gr.Markdown("### 📌 点击示例问题快速测试")
        with gr.Row():
            btn1 = gr.Button("什么是RAG系统？")
            btn2 = gr.Button("FAISS库有什么作用？")
            btn3 = gr.Button("SentenceTransformer能做什么？")
        
        btn1.click(lambda: rag_pipeline("什么是RAG系统？"), outputs=answer_output)
        btn2.click(lambda: rag_pipeline("FAISS库有什么作用？"), outputs=answer_output)
        btn3.click(lambda: rag_pipeline("SentenceTransformer能做什么？"), outputs=answer_output)
    
    return demo

# ========================== 10. 主程序执行 ==========================
if __name__ == "__main__":
    # 初始化系统
    init_rag_system()
    
    # 单问题测试
    print("\n" + "=" * 50)
    print("测试RAG系统：")
    test_query = "什么是RAG系统？"
    print(rag_pipeline(test_query))
    
    # 系统评估
    test_cases = [
        {"query": "什么是RAG系统？", "expected": "RAG系统是结合检索和生成的问答系统，提升回答准确性"},
        {"query": "FAISS库有什么作用？", "expected": "FAISS库实现高效的相似度搜索，支持百万级向量检索"},
        {"query": "SentenceTransformer能做什么？", "expected": "SentenceTransformer将文本转换为768维向量表示"},
        {"query": "知识库文档该如何分割？", "expected": "知识库文档分割成256-512个token的块"},
        {"query": "检索增强生成的优势是什么？", "expected": "RAG结合检索系统和生成模型的优势"}
    ]
    df_eval = evaluate_rag_system(test_cases)
    print("\n📋 评估结果详情：")
    print(df_eval[["query", "match_ratio", "max_retrieval_similarity"]])
    
    # 批量测试
    test_queries = ["RAG系统的优势是什么？", "如何构建向量数据库？", "文本向量化的维度是多少？"]
    print("\n🔍 批量测试RAG系统：")
    print("=" * 60)
    for query in test_queries:
        print(f"\n📌 测试问题：{query}")
        print("-" * 40)
        print(rag_pipeline(query))
        print("=" * 60)
    
    # 启动Gradio界面
    print("\n🚀 启动Gradio可视化界面...")
    demo = build_gradio_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
        show_error=True
    )