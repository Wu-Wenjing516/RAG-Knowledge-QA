import pandas as pd
import matplotlib.pyplot as plt
import os
from sqlalchemy import create_engine
from config_loader import config

# 全局配置：解决matplotlib中文显示
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

def mysql_query_tool(sql: str) -> str:
    """
    MySQL数据查询工具（使用SQLAlchemy连接，消除pandas警告）
    :param sql: 合法的SQL查询语句
    :return: 格式化的查询结果/错误信息
    """
    try:
        mysql_conf = config["mysql"]
        # 构建SQLAlchemy连接字符串
        engine_url = f"mysql+pymysql://{mysql_conf['user']}:{mysql_conf['password']}@{mysql_conf['host']}:{mysql_conf['port']}/{mysql_conf['database']}"
        engine = create_engine(engine_url, pool_pre_ping=True, pool_recycle=3600)
        
        # 执行查询
        df = pd.read_sql(sql, engine)
        engine.dispose()  # 释放连接
        
        if df.empty:
            return "📊 MySQL查询结果：未查询到任何数据"
        return f"📊 MySQL查询结果：\n{df.to_string(index=False, max_rows=100)}"
    except Exception as e:
        return f"❌ MySQL查询失败：{str(e)}"

def data_clean_tool(data_path: str) -> str:
    """数据清洗工具：去空值、去重 + 基础统计"""
    try:
        if not os.path.exists(data_path):
            return f"❌ 数据清洗失败：文件 {data_path} 不存在！"
        
        df = pd.read_csv(data_path, encoding="utf-8")
        df_clean = df.dropna().drop_duplicates()
        stats = df_clean.describe().round(2)
        
        return f"""🧹 数据清洗完成！
原始数据行数：{len(df)} | 清洗后行数：{len(df_clean)}
基础统计信息：
{stats.to_string()}"""
    except Exception as e:
        return f"❌ 数据清洗失败：{str(e)}"

def data_vis_tool(data_path: str, chart_type: str = "bar") -> str:
    """数据可视化工具：生成柱状图/折线图/直方图"""
    try:
        if not os.path.exists(data_path):
            return f"❌ 可视化失败：文件 {data_path} 不存在！"
        
        df = pd.read_csv(data_path, encoding="utf-8")
        if len(df.columns) < 2:
            return "❌ 可视化失败：数据至少需要2列！"
        
        x_col, y_col = df.columns[0], df.columns[1]
        plt.figure(figsize=(10, 6))
        
        if chart_type == "bar":
            plt.bar(df[x_col], df[y_col], color="#4285F4", alpha=0.8)
        elif chart_type == "line":
            plt.plot(df[x_col], df[y_col], color="#EA4335", linewidth=2, marker="o")
        elif chart_type == "hist":
            plt.hist(df[y_col], bins=10, color="#FBBC05", alpha=0.8)
        else:
            return "❌ 可视化失败：仅支持bar/line/hist！"
        
        plt.title(f"{x_col} vs {y_col} ({chart_type} chart)", fontsize=14)
        plt.xlabel(x_col, fontsize=12)
        plt.ylabel(y_col, fontsize=12)
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        
        save_path = "data_visualization.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        
        return f"📊 可视化完成！图表已保存为：{os.path.abspath(save_path)}"
    except Exception as e:
        return f"❌ 可视化失败：{str(e)}"

def rag_search_tool(query: str) -> str:
    """RAG知识检索工具（占位，可扩展）"""
    try:
        rag_results = [
            f"📚 RAG检索结果1：关于「{query}」的相关知识：test_table包含id/name/value/create_time字段",
            f"📚 RAG检索结果2：MySQL查询语法：SELECT * FROM 表名 可查询所有数据"
        ]
        return "\n".join(rag_results)
    except Exception as e:
        return f"❌ RAG检索失败：{str(e)}"

def get_agent_tools():
    """注册Agent可用工具（LangChain标准格式）"""
    from langchain.tools import Tool
    tools = [
        Tool(
            name="MySQL数据查询工具",
            func=mysql_query_tool,
            description="用于查询MySQL数据库数据，输入为合法SQL查询语句（如SELECT * FROM test_table;）"
        ),
        Tool(
            name="数据清洗统计工具",
            func=data_clean_tool,
            description="用于清洗CSV数据（去空值/去重）并生成统计信息，输入为CSV文件路径"
        ),
        Tool(
            name="数据可视化工具",
            func=data_vis_tool,
            description="用于生成CSV数据可视化图表，输入为CSV路径+图表类型（如data.csv bar）"
        ),
        Tool(
            name="RAG知识检索工具",
            func=rag_search_tool,
            description="用于检索知识库信息，输入为自然语言查询问题"
        )
    ]
    return tools