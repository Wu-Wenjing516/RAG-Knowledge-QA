import sys
import io

# 全局编码修复：解决中文输出问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

# 导入LangChain核心模块
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.prompts import PromptTemplate
from langchain_community.llms import Tongyi

# 导入自定义模块
from tools import get_agent_tools
from config_loader import config

def init_llm():
    """初始化通义千问LLM（带密钥校验）"""
    try:
        llm_config = config["llm"]["dashscope"]
        # 校验API Key是否替换
        if llm_config["api_key"] == "替换为你的真实通义千问API密钥":
            print("❌ 错误：请先在config.yaml中替换真实的通义千问API Key！")
            sys.exit(1)
        return Tongyi(
            model_name=llm_config["model"],
            dashscope_api_key=llm_config["api_key"],
            temperature=0.0,  # 0温度消除幻觉
            streaming=False,
            max_tokens=2048,
            timeout=30
        )
    except KeyError as e:
        print(f"❌ 错误：config.yaml缺少配置项 - {str(e)}")
        sys.exit(1)

def build_agent():
    """构建React Agent（适配LangChain 0.1+标准）"""
    llm = init_llm()
    tools = get_agent_tools()

    # 官方标准React Prompt模板（确保格式可解析）
    prompt_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["input", "tools", "tool_names", "agent_scratchpad"]
    )

    # 创建Agent
    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    # 创建Agent执行器
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=10,
        handle_parsing_errors="raise"
    )

if __name__ == "__main__":
    print("============================================================")
    print("🚀 LLM Agent 启动中...")
    print("============================================================")
    try:
        agent = build_agent()
        # 执行自然语言查询
        result = agent.invoke({"input": "查询test_table表中的所有数据"})
        
        # 格式化输出结果
        print("\n" + "="*50)
        print("✅ Agent 最终回答：")
        print(result["output"])
        print("="*50)
    except Exception as e:
        print(f"\n❌ Agent 运行失败：{str(e)}")
        import traceback
        traceback.print_exc()