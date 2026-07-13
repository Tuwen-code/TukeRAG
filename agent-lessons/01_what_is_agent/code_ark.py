"""
L01 - 认识 Agent：从问答到行动（火山方舟 / 豆包版）
================================
本脚本和 code.py 是同一份教学代码，只是把 LLM 后端从智谱 GLM 换成了火山方舟（豆包）。
火山方舟的 API 兼容 OpenAI 格式，所以用 openai SDK、把 base_url 指向方舟即可，
Agent 的决策循环、tools 定义、工具调度都不用改。

运行前提：
    1. pip install openai python-dotenv
    2. 在项目根目录建 .env，填入：
         ARK_API_KEY=你的火山方舟 API Key
         ARK_MODEL=doubao-1-5-pro-32k   # 换成你 Coding Plan 支持的模型 ID
    3. python agent-lessons/01_what_is_agent/code_ark.py

Key 获取：https://www.volcengine.com/product/ark  登录 -> 方舟控制台 -> API Key 管理
模型 ID：方舟控制台 -> 模型库，看你的 Coding Plan 开通了哪些模型，把模型 ID 填到 .env 的 ARK_MODEL。
"""
from __future__ import annotations

import json
import os
from datetime import datetime

from dotenv import load_dotenv
from openai import OpenAI

# 火山方舟兼容 OpenAI 格式，base_url 固定是这个
ARK_BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"

# 模型可从 .env 的 ARK_MODEL 读；没配就用 doubao-1-5-pro-32k
load_dotenv()
CHAT_MODEL = os.getenv("ARK_MODEL", "doubao-1-5-pro-32k")


def create_client() -> OpenAI:
    """从 .env 读 Key，创建火山方舟（OpenAI 兼容）客户端。"""
    api_key = os.getenv("ARK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "还没配置 API Key！请在项目根目录建 .env，填入 ARK_API_KEY=你的火山方舟 Key。"
        )
    return OpenAI(api_key=api_key, base_url=ARK_BASE_URL)


# ════════════════════════════════════════════════════════════
# 第 1 步：定义工具（真正的 Python 函数）—— 和智谱版完全一样
# ════════════════════════════════════════════════════════════
# 这些是 Agent 的"手脚"--LLM 自己做不到的事，靠这些函数完成。


def get_current_time() -> str:
    """获取当前时间。"""
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")


def calculator(expression: str) -> str:
    """计算数学表达式。

    ⚠️ 生产环境绝不能用 eval 直接算用户输入（有安全风险）！
    这里为了教学简洁用 eval，真实项目用 ast.literal_eval 或专门的计算库。
    """
    try:
        # 只允许数字和基本运算符，做最基础的安全过滤
        allowed = set("0123456789+-*/.() ")
        if not all(c in allowed for c in expression):
            return "错误：表达式包含非法字符"
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误：{e}"


def get_day_of_week(date_str: str = None) -> str:
    """获取指定日期（或今天）是星期几。"""
    days = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
    try:
        if date_str:
            dt = datetime.strptime(date_str, "%Y-%m-%d")
        else:
            dt = datetime.now()
        return f"{dt.strftime('%Y-%m-%d')} 是 {days[dt.weekday()]}"
    except ValueError:
        return f"错误：日期格式不对，请使用 YYYY-MM-DD 格式，如 2026-06-29"


# ════════════════════════════════════════════════════════════
# 第 2 步：把工具"告诉"大模型（tools 定义）—— 和智谱版完全一样
# ════════════════════════════════════════════════════════════
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前的日期和时间。当用户问'现在几点''今天日期'等需要实时时间的问题时使用。",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "计算数学表达式。当需要精确计算加减乘除时使用。expression 是数学表达式字符串，如 '12 * 34'。",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "要计算的数学表达式，如 '3 * (4 + 5)'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_day_of_week",
            "description": "根据日期字符串获取是星期几。当用户问'今天是星期几''某年某月某日是周几'时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "日期字符串，格式为 YYYY-MM-DD，如 '2026-06-29'。如果不传则默认查今天。",
                    }
                },
                "required": [],
            },
        },
    },
]


# ════════════════════════════════════════════════════════════
# 第 3 步：工具调度器 —— 和智谱版完全一样
# ════════════════════════════════════════════════════════════
def execute_function(name: str, arguments: dict) -> str:
    """根据函数名和参数，执行对应的 Python 函数，返回结果字符串。"""
    if name == "get_current_time":
        return get_current_time()
    elif name == "calculator":
        return calculator(arguments.get("expression", ""))
    elif name == "get_day_of_week":
        return get_day_of_week(arguments.get("date_str"))
    else:
        return f"未知函数：{name}"


# ════════════════════════════════════════════════════════════
# 第 4 步：Agent 的核心——决策循环 —— 和智谱版完全一样
# ════════════════════════════════════════════════════════════
# 唯一的区别：client 是 OpenAI 类型（指向火山方舟），而不是 ZhipuAI。
# chat.completions.create 的接口两者完全一致，所以循环代码一字不改。
def run_agent(client: OpenAI, user_question: str, max_steps: int = 5):
    """运行 Agent：处理用户问题，自主调用工具直到给出最终答案。"""
    messages = [
        {
            "role": "system",
            "content": (
                "你是严谨的助手。遇到涉及日期/时间的计算时，"
                "必须先用 get_current_time 获取当前准确时间，再推理。不要凭空猜测日期。"
            ),
        },
        {"role": "user", "content": user_question},
    ]

    for step in range(1, max_steps + 1):
        print(f"\n{'─' * 50}")
        print(f"🔄 Agent 第 {step} 步")

        response = client.chat.completions.create(
            model=CHAT_MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",
        )
        msg = response.choices[0].message

        if msg.content:
            print(f"🗣️  LLM 说：{msg.content}")
        if msg.tool_calls:
            print(f"🛠️  LLM 想调 {len(msg.tool_calls)} 个工具")

        if msg.tool_calls:
            messages.append(msg.model_dump())
            for tool_call in msg.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)
                print(f"🤔 Agent 决定调用工具：{func_name}({func_args})")

                result = execute_function(func_name, func_args)
                print(f"🔧 工具返回：{result}")

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
        else:
            print(f"💬 Agent 最终回答：\n{msg.content}")
            return msg.content

    print("⚠️ 达到最大步数，Agent 被迫停止。")
    return None


# ════════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("L01 - 认识 Agent：从问答到行动（火山方舟 / 豆包版）")
    print(f"模型：{CHAT_MODEL}")
    print("=" * 60)

    client = create_client()

    print("\n\n" + "═" * 60)
    print("问题 1：现在几点了？")
    print("═" * 60)
    run_agent(client, "现在几点了？")

    print("\n\n" + "═" * 60)
    print("问题 2：现在是几点？距离今天 18:00 还有多少分钟？")
    print("═" * 60)
    run_agent(client, "现在是几点？距离今天 18:00 还有多少分钟？（请用计算器算）")

    print("\n\n" + "═" * 60)
    print("问题 3：帮我算一下 abc + 123")
    print("═" * 60)
    run_agent(client, "帮我算一下 abc + 123")

    print("\n\n" + "═" * 60)
    print("问题 4：今天星期几？是星期四嘛？后天星期几啊？")
    print("═" * 60)
    run_agent(client, "今天星期几？是星期四嘛？后天星期几啊？")

    print("\n" + "=" * 60)
    print("完成！你刚刚看到了一个 Agent 的工作过程。")
    print("核心：LLM 负责'决定'，代码负责'执行'，两者循环协作。")
    print("=" * 60)


if __name__ == "__main__":
    main()
