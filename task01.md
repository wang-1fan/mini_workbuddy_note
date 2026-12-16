# 第一章
## 笔记
- Agent = 模型 + 循环 + 工具
  1. 模型（model-大脑）缺模型成传统编程产物
  根据已有的文本，猜后面的内容
  2. 循环（loop-骨架）缺模型成一次性
  观察 → 思考 → 行动 → 再观察 → 再思考
  先看、再想、然后动手，根据结果修正，直到把事情做成
  4. 工具（tools-手脚）缺工具成只会聊天
  获取外部信息，比如：读文件、执行命令、查数据库、发请求

- 环境
  1. 介绍
      1. API  
         DeepSeek API 文档见 https://api-docs.deepseek.com/zh-cn/
      3. Python 版本建议 3.11 以上  
          ```
          pip install "agentscope>=2.0,<3" python-dotenv
          # 2.x 版本把消息、工具、事件、状态拆成了各自独立的对象`
          ```
          <img width="1792" height="360" alt="image" src="https://github.com/user-attachments/assets/30bbf07b-4307-4a98-8b1a-32d1e3b0436f" />
          要先启用这个环境再用pip
          ```
          python -c "import agentscope; print(agentscope.__version__)"
          # 2.x
          ```
          AgentScope 官方文档见 https://docs.agentscope.io/zh/versions/2.0.11
  2. 如何接入模型
      1. 环境文件
          ```
          # .env文件
          OPENAI_API_KEY=sk-你的key
          OPENAI_BASE_URL=https://api.deepseek.com
          OPENAI_MODEL=deepseek-chat
          ```
          ```
          # 1) 服务商给的 key
          OPENAI_API_KEY=sk-***********
          
          # 2) OpenAI 兼容端点。注意要带 /v1，末尾不要加斜杠。
          #    各家取值见 docs/A-附录.md A.3，常见例子：
          #      DeepSeek          https://api.deepseek.com/v1
          #      阿里百炼兼容模式   https://dashscope.aliyuncs.com/compatible-mode/v1
          #      月之暗面           https://api.moonshot.cn/v1
          #      本地 Ollama        http://127.0.0.1:11434/v1
          OPENAI_BASE_URL=https://api.deepseek.com/v1
          
          # 3) 模型名，必须与端点实际提供的名字一致
          OPENAI_MODEL=deepseek-v4.1-flash
          ```
          base_url 的取值:
          | 服务商 | OPENAI_BASE_URL |
          | --- | --- |
          | DeepSeek | https://api.deepseek.com |
          | 阿里百炼（兼容模式） | https://dashscope.aliyuncs.com/compatible-mode/v1 |
          | 月之暗面	| https://api.moonshot.cn/v1 |
          | 本地 Ollama | http://localhost:11434/v1 |
          | vLLM | http://你的服务器:8000/v1 |

  3. 和 agent 对话
      ```
      """第 1 章 让 mini-workbuddy 开口说第一句话。
      
      这一章只做一件事，就是创建一个 Agent，然后和它聊几轮。
      """
      
      # asyncio 是标准库的异步 IO 库。Agent 的 reply() 是异步方法，必须放在事件循环里跑
      import asyncio
      # os 用来读取环境变量（API key、base_url、模型名都从这里读）
      import os
      
      # load_dotenv 把项目根目录 .env 文件里的键值对加载进 os.environ
      from dotenv import load_dotenv
      
      # Agent 是框架里的智能体主体，负责维护对话历史、调用模型
      from agentscope.agent import Agent
      # OpenAICredential 是模型的凭证对象（api_key + 可选 base_url）
      from agentscope.credential import OpenAICredential
      # UserMsg 是用户消息的数据结构，用来把一行文本包装成「用户说的话」
      from agentscope.message import UserMsg
      # OpenAIChatModel 是 OpenAI 兼容协议的聊天模型实现
      from agentscope.model import OpenAIChatModel
      
      # override=True 表示 .env 里的值优先于系统已有环境变量，改配置后立即生效
      load_dotenv(override=True)
      
      # 配置全部从环境变量读，别写死在代码里。换模型只改 .env，代码一行不动。
      API_KEY = os.getenv("OPENAI_API_KEY", "")  # 密钥；第二个参数是取不到时的默认值
      BASE_URL = os.getenv("OPENAI_BASE_URL", "")  # 留空则走 OpenAI 官方地址
      MODEL_NAME = os.getenv("OPENAI_MODEL", "")  # 模型名，必须自己在 .env 里配，没有默认值
      
      PROMPT = "> "  # 输入提示符
      # 一组退出指令，大小写不敏感（比较时统一转小写）
      EXIT_WORDS = {"/exit", "/quit", "exit", "quit", "q"}
      
      
      def build_model() -> OpenAIChatModel:
          """造一个模型实例。后面每一章都复用它。"""
          return OpenAIChatModel(
              # 这里的 key 必填，base_url 为空时传 None，让 SDK 用官方默认地址
              credential=OpenAICredential(
                  api_key=API_KEY,
                  base_url=BASE_URL or None,  # 空字符串是假值，这里顺便转成 None
              ),
              model=MODEL_NAME,  # 指定要调用的模型
          )
      
      
      async def chat_loop(agent: Agent) -> None:
          """读一行 -> 问一句 -> 打一句，直到你说退出。
      
          这个 while 循环不是框架要求的，写它只为了两件事。
          1. 你可以连着问，像真的在用一个助手，而不是跑一次脚本看一行输出；
          2. 你会亲眼看到"对话是有记忆的"——历史存在 Agent 对象里，
             每次 reply() 都会把之前几轮一起带进模型，所以第二句里出现"它"时，Agent 知道你在指谁。
          """
          while True:  # 死循环，靠下面的 return 退出
              # Ctrl+C 和 Ctrl+D（管道结束）都当作"我要走了"，而不是抛一堆堆栈
              try:
                  # input() 是阻塞式读取一行；strip() 去掉首尾空白（含换行）
                  text = input(PROMPT).strip()
              # KeyboardInterrupt 对应 Ctrl+C，EOFError 对应输入流结束（Ctrl+D 或管道关闭）
              except (KeyboardInterrupt, EOFError):
                  print("\n（已退出）")
                  return  # 结束整个对话循环
      
              if not text:  # 空行直接跳过，不浪费一次模型调用
                  continue
              if text.lower() in EXIT_WORDS:  # 命中退出词就收工
                  print("（已退出）")
                  return
      
              try:
                  # reply 内部会跑完整个「推理-行动」循环，返回最终消息
                  # 把用户输入包装成 UserMsg 交给 Agent，Agent 自己维护历史
                  reply = await agent.reply(UserMsg(name="user", content=text))
                  # get_text_content() 取出消息里的纯文本部分并打印
                  print(reply.get_text_content())
              except Exception as exc:  # noqa: BLE001
                  # 网络抖动、key 过期、额度用光——都只让这一轮失败，不该把整个会话打死。
                  # 第 12 章会把这里换成框架自带的错误对象。
                  # type(exc).__name__ 打出异常类名，便于快速定位是哪类问题
                  print(f"[出错] {type(exc).__name__}: {exc}")
                  print("  先查 .env 里的 BASE_URL 与 MODEL 是否配对，常见错误见 1.5 节。")
      
      
      async def main() -> None:
          # 创建 Agent 实例，名字、人设、模型三样齐了就能聊
          agent = Agent(
              name="Buddy",  # 它自己的名字，会出现在消息的 name 字段里
              system_prompt=(  # 系统提示 = 人设与行为约束，每轮都会带给模型
                  "你叫 Buddy，是一个住在命令行里的工作助手。"
                  "说话直接、简短，不超过两句话。"
              ),
              model=build_model(),  # 复用上面造的模型
          )
      
          print("Buddy 已就位（第 1 章版本，还没有工具，只能聊天。输入 /exit 退出）")
          await chat_loop(agent)  # 进入对话循环，直到用户退出
      
      
      if __name__ == "__main__":  # 只有直接运行本文件时才执行，被 import 时不执行
          # except Exception 抓不到 KeyboardInterrupt（它是 BaseException），
          # 所以"模型正在输出时按 Ctrl+C"要在这里接住，否则会弹一堆堆栈。
          try:
              asyncio.run(main())  # 启动事件循环，运行 main() 协程
          except KeyboardInterrupt:
              print("\n（已中断）")
      ```
      运行
      ` cd code/ch01 && python main.py `
      <img width="1450" height="256" alt="image" src="https://github.com/user-attachments/assets/7b3b5498-ddcd-4603-ada5-29642479bfd8" />

