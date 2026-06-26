# Naxida Agent

基于 LangGraph + DeepSeek API 的最小多轮对话 agent，上下文以"完整历史拼接"的方式喂给模型，对话历史通过 SQLite checkpointer 持久化到本地，可跨进程续聊。

## 快速开始

```bash
cd /mnt/ssd/naxida_agent
pip install -r requirements.txt

cp .env.example .env
# 编辑 .env 填入真实 DEEPSEEK_API_KEY

# 让 src/ 进入 PYTHONPATH
export PYTHONPATH=src

python -m naxida_agent.cli --thread demo
```

退出输入 `exit` / `quit` / `:q`。

## 验证多轮记忆

```
you> 我叫小明
ai>  你好小明，...
you> 我叫什么名字？
ai>  你刚才告诉我你叫小明。
```

退出再启动同一个 thread，可继续上次对话：

```
python -m naxida_agent.cli --thread demo
you> 我刚才告诉你我叫什么？
ai>  小明
```

## 目录

```
src/naxida_agent/
  config.py   # 集中读取 env 配置
  llm.py      # DeepSeek (OpenAI 兼容) 客户端工厂
  state.py    # LangGraph AgentState
  graph.py    # 单节点图：START → call_model → END
  cli.py      # 终端 REPL
tests/
  test_smoke.py
data/
  naxida_agent.sqlite   # 运行时生成，存对话历史
```

## 测试

```bash
PYTHONPATH=src pytest tests/
```
