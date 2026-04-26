.PHONY: help install run test clean start stop status restart web agent

SHELL := /bin/bash
PYTHON := python3
LOG_DIR := .log

# 创建日志目录
$(LOG_DIR):
	mkdir -p $(LOG_DIR)

# 帮助信息
help:
	@echo "古诗智能问答系统 - Makefile 管理脚本"
	@echo ""
	@echo "用法: make <目标>"
	@echo ""
	@echo "服务管理:"
	@echo "  make start      启动所有服务 (agent + web)"
	@echo "  make stop       停止所有服务"
	@echo "  make restart    重启所有服务"
	@echo "  make status     查看服务状态"
	@echo ""
	@echo "单独服务管理:"
	@echo "  make agent      启动 Agent 服务 (端口5000)"
	@echo "  make web        启动 Web 服务 (端口5001)"
	@echo ""
	@echo "测试:"
	@echo "  make test       运行对话测试 (默认3轮)"
	@echo "  make test N=5   运行对话测试 (N轮)"
	@echo ""
	@echo "清理:"
	@echo "  make clean      停止所有服务并清理日志"
	@echo "  make logs       查看最近日志"

# 检查服务是否运行
define check_service
	@if pgrep -f "$(1)" > /dev/null 2>&1; then \
		echo "$(2) 服务: 运行中 (PID: $$(pgrep -f '$(1)' | head -1))"; \
	else \
		echo "$(2) 服务: 未运行"; \
	fi
endef

# 查看服务状态
status:
	$(call check_service,agent/server:app,Agent)
	$(call check_service,web/app.py,Web)
	$(call check_service,model_server/embedding_server.py,Embedding)
	$(call check_service,model_server/llm_server.py,LLM)

# 启动 Agent 服务
agent: $(LOG_DIR)
	@echo "启动 Agent 服务 (端口9001)..."
	@cd /mnt/e/test/proj/Cpgentrans && \
		nohup $(PYTHON) -m uvicorn agent.server:app --host 0.0.0.0 --port 9001 \
		> $(LOG_DIR)/agent.log 2>&1 & \
		echo $! > $(LOG_DIR)/agent.pid
	@echo "Agent 服务已启动 (PID: $$(cat $(LOG_DIR)/agent.pid))"
	@sleep 1
	@tail -n 3 $(LOG_DIR)/agent.log

# 启动 Web 服务
web: $(LOG_DIR)
	@echo "启动 Web 服务 (端口9000)..."
	@cd /mnt/e/test/proj/Cpgentrans && \
		nohup $(PYTHON) web/app.py \
		> $(LOG_DIR)/web.log 2>&1 & \
		echo $! > $(LOG_DIR)/web.pid
	@echo "Web 服务已启动 (PID: $$(cat $(LOG_DIR)/web.pid))"
	@sleep 1
	@tail -n 3 $(LOG_DIR)/web.log

# 启动所有服务
start: $(LOG_DIR)
	@echo "启动所有服务..."
	@make agent
	@make web
	@echo ""
	@echo "所有服务已启动"
	@make status

# 停止 Agent 服务
stop-agent:
	@if [ -f $(LOG_DIR)/agent.pid ]; then \
		PID=$$(cat $(LOG_DIR)/agent.pid); \
		if ps -p $$PID > /dev/null 2>&1; then \
			kill $$PID && echo "Agent 服务已停止 (PID: $$PID)"; \
			rm -f $(LOG_DIR)/agent.pid; \
		else \
			echo "Agent 服务未运行"; \
			rm -f $(LOG_DIR)/agent.pid; \
		fi; \
	else \
		if pgrep -f "agent.server:app" > /dev/null 2>&1; then \
			pgrep -f "agent.server:app" | xargs kill 2>/dev/null && echo "Agent 服务已停止"; \
		else \
			echo "Agent 服务未运行"; \
		fi; \
	fi

# 停止 Web 服务
stop-web:
	@if [ -f $(LOG_DIR)/web.pid ]; then \
		PID=$$(cat $(LOG_DIR)/web.pid); \
		if ps -p $$PID > /dev/null 2>&1; then \
			kill $$PID && echo "Web 服务已停止 (PID: $$PID)"; \
			rm -f $(LOG_DIR)/web.pid; \
		else \
			echo "Web 服务未运行"; \
			rm -f $(LOG_DIR)/web.pid; \
		fi; \
	else \
		if pgrep -f "web/app.py" > /dev/null 2>&1; then \
			pgrep -f "web/app.py" | xargs kill 2>/dev/null && echo "Web 服务已停止"; \
		else \
			echo "Web 服务未运行"; \
		fi; \
	fi

# 停止所有服务
stop: stop-agent stop-web
	@echo "所有服务已停止"

# 重启所有服务
restart: stop start

# 运行测试
test: $(LOG_DIR)
	@echo "运行对话测试 (N=$(N), 默认3)..."
	@cd /mnt/e/test/proj/Cpgentrans && $(PYTHON) test/test_conversation.py $(N)

# 查看日志
logs:
	@echo "=== Agent 日志 (最近10行) ==="
	@tail -n 10 $(LOG_DIR)/agent.log 2>/dev/null || echo "无日志文件"
	@echo ""
	@echo "=== Web 日志 (最近10行) ==="
	@tail -n 10 $(LOG_DIR)/web.log 2>/dev/null || echo "无日志文件"

# 清理日志和PID文件
clean:
	@echo "停止所有服务..."
	@make stop
	@echo "清理日志和PID文件..."
	@rm -rf $(LOG_DIR)/*.log $(LOG_DIR)/*.pid
	@echo "清理完成"
