.DEFAULT_GOAL := run

ifeq ($(OS),Windows_NT)
  OMNI_PYTHON ?= python
else
  OMNI_PYTHON ?= python3
endif

.PHONY: help run dev setup build check test smoke clean

help: ## 显示可用命令说明
	@$(OMNI_PYTHON) scripts/dev.py help

run: ## 一键启动控制面与 Worker（自动按需准备依赖并构建）
	@$(OMNI_PYTHON) scripts/dev.py run

dev: ## 热更新开发模式（控制面 + Worker + Vite HMR :5173）
	@$(OMNI_PYTHON) scripts/dev.py dev

setup: ## 一键同步前端与 Python Worker 依赖
	@$(OMNI_PYTHON) scripts/dev.py setup

build: ## 构建前端生产产物与 Rust Workspace
	@$(OMNI_PYTHON) scripts/dev.py build

check: ## 运行全栈代码规范、类型检查与单元测试
	@$(OMNI_PYTHON) scripts/dev.py check

test: check ## check 的别名

smoke: ## 运行跨服务离线冒烟测试
	@$(OMNI_PYTHON) scripts/dev.py smoke

clean: ## 清理前端构建产物与本地临时数据库
	@$(OMNI_PYTHON) scripts/dev.py clean
