#!/bin/bash

# 虚拟环境激活脚本
# Virtual Environment Activation Script

echo "正在激活虚拟环境..."
echo "Activating virtual environment..."

# 检查虚拟环境是否存在
if [ ! -d "venv" ]; then
    echo "错误：虚拟环境不存在！请先运行 python3 -m venv venv 创建虚拟环境。"
    echo "Error: Virtual environment does not exist! Please run 'python3 -m venv venv' first."
    exit 1
fi

# 激活虚拟环境
source venv/bin/activate

echo "虚拟环境已激活！"
echo "Virtual environment activated!"
echo ""
echo "可用的命令："
echo "Available commands:"
echo "  python precipitation_analysis.py  - 运行降水分析"
echo "  python read_couplet_csv.py       - 运行对联数据分析"
echo "  pip list                         - 查看已安装的包"
echo "  deactivate                       - 退出虚拟环境"
echo ""
echo "要退出虚拟环境，请输入: deactivate"
echo "To deactivate virtual environment, type: deactivate"

# 启动一个新的shell会话，保持虚拟环境激活状态
exec $SHELL
