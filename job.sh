#!/bin/bash
#SBATCH --job-name=Bioemu          # 作业名称
#SBATCH --output=logs/train_%j.out       # 输出日志 (%j 会被替换为作业ID)
#SBATCH --error=logs/train_%j.err        # 错误日志
#SBATCH --time=20:00:00                  # 最大运行时间
#SBATCH --nodes=1                        # 节点数
#SBATCH --gres=gpu:1                     # GPU数量
#SBATCH --partition=workq                # 分区名称

# 可选：邮件通知（取消注释并填写邮箱）
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=wm385@exeter.ac.uk

# 创建日志目录
mkdir -p logs

# 打印作业信息
echo "========================================"
echo "作业ID: $SLURM_JOB_ID"
echo "作业名称: $SLURM_JOB_NAME"
echo "节点: $SLURM_NODELIST"
echo "开始时间: $(date)"
echo "工作目录: $(pwd)"
echo "工作说明："
cat <<'EOF'
回归 GVP

EOF
echo "========================================"
echo ""

# 激活conda环境（如果需要）
source ~/miniconda3/etc/profile.d/conda.sh
conda activate rna


# 修复临时目录问题
echo "检查临时目录设置..."
if [ -n "$TMPDIR" ]; then
    echo "  当前 TMPDIR: $TMPDIR"
    if [ ! -d "$TMPDIR" ]; then
        echo "  ⚠️  警告: TMPDIR 不存在，重置临时目录"
        export TMPDIR=$HOME/tmp
        mkdir -p $TMPDIR
        echo "  ✓ 新 TMPDIR: $TMPDIR"
    fi
else
    echo "  TMPDIR 未设置，使用默认位置"
    export TMPDIR=$HOME/tmp
    mkdir -p $TMPDIR
    echo "  ✓ TMPDIR: $TMPDIR"
fi
echo ""
    
# 打印GPU信息
echo "GPU信息:"
nvidia-smi
echo ""

# 运行训练脚本
echo "开始训练..."
echo "========================================"
echo ""

# 启动 BioEmu 训练
python src/bioemu/training/train.py --config config/training/config.yaml

echo ""
echo "========================================"
echo "训练完成"
echo "结束时间: $(date)"
echo "========================================"
