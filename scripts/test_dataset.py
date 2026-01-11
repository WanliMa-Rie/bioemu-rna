import torch
import sys
from pathlib import Path
from bioemu.training.rna_cluster_dataset import RNAClusterDataset

# 1. 设置数据路径
DATA_ROOT = "/projects/u5cs/wanli/rna_ensemble_data"

def main():
    # 2. 初始化数据集
    print("正在载入数据集记录 (Dataset Records)... 可至 log_data.txt 查看详情")
    dataset = RNAClusterDataset(
        data_root=DATA_ROOT,
        split="val",
        val_ratio=0.01, 
        new_data=True,
        real_structure=True
    )

    # 重定向输出到文件
    with open("log_data.txt", "w", encoding="utf-8") as f:
        original_stdout = sys.stdout
        sys.stdout = f

        if len(dataset.records) > 0:
            record = dataset.records[10]
            
            print("\n" + " RNA Structure Record 详情 ".center(60, "="))
            print(f"结构 ID (Structure ID):   {record.structure_id}")
            print(f"簇 ID (Cluster ID):      {record.cluster_id}")
            print(f"序列 (Sequence):         {record.sequence}")
            print("-" * 60)
            
            # 有效性检查
            num_valid = int(record.bb_mask.sum().item())
            total_len = len(record.bb_mask)
            print(f"\n有效残基数 (Masked):      {num_valid} / {total_len}")
            
            if num_valid > 0:
                centroid = record.bb_positions[record.bb_mask.bool()].mean(dim=0)
                print(f"物理几何中心 (Å, 应接近 0): {centroid.tolist()}")
            
            print("=" * 60)
            
            # 对应的 ChemGraph
            print("\n[对比] 对应的 ChemGraph (即送入模型的数据):")
            chemgraph = dataset[0]  
            print(f"ChemGraph Pos 坐标:\n{chemgraph.pos}")
            print(f"ChemGraph node_labels (碱基索引):\n{chemgraph.node_labels}")
            print(f"ChemGraph node_lables shape: {chemgraph.node_labels.shape}")
            print(f"ChemGraph Residue Mask:\n{chemgraph.residue_mask}")
            print(f"ChemGraph Residue Mask shape: {chemgraph.residue_mask.shape}")
            
            if hasattr(chemgraph, 'single_embeds'):
                print(f"Single Embeds 形状: {chemgraph.single_embeds.shape}")
                print(f"Pair Embeds 形状:   {chemgraph.pair_embeds.shape}")

        else:
            print("错误：未能在该目录下找到有效的数据记录。")

        sys.stdout = original_stdout
    print("✓ 数据详情已保存至 log_data.txt")

if __name__ == "__main__":
    main()
