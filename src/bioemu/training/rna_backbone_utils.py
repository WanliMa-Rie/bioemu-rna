"""
RNA backbone parsing helpers - 完全复用 rna_backbone/process_rna_pdb_files.py 的解析逻辑。

This module provides utilities to parse RNA PDB files by directly reusing the
parsing pipeline from rna_backbone_design:
    - parsers.process_chain_pdb() -> parsing.structure_to_XCS()
    - utils.parse_chain_feats_pdb()

This ensures consistency with the original RNAFrameFlow data processing.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from Bio import PDB

# -------------------------------------------------------------------------------------
# 直接复用 bioemu.rna_backbone 的解析模块 (本地包)
# Directly reuse the parsing modules from bioemu.rna_backbone (local package)
# -------------------------------------------------------------------------------------
from bioemu.rna_backbone.data import parsers
from bioemu.rna_backbone.data import utils as rna_utils
from bioemu.rna_backbone.data import vocabulary


def parse_rna_pdb(pdb_path: str, verbose: bool = False) -> Dict[str, Any]:
    """
    从PDB文件解析RNA结构 - 完全复用原始代码。
    
    Parse a PDB file using the same pipeline as process_rna_pdb_files.py:
    1. BioPython PDBParser
    2. parsers.process_chain_pdb() for each chain
    3. parsers.macromolecule_outputs_to_dict()
    4. utils.parse_chain_feats_pdb() to extract C4' backbone
    
    返回格式与原始 process_rna_pdb_files.py 完全一致。
    
    Args:
        pdb_path: PDB文件路径
        verbose: 是否打印详细信息
        
    Returns:
        Dict containing:
            - atom_positions: [N, 23, 3] 全原子坐标 (compact format)
                  每个残基23个原子, 顺序由 nucleotide_constants.atom_order 定义
                  坐标已居中 (以所有C4'质心为中心)
                  
            - atom_mask: [N, 23] 原子存在掩码
                  1.0 = 该原子存在于PDB中, 0.0 = 缺失
                  
            - aatype: [N] 序列索引 (vocabulary.restype_order)
                  每个残基的类型索引, RNA范围: a=21, c=22, g=23, t=24, u=25, x=26
                  用于查表计算扭转角、刚体帧等
                  
            - bb_positions: [N, 3] C4'骨架坐标 (已居中)
                  从 atom_positions[:, C4'_index, :] 提取
                  
            - bb_mask: [N] C4'原子掩码
                  1.0 = 该残基C4'原子存在, 0.0 = C4'缺失 (残基不完整)
                  
            - atom_b_factors: [N, 23] B因子 (温度因子)
                  反映原子位置的不确定性, 值越大越不稳定
                  
            - atom_deoxy: [N] DNA标记
                  True = DNA残基 (有T无U, 缺少2'-OH)
                  False = RNA残基
                  
            - molecule_type_encoding: [N, 4] 分子类型独热编码
                  [1,0,0,0] = 蛋白质
                  [0,1,0,0] = DNA
                  [0,0,1,0] = RNA
                  [0,0,0,1] = 其他
            
    Raises:
        ValueError: 如果结构不包含有效的RNA链
    """
    # -------------------------------------------------------------------------
    # Step 1: 使用BioPython解析PDB文件 (与原始代码一致)
    # -------------------------------------------------------------------------
    parser = PDB.PDBParser(QUIET=True)
    pdb_name = pdb_path.split("/")[-1].replace(".pdb", "")
    structure = parser.get_structure(pdb_name, pdb_path)
    
    # 提取所有链 (与原始代码一致)
    struct_chains = {chain.id.upper(): chain for chain in structure.get_chains()}
    
    # -------------------------------------------------------------------------
    # Step 2: 处理每条链 (与原始代码一致)
    # -------------------------------------------------------------------------
    struct_feats = []
    
    for chain_id, chain in struct_chains.items():
        # 转换chain id为整数 (与原始代码一致)
        chain_index = rna_utils.chain_str_to_int(chain_id)
        
        # 调用原始的 process_chain_pdb 函数
        chain_mol = parsers.process_chain_pdb(
            chain, chain_index, chain_id, verbose=verbose
        )
        
        if chain_mol is None:
            # 既不是蛋白也不是核酸链
            continue
        
        # 只处理核酸链 (RNA)
        if chain_mol[-1]["molecule_type"] != "na":
            continue
        
        # 检查是否是RNA (非DNA)
        if chain_mol[-1]["deoxy"].all().item():
            # 这是DNA链，跳过
            if verbose:
                print(f"Skipping DNA chain {chain_id}")
            continue
        
        # -------------------------------------------------------------------------
        # Step 3: 转换为字典格式 (与原始代码一致)
        # -------------------------------------------------------------------------
        chain_mol_constants = chain_mol[-1]["molecule_constants"]
        chain_mol_backbone_atom_name = chain_mol[-1]["molecule_backbone_atom_name"]
        
        chain_dict = parsers.macromolecule_outputs_to_dict(chain_mol)
        
        # -------------------------------------------------------------------------
        # Step 4: 解析骨架特征 (与原始代码一致)
        # -------------------------------------------------------------------------
        chain_dict = rna_utils.parse_chain_feats_pdb(
            chain_feats=chain_dict,
            molecule_constants=chain_mol_constants,
            molecule_backbone_atom_name=chain_mol_backbone_atom_name,
        )
        
        struct_feats.append(chain_dict)
    
    # -------------------------------------------------------------------------
    # Step 5: 检查是否找到有效的RNA链
    # -------------------------------------------------------------------------
    if not struct_feats:
        raise ValueError(
            f"PDB file {pdb_path} does not contain any valid RNA chains. "
            "No nucleic acid chains (non-DNA) were found."
        )
    
    # -------------------------------------------------------------------------
    # Step 6: 合并所有链的特征 (如果有多条链)
    # -------------------------------------------------------------------------
    if len(struct_feats) == 1:
        return struct_feats[0]
    else:
        return rna_utils.concat_np_features(struct_feats, add_batch_dim=False)


def get_sequence_from_aatype(aatype: np.ndarray) -> str:
    """
    将aatype索引转换为序列字符串。
    
    Args:
        aatype: [N] 序列索引数组
        
    Returns:
        序列字符串 (大写RNA单字母代码)
    """
    sequence_chars = []
    for idx in aatype:
        if 0 <= idx < len(vocabulary.restypes):
            char = vocabulary.restypes[idx]
            # 小写字母表示核酸 (a, c, g, u)，转为大写
            sequence_chars.append(char.upper() if char.islower() else char)
        else:
            sequence_chars.append("X")
    return "".join(sequence_chars)


# -------------------------------------------------------------------------------------
# 辅助函数：序列比对 (保留，用于处理长度不匹配)
# -------------------------------------------------------------------------------------

def needleman_wunsch(seq_a: str, seq_b: str) -> Tuple[str, str]:
    """
    全局序列比对 (Needleman-Wunsch算法)。
    
    Args:
        seq_a: 第一个序列
        seq_b: 第二个序列
        
    Returns:
        (aligned_seq_a, aligned_seq_b) with gaps marked as '-'
    """
    match_score = 2
    mismatch_score = -1
    gap_penalty = -2
    
    n, m = len(seq_a), len(seq_b)
    scores = [[0] * (m + 1) for _ in range(n + 1)]
    trace = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        scores[i][0] = i * gap_penalty
        trace[i][0] = 1
    for j in range(1, m + 1):
        scores[0][j] = j * gap_penalty
        trace[0][j] = 2

    for i in range(1, n + 1):
        a = seq_a[i - 1]
        for j in range(1, m + 1):
            b = seq_b[j - 1]
            diag = scores[i - 1][j - 1] + (match_score if a == b else mismatch_score)
            up = scores[i - 1][j] + gap_penalty
            left = scores[i][j - 1] + gap_penalty
            best = diag
            direction = 0
            if up > best:
                best = up
                direction = 1
            if left > best:
                best = left
                direction = 2
            scores[i][j] = best
            trace[i][j] = direction

    aligned_a: List[str] = []
    aligned_b: List[str] = []
    i, j = n, m
    
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            direction = trace[i][j]
        elif i > 0:
            direction = 1
        else:
            direction = 2
            
        if direction == 0:
            aligned_a.append(seq_a[i - 1])
            aligned_b.append(seq_b[j - 1])
            i -= 1
            j -= 1
        elif direction == 1:
            aligned_a.append(seq_a[i - 1])
            aligned_b.append("-")
            i -= 1
        else:
            aligned_a.append("-")
            aligned_b.append(seq_b[j - 1])
            j -= 1

    aligned_a.reverse()
    aligned_b.reverse()
    return "".join(aligned_a), "".join(aligned_b)


def alignment_mask(struct_seq: str, rep_seq: str) -> List[float]:
    """
    构建比对掩码，标记与代表序列匹配的残基。
    
    Args:
        struct_seq: 结构序列
        rep_seq: 代表序列
        
    Returns:
        List of floats (1.0 or 0.0)
    """
    aligned_struct, aligned_rep = needleman_wunsch(struct_seq, rep_seq)
    
    mask: List[float] = []
    for aa_struct, aa_rep in zip(aligned_struct, aligned_rep):
        if aa_struct == "-":
            continue
        if aa_rep == "-" or aa_struct == "X" or aa_rep == "X":
            mask.append(0.0)
        elif aa_struct == aa_rep:
            mask.append(1.0)
        else:
            mask.append(0.0)
    return mask
