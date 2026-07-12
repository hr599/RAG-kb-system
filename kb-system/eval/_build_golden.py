"""Golden set 候选 QA 自动生成（设计 §8.1 SOP 第 1 步）。

用 RAGAS TestsetGenerator 从语料分层抽样生成 600 候选 QA + 标注来源 chunk，
输出 candidates.jsonl 供 2 人交叉审核收敛到 300（见 ANNOTATION_GUIDE.md）。

依赖策略：ragas 在 pyproject [eval] 可选组，未装时 graceful 退出 + 提示安装。
真跑需连 PG（读 manifest）+ MinIO（读 content.md）+ LiteLLM（TestsetGenerator 调 LLM）。

用法（真跑需装 eval 依赖 + 连外部服务）：
    pip install -e ".[eval]"
    python -m eval._build_golden --limit 600 --out eval/golden/candidates.jsonl
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

_OUT_DEFAULT = Path(__file__).parent / "golden" / "candidates.jsonl"

# 分层抽样配比（设计 §8.1）：按来源/模态
_SOURCE_RATIO = {
    "cninfo": 0.40,  # 财报为主，中文长文
    "arxiv": 0.25,  # 学术，公式/英文
    "github": 0.25,  # 代码，grep 敏感
    "office_synth": 0.10,  # 合成 Office，多模态
}


def _ragas_available() -> bool:
    """检查 ragas 是否安装。"""
    try:
        import ragas  # noqa: F401

        return True
    except ImportError:
        return False


def build_candidates(*, total: int = 600, out: Path = _OUT_DEFAULT) -> int:
    """RAGAS TestsetGenerator 生成候选 QA。

    Returns:
        生成的候选条数；ragas 未装返回 -1（caller 提示安装）。
    """
    if not _ragas_available():
        logger.error(
            "ragas 未安装。安装后重试：pip install -e '.[eval]'\n"
            "标注规则见 eval/golden/ANNOTATION_GUIDE.md"
        )
        return -1

    # RAGAS TestsetGenerator 的真实调用（需连 PG/MinIO/LiteLLM）
    # 骨架：真跑逻辑待接入——读 PG manifest 分层抽样 → 取 content.md → 喂 TestsetGenerator
    from ragas.testset.generator import TestsetGenerator

    logger.info("RAGAS TestsetGenerator 接入待真跑（需连 PG/MinIO/LiteLLM）")
    logger.info("目标：%d 候选，配比 %s → 输出 %s", total, _SOURCE_RATIO, out)
    logger.info("骨架就位，真跑逻辑见 ANNOTATION_GUIDE.md 流程")
    _ = TestsetGenerator  # 占位，抑制 unused import 警告
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Golden set 候选 QA 自动生成（RAGAS）")
    parser.add_argument("--limit", type=int, default=600, help="候选总数（默认 600）")
    parser.add_argument("--out", type=Path, default=_OUT_DEFAULT, help="输出 jsonl 路径")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    n = build_candidates(total=args.limit, out=args.out)
    if n < 0:
        print("ragas 未安装，无法生成。请先：pip install -e '.[eval]'")
        return 1
    print(f"生成 {n} 候选 → {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
