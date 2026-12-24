"""移动八段的分阶段可复现评测，估计与评分分开运行。"""

import argparse
import json
from pathlib import Path


def main():
    """按选定阶段执行冻结、推断或独立评分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="先冻结激光结果、配对时间轴和共同分母")
    score = sub.add_parser("score", help="只对已冻结的整套结果评分")
    evidence = sub.add_parser("evidence", help="只用历史图像与冻结可见点计算运动证据")
    candidates = sub.add_parser("candidates", help="关联前查询两路可见候选，冻结逐点证据和轨迹号")
    controlled = sub.add_parser("controlled", help="合成平面慢移及静态负对照")
    support = sub.add_parser("support", help="同一扫激光邻域与补偿视觉的独立增量")
    support.add_argument("--base", type=Path, required=True)
    support.add_argument("--evidence", type=Path, required=True)
    for cmd in (freeze, score, evidence, candidates):
        cmd.add_argument("--source", type=Path, required=True)
        cmd.add_argument("--base", type=Path, required=True)
    for cmd in (score, evidence, controlled, support, candidates):
        cmd.add_argument("--output", type=Path, required=True)
    arm = score.add_mutually_exclusive_group()
    arm.add_argument("--evidence", type=Path)
    arm.add_argument("--candidates", type=Path, help="独立评分多时间窗跟踪与关联前的查询结果")
    score.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if args.command == "freeze":
        import baseline

        baseline.freeze(args.source, args.base)
    elif args.command == "support":
        from support import compare_support

        compare_support(args.base, args.evidence, args.output)
    elif args.command == "score":
        from evaluate import evaluate

        report = evaluate(args.source, args.base, args.output, evidence=args.evidence,
                          reference=args.reference, candidates=args.candidates)
        print(json.dumps(report["pooled"], indent=2, allow_nan=False))
    else:
        import cv2
        from evidence import controlled as run_controlled, run_evidence

        cv2.setNumThreads(4)
        if args.command == "candidates":
            from candidates import run_candidates

            run_candidates(args.source, args.base, args.output)
            return
        if args.command == "controlled":
            run_controlled(args.output)
        else:
            run_evidence(args.source, args.base, args.output)


if __name__ == "__main__":
    main()
