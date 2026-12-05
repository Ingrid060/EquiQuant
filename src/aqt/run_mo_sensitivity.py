"""MO 敏感度分析子进程入口。

将 Model Optimizer 敏感度分析放到独立子进程中执行，分析完成后子进程退出，
NPU 驱动/HCCL 通信域资源由操作系统彻底回收，避免污染主进程的 NPU 状态。

根因：MO 的 auto_quantize 在主进程内加载 57GB 模型到 NPU 后，即使
del model + gc + empty_cache，NPU 驱动层/HCCL 仍有残留状态，导致后续
vLLM 的 NPU graph replay hang（31 分钟后 NPU error 507011 崩溃）。
Trial 1（clean restart）正常，Trial 2/3（MO re-solve 后）必 hang。
子进程隔离后，主进程的 NPU context 从未被 MO 初始化，彻底避免污染。

参照 MSE 方法的 _compute_sensitivity_scores_cmd 子进程模式。

用法：
    python -m src.aqt.run_mo_sensitivity \
        --model-path /tmp/models/Qwen3-30B-A3B \
        --calib-data-path /opt/wyy/datasets/... \
        --save-dir /opt/wyy/code/EquiQuant/workspace/aqt_results/minmax \
        --sensitivity-scores-save-path .../sensitivity_scores.json \
        --mo-config-json /tmp/mo_config.json \
        --disabled-layers-json /tmp/disabled_layers.json \
        --reuse-damage-model \
        --result-json /tmp/mo_result.json
"""
import argparse
import json
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="MO sensitivity analysis subprocess entry"
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--calib-data-path", required=True)
    parser.add_argument("--save-dir", required=True)
    parser.add_argument("--sensitivity-scores-save-path", required=True)
    parser.add_argument("--mo-config-json", required=True,
                        help="JSON file containing mo_config dict")
    parser.add_argument("--disabled-layers-json", default="",
                        help="JSON file containing disabled_layers list")
    parser.add_argument("--reuse-damage-model", action="store_true",
                        help="Reuse cached damage_model, only re-solve ILP/LP")
    parser.add_argument("--result-json", required=True,
                        help="Output JSON file for result summary")
    args = parser.parse_args()

    # 加载 mo_config
    with open(args.mo_config_json, "r") as f:
        mo_config = json.load(f)

    # 加载 disabled_layers
    disabled_layers = None
    if args.disabled_layers_json and os.path.exists(args.disabled_layers_json):
        with open(args.disabled_layers_json, "r") as f:
            disabled_layers = json.load(f)

    # 导入并执行 MO 敏感度分析
    # 注意：import 必须在 ASCEND_RT_VISIBLE_DEVICES 环境变量设置之后，
    # 因为 mo_sensitivity.py 内部会在 import torch_npu 之前检查并设置该变量。
    from src.aqt.mo_sensitivity import run_mo_sensitivity_analysis

    result = run_mo_sensitivity_analysis(
        model_path=args.model_path,
        calib_data_path=args.calib_data_path,
        save_dir=args.save_dir,
        sensitivity_scores_save_path=args.sensitivity_scores_save_path,
        mo_config=mo_config,
        disabled_layers=disabled_layers,
        reuse_damage_model=args.reuse_damage_model,
    )

    if result is None:
        print("ERROR: MO sensitivity analysis returned None", file=sys.stderr)
        # 写入失败标记
        with open(args.result_json, "w") as f:
            json.dump({"status": "failed"}, f)
        sys.exit(1)

    # 结果中可能包含不可序列化的对象，只保存可序列化的摘要
    # run_mo_sensitivity_analysis 内部已将完整结果保存到 save_dir 下的文件，
    # 这里只回传状态和关键路径，主进程从文件读取完整结果。
    result_summary = {
        "status": "ok",
        "save_dir": args.save_dir,
        "sensitivity_scores_save_path": args.sensitivity_scores_save_path,
        "hybrid_quant_schema_path": os.path.join(args.save_dir, "mo_hybrid_quant_schema.json"),
        "layer_configs_path": os.path.join(args.save_dir, "mo_layer_configs.json"),
        "state_dict_path": os.path.join(args.save_dir, "mo_state_dict.json"),
    }
    with open(args.result_json, "w") as f:
        json.dump(result_summary, f, indent=2)

    print(f"MO sensitivity analysis completed. Result: {result_summary}")


if __name__ == "__main__":
    main()
