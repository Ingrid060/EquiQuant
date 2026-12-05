def _bootstrap_workspace():
    """
    2026-12-04: 先确定工作区根目录（config.yaml 的 workspace_base_dir）并写入环境变量
    EQ_WORKSPACE_BASE_DIR，再导入其余模块。
    必须放在最前面：logger 在被导入时就创建主日志文件，所有子进程也依赖这个环境变量。
    这里只导入 src.utils.paths，它不会触发 logger 的导入。
    """
    from src.utils.paths import bootstrap_workspace_env

    return bootstrap_workspace_env()


if __name__ == "__main__":
    _bootstrap_workspace()

    # 以下模块都会导入 logger（导入时即按工作区创建日志文件），必须放在 _bootstrap_workspace() 之后
    from src.modules import check_requirements
    from src.utils import set_global_args, get_config
    from src.core.engine import EquiQuantEngine

    if not check_requirements():
        exit()
    set_global_args()
    config = get_config()

    # 统一进入 EquiQuantEngine 端到端流程
    # Model Optimizer 的 Aumann-Shapley 敏感度分析通过配置
    # aqt_sensitivity_method: "aumann_shapley" 在 Step 0 中接入
    engine = EquiQuantEngine(config.raw_config)
    engine.run()
