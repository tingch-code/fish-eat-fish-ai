import numpy as np
import os
import logging
import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Any, Tuple, Optional

# 创建config模块的logger
logger = logging.getLogger('fish_game.config')

# ================================= 基础配置类 =================================
@dataclass
class GameConfig:
    """游戏基础配置"""
    # 游戏窗口配置
    game_window: Dict[str, int] = field(default_factory=lambda: {
        "top": 100,    # 游戏窗口左上角Y坐标
        "left": 200,   # 游戏窗口左上角X坐标
        "width": 800,  # 游戏窗口宽度
        "height": 600  # 游戏窗口高度
    })
    game_window_title: str = "鱼吃鱼"
    
    # 按键映射
    action_map: List[Tuple[str, str]] = field(default_factory=lambda: [
        # 基本8方向移动 (0-7)
        ("move", "up"),        # 0: 上
        ("move", "down"),      # 1: 下
        ("move", "left"),      # 2: 左
        ("move", "right"),     # 3: 右
        ("move", "up+left"),   # 4: 左上
        ("move", "up+right"),  # 5: 右上
        ("move", "down+left"), # 6: 左下
        ("move", "down+right"),# 7: 右下
        
        # 移动+咬动作 (8-15)
        ("move+func", "up+space"),        # 8: 上+咬
        ("move+func", "down+space"),      # 9: 下+咬
        ("move+func", "left+space"),      # 10: 左+咬
        ("move+func", "right+space"),     # 11: 右+咬
        ("move+func", "up+left+space"),   # 12: 左上+咬
        ("move+func", "up+right+space"),  # 13: 右上+咬
        ("move+func", "down+left+space"), # 14: 左下+咬
        ("move+func", "down+right+space"),# 15: 右下+咬
        
        # 移动+加速动作 (16-23)
        ("move+func", "up+shift"),        # 16: 上+加速
        ("move+func", "down+shift"),      # 17: 下+加速
        ("move+func", "left+shift"),      # 18: 左+加速
        ("move+func", "right+shift"),     # 19: 右+加速
        ("move+func", "up+left+shift"),   # 20: 左上+加速
        ("move+func", "up+right+shift"),  # 21: 右上+加速
        ("move+func", "down+left+shift"), # 22: 左下+加速
        ("move+func", "down+right+shift") # 23: 右下+加速
    ])
    
    # 视觉识别参数
    player_fish_lower_hsv: np.ndarray = field(default_factory=lambda: np.array([10, 100, 100]))  # 橙色鱼的低阈值
    player_fish_upper_hsv: np.ndarray = field(default_factory=lambda: np.array([25, 255, 255]))  # 橙色鱼的高阈值
    accel_lower_hsv: np.ndarray = field(default_factory=lambda: np.array([0, 120, 120]))        # 红色加速特效
    accel_upper_hsv: np.ndarray = field(default_factory=lambda: np.array([10, 255, 255]))
    
    # 游戏逻辑参数
    eat_threshold: int = 3                      # 吃鱼半径变化阈值
    bite_range: int = 30                        # 咬动作有效距离
    restart_template_threshold: float = 0.8     # 重新开始按钮匹配阈值
    restart_template_path: str = "./img/restart_button.png"  # 重启按钮模板路径
    dead_icon_path: str = "./img/dead_icon.png"  # 死亡图标模板路径
    summary_icon_path: str = "./img/summary_icon.png"  # 总结图标模板路径
    start_icon_path: str = "./img/start_game.png"  # 开始游戏图标模板路径
    min_fish_area: int = 50                     # 过滤小噪点

@dataclass
class RLConfig:
    """强化学习基础配置"""
    total_train_steps: int = 250000   # 进一步增加总训练步数以提高性能
    
    # 优化器和学习率参数
    learning_rate: float = 3e-5       # 初始学习率
    optimizer_type: str = "adam"       # 优化器类型：adam, adamw, rmsprop
    
    # 学习率调度参数
    use_lr_schedule: bool = True      # 是否使用学习率调度
    lr_schedule_type: str = "linear"   # 学习率调度类型：linear, exponential, cosine
    lr_decay_rate: float = 0.1        # 学习率衰减率
    lr_decay_steps: int = 100000      # 学习率衰减步数
    
    # 经验回放参数
    buffer_size: int = 200000         # 大幅增大经验池以存储更多经验，支持更长时间的训练
    learning_starts: int = 15000      # 进一步增加延迟学习步数，确保经验池有足够样本
    batch_size: int = 128             # 保持批次大小以平衡性能和内存
    
    # 算法核心参数
    gamma: float = 0.995              # 稍微提高折扣因子，更注重长期奖励
    log_interval: int = 100           # 保持日志频率以便更好地监控训练
    target_update_interval: int = 2000  # 增加目标网络更新间隔，提高稳定性
    
    # 探索策略参数
    exploration_initial_eps: float = 1.0  # 初始探索率
    exploration_fraction: float = 0.2     # 增加探索率衰减的步数比例，延长探索期
    exploration_final_eps: float = 0.02   # 稍微提高最终探索率，保持一定探索
    
    # 内在奖励机制参数
    intrinsic_reward_weight: float = 0.1  # 内在奖励权重
    curiosity_scale: float = 1.0          # 好奇心奖励缩放因子
    
    # 模型保存参数
    save_interval: int = 5000         # 保持模型保存频率
    model_save_path: str = "./model/"  # 模型保存路径
    log_save_path: str = "./logs/"    # 日志保存路径
    eval_freq: int = 2000             # 保持评估频率
    n_eval_episodes: int = 10         # 保持评估回合数以获得更准确的评估结果

@dataclass
class CNNConfig:
    """CNN特定配置"""
    # 输入尺寸
    input_width: int = 128            # 保持输入宽度以平衡性能和细节
    input_height: int = 128           # 保持输入高度以平衡性能和细节
    input_channels: int = 3           # CNN输入通道数（RGB为3，保留彩色信息）
    stack_frames: int = 8             # 增加帧堆叠数以捕获更长的时序信息，支持更远距离策略
    frame_stack: int = 8              # 兼容属性，与stack_frames相同
    enhance_contrast: bool = True     # 保持对比度增强以提高特征可读性
    
    # CNN模型参数
    cnn_features_dim: int = 2048      # 大幅增加特征维度以提高表达能力
    net_arch: List[int] = field(default_factory=lambda: [1024, 512, 256])  # 增加网络深度，使用更深的架构
    
    # CNN特定学习率
    cnn_learning_rate: float = 3e-5   # 保持较低学习率以获得更稳定的训练
    cnn_buffer_size: int = 300000     # 大幅增大CNN经验池以存储更多经验，支持更长时间的训练
    
    # 兼容属性
    resize_width: int = 128           # 与input_width相同
    resize_height: int = 128          # 与input_height相同
    
    def __post_init__(self):
        # 确保兼容属性与主要属性保持一致
        self.frame_stack = self.stack_frames
        self.resize_width = self.input_width
        self.resize_height = self.input_height

# 移除MLConfig类，只保留CNN相关配置

@dataclass
class AugmentationConfig:
    """数据增强配置"""
    # 基础增强开关
    enable: bool = True  # 是否启用数据增强
    enable_random_crop: bool = True
    enable_random_flip: bool = False  # 保持禁用水平翻转，避免方向感混淆
    enable_brightness_contrast: bool = True
    enable_noise: bool = True
    enable_rotation: bool = True      # 启用轻微旋转，增加数据多样性
    enable_shearing: bool = True      # 新增：启用剪切变换
    enable_translation: bool = True   # 新增：启用平移变换
    
    # 增强参数
    crop_scale_min: float = 0.8       # 进一步扩大裁剪范围以增加多样性
    crop_scale_max: float = 1.0       # 随机裁剪最大比例
    brightness_range: Tuple[float, float] = (0.6, 1.4)  # 进一步扩大亮度调整范围
    contrast_range: Tuple[float, float] = (0.6, 1.4)    # 进一步扩大对比度调整范围
    noise_std: float = 0.02           # 稍微降低噪声标准差，避免过度干扰
    rotation_range: int = 5           # 轻微旋转范围，避免破坏游戏结构
    shear_range: float = 0.05         # 剪切变换范围
    translation_range: float = 0.05   # 平移变换范围
    
    # 增强概率
    crop_probability: float = 0.5     # 调整裁剪概率
    brightness_contrast_probability: float = 0.7  # 增加亮度对比度调整概率
    noise_probability: float = 0.3    # 调整噪声添加概率
    rotation_probability: float = 0.4  # 旋转概率
    shearing_probability: float = 0.3  # 剪切概率
    translation_probability: float = 0.3  # 平移概率

@dataclass
class RewardConfig:
    """奖励机制配置"""
    # 奖励
    reward_eat: float = 35.0             # 大幅增加吃到鱼的奖励，强化捕食行为
    reward_bite_hit: float = 12.0        # 增加咬中鱼的额外奖励，鼓励精准攻击
    reward_survive_per_step: float = 0.2  # 增加每步存活奖励，鼓励长期生存
    reward_accel_success: float = 5.0    # 增加加速避险成功奖励，强化有效避险
    reward_avoid_big_fish: float = 3.0   # 增加远离大鱼的奖励，提高生存能力
    reward_progress: float = 2.0         # 增加得分进步奖励，鼓励整体进步
    reward_exploration: float = 0.2      # 增加探索奖励，鼓励智能体探索新区域
    reward_eat_small_fish: float = 40.0  # 新增：吃小鱼的额外奖励（小鱼更容易捕食）
    reward_eat_large_fish: float = 60.0  # 新增：吃大鱼的额外奖励（大鱼更难捕食）
    reward_maintain_safe_distance: float = 0.5  # 新增：保持安全距离的持续奖励
    reward_bite_chain: float = 5.0       # 新增：连续咬中奖励，鼓励连击
    
    # 惩罚
    punish_dead: float = -100.0          # 保持死亡惩罚，强调生存重要性
    punish_hit_border: float = -15.0     # 增加撞边界惩罚，避免频繁撞墙
    punish_accel_failed: float = -5.0    # 保持加速无效惩罚
    punish_bite_miss: float = -3.0       # 增加咬空惩罚，减少无效动作
    punish_accel_hit_border: float = -25.0  # 增加加速时撞边界惩罚，避免危险加速
    punish_stuck: float = -1.5           # 增加卡住不动的惩罚，鼓励持续移动
    punish_near_big_fish: float = -0.8   # 增加靠近大鱼的惩罚，强化避险行为
    punish_near_multiple_big_fish: float = -2.0  # 新增：同时靠近多条大鱼的额外惩罚
    punish_wasted_accel: float = -2.0    # 新增：在安全情况下使用加速的惩罚，鼓励节省加速

# ================================= 全局配置实例 =================================
# 实例化配置类
game_config = GameConfig()
rl_config = RLConfig()
cnn_config = CNNConfig()
# 移除ml_config实例，只保留CNN相关配置
augmentation_config = AugmentationConfig()
reward_config = RewardConfig()

# ================================= 向后兼容的常量 =================================
# 为了保持与旧代码的兼容性，保留原有的常量名称
GAME_WINDOW = game_config.game_window
GAME_WINDOW_TITLE = game_config.game_window_title
ACTION_MAP = game_config.action_map

PLAYER_FISH_LOWER_HSV = game_config.player_fish_lower_hsv
PLAYER_FISH_UPPER_HSV = game_config.player_fish_upper_hsv
ACCEL_LOWER_HSV = game_config.accel_lower_hsv
ACCEL_UPPER_HSV = game_config.accel_upper_hsv

EAT_THRESHOLD = game_config.eat_threshold
BITE_RANGE = game_config.bite_range
RESTART_TEMPLATE_THRESHOLD = game_config.restart_template_threshold
MIN_FISH_AREA = game_config.min_fish_area

TOTAL_TRAIN_STEPS = rl_config.total_train_steps
LEARNING_RATE = rl_config.learning_rate
BUFFER_SIZE = rl_config.buffer_size
LEARNING_STARTS = rl_config.learning_starts
BATCH_SIZE = rl_config.batch_size
GAMMA = rl_config.gamma
LOG_INTERVAL = rl_config.log_interval

REWARD_EAT = reward_config.reward_eat
REWARD_BITE_HIT = reward_config.reward_bite_hit
REWARD_SURVIVE_PER_STEP = reward_config.reward_survive_per_step
REWARD_ACCEL_SUCCESS = reward_config.reward_accel_success
REWARD_AVOID_BIG_FISH = reward_config.reward_avoid_big_fish

PUNISH_DEAD = reward_config.punish_dead
PUNISH_HIT_BORDER = reward_config.punish_hit_border
PUNISH_ACCEL_FAILED = reward_config.punish_accel_failed
PUNISH_BITE_MISS = reward_config.punish_bite_miss
PUNISH_ACCEL_HIT_BORDER = reward_config.punish_accel_hit_border

# ================================= 辅助函数 =================================
def create_directory_if_not_exists(directory: str) -> None:
    """创建目录（如果不存在）"""
    if not os.path.exists(directory):
        os.makedirs(directory)
        logger.info(f"创建目录: {directory}")

def get_model_path(model_type: str, use_augmentation: bool = False, suffix: str = "", score: Optional[int] = None) -> str:
    """
    获取模型保存路径
    
    Args:
        model_type: 模型类型 ('cnn')
        use_augmentation: 是否使用数据增强
        suffix: 文件名后缀
        score: 可选，得分信息，用于命名模型
        
    Returns:
        完整的模型路径
    """
    # 确保保存目录存在
    create_directory_if_not_exists(rl_config.model_save_path)
    
    # 构建文件名
    aug_str = "_aug" if use_augmentation else ""
    suffix_str = f"_{suffix}" if suffix else ""
    
    # 添加时间戳
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamp_str = f"_{timestamp}"
    
    # 添加得分信息（如果提供）
    score_str = f"_score{score}" if score is not None else ""
    
    return os.path.join(
        rl_config.model_save_path,
        f"fish_eat_fish_{model_type.lower()}{aug_str}{suffix_str}{timestamp_str}{score_str}"
    )

def get_log_path(model_type: str, use_augmentation: bool = False) -> str:
    """
    获取日志保存路径
    
    Args:
        model_type: 模型类型 ('cnn')
        use_augmentation: 是否使用数据增强
        
    Returns:
        日志目录路径
    """
    aug_str = "_aug" if use_augmentation else ""
    log_dir = os.path.join(rl_config.log_save_path, f"{model_type.lower()}{aug_str}")
    
    # 确保日志目录存在
    create_directory_if_not_exists(log_dir)
    
    return log_dir

def get_learning_rate(model_type: str = 'cnn') -> float:
    """
    获取学习率 - 现在只返回CNN的学习率
    
    Args:
        model_type: 模型类型 ('cnn')
        
    Returns:
        学习率
    """
    return cnn_config.cnn_learning_rate

def get_buffer_size(model_type: str = 'cnn', use_augmentation: bool = False) -> int:
    """
    获取缓冲区大小 - 现在只返回CNN的缓冲区大小
    
    Args:
        model_type: 模型类型 ('cnn')
        use_augmentation: 是否使用数据增强
        
    Returns:
        缓冲区大小
    """
    return cnn_config.cnn_buffer_size

def get_model_dir(model_type: str = 'cnn', use_augmentation: bool = False) -> str:
    """
    获取模型目录
    
    Args:
        model_type: 模型类型 ('cnn')
        use_augmentation: 是否使用数据增强
        
    Returns:
        模型目录路径
    """
    return get_model_path(model_type, use_augmentation)

def validate_config() -> bool:
    """
    验证配置参数的有效性 - 移除MLP相关验证
    
    Returns:
        配置是否有效
    """
    # 验证学习率
    if rl_config.learning_rate <= 0 or cnn_config.cnn_learning_rate <= 0:
        logger.error("错误：学习率必须为正数")
        return False
    
    # 验证缓冲区大小
    if rl_config.buffer_size <= 0 or cnn_config.cnn_buffer_size <= 0:
        logger.error("错误：缓冲区大小必须为正数")
        return False
    
    # 验证批次大小
    if rl_config.batch_size <= 0:
        logger.error("错误：批次大小必须为正数")
        return False
    
    # 验证CNN输入尺寸
    if cnn_config.input_width <= 0 or cnn_config.input_height <= 0 or cnn_config.input_channels <= 0:
        logger.error("错误：CNN输入尺寸必须为正数")
        return False
    
    # 验证折扣因子
    if not 0 <= rl_config.gamma <= 1:
        logger.error("错误：折扣因子必须在0到1之间")
        return False
    
    # 验证游戏配置
    if not isinstance(game_config.game_window_title, str):
        logger.error("错误：游戏窗口标题必须是字符串类型")
        return False
    
    # 验证奖励配置
    if reward_config.punish_dead >= 0:
        logger.error("错误：死亡惩罚应该是负数")
        return False
    
    logger.info("配置验证通过")
    return True

# 运行配置验证
if __name__ == "__main__":
    validate_config()
    logger.info(f"模型保存路径: {rl_config.model_save_path}")
    logger.info(f"日志保存路径: {rl_config.log_save_path}")
    logger.info(f"CNN输入尺寸: {cnn_config.input_width}x{cnn_config.input_height}x{cnn_config.input_channels}")
    logger.info(f"帧堆叠数: {cnn_config.stack_frames}")