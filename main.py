import numpy as np
import logging
import os
from stable_baselines3 import DQN
from gym import spaces
import config as cfg
import cnn_env  # 导入CNN环境模块

# 配置日志系统
def setup_logging(log_dir):
    """设置日志系统，同时输出到控制台和文件"""
    # 创建日志目录
    cfg.create_directory_if_not_exists(log_dir)
    
    # 配置根日志记录器
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('fish_game_training')

# 全局变量声明
logger = None

def initialize_cnn_model(use_augmentation=True, use_tensorboard=True):
    """初始化基于CNN的DQN模型（直接处理游戏画面）"""
    global logger
    logger.info("初始化基于CNN的DQN模型...")
    
    # 创建基于CNN的游戏环境，配置数据增强
    env = cnn_env.FishGameCNNEnv(
        use_augmentation=use_augmentation,
        train_mode=True,
        augmentation_config=cfg.augmentation_config if use_augmentation else None
    )
    
    # 为CNN模型配置特殊的超参数
    log_path = cfg.get_log_path('cnn', use_augmentation)
    logger.info(f"TensorBoard日志路径: {log_path}")
    logger.info(f"是否启用TensorBoard: {use_tensorboard}")
    
    # 配置学习率调度
    if cfg.rl_config.use_lr_schedule:
        # 线性学习率调度
        def linear_schedule(initial_value=cfg.cnn_config.cnn_learning_rate):
            def func(progress_remaining):
                return initial_value * progress_remaining
            return func
        
        # 指数学习率调度
        def exponential_schedule(initial_value=cfg.cnn_config.cnn_learning_rate, decay_rate=cfg.rl_config.lr_decay_rate):
            def func(progress_remaining):
                return initial_value * (decay_rate ** (1 - progress_remaining))
            return func
        
        if cfg.rl_config.lr_schedule_type == 'linear':
            learning_rate = linear_schedule()
        elif cfg.rl_config.lr_schedule_type == 'exponential':
            learning_rate = exponential_schedule()
        else:
            learning_rate = cfg.cnn_config.cnn_learning_rate
    else:
        learning_rate = cfg.cnn_config.cnn_learning_rate
    
    # 配置优化器
    optimizer_kwargs = {}
    if cfg.rl_config.optimizer_type.lower() == 'adamw':
        optimizer_kwargs['weight_decay'] = 1e-4
    elif cfg.rl_config.optimizer_type.lower() == 'rmsprop':
        optimizer_kwargs['alpha'] = 0.99
        optimizer_kwargs['eps'] = 1e-5
    
    cnn_kwargs = {
        'policy': 'CnnPolicy',  # 使用CNN策略
        'env': env,  # 传递CNN环境
        'learning_rate': learning_rate,
        'buffer_size': cfg.get_buffer_size('cnn', use_augmentation),
        'learning_starts': cfg.rl_config.learning_starts,
        'batch_size': cfg.rl_config.batch_size,
        'gamma': cfg.rl_config.gamma,
        'verbose': 2,  # 增加日志详细程度
        # 只有在tensorboard可用时才设置tensorboard_log
        'tensorboard_log': log_path if use_tensorboard else None,
        'policy_kwargs': {
            'features_extractor_kwargs': {
                'features_dim': cfg.cnn_config.cnn_features_dim
            },
            'net_arch': cfg.cnn_config.net_arch,
            'optimizer_kwargs': optimizer_kwargs
        },
        # 配置探索策略
        'exploration_initial_eps': cfg.rl_config.exploration_initial_eps,
        'exploration_fraction': cfg.rl_config.exploration_fraction,
        'exploration_final_eps': cfg.rl_config.exploration_final_eps
    }
    
    logger.info(f"CNN配置: 输入尺寸 {cfg.cnn_config.input_width}x{cfg.cnn_config.input_height}x{cfg.cnn_config.input_channels}, 帧堆叠数 {cfg.cnn_config.frame_stack}")
    logger.debug(f"模型初始化参数: {cnn_kwargs}")
    
    model = DQN(**cnn_kwargs)
    logger.info("CNN模型初始化完成")
    
    return model, env

def log_episode_info(logger, episode_num, total_reward, episode_length, total_steps, metrics=None):
    """记录回合信息，支持额外指标"""
    log_content = f"\n========== 回合 {episode_num} 结束 ==========\n"
    log_content += f"总奖励: {total_reward:.2f}\n"
    log_content += f"回合长度: {episode_length} 步\n"
    log_content += f"总训练步数: {total_steps}\n"
    log_content += f"平均每步奖励: {total_reward/episode_length:.4f}\n"
    
    # 如果有额外指标，添加到日志
    if metrics:
        for key, value in metrics.items():
            log_content += f"{key}: {value}\n"
    
    log_content += "==================================\n"
    
    # 输出到控制台和日志文件
    print(log_content)  # 保留用户交互
    logger.info(log_content.replace('\n', ' '))

def main():
    # 创建必要的目录
    cfg.create_directory_if_not_exists(cfg.rl_config.log_save_path)
    cfg.create_directory_if_not_exists(cfg.rl_config.model_save_path)
    
    # 设置日志系统
    log_dir = cfg.get_log_path('cnn', True)  # 使用与Tensorboard相同的日志目录
    global logger
    logger = setup_logging(log_dir)
    
    # 验证配置
    if not cfg.validate_config():
        logger.error("配置无效，退出程序")
        print("配置无效，退出程序")
        return
    
    # 直接启用TensorBoard，不依赖自动检测
    TENSORBOARD_AVAILABLE = True
    logger.info("强制启用Tensorboard日志")
    
    logger.info("开始训练过程")
    logger.info(f"CNN配置: 输入尺寸 {cfg.cnn_config.input_width}x{cfg.cnn_config.input_height}x{cfg.cnn_config.input_channels}, 帧堆叠数 {cfg.cnn_config.frame_stack}")
    logger.info(f"RL配置: 总步数 {cfg.rl_config.total_train_steps}, 学习率 {cfg.cnn_config.cnn_learning_rate}, 批量大小 {cfg.rl_config.batch_size}")
     
    # 简化为只使用CNN模型 
    model_type = 'cnn'
    logger.info("使用CNN模型（直接处理游戏画面）")
    
    # 对于CNN模型，询问是否启用数据增强
    use_augmentation = True
    try:
        aug_choice = 'y'
        use_augmentation = aug_choice.lower() != 'n'
        logger.info(f"数据增强已{'启用' if use_augmentation else '禁用'}")
        print(f"数据增强已{'启用' if use_augmentation else '禁用'}")
    except Exception:
        logger.warning("输入无效，默认启用数据增强")
        print("输入无效，默认启用数据增强")
        use_augmentation = True
    
    
    # # 加载已有模型
    # env = cnn_env.FishGameCNNEnv(
    #     use_augmentation=use_augmentation,
    #     train_mode=True,
    #     augmentation_config=cfg.augmentation_config if use_augmentation else None
    # )
    # model = DQN.load(latest_model_path, env=env)
    
    # 从头开始训练
    model, env = initialize_cnn_model(use_augmentation=use_augmentation, use_tensorboard=TENSORBOARD_AVAILABLE)
    
    # 第三步：使用标准SB3训练方式
    # 使用自定义回调函数来监控训练进度
    class CustomCallback:
        def __init__(self, env, logger, log_dir, cfg, check_freq=5000):
            self.env = env
            self.logger = logger
            self.log_dir = log_dir
            self.cfg = cfg
            self.check_freq = check_freq
            self.episode_rewards = []
            self.episode_lengths = []
            self.last_checkpoint_step = 0
            self.best_mean_reward = -float('inf')
            self.highest_score = -float('inf')  # 跟踪最高分
            
            # 自己创建独立的TensorBoard写入器
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=log_dir)
            self.logger.info(f"自定义TensorBoard写入器已创建，日志目录: {log_dir}")
            
        def __call__ (self, locals_, globals_):
            # 获取当前步数
            step = locals_['self'].num_timesteps
            
            # 记录当前环境的指标
            if hasattr(self.env, 'episode_reward') and self.env.episode_reward is not None:
                self.episode_rewards.append(self.env.episode_reward)
                self.episode_lengths.append(self.env.episode_length)
                self.env.episode_reward = None
                self.env.episode_length = None
            
            # 记录到Tensorboard
            writer = self.writer
            if writer:
                # 记录当前步数和进度
                writer.add_scalar('training/current_step', step, step)
                writer.add_scalar('training/progress_percent', step / self.cfg.rl_config.total_train_steps * 100, step)
                
                # 每10步记录一次用于训练的处理后图片到TensorBoard
                if step % 10 == 0:
                    try:
                        import cv2
                        import numpy as np
                        
                        # 直接使用环境中保存的最后处理的帧，避免重复处理
                        if hasattr(self.env, 'last_processed_frame') and hasattr(self.env, 'last_raw_frame'):
                            processed_frame = self.env.last_processed_frame
                            raw_frame = self.env.last_raw_frame
                            
                            # 转换为TensorBoard可接受的格式
                            if len(processed_frame.shape) == 3 and processed_frame.shape[2] == 1:
                                # 移除单通道维度
                                processed_frame = processed_frame.squeeze(2)
                            
                            # 处理原始帧
                            raw_frame_rgb = cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB)
                            
                            # 处理处理后帧
                            if len(processed_frame.shape) == 2:
                                # 灰度图转为RGB
                                tb_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_GRAY2RGB)
                                dataformats = 'HWC'
                            else:
                                # 确保通道顺序正确
                                tb_frame_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                                dataformats = 'HWC'
                            
                            # 记录到TensorBoard
                            writer.add_image('training_frames/processed_frame', tb_frame_rgb, step, dataformats=dataformats)
                            writer.add_image('game_screenshots/original_frame', raw_frame_rgb, step, dataformats='HWC')
                            
                    except Exception as e:
                        self.logger.error(f"记录训练图片到TensorBoard失败: {e}")
            
            # 检查点逻辑
            if step % self.check_freq == 0 and step > self.last_checkpoint_step:
                self.last_checkpoint_step = step
                
                # 计算统计信息
                if self.episode_rewards:
                    mean_reward = np.mean(self.episode_rewards)
                    max_reward = np.max(self.episode_rewards)
                    mean_length = np.mean(self.episode_lengths)
                    
                    metrics = {
                        "平均奖励": f"{mean_reward:.2f}",
                        "最大奖励": f"{max_reward:.2f}",
                        "平均回合长度": f"{mean_length:.1f}",
                        "总回合数": len(self.episode_rewards)
                    }
                    
                    # 记录到Tensorboard，使用SB3提供的writer
                    if writer:
                        # 基本性能指标
                        writer.add_scalar('rollout/mean_reward', mean_reward, step)
                        writer.add_scalar('rollout/max_reward', max_reward, step)
                        writer.add_scalar('rollout/mean_episode_length', mean_length, step)
                        
                        # 每步平均奖励
                        mean_reward_per_step = mean_reward / mean_length if mean_length > 0 else 0
                        writer.add_scalar('rollout/mean_reward_per_step', mean_reward_per_step, step)
                                            
                    # 记录日志
                    self.logger.info(f"训练进度: {step}/{self.cfg.rl_config.total_train_steps} ({step/self.cfg.rl_config.total_train_steps*100:.1f}%)")
                    self.logger.info(f"统计信息 - 平均奖励: {mean_reward:.2f}, 最大奖励: {max_reward:.2f}, 平均回合长度: {mean_length:.1f}")
                    
                    # 如果性能提升，记录为最佳模型
                    if mean_reward > self.best_mean_reward :
                        self.best_mean_reward = mean_reward 
                        self.logger.info(f"新的最佳平均奖励: {mean_reward:.2f}")
                    
                    # 检查是否获得新的最高分，如果是则保存模型
                    if max_reward > self.highest_score:
                        self.highest_score = max_reward
                        # 获取当前模型（从回调的locals中获取）
                        current_model = locals_['self']
                        # 保存模型，包含得分信息
                        import config as cfg
                        model_path = cfg.get_model_path('cnn', True, 'best', score=int(max_reward))
                        current_model.save(model_path)
                        self.logger.info(f"获得新高分: {max_reward:.2f}，模型已保存到: {model_path}")
                        print(f"获得新高分: {max_reward:.2f}，模型已保存到: {model_path}")
                    
                    # 清空统计数据
                    self.episode_rewards = []
                    self.episode_lengths = []
            
            return True
    
    # 创建自定义回调，将检查频率从5000步改为100步，让TensorBoard日志记录更频繁
    callback = CustomCallback(env, logger, log_dir, cfg, check_freq=100)
    logger.info("Tensorboard配置完成，请参考 tensorboard_guide.md 了解如何使用可视化功能")
    
    # 使用标准SB3训练方式，并传入回调
    logger.info(f"开始训练，总步数: {cfg.rl_config.total_train_steps}")

    logger.info(f"日志将同时输出到控制台和文件: {os.path.join(log_dir, 'training.log')}")
    logger.info(f"Tensorboard日志目录: {log_dir}")
    print("\n按 Ctrl+C 可以随时中断训练\n")
     
    try:
        # 使用SB3自带的TensorBoard功能
        tb_log_name = "fish_game_cnn_training"
        
        # 修改日志间隔，让TensorBoard更快看到效果
        log_interval = 10  # 每10步记录一次日志
        
        # 开始训练
        model.learn(total_timesteps=cfg.rl_config.total_train_steps, 
                    log_interval=log_interval,
                    tb_log_name=tb_log_name,
                    callback=callback)
        logger.info("训练完成")
    except KeyboardInterrupt:
        logger.info("训练被用户中断")
    
    # 保存最终模型，使用新的命名格式
    final_model_path = cfg.get_model_path(model_type, use_augmentation, 'final')
    model.save(final_model_path)
    logger.info(f"最终模型已保存到: {final_model_path}")
    logger.info(f"完整日志记录在: {os.path.join(log_dir, 'training.log')}")
    logger.info(f"可以使用 Tensorboard 查看可视化: tensorboard --logdir={log_dir}")
    logger.info("CNN 模型训练成功，现在可以使用该模型进行游戏了！")

if __name__ == "__main__":
    main()  