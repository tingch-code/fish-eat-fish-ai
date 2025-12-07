import numpy as np
import time
import gym
from gym import spaces
import cv2
import utils
import config as cfg
import logging

# 创建cnn_env模块的logger
logger = logging.getLogger('fish_game.cnn_env')

class FishGameCNNEnv(gym.Env):
    def __init__(self, frame_stack=None, resize_width=None, resize_height=None, use_augmentation=True, train_mode=True, augmentation_config=None):
        super(FishGameCNNEnv, self).__init__()
        
        # 使用配置类中的参数或默认值
        self.frame_stack = cfg.cnn_config.frame_stack if frame_stack is None else frame_stack
        self.resize_width = resize_width or cfg.cnn_config.resize_width
        self.resize_height = resize_height or cfg.cnn_config.resize_height
        
        # 获取输入通道数
        self.input_channels = cfg.cnn_config.input_channels
        
        # 根据输入通道数定义观察空间形状
        if self.input_channels == 1:
            # 灰度图情况: (frame_stack, height, width)
            observation_shape = (self.frame_stack, self.resize_height, self.resize_width)
        else:
            # 彩色图情况: (frame_stack*channels, height, width)
            observation_shape = (self.frame_stack * self.input_channels, self.resize_height, self.resize_width)
        
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=observation_shape,
            dtype=np.uint8
        )
        
        # 记录观察空间的实际形状
        logger.info(f"观察空间形状: {observation_shape}, 输入通道数: {self.input_channels}")
        
        # 更新动作空间以支持8方向移动和动作组合
        self.action_space = spaces.Discrete(24)  # 24种动作 (8方向+8方向咬+8方向加速)
        
        # 添加回合统计变量，用于日志记录
        self.episode_reward = None
        self.episode_length = None
        
        # 用于存储最近的几帧图像
        self.frames = []
        
        # 数据增强相关设置
        self.use_augmentation = use_augmentation
        self.train_mode = train_mode
        self.augmentation_config = augmentation_config or cfg.augmentation_config
        
        # 创建数据增强流水线
        if self.use_augmentation:
            self.augmentation_pipeline = utils.create_augmentation_pipeline(self.augmentation_config)
            logger.info("CNN鱼游戏环境初始化完成，已启用数据增强")
        else:
            self.augmentation_pipeline = None
            logger.info("CNN鱼游戏环境初始化完成，未启用数据增强")
        
        # 保存上一个有效帧和得分记录
        self._last_valid_frame = None
        self.prev_score = 0  # 保存前一帧得分，用于计算得分变化
        
        logger.info(f"图像尺寸: {self.resize_height}x{self.resize_width}")
        logger.info(f"帧堆叠数: {self.frame_stack}")
    
    def reset(self, seed=None, options=None):
        """重置游戏环境
        
        优化点：
        1. 增加帧验证和错误处理
        2. 优化游戏重启逻辑
        3. 确保状态格式与观察空间一致
        """
        try:
            # 设置随机种子
            if seed is not None:
                np.random.seed(seed)
            
            # 重置帧缓冲区
            self.frames = []
            
            # 重置回合统计
            self.episode_reward = 0.0
            self.episode_length = 0
            
            # 捕获初始游戏状态，确保获取有效帧
            max_attempts = 5
            frame = None
            for attempt in range(max_attempts):
                frame = utils.capture_game_frame()
                if frame is not None and frame.shape[0] > 0 and frame.shape[1] > 0:
                    break
                logger.warning(f"尝试获取初始帧失败，重试 ({attempt+1}/{max_attempts})")
                time.sleep(0.1)
            
            if frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                logger.warning("无法获取有效游戏帧，使用默认空白帧")
                frame = np.zeros((self.resize_height, self.resize_width, 3), dtype=np.uint8)
            
            # 确保游戏在开始状态
            restart_attempts = 0
            max_restart_attempts = 10
            while not utils.auto_restart() and restart_attempts < max_restart_attempts:
                logger.info(f"尝试自动重启游戏 ({restart_attempts+1}/{max_restart_attempts})")
                frame = utils.capture_game_frame()
                restart_attempts += 1
                time.sleep(0.5)  # 增加短暂延迟确保重启操作生效
            
            if restart_attempts >= max_restart_attempts:
                logger.warning("自动重启游戏达到最大尝试次数，继续执行")
            
            # 重置游戏状态变量
            utils.reset_game_state()
            
            # 预处理并堆叠初始帧
            processed_frame = self._preprocess_frame(frame)
            
            # 初始化为frame_stack帧相同的图像
            for _ in range(self.frame_stack):
                self.frames.append(processed_frame)
            
            # 组合成状态 - 确保与观察空间格式一致
            stacked_frames = np.stack(self.frames, axis=0)
            
            # 根据堆叠后帧的维度数进行不同处理
            try:
                if len(stacked_frames.shape) == 3:
                    # 灰度图情况: (frame_stack, height, width)
                    state = stacked_frames.reshape(-1, stacked_frames.shape[1], stacked_frames.shape[2])
                elif len(stacked_frames.shape) == 4:
                    # 彩色图情况，需要检查通道位置
                    if stacked_frames.shape[3] == cfg.cnn_config.input_channels:
                        # (frame_stack, height, width, channels) -> (frame_stack, channels, height, width)
                        stacked_frames = np.transpose(stacked_frames, (0, 3, 1, 2))
                    # 重塑为 (frame_stack*channels, height, width)
                    state = stacked_frames.reshape(-1, stacked_frames.shape[2], stacked_frames.shape[3])
                else:
                    raise ValueError(f"未知的堆叠帧形状: {stacked_frames.shape}")
            except Exception as e:
                logger.error(f"状态转换失败: {e}")
                # 创建默认状态
                state = np.zeros((self.frame_stack, self.resize_height, self.resize_width), dtype=np.uint8)
                state = state.reshape(-1, self.resize_height, self.resize_width)
            
            # 验证状态形状是否与观察空间一致
            if state.shape != self.observation_space.shape:
                logger.warning(f"状态形状 {state.shape} 与观察空间形状 {self.observation_space.shape} 不一致")
                # 调整状态形状以匹配观察空间
                state = np.resize(state, self.observation_space.shape)
            
            logger.info("游戏环境重置成功")
            return state, {}
        except Exception as e:
            logger.error(f"重置环境失败: {e}")
            # 创建默认状态并返回
            default_state = np.zeros(self.observation_space.shape, dtype=np.uint8)
            return default_state, {}
    
    def step(self, action):
        """执行动作并返回状态、奖励等信息
        
        优化点：
        1. 增加动作验证
        2. 添加错误处理和异常捕获
        3. 确保帧处理的稳定性
        4. 优化状态转换逻辑
        """
        
        try:
            # 验证动作是否在合法范围内
            if action < 0 or action >= self.action_space.n:
                logger.warning(f"无效动作: {action}，动作范围应在0-{self.action_space.n-1}之间")
                action = 0  # 使用默认动作
            
            # 执行动作
            utils.execute_action(action)
            
            # 捕获新状态，确保获取有效帧
            frame = utils.capture_game_frame()
            
            # 验证帧有效性
            if frame is None or frame.shape[0] == 0 or frame.shape[1] == 0:
                logger.warning("获取到无效游戏帧，使用前一帧")
                # 如果有之前的帧，使用最后一帧的原始图像
                if hasattr(self, '_last_valid_frame') and self._last_valid_frame is not None:
                    frame = self._last_valid_frame.copy()
                else:
                    # 否则使用空白帧
                    frame = np.zeros((self.resize_height, self.resize_width, 3), dtype=np.uint8)
            else:
                # 保存有效帧
                self._last_valid_frame = frame.copy()
            
            # 预处理帧
            processed_frame = self._preprocess_frame(frame)
            
            # 更新帧缓冲区
            self.frames.append(processed_frame)
            if len(self.frames) > self.frame_stack:
                self.frames.pop(0)
            
            # 组合成状态 - 与reset方法保持一致的逻辑
            stacked_frames = np.stack(self.frames, axis=0)
            
            # 根据堆叠后帧的维度数进行不同处理
            try:
                if len(stacked_frames.shape) == 3:
                    # 灰度图情况: (frame_stack, height, width)
                    state = stacked_frames.reshape(-1, stacked_frames.shape[1], stacked_frames.shape[2])
                elif len(stacked_frames.shape) == 4:
                    # 彩色图情况，需要检查通道位置
                    if stacked_frames.shape[3] == cfg.cnn_config.input_channels:
                        # (frame_stack, height, width, channels) -> (frame_stack, channels, height, width)
                        stacked_frames = np.transpose(stacked_frames, (0, 3, 1, 2))
                    # 重塑为 (frame_stack*channels, height, width)
                    state = stacked_frames.reshape(-1, stacked_frames.shape[2], stacked_frames.shape[3])
                else:
                    raise ValueError(f"未知的堆叠帧形状: {stacked_frames.shape}")
            except Exception as e:
                logger.error(f"状态转换失败: {e}")
                # 创建默认状态
                state = np.zeros((self.frame_stack, self.resize_height, self.resize_width), dtype=np.uint8)
                state = state.reshape(-1, self.resize_height, self.resize_width)
            
            # 验证状态形状是否与观察空间一致
            if state.shape != self.observation_space.shape:
                logger.warning(f"状态形状 {state.shape} 与观察空间形状 {self.observation_space.shape} 不一致")
                # 调整状态形状以匹配观察空间
                state = np.resize(state, self.observation_space.shape)
        
            # 检查是否死亡（使用基于坐标点颜色的游戏状态判断）
            is_dead = False
            
            try:
                # 使用新的游戏状态判断逻辑
                game_state_result = utils.check_game_state(frame)
                if not game_state_result:
                    logger.debug("游戏状态检测：非游戏状态（可能是死亡、菜单等）再次用图标来进行确认")

                    # 作为备用，仍然检查死亡图标
                    dead_icon_pos = utils.find_pic_position(cfg.game_config.dead_icon_path, confidence=cfg.game_config.restart_template_threshold)
                    restart_icon_pos = utils.find_pic_position(cfg.game_config.restart_template_path, confidence=cfg.game_config.restart_template_threshold)
                    summary_icon_pos = utils.find_pic_position(cfg.game_config.summary_icon_path, confidence=cfg.game_config.restart_template_threshold)
                    start_game_pos = utils.find_pic_position(cfg.game_config.start_icon_path, confidence=cfg.game_config.restart_template_threshold)
                    if dead_icon_pos is not None or restart_icon_pos is not None or summary_icon_pos is not None or start_game_pos is not None:
                        logger.info("检测到死亡图标，游戏确定结束")
                        is_dead = True
                    else:
                        logger.debug("游戏状态检测：游戏进行中 属于误报")
                else:
                    logger.debug("游戏状态检测：游戏进行中")
            except Exception as e:
                logger.error(f"游戏状态检测失败: {e}")
                # 默认认为游戏进行中，避免误判导致游戏结束
                is_dead = False
            
            try:
                # 获取其他游戏信息用于奖励计算
                current_score = utils.prev_score  # 默认使用之前的得分
                fish_info = utils.get_fish_info(frame)
                
                # 更新OCR检查计数器
                utils.ocr_check_counter += 1
                
                # 检查是否需要进行OCR检查
                should_check_ocr = False
                is_eat = False
                
                # 1. 检查是否处于连续检查模式
                if utils.ocr_continuous_check_enabled:
                    utils.ocr_continuous_check_count += 1
                    if utils.ocr_continuous_check_count % utils.OCR_CONTINUOUS_CHECK_INTERVAL == 0:
                        should_check_ocr = True
                    
                    # 如果连续检查次数达到上限，关闭连续检查模式
                    if utils.ocr_continuous_check_count >= utils.OCR_CONTINUOUS_CHECK_TIMES:
                        utils.ocr_continuous_check_enabled = False
                        utils.ocr_continuous_check_count = 0
                # 2. 检查是否达到固定检查间隔
                elif utils.ocr_check_counter >= utils.OCR_FIXED_INTERVAL:
                    should_check_ocr = True
                # 3. 如果执行了咬动作，启用连续检查模式
                if action == 4:
                    utils.ocr_continuous_check_enabled = True
                    utils.ocr_continuous_check_count = 0
                    should_check_ocr = True  # 立即检查
                
                # 执行OCR检查
                if should_check_ocr:
                    try:
                        current_score = utils.detect_game_score(frame)
                        if current_score != utils.prev_score:
                            is_eat = True
                            score_change = current_score - utils.prev_score
                            utils.prev_score = current_score  # 更新之前的得分
                            self.prev_score = current_score  # 同时更新本地记录
                            logger.warning(f"得分变化: {score_change}")
                        else:
                            score_change = 0
                        
                        # 重置检查计数器
                        utils.ocr_check_counter = 0
                    except Exception as e:
                            logger.error(f"检测游戏得分失败: {e}")
                            current_score = self.prev_score
                            score_change = 0
                else:
                    current_score = self.prev_score
                    score_change = 0
                
                # 简化奖励计算：吃到了就加分，死了就扣分，其他情况无奖励惩罚
                if is_dead:
                    reward = cfg.reward_config.punish_dead
                elif is_eat:
                    reward = 50
                else:
                    # 其他情况不做任何奖励和惩罚
                    reward = 0.0
            except Exception as e:
                logger.error(f"奖励计算失败: {e}")
                # 使用默认奖励值（0.0，符合简化要求）
                reward = 0.0
                current_score = 0
            
            # 更新回合统计
            if self.episode_reward is not None:
                self.episode_reward += reward
                self.episode_length += 1
            
            # 回合结束条件
            done = is_dead
            
            # 返回完整的状态转移信息
            result = (
                state, 
                reward, 
                done, 
                False, 
                {
                    "current_score": current_score,
                    "is_dead": is_dead,
                    "episode_reward": self.episode_reward,
                    "episode_length": self.episode_length
                }
            )
            
            return result
        except Exception as e:
            logger.error(f"step函数执行失败: {e}")
            # 返回默认状态和奖励，避免程序崩溃
            default_state = np.zeros(self.observation_space.shape, dtype=np.uint8)
            default_reward = 0.0  # 使用0.0作为默认奖励，符合简化要求
            return default_state, default_reward, False, False, {"error": str(e)}
    
    def _preprocess_frame(self, frame):
        """预处理游戏帧，转换为适合CNN输入的格式"""
        # 确保目标尺寸一致
        target_size = (self.resize_width, self.resize_height)
        
        if self.use_augmentation and self.train_mode and hasattr(self, 'augmentation_pipeline') and self.augmentation_pipeline:
            # 先进行基本预处理（包括尺寸调整）
            base_processed = utils.preprocess_image_for_cnn(
                frame, 
                target_size=target_size,
                normalize=False,
                enhance_contrast=False  # 增强在增强流水线中可能已经处理
            )
            
            # 应用增强流水线
            processed = self.augmentation_pipeline(base_processed, train_mode=True)
            processed = (processed * 255).astype(np.uint8)
        else:
            # 标准预处理
            processed = utils.preprocess_image_for_cnn(
                frame, 
                target_size=target_size,
                normalize=False,
                enhance_contrast=cfg.cnn_config.enhance_contrast
            )
            processed = processed.astype(np.uint8)
        
        # 确保最终尺寸正确
        if (processed.shape[1], processed.shape[0]) != target_size:
            processed = cv2.resize(processed, target_size, interpolation=cv2.INTER_AREA)
        
        # 保存最后处理的帧，供TensorBoard使用
        self.last_processed_frame = processed.copy()
        self.last_raw_frame = frame.copy()
        
        return processed
    
    def render(self, mode='human'):
        # 可视化当前状态
        if len(self.frames) > 0:
            # 显示最后一帧
            cv2.imshow("Current Frame", self.frames[-1])
            cv2.waitKey(1)
    
    def set_train_mode(self, train_mode=True):
        """设置训练或评估模式"""
        self.train_mode = train_mode
        logger.info(f"CNN环境模式已切换为：{'训练' if train_mode else '评估'}")
    
    def set_augmentation(self, use_augmentation=True, augmentation_config=None):
        """启用或禁用数据增强，并可选地更新增强配置"""
        self.use_augmentation = use_augmentation
        if augmentation_config:
            self.augmentation_config = augmentation_config
        
        if use_augmentation:
            self.augmentation_pipeline = utils.create_augmentation_pipeline(self.augmentation_config)
        else:
            self.augmentation_pipeline = None
            
        logger.info(f"数据增强已{'启用' if use_augmentation else '禁用'}")
    
    def get_config(self):
        """获取当前环境配置"""
        return {
            "frame_stack": self.frame_stack,
            "resize_width": self.resize_width,
            "resize_height": self.resize_height,
            "use_augmentation": self.use_augmentation,
            "train_mode": self.train_mode
        }
    
    def close(self):
        # 清理资源
        cv2.destroyAllWindows()