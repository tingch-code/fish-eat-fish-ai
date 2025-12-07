import cv2
import numpy as np
import time
from mss import mss
import config as cfg
import os
import logging
import re

# 创建utils模块的logger
logger = logging.getLogger('fish_game.utils')

# 尝试导入pytesseract，如果失败则提供替代功能
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    logger.warning("警告: 无法导入pytesseract，OCR功能将不可用")
    # 创建模拟的pytesseract对象
    class MockPyTesseract:
        def image_to_string(self, *args, **kwargs):
            logger.debug("模拟OCR: 返回空字符串")
            return ""
    pytesseract = MockPyTesseract()
    TESSERACT_AVAILABLE = False

# 尝试导入pyautogui，如果失败则提供替代功能
try:
    import pyautogui
    PYAUTOGUI_AVAILABLE = True
    logger.info("成功导入pyautogui")
except ImportError:
    logger.warning("警告: 无法导入pyautogui，将使用模拟功能替代")
    # 创建模拟的pyautogui对象，提供必要的函数
    class MockPyAutoGUI:
        def press(self, *args, **kwargs):
            logger.debug(f"模拟按键: {args}")
        def moveTo(self, *args, **kwargs):
            logger.debug(f"模拟移动鼠标: {args}")
        def click(self, *args, **kwargs):
            logger.debug(f"模拟点击: {args}")
        def screenshot(self, *args, **kwargs):
            logger.debug(f"模拟截图: {args}")
            return None
        def keyDown(self, *args, **kwargs):
            logger.debug(f"模拟按下键: {args}")
        def keyUp(self, *args, **kwargs):
            logger.debug(f"模拟释放键: {args}")
    pyautogui = MockPyAutoGUI()
    PYAUTOGUI_AVAILABLE = False
# 为了测试性能，我们强制使用真实的pyautogui，即使可能触发AssertionError
# 如果在实际环境中遇到问题，可以恢复上面的代码
try:
    import pyautogui as real_pyautogui
    pyautogui = real_pyautogui
    PYAUTOGUI_AVAILABLE = True
    logger.info("已强制使用真实的pyautogui")
except Exception as e:
    logger.warning(f"无法强制使用真实的pyautogui: {e}")
# Mac窗口检测相关导入
import sys
if sys.platform == 'darwin':
    try:
        from AppKit import NSWorkspace
        import Quartz
        MAC_SUPPORT = True
    except ImportError:
        logger.warning("警告: pyobjc未正确安装，窗口检测功能将不可用")
        MAC_SUPPORT = False
else:
    MAC_SUPPORT = False

# 全局变量
prev_player_r = 0
current_move_dir = []  # 改为列表，支持多个方向键
prev_bite_executed = False
prev_biteable_fish_pos = None
prev_score = 0  # 前一次游戏得分

# OCR检查相关全局变量
ocr_check_counter = 0  # 距离上次OCR检查的步数计数器
ocr_continuous_check_count = 0  # 咬动作后连续检查的次数
ocr_continuous_check_enabled = True  # 是否启用连续检查模式

# OCR检查配置
OCR_FIXED_INTERVAL = 10  # 固定检查间隔（步数）
OCR_CONTINUOUS_CHECK_TIMES = 3  # 咬动作后连续检查的次数
OCR_CONTINUOUS_CHECK_INTERVAL = 1  # 连续检查的间隔（步数）

# 游戏状态判断的坐标和RGB值配置
# 所有坐标值除以2以适应高分辨率屏幕
GAME_STATE_CONFIG = {
    "required_white_coords": [(41, 75), (41, 85), (55, 75), (55, 85), (600, 405)],
    "required_blue_coord": (590, 385),
    "required_yellow_coord": (365, 69),
    "white_color": (255, 255, 255),
    "blue_color": (123, 250, 253),
    "yellow_color": (234, 211, 73),
    "color_tolerance": 30  # 增加颜色容差范围以适应屏幕亮度和截图变化
}

# 初始化屏幕截图工具
sct = mss()

def check_color_match(pixel_color, target_color, tolerance=20):
    """
    检查像素颜色是否与目标颜色匹配（考虑容差）
    :param pixel_color: 像素的RGB颜色值 (r, g, b)
    :param target_color: 目标RGB颜色值 (r, g, b)
    :param tolerance: 颜色容差范围
    :return: 是否匹配
    """
    # 确保像素颜色是numpy数组，避免溢出问题
    pixel_color = np.array(pixel_color)
    target_color = np.array(target_color)
    return all(abs(p - t) <= tolerance for p, t in zip(pixel_color, target_color))

def check_game_state(frame, debug=False):
    """
    基于特定坐标的RGB颜色值判断游戏状态（优化版）
    :param frame: 游戏画面帧 (BGR格式)
    :param debug: 是否启用调试模式 (默认False)
    :return: 游戏状态判断结果 (True表示正常游戏状态, False表示其他状态)
    """
    try:
        if frame is None:
            logger.warning("游戏状态检测：帧为空")
            return False
        
        # 检查图像维度
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            logger.warning(f"游戏状态检测：无效的图像维度 {frame.shape}")
            return False
        
        # 将BGR转换为RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        height, width, _ = rgb_frame.shape
        
        # 检查坐标是否在画面范围内的辅助函数
        def is_coord_in_range(x, y):
            return 0 <= x < width and 0 <= y < height
        
        # 预计算所有坐标的有效性，避免重复检查
        valid_white_coords = [coord for coord in GAME_STATE_CONFIG["required_white_coords"] if is_coord_in_range(*coord)]
        white_matches = 0
        total_white_coords = len(valid_white_coords)
        white_check_results = []
        
        for (x, y) in valid_white_coords:
            pixel_color = rgb_frame[y, x]
            # 优化：对白色使用动态容差，根据图像亮度调整
            brightness_factor = max(pixel_color) / 255.0
            white_tolerance = GAME_STATE_CONFIG["color_tolerance"] * (1.5 + brightness_factor * 0.5)
            matched = check_color_match(pixel_color, GAME_STATE_CONFIG["white_color"], white_tolerance)
            white_check_results.append({
                "coord": (x, y),
                "actual_rgb": pixel_color,
                "expected_rgb": GAME_STATE_CONFIG["white_color"],
                "matched": matched
            })
            if matched:
                white_matches += 1
        
        # 移除蓝色坐标检查，因为蓝色已经被过滤掉了
        
        # 检查黄色坐标
        yellow_match = False
        yellow_x, yellow_y = GAME_STATE_CONFIG["required_yellow_coord"]
        yellow_check_result = None
        if is_coord_in_range(yellow_x, yellow_y):
            yellow_pixel = rgb_frame[yellow_y, yellow_x]
            # 优化：对黄色使用自适应容差
            yellow_tolerance = GAME_STATE_CONFIG["color_tolerance"] * 1.2
            yellow_match = check_color_match(yellow_pixel, GAME_STATE_CONFIG["yellow_color"], yellow_tolerance)
            yellow_check_result = {
                "coord": (yellow_x, yellow_y),
                "actual_rgb": yellow_pixel,
                "expected_rgb": GAME_STATE_CONFIG["yellow_color"],
                "matched": yellow_match
            }
        
        # 使用统一的逻辑来判断游戏状态，无论图像尺寸大小
        # 检查白色坐标匹配率
        white_match_rate = white_matches / total_white_coords if total_white_coords > 0 else 0
        
        # 综合判断：优化容错机制，减少误判
        # 白色坐标匹配率 >= 0.5（降低阈值，提高容错），并且黄色坐标匹配
        result = white_match_rate >= 0.5 and yellow_match
        
        # 增加额外的稳定性检查：检查图像尺寸是否合理
        if result and (height < 400 or width < 600):
            logger.warning(f"游戏状态检测：图像尺寸过小 {width}x{height}，可能是无效的游戏画面")
            result = False
            
        # 调试模式：如果返回False，显示当前帧并打印详细信息
        if not result and debug:
            # 在帧上标记所有检查点
            debug_frame = frame.copy()
            
            # 标记白色检查点
            for check in white_check_results:
                x, y = check["coord"]
                color = (0, 255, 0) if check["matched"] else (0, 0, 255)
                cv2.circle(debug_frame, (x, y), 5, color, -1)
                
            # 移除蓝色坐标检查点标记，因为蓝色已经被过滤掉了
                
            # 标记黄色检查点
            if yellow_check_result:
                x, y = yellow_check_result["coord"]
                color = (0, 255, 255) if yellow_check_result["matched"] else (0, 0, 255)
                cv2.circle(debug_frame, (x, y), 10, color, -1)
                cv2.putText(debug_frame, "Yellow", (x+15, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
            # 打印详细的检查点信息
            logger.debug("\n=== 检查点详细信息 ===")
            logger.debug(f"白色坐标匹配率: {white_match_rate:.2f} (需要 >= 0.5)")
            logger.debug(f"黄色坐标匹配: {yellow_match}")
            
            logger.debug("\n白色检查点详情:")
            for i, check in enumerate(white_check_results):
                x, y = check["coord"]
                actual = check["actual_rgb"]
                expected = check["expected_rgb"]
                matched = check["matched"]
                logger.debug(f"  点{i+1} [{x},{y}]: 实际RGB={actual}, 期望RGB={expected}, 匹配={matched}")
            
            logger.debug("\n蓝色检查点详情:")
            if blue_check_result:
                x, y = blue_check_result["coord"]
                actual = blue_check_result["actual_rgb"]
                expected = blue_check_result["expected_rgb"]
                matched = blue_check_result["matched"]
                logger.debug(f"  [{x},{y}]: 实际RGB={actual}, 期望RGB={expected}, 匹配={matched}")
            else:
                logger.debug("  坐标超出图像范围")
            
            logger.debug("\n黄色检查点详情:")
            if yellow_check_result:
                x, y = yellow_check_result["coord"]
                actual = yellow_check_result["actual_rgb"]
                expected = yellow_check_result["expected_rgb"]
                matched = yellow_check_result["matched"]
                logger.debug(f"  [{x},{y}]: 实际RGB={actual}, 期望RGB={expected}, 匹配={matched}")
            else:
                logger.debug("  坐标超出图像范围")
            
            # 显示调试帧
            cv2.imshow("Game State Debug", debug_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        return result
    except Exception as e:
        logger.error(f"游戏状态检测时发生错误：{e}")
        import traceback
        logger.error(traceback.format_exc())
        return False

def apply_color_filter(frame):
    """
    应用颜色过滤，只保留白色、黄色、红色和绿色等高亮度颜色，过滤掉蓝色背景
    
    Args:
        frame: BGR格式的原始图像
        
    Returns:
        应用了颜色过滤的图像
    """
    # 将BGR转换为RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # 将BGR转换为HSV，用于颜色检测
    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # 计算亮度（RGB的最大值）
    brightness = np.max(rgb_frame, axis=2)
    # 创建亮度掩码（亮度高于阈值的像素）
    brightness_mask = brightness > 150
    
    # 定义颜色范围（HSV）
    # 白色范围
    white_lower = np.array([0, 0, 200])
    white_upper = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv_frame, white_lower, white_upper)
    
    # 黄色范围（扩大范围以提高灵敏度，包含更多黄色变体）
    yellow_lower = np.array([15, 30, 80])  # 降低H和S的下限，提高灵敏度
    yellow_upper = np.array([45, 255, 255])  # 扩大H的上限
    yellow_mask = cv2.inRange(hsv_frame, yellow_lower, yellow_upper)
    
    # 红色范围（调整以排除粉红色珊瑚）
    red_lower1 = np.array([0, 150, 150])  # 提高S和V的下限，排除粉红色
    red_upper1 = np.array([8, 255, 255])  # 缩小H的范围，排除粉红色
    red_mask1 = cv2.inRange(hsv_frame, red_lower1, red_upper1)
    
    red_lower2 = np.array([165, 150, 150])  # 提高S和V的下限，排除粉红色
    red_upper2 = np.array([180, 255, 255])
    red_mask2 = cv2.inRange(hsv_frame, red_lower2, red_upper2)
    
    red_mask = cv2.bitwise_or(red_mask1, red_mask2)
    
    # 绿色范围（缩小范围以排除浅绿色海草）
    green_lower = np.array([50, 150, 150])  # 提高H、S和V的下限，排除浅绿色
    green_upper = np.array([70, 255, 255])  # 缩小H的范围，排除浅绿色
    green_mask = cv2.inRange(hsv_frame, green_lower, green_upper)
    
    # 组合所有颜色掩码，优先强调黄色和红色
    color_mask = cv2.bitwise_or(yellow_mask, red_mask)  # 先组合黄色和红色
    color_mask = cv2.bitwise_or(color_mask, white_mask)  # 再添加白色
    color_mask = cv2.bitwise_or(color_mask, green_mask)  # 最后添加绿色
    
    # 转换为布尔数组
    color_mask_bool = color_mask.astype(bool)
    
    # 创建最终掩码：亮度掩码与颜色掩码的交集
    # 降低亮度阈值，提高黄色和红色的检测灵敏度
    brightness_mask = brightness > 120  # 从150降低到120，提高灵敏度
    final_mask = np.logical_and(brightness_mask, color_mask_bool)
    
    # 将掩码应用到原始图像
    filtered_frame = frame.copy()
    filtered_frame[~final_mask] = [0, 0, 0]  # 将过滤掉的像素设为黑色
    
    # 为黄色和红色创建单独的提纯掩码（结合亮度掩码）
    yellow_pure_mask = np.logical_and(brightness_mask, yellow_mask.astype(bool))
    red_pure_mask = np.logical_and(brightness_mask, red_mask.astype(bool))
    
    # 将黄色区域替换为纯黄色 (BGR格式: [0, 255, 255])
    filtered_frame[yellow_pure_mask] = [0, 255, 255]
    
    # 将红色区域替换为纯红色 (BGR格式: [0, 0, 255])
    filtered_frame[red_pure_mask] = [0, 0, 255]
    
    # 显示处理后的图像（非阻塞方式，不影响游戏运行）
    cv2.imshow("Processed Brightness Image", filtered_frame)
    cv2.waitKey(1)  # 1毫秒等待，确保图像显示且不阻塞
    
    return filtered_frame

# CNN相关图像处理函数
def preprocess_image_for_cnn(image, target_size=(84, 84), normalize=True, enhance_contrast=True):
    """
    为CNN模型预处理游戏图像
    
    Args:
        image: BGR格式的原始图像
        target_size: 目标尺寸 (width, height)
        normalize: 是否归一化到[0,1]范围
        enhance_contrast: 是否增强对比度
        
    Returns:
        预处理后的图像数组
    """
    # 应用颜色过滤
    filtered = apply_color_filter(image)
    # 根据配置决定是否保留彩色信息
    if cfg.cnn_config.input_channels == 1:
        # 转换为灰度图
        if len(filtered.shape) == 3 and filtered.shape[2] == 3:
            processed = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        else:
            processed = filtered.copy()
    else:
        # 保留彩色信息
        processed = filtered.copy()
    
    # 调整大小到目标尺寸
    if target_size:
        processed = cv2.resize(processed, target_size, interpolation=cv2.INTER_AREA)
    
    # 增强对比度（如果需要）
    if enhance_contrast:
        if cfg.cnn_config.input_channels == 1:
            # 自适应直方图均衡化（灰度图）
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            processed = clahe.apply(processed)
        else:
            # 对彩色图像进行对比度增强
            # 将BGR转换为HSV以更好地控制亮度对比度
            hsv = cv2.cvtColor(processed, cv2.COLOR_BGR2HSV)
            # 分离通道
            h, s, v = cv2.split(hsv)
            # 对V通道应用自适应直方图均衡化
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            v = clahe.apply(v)
            # 合并通道
            hsv = cv2.merge([h, s, v])
            # 转换回BGR
            processed = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    # 归一化（如果需要）
    if normalize:
        processed = processed.astype(np.float32) / 255.0
    
    # 确保通道顺序正确：如果是RGB，需要转换通道顺序
    if cfg.cnn_config.input_channels == 3:
        # 从BGR转换为RGB（PyTorch的默认格式）
        processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
    
    return processed

def preprocess_image_for_mlp(frame):
    """
    预处理图像用于MLP输入
    
    Args:
        frame: 输入图像
        
    Returns:
        18维状态特征向量
    """
    # 使用现有的extract_state函数获取18维特征，只返回状态向量部分
    state_vector, _ = extract_state(frame)
    return state_vector

def stack_frames(frames, stack_size=4):
    """
    堆叠多个帧以捕获动作的时序信息
    
    Args:
        frames: 帧列表
        stack_size: 堆叠帧数
        
    Returns:
        堆叠后的帧数组，形状为(stack_size, height, width)
    """
    # 确保帧数不超过stack_size
    if len(frames) > stack_size:
        frames = frames[-stack_size:]
    # 如果帧数不足，用最后一帧填充
    elif len(frames) < stack_size and frames:
        last_frame = frames[-1]
        while len(frames) < stack_size:
            frames.append(last_frame.copy())
    
    return np.stack(frames, axis=0)

def enhance_game_features(image, fish_threshold=0.8):
    """
    增强游戏中的关键特征（鱼、边界等）
    
    Args:
        image: 原始图像
        fish_threshold: 鱼检测的阈值
        
    Returns:
        增强后的图像
    """
    # 转换为HSV色彩空间以更好地检测鱼的颜色
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    
    # 创建鱼的掩码
    mask = cv2.inRange(hsv, cfg.PLAYER_FISH_LOWER_HSV, cfg.PLAYER_FISH_UPPER_HSV)
    
    # 应用掩码到原始图像（增强鱼的可见性）
    result = cv2.bitwise_and(image, image, mask=mask)
    
    # 添加边界标记（可选）
    h, w = image.shape[:2]
    cv2.rectangle(result, (10, 10), (w-10, h-10), (255, 255, 255), 2)
    
    return result

def random_crop(image, crop_size=(84, 84)):
    """
    随机裁剪图像，用于数据增强
    
    Args:
        image: 输入图像
        crop_size: 裁剪尺寸 (width, height)
        
    Returns:
        裁剪后的图像
    """
    h, w = image.shape[:2]
    crop_h, crop_w = crop_size
    
    # 确保裁剪尺寸小于原图尺寸
    if crop_h > h or crop_w > w:
        return cv2.resize(image, crop_size)
    
    # 随机选择裁剪位置
    x = np.random.randint(0, w - crop_w + 1)
    y = np.random.randint(0, h - crop_h + 1)
    
    # 裁剪图像
    cropped = image[y:y+crop_h, x:x+crop_w]
    return cropped

def random_flip(image, flip_prob=0.5):
    """
    随机水平翻转图像
    
    Args:
        image: 输入图像
        flip_prob: 翻转概率
        
    Returns:
        翻转后的图像
    """
    if np.random.random() < flip_prob:
        return cv2.flip(image, 1)  # 水平翻转
    return image

def adjust_brightness_contrast(image, brightness_range=(-30, 30), contrast_range=(0.8, 1.2)):
    """
    随机调整亮度和对比度
    
    Args:
        image: 输入图像
        brightness_range: 亮度调整范围
        contrast_range: 对比度调整范围
        
    Returns:
        调整后的图像
    """
    # 随机选择亮度和对比度值
    brightness = np.random.uniform(*brightness_range)
    contrast = np.random.uniform(*contrast_range)
    
    # 应用亮度和对比度调整
    adjusted = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)
    return adjusted

def add_random_noise(image, noise_level=0.01):
    """
    添加随机高斯噪声
    
    Args:
        image: 输入图像
        noise_level: 噪声水平，范围[0, 1]
        
    Returns:
        添加噪声后的图像
    """
    # 生成随机噪声
    noise = np.random.normal(0, 255 * noise_level, image.shape)
    noisy_image = image.astype(np.float32) + noise
    
    # 确保像素值在有效范围内
    noisy_image = np.clip(noisy_image, 0, 255).astype(np.uint8)
    return noisy_image

def create_augmentation_pipeline(config=None):
    """
    创建数据增强流水线
    
    Args:
        config: 增强配置对象
        
    Returns:
        增强流水线函数
    """
    # 如果没有提供配置，使用默认配置
    import config as cfg
    if config is None:
        config = cfg.augmentation_config
    
    def augmentation_pipeline(frame, train_mode=True):
        # 根据配置决定是否保留彩色信息
        import config as cfg
        input_channels = getattr(cfg.cnn_config, 'input_channels', 3)
        
        # 保留彩色或灰度
        if input_channels == 1:
            # 需要灰度图
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                augmented_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            else:
                augmented_frame = frame.copy()
        else:
            # 保留彩色信息
            if len(frame.shape) == 3 and frame.shape[2] == 3:
                augmented_frame = frame.copy()
            else:
                # 如果输入是灰度图但需要彩色，将其转换为3通道
                augmented_frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        
        # 随机裁剪
        if hasattr(config, 'enable_random_crop') and config.enable_random_crop and np.random.random() < getattr(config, 'crop_probability', 0.5):
            # 获取裁剪尺寸
            width = getattr(config, 'input_width', getattr(config, 'resize_width', 84))
            height = getattr(config, 'input_height', getattr(config, 'resize_height', 84))
            augmented_frame = random_crop(augmented_frame, crop_size=(width, height))
        
        # 随机翻转
        if hasattr(config, 'enable_random_flip') and config.enable_random_flip and np.random.random() < getattr(config, 'flip_probability', 0.3):
            augmented_frame = random_flip(augmented_frame, flip_prob=1.0)
        
        # 亮度和对比度调整
        if hasattr(config, 'enable_brightness_contrast') and config.enable_brightness_contrast and np.random.random() < getattr(config, 'brightness_contrast_probability', 0.5):
            brightness_range = getattr(config, 'brightness_range', (-30, 30))
            contrast_range = getattr(config, 'contrast_range', (0.8, 1.2))
            augmented_frame = adjust_brightness_contrast(
                augmented_frame,
                brightness_range=brightness_range,
                contrast_range=contrast_range
            )
        
        # 添加噪声
        if hasattr(config, 'enable_noise') and config.enable_noise and np.random.random() < getattr(config, 'noise_probability', 0.3):
            noise_std = getattr(config, 'noise_std', 0.02)
            augmented_frame = add_random_noise(augmented_frame, noise_level=noise_std)
        
        # 确保返回正确格式
        return augmented_frame.astype(np.float32) / 255.0
    
    return augmentation_pipeline

def apply_random_augmentation(image, config=None):
    """
    应用随机数据增强组合
    
    Args:
        image: 输入图像
        config: 增强配置字典
        
    Returns:
        增强后的图像
    """
    # 默认配置
    default_config = {
        'flip': True,
        'flip_prob': 0.5,
        'brightness_contrast': True,
        'noise': True,
        'noise_level': 0.01
    }
    
    if config is not None:
        default_config.update(config)
    config = default_config
    
    augmented = image.copy()
    
    # 应用随机翻转
    if config['flip']:
        augmented = random_flip(augmented, config['flip_prob'])
    
    # 应用亮度和对比度调整
    if config['brightness_contrast']:
        augmented = adjust_brightness_contrast(augmented)
    
    # 应用随机噪声
    if config['noise']:
        augmented = add_random_noise(augmented, config['noise_level'])
    
    return augmented

# 该函数已被上面的版本替换 - 保留单个版本以避免冲突

# 窗口信息缓存
cached_window_info = None

# 游戏窗口标题关键词（可在config.py中配置）
# 已确认窗口列表中有'Mini Program'
GAME_WINDOW_TITLE = getattr(cfg, 'GAME_WINDOW_TITLE', 'Mini Program (普通应用)')  # 默认关键词

def debug_color_threshold():
    """调试颜色阈值（运行一次，查看鱼的识别效果）"""
    logger.info("调试颜色阈值，按ESC退出...")
    while True:
        # 截图游戏窗口
        frame = capture_game_frame()
        # 转HSV颜色空间
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # 应用阈值
        mask = cv2.inRange(hsv, cfg.PLAYER_FISH_LOWER_HSV, cfg.PLAYER_FISH_UPPER_HSV)
        # 显示结果
        # cv2.imshow("Fish Mask", mask)
        if cv2.waitKey(1) & 0xFF == 27:
            cv2.destroyAllWindows()
            break

def find_game_window(title_keyword):
    """
    根据标题关键词查找游戏窗口（Mac版本）
    特别优化对微信小程序窗口的支持
    
    Args:
        title_keyword: 窗口标题中的关键词
        
    Returns:
        dict: 包含窗口位置和大小的字典，如果没找到返回None
    """
    if not MAC_SUPPORT:
        logger.warning("Mac窗口检测功能不可用，使用配置文件中的固定坐标")
        return None
    
    try:
        
        # 获取共享工作区实例
        workspace = NSWorkspace.sharedWorkspace()
        
        # 获取所有运行中的应用程序
        running_apps = workspace.runningApplications()
        
        # 首先尝试直接获取所有窗口
        window_list = Quartz.CGWindowListCopyWindowInfo(
            Quartz.kCGWindowListOptionOnScreenOnly,
            Quartz.kCGNullWindowID
        )
        
        
        # 1. 尝试精确匹配标题
        for window in window_list:
            title = window.get('kCGWindowName', '')
            if isinstance(title, bytes):
                title = title.decode('utf-8', 'replace')
            
            owner_name = window.get('kCGWindowOwnerName', '')
            if isinstance(owner_name, bytes):
                owner_name = owner_name.decode('utf-8', 'replace')
            
            # 打印调试信息，帮助排查问题
            if title_keyword in title or "WeChat" in owner_name:
                bounds = window.get('kCGWindowBounds', {})
            
            # 精确匹配标题
            if title == title_keyword:
                bounds = window.get('kCGWindowBounds', {})
                width = int(bounds.get('Width', 0))
                height = int(bounds.get('Height', 0))
                
                # 检查窗口是否有效（有足够的大小）
                if width > 100 and height > 100:
                    left = int(bounds.get('X', 0))
                    top = int(bounds.get('Y', 0))
                    return {
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height
                    }
        
        # 2. 尝试模糊匹配标题或所有者
        for window in window_list:
            title = window.get('kCGWindowName', '')
            if isinstance(title, bytes):
                title = title.decode('utf-8', 'replace')
            
            owner_name = window.get('kCGWindowOwnerName', '')
            if isinstance(owner_name, bytes):
                owner_name = owner_name.decode('utf-8', 'replace')
            
            title_keyword_lower = title_keyword.lower()
            
            # 检查窗口标题或应用名称是否包含关键词
            if (title and title_keyword_lower in title.lower()) or \
               (owner_name and title_keyword_lower in owner_name.lower()):
                bounds = window.get('kCGWindowBounds', {})
                width = int(bounds.get('Width', 0))
                height = int(bounds.get('Height', 0))
                
                # 检查窗口是否有效
                if width > 100 and height > 100:
                    left = int(bounds.get('X', 0))
                    top = int(bounds.get('Y', 0))
                    return {
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height
                    }
        
        # 3. 特别处理微信应用下的窗口
        for window in window_list:
            owner_name = window.get('kCGWindowOwnerName', '')
            if isinstance(owner_name, bytes):
                owner_name = owner_name.decode('utf-8', 'replace')
            
            title = window.get('kCGWindowName', '')
            if isinstance(title, bytes):
                title = title.decode('utf-8', 'replace')
            
            # 如果是微信应用的窗口
            if "WeChat" in owner_name:
                bounds = window.get('kCGWindowBounds', {})
                width = int(bounds.get('Width', 0))
                height = int(bounds.get('Height', 0))
                
                # 微信小程序窗口通常在400-900像素范围内
                if 400 <= width <= 900 and 400 <= height <= 600:
                    left = int(bounds.get('X', 0))
                    top = int(bounds.get('Y', 0))
                    return {
                        "left": left,
                        "top": top,
                        "width": width,
                        "height": height
                    }
        
        # 打印所有WeChat相关窗口，帮助调试
        
        for window in window_list:
            owner_name = window.get('kCGWindowOwnerName', '')
            if isinstance(owner_name, bytes):
                owner_name = owner_name.decode('utf-8', 'replace')
            
            if "WeChat" in owner_name:
                title = window.get('kCGWindowName', '')
                if isinstance(title, bytes):
                    title = title.decode('utf-8', 'replace')
                
                bounds = window.get('kCGWindowBounds', {})
                logger.debug(f"- 标题: '{title}', 大小: {bounds.get('Width', 0)}x{bounds.get('Height', 0)}")
        
        logger.warning(f"未找到标题包含'{title_keyword}'的游戏窗口")
        return None
    except Exception as e:
        logger.error(f"窗口检测出错: {e}")
        import traceback
        traceback.print_exc()
        return None

def get_game_window_region():
    """
    获取游戏窗口区域，优先使用窗口检测，失败则使用配置文件中的固定坐标
    
    Returns:
        dict: 包含窗口位置和大小的字典
    """
    global cached_window_info
    
    # 尝试通过窗口标题查找窗口
    window_info = find_game_window(GAME_WINDOW_TITLE)
    
    # 如果找到窗口，返回窗口信息
    if window_info:
        return window_info
    
    # 如果没找到窗口，使用配置文件中的固定坐标
    logger.info("使用配置文件中的固定窗口坐标")
    return cfg.GAME_WINDOW

def capture_game_frame():
    """捕获游戏窗口画面，返回BGR格式图像"""
    
    # 获取游戏窗口区域（优先通过窗口标题查找，失败则使用配置文件中的固定坐标）
    game_window = get_game_window_region()
    
    # 确保游戏窗口区域有效
    if not game_window or 'left' not in game_window or 'top' not in game_window or 'width' not in game_window or 'height' not in game_window:
        # 如果无法获取窗口区域，使用默认大小创建一个测试帧
        logger.warning("无法获取有效的游戏窗口区域，创建测试帧")
        return np.zeros((600, 800, 3), dtype=np.uint8)
    
    try:
        # 使用mss捕获游戏窗口区域
        sct_img = sct.grab(game_window)
        frame = np.array(sct_img)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        
        return frame_bgr
    except Exception as e:
        logger.error(f"截图失败: {e}")
        # 如果截图失败，返回一个空帧（避免程序崩溃）
        return np.zeros((game_window['height'], game_window['width'], 3), dtype=np.uint8)

def get_fish_info(frame):
    """简化的鱼检测函数，只返回检测到的轮廓信息，不做任何逻辑处理
    由于所有逻辑现在由CNN处理，此函数仅作为基本的视觉检测功能
    """
    # 转换为HSV色彩空间
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # 使用颜色阈值进行分割
    mask = cv2.inRange(hsv, cfg.game_config.player_fish_lower_hsv, cfg.game_config.player_fish_upper_hsv)
    # 去除噪点的形态学操作
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)
    # 查找轮廓
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # 仅返回检测到的轮廓数量和总面积，不处理具体坐标
    total_area = sum(cv2.contourArea(cnt) for cnt in contours if cv2.contourArea(cnt) > cfg.game_config.min_fish_area)
    fish_count = len([cnt for cnt in contours if cv2.contourArea(cnt) > cfg.game_config.min_fish_area])
    # 返回一个简单的字典，包含基本统计信息
    return {"count": fish_count, "total_area": total_area}

def extract_state(frame):
    """此函数已废弃，所有状态识别现在由CNN直接处理"""
    # 由于完全转向CNN模型，不再需要手动提取状态特征
    # 仅返回一个空数组和False作为占位符
    return np.zeros(18), False

def execute_action(action):
    """执行AI输出的动作（支持8方向移动和动作组合）
    
    支持的动作类型：
    1. 基本8方向移动 (0-7)
    2. 移动+咬动作 (8-15)
    3. 移动+加速动作 (16-23)
    
    优化点：
    1. 支持8方向移动（包括对角线）
    2. 支持移动与咬/加速动作的组合
    3. 改进方向键管理，支持同时按下多个键
    4. 增加动作范围验证和异常处理
    5. 优化键的按下和释放逻辑
    6. 添加详细日志记录
    """
    global current_move_dir, prev_bite_executed
    
    try:
        # 验证动作是否有效
        if action < 0 or action >= len(cfg.game_config.action_map):
            logger.warning(f"无效动作: {action}，动作范围应在0-{len(cfg.game_config.action_map)-1}之间")
            return
        
        action_type, key_combo = cfg.game_config.action_map[action]
        keys = key_combo.split("+")  # 解析键组合
        
        # 移动类动作（更新方向，执行移动）
        if action_type == "move":
            logger.debug(f"执行移动动作: {key_combo}")
            
            # 释放之前的移动方向（如果有不同的键）
            if set(current_move_dir) != set(keys):
                for key in current_move_dir:
                    try:
                        pyautogui.keyUp(key)
                        time.sleep(0.01)  # 短暂延迟，确保键被释放
                        logger.debug(f"已释放移动方向键: {key}")
                    except Exception as e:
                        logger.error(f"释放移动方向键失败: {e}")
                
                # 清空当前移动方向
                current_move_dir.clear()
            
            # 按下新的移动方向键
            if set(current_move_dir) != set(keys):
                for key in keys:
                    try:
                        pyautogui.keyDown(key)
                        time.sleep(0.01)  # 短暂延迟，确保键被按下
                        current_move_dir.append(key)
                        logger.debug(f"已按下移动方向键: {key}")
                    except Exception as e:
                        logger.error(f"按下移动方向键失败: {e}")
        
        # 移动+功能类动作（同时执行移动和功能动作）
        elif action_type == "move+func":
            # 分离移动键和功能键
            move_keys = [k for k in keys if k in ["up", "down", "left", "right"]]
            func_key = [k for k in keys if k not in ["up", "down", "left", "right"]][0]
            
            logger.debug(f"执行组合动作: {key_combo} (移动: {move_keys}, 功能: {func_key})")
            
            # 按下移动方向键
            for key in move_keys:
                try:
                    pyautogui.keyDown(key)
                    time.sleep(0.01)
                    logger.debug(f"已按下移动方向键: {key}")
                except Exception as e:
                    logger.error(f"按下移动方向键失败: {e}")
            
            # 执行功能动作
            try:
                pyautogui.keyDown(func_key)
                time.sleep(0.05)  # 功能键按下延迟，确保游戏能检测到
                pyautogui.keyUp(func_key)
                time.sleep(0.01)
                logger.debug(f"功能动作执行完成: {func_key}")
            except Exception as e:
                logger.error(f"执行功能动作失败: {e}")
            
            # 释放移动方向键
            for key in move_keys:
                try:
                    pyautogui.keyUp(key)
                    time.sleep(0.01)
                    logger.debug(f"已释放移动方向键: {key}")
                except Exception as e:
                    logger.error(f"释放移动方向键失败: {e}")
            
            # 记录咬动作状态
            if func_key == "space":
                prev_bite_executed = True
                logger.debug("已记录咬动作执行")
    
    except Exception as e:
        logger.error(f"执行动作失败: {e}")
        import traceback
        logger.error(traceback.format_exc())

def check_bite_hit(current_fish_info, current_player_r):
    """简化版咬动作命中检测，不再依赖详细的鱼位置信息"""
    global prev_bite_executed
    is_hit = False
    
    # 由于使用CNN，我们不再需要复杂的命中检测逻辑
    # 简化为仅检查是否执行了咬动作
    if prev_bite_executed:
        # 这里可以添加简单的检测逻辑，比如检查鱼的总数是否减少
        # 但在CNN模式下，这些判断主要由CNN自己学习
        pass
    
    # 重置状态
    prev_bite_executed = False
    return is_hit

def auto_restart():
    # 如果没有restart和start按钮 则认为restart成功
    logger.info("开始自动重启检测...")
    # 尝试次数
    max_attempts = 10
    attempt = 0
    
    while attempt < max_attempts:
        # 先获取游戏窗口信息
        result = 0
        game_window = get_game_window_region()
        
        if not game_window or not isinstance(game_window, dict):
            logger.warning(f"未找到游戏窗口或窗口信息格式错误，等待重试... (尝试 {attempt+1}/{max_attempts})")
            attempt += 1
            # 移除sleep以提高训练效率
            # time.sleep(1)
            continue
        
        # 检测重启界面，传入游戏窗口以获取屏幕坐标
        restart_pos = find_pic_position(cfg.game_config.restart_template_path, confidence=cfg.game_config.restart_template_threshold)
        summary_pos = find_pic_position(cfg.game_config.summary_icon_path, confidence=cfg.game_config.restart_template_threshold)

        if restart_pos or summary_pos:
            # 确保点击的是屏幕坐标
            screen_x, screen_y = restart_pos if restart_pos else summary_pos
            logger.debug(f"检测到重启按钮，准备点击屏幕坐标: ({screen_x}, {screen_y})")
            
            # 点击重启按钮
            os.system(f"cliclick c:{screen_x},{screen_y}")
            logger.debug("已点击重启按钮")

            # 重置全局状态
            reset_game_state()
            logger.info("重启成功！")
        else:
            logger.debug(f"未检测到重启界面，等待重试... (尝试 {attempt+1}/{max_attempts})")
            attempt += 1
            result += 1

        start_game_position = find_pic_position(cfg.game_config.start_icon_path, confidence=cfg.game_config.restart_template_threshold)
        if start_game_position:
            logger.debug(f"检测到开始游戏按钮，准备点击屏幕坐标: ({start_game_position[0]}, {start_game_position[1]})")
            screen_x, screen_y = start_game_position
            os.system(f"cliclick c:{screen_x},{screen_y}")

            logger.debug("已点击开始游戏按钮")
            
            # 重置全局状态
            reset_game_state()
            logger.info("游戏开始！")
        else:
            logger.debug(f"未检测到开始游戏界面，等待重试... (尝试 {attempt+1}/{max_attempts})")
            attempt += 1
            result += 1
        
        if result == 2:
            return True
    logger.error("达到最大尝试次数，重启失败")
    return False

# 缓存模板图像，避免重复加载
template_cache = {}

def find_pic_position(template_path, region=None, confidence=0.7):
    """
    屏幕查找工具（使用pyautogui实现，检测更可靠）
    :param template_path: 模板图路径（如restart_template.png）
    :param region: 查找区域（left, top, width, height），None=全屏
    :param confidence: 相似度（0-1）
    :return: 目标中心点坐标 (x,y)，未找到返回None
    """
    template_name = template_path.split('/')[-1] if '/' in template_path else template_path.split('\\')[-1]
    
    # 确保使用绝对路径
    if not os.path.isabs(template_path):
        template_path = os.path.abspath(template_path)
    
    try:
        # 检查模板文件是否存在
        if not os.path.exists(template_path):
            logger.error(f"[FindPic] 模板文件不存在: {template_path}")
            return None
            
        # 使用pyautogui的locateCenterOnScreen函数查找图像
        # 注意：confidence参数需要pyautogui 0.9.41+版本
        logger.debug(f"[FindPic] 使用绝对路径查找: {template_path}, 置信度: {confidence}")
        
        try:
            result = pyautogui.locateCenterOnScreen(template_path, region=region, confidence=confidence)
            
            if result:
                # 坐标除以2，以适应高分辨率屏幕（如Retina屏幕）的显示比例
                x, y = result
                adjusted_result = (int(x / 2), int(y / 2))
                logger.debug(f"[FindPic] 查找 {template_name} - 原始位置: {result}，调整后位置: {adjusted_result}")
                return adjusted_result
            else:
                logger.debug(f"[FindPic] 查找 {template_name} - 未找到")
                return None
        except pyautogui.ImageNotFoundException:
            # 捕获ImageNotFoundException并返回None，而不是让它传播
            logger.debug(f"[FindPic] 查找 {template_name} - 未找到（ImageNotFoundException）")
            return None
    except Exception as e:
        # 处理其他异常
        logger.error(f"[FindPic] 查找 {template_name} 失败，错误: {e.__class__.__name__} - {e}")
        return None

def detect_game_score(frame):
    """使用朴素OCR检测指定区域的游戏得分
    
    Args:
        frame: 游戏画面
        
    Returns:
        int: 检测到的分数，如果未检测到返回0
    """
    global prev_score
    global ocr_check_counter
    global ocr_continuous_check_count
    global ocr_continuous_check_enabled
    
    logger.debug("开始OCR分数检测...")
    # 检查帧是否有效
    if frame is None or frame.size == 0:
        logger.warning("无效的帧输入，使用前一个分数")
        return prev_score
    
    try:
        # 根据实际图像尺寸设置得分区域
        # 图像尺寸为796x491，分数位于顶部中间位置
        x1, y1 = 370, 50
        x2, y2 = 470, 87
        
        # 确保坐标在有效范围内
        h, w = frame.shape[:2]
        x1 = max(0, min(x1, w-1))
        y1 = max(0, min(y1, h-1))
        x2 = max(x1+1, min(x2, w))
        y2 = max(y1+1, min(y2, h))
        
        # 确保区域有效
        if x2 <= x1 or y2 <= y1:
            return prev_score
        
        # 裁剪区域
        score_region = frame[y1:y2, x1:x2]
        cv2.imshow("OCR Score Region", score_region)
        
        detected_score = None
        
        try:
            # 1. 转换为灰度图
            gray = cv2.cvtColor(score_region, cv2.COLOR_BGR2GRAY)
            
            # 2. 应用简单的二值化
            _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
            
            # 3. 应用简单的形态学操作（可选）
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # 4. 使用Tesseract识别数字
            custom_config = r'--oem 3 --psm 6 -c tessedit_char_whitelist=0123456789'
            text = pytesseract.image_to_string(binary, config=custom_config)
            
            # 5. 提取数字
            numbers = re.findall(r'\d+', text)
            
            if numbers:
                detected_score = int(numbers[0])
                logger.warning(f"OCR识别结果: {text.strip()} -> {detected_score}")
                
        except Exception as e:
            logger.error(f"OCR处理错误: {e}")
        
        # 结果验证和更新
        if detected_score is not None:
            # 基本合理性检查：分数不应突变过大
            score_diff = abs(detected_score - prev_score)
            
            # 如果分数变化过大，可能是错误识别，保留前一个分数
            if prev_score > 0 and score_diff > prev_score * 1.5 and score_diff > 1000:
                logger.warning(f"分数突变过大，保留前一个分数: {prev_score}")
            else:
                prev_score = detected_score
        
        return prev_score
    except Exception as e:
        logger.error(f"OCR分数检测失败: {e}")
        return prev_score

def reset_game_state():
    """重置游戏状态，用于新游戏开始时"""
    global prev_player_r, current_move_dir, prev_bite_executed, prev_score
    global ocr_check_counter, ocr_continuous_check_count, ocr_continuous_check_enabled
    
    prev_player_r = 0
    current_move_dir = []  # 重置为列表而不是None
    prev_bite_executed = False
    prev_score = 0
    
    # 重置OCR检查相关变量
    ocr_check_counter = 0
    ocr_continuous_check_count = 0
    ocr_continuous_check_enabled = False
    
    logger.info("游戏状态已重置")

def calculate_reward(is_eat, is_dead, border_dist, is_bite_hit, nearest_big_dist, current_score=0):
    """计算每步奖励/惩罚"""
    global prev_score
    reward = 0.0
    
    # 基于得分变化的奖励
    if prev_score is None:
        prev_score = 0
    score_change = current_score - prev_score
    if score_change > 0:
        # 得分增加给予正向奖励
        reward += score_change * 0.1  # 每增加10分奖励1分
        logger.info(f"得分增加：+{score_change}，获得奖励：{score_change * 0.1:.2f}")
        prev_score = current_score
    
    # 基础奖励
    if is_eat:
        reward += cfg.REWARD_EAT
    if not is_dead:
        reward += cfg.REWARD_SURVIVE_PER_STEP
    # 远离大鱼奖励
    if nearest_big_dist > 50:
        reward += cfg.REWARD_AVOID_BIG_FISH * 0.1  # 每步0.1秒，所以乘以0.1
    
    # 功能动作奖励
    if is_bite_hit:
        reward += cfg.REWARD_BITE_HIT
    
    # 惩罚
    if is_dead:
        reward += cfg.PUNISH_DEAD
    if min(border_dist) < 10:
        reward += cfg.PUNISH_HIT_BORDER
    if not is_bite_hit and prev_bite_executed:
        reward += cfg.PUNISH_BITE_MISS  # 咬空惩罚
    
    return reward