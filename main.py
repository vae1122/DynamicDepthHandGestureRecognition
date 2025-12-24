import cv2
import numpy as np
import time
from PIL import Image
# 导入奥比中光 SDK
from pyorbbecsdk import Pipeline, Config, OBSensorType, OBFormat

# ---------------------- 深度范围配置 ----------------------
DEPTH_MIN_MM = 100   # 最小深度值（毫米）
DEPTH_MAX_MM = 1000  # 最大深度值（毫米）
HAND_DEPTH_RANGE = 200  # 手部深度范围（毫米），只保留最近点附近这个范围内的数据

# ---------------------- 初始化奥比中光相机 ----------------------
print("正在初始化奥比中光深度相机...")
print(f"深度范围: {DEPTH_MIN_MM}mm - {DEPTH_MAX_MM}mm")
print(f"手部深度范围: 最近点 + {HAND_DEPTH_RANGE}mm")
pipeline = Pipeline()
config = Config()

# 配置深度流（选择最高fps的配置）
try:
    depth_profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
    depth_profile = None
    best_fps = 0
    
    resolutions = [(640, 480), (320, 240), (640, 360), (1280, 720)]
    fps_options = [90, 60, 30, 15]
    
    for res_w, res_h in resolutions:
        for fps_opt in fps_options:
            try:
                profile = depth_profile_list.get_video_stream_profile(res_w, res_h, OBFormat.Y16, fps_opt)
                if profile is not None:
                    try:
                        profile_fps = profile.get_fps()
                    except AttributeError:
                        profile_fps = profile.fps
                    if profile_fps > best_fps:
                        best_fps = profile_fps
                        depth_profile = profile
            except Exception:
                pass
    
    if depth_profile is None:
        depth_profile = depth_profile_list.get_default_video_stream_profile()
    
    config.enable_stream(depth_profile)
    try:
        w = depth_profile.get_width()
        h = depth_profile.get_height()
        fps = depth_profile.get_fps()
    except AttributeError:
        try:
            w = depth_profile.width
            h = depth_profile.height
            fps = depth_profile.fps
        except AttributeError:
            w, h, fps = "?", "?", "?"
    print(f"深度流配置: {w}x{h} @ {fps}fps")
except Exception as e:
    print(f"配置深度流失败: {e}")
    raise

# 启动管道
pipeline.start(config)
print("奥比中光深度相机初始化完成")


def extract_nearest_object(depth_frame):
    """提取距离相机最近的物体（手部）"""
    # 兼容不同版本的pyorbbecsdk API
    try:
        h = depth_frame.get_height()
        w = depth_frame.get_width()
    except AttributeError:
        h = depth_frame.height()
        w = depth_frame.width()

    depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((h, w))

    # 创建有效深度掩码（在设定范围内且非零）
    valid_mask = (depth_data >= DEPTH_MIN_MM) & (depth_data <= DEPTH_MAX_MM)

    if not np.any(valid_mask):
        return np.zeros((h, w, 3), dtype=np.uint8)

    # 找到最近的深度值（有效数据中的最小值）
    min_depth = np.min(depth_data[valid_mask])

    # 只保留最近点附近HAND_DEPTH_RANGE范围内的数据
    hand_mask = valid_mask & (depth_data <= min_depth + HAND_DEPTH_RANGE)

    # 创建输出图像（单通道）
    depth_normalized = np.zeros((h, w), dtype=np.uint8)

    if np.any(hand_mask):
        hand_data = depth_data[hand_mask]
        hand_min = np.min(hand_data)
        hand_max = np.max(hand_data)
        if hand_max > hand_min:
            depth_normalized[hand_mask] = 255 - (
                    (depth_data[hand_mask] - hand_min) * 255 // (hand_max - hand_min)
            ).astype(np.uint8)
        else:
            depth_normalized[hand_mask] = 255

    # 这里传入 2D 单通道给 preprocess_depth_frame（不要传 BGR）
    depth_pil = preprocess_depth_frame(depth_normalized, DEPTH_MIN_MM, DEPTH_MAX_MM)

    # PIL(L) -> numpy(2D) -> OpenCV BGR(3通道) 用于显示
    depth_u8 = np.array(depth_pil, dtype=np.uint8)
    depth_bgr = cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2BGR)
    return depth_bgr


# ==================== Depth Frame Preprocessing ====================
def preprocess_depth_frame(depth_data, min_depth=None, max_depth=None):
    """
    将深度流数据转换为与nvGesture深度图片相同格式的灰度图

    Args:
        depth_data: Raw depth data (H, W), uint16, unit: mm
        min_depth: Minimum valid depth (mm)
        max_depth: Maximum valid depth (mm)

    Returns:
        PIL Image (grayscale mode 'L', 1 channel)
    """
    if min_depth is None:
        min_depth = DEPTH_MIN_MM
    if max_depth is None:
        max_depth = DEPTH_MAX_MM

    # Create valid depth mask
    valid_mask = (depth_data > min_depth) & (depth_data < max_depth)

    # 初始化输出图像（无效区域为0/黑色）
    depth_uint8 = np.zeros_like(depth_data, dtype=np.uint8)

    if valid_mask.any():
        # 将有效深度值归一化到0-255
        # 近处（min_depth）-> 255（白色/亮）
        # 远处（max_depth）-> 0（黑色/暗）
        # 这样与nvGesture的深度图格式一致
        valid_depths = depth_data[valid_mask].astype(np.float32)
        normalized = 255.0 * (1.0 - (valid_depths - min_depth) / (max_depth - min_depth))
        normalized = np.clip(normalized, 0, 255)
        depth_uint8[valid_mask] = normalized.astype(np.uint8)

    return Image.fromarray(depth_uint8, mode='L')

# ---------------------- FPS计算变量 ----------------------
fps_start_time = time.time()
fps_frame_count = 0
current_fps = 0

# ---------------------- 核心循环 ----------------------
while True:
    # 获取帧集
    frames = pipeline.wait_for_frames(10)
    if frames is None:
        continue
    
    depth_frame = frames.get_depth_frame()
    if depth_frame is None:
        continue

    # 计算FPS
    fps_frame_count += 1
    elapsed = time.time() - fps_start_time
    if elapsed >= 1.0:
        current_fps = fps_frame_count / elapsed
        fps_frame_count = 0
        fps_start_time = time.time()
    
    # 提取最近物体（手部）
    frame = extract_nearest_object(depth_frame)

    # 镜像翻转（符合视觉习惯）
    frame = cv2.flip(frame, 1)

    # 显示FPS
    h, w, _ = frame.shape
    fps_text = f"FPS: {current_fps:.1f}"
    cv2.putText(frame, fps_text, (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(frame, "Hand Extraction (ESC to exit)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2, cv2.LINE_AA)
    
    cv2.imshow("Depth View", frame)

    # 按 ESC 键退出
    if cv2.waitKey(1) & 0xFF == 27:
        break

# ---------------------- 释放资源 ----------------------
pipeline.stop()
cv2.destroyAllWindows()
print("程序已退出")
