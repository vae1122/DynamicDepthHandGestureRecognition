"""
保存 extract_nearest_object 处理后的深度视频流
按 'q' 退出并保存视频
"""
import os
import sys
import time
import numpy as np
import cv2
from PIL import Image

# 添加项目根目录到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, PROJECT_ROOT)

from pyorbbecsdk import Config as OBConfig, Pipeline, OBSensorType, OBFormat


# ==================== 深度范围配置 ====================
MIN_DEPTH = 100   # 最小有效深度 (mm)
MAX_DEPTH = 1000  # 最大有效深度 (mm)
HAND_DEPTH_RANGE = 200  # 手部深度范围（毫米）


# ==================== 切割算法：提取最近物体（手部） ====================
def extract_nearest_object(depth_data, min_depth=None, max_depth=None, hand_depth_range=None):
    """
    提取距离相机最近的物体（手部），并转换为与训练集相同的格式
    """
    if min_depth is None:
        min_depth = MIN_DEPTH
    if max_depth is None:
        max_depth = MAX_DEPTH
    if hand_depth_range is None:
        hand_depth_range = HAND_DEPTH_RANGE
    
    # Step 1: 创建有效深度掩码
    valid_mask = (depth_data > min_depth) & (depth_data < max_depth)
    
    # 初始化输出图像（无效区域为0/黑色）
    depth_normalized = np.zeros_like(depth_data, dtype=np.uint8)
    
    # 如果没有有效深度数据，返回全黑图像
    if not valid_mask.any():
        return depth_normalized
    
    # Step 2: 找到最近物体（手部）
    min_depth_val = np.min(depth_data[valid_mask])
    
    # Step 3: 切割 - 只保留手部区域（最近点附近 hand_depth_range 范围内）
    hand_mask = valid_mask & (depth_data <= min_depth_val + hand_depth_range)
    
    # Step 4: 归一化
    if hand_mask.any():
        hand_depths = depth_data[hand_mask].astype(np.float32)
        # 近处（min_depth）-> 255（白色/亮）
        # 远处（max_depth）-> 0（黑色/暗）
        normalized = 255.0 * (1.0 - (hand_depths - min_depth) / (max_depth - min_depth))
        normalized = np.clip(normalized, 0, 255)
        depth_normalized[hand_mask] = normalized.astype(np.uint8)
    
    return depth_normalized


def main():
    print("\n" + "=" * 60)
    print("保存 extract_nearest_object 处理后的深度视频")
    print("=" * 60)
    print(f"深度范围: {MIN_DEPTH}mm - {MAX_DEPTH}mm")
    print(f"手部深度范围: {HAND_DEPTH_RANGE}mm")
    
    # ==================== 初始化奥比中光相机 ====================
    print("\n[信息] 初始化奥比中光深度摄像头...")
    orb_config = OBConfig()
    pipeline = Pipeline()

    try:
        profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        depth_profile = profile_list.get_default_video_stream_profile()
        print(f'  深度流配置: {depth_profile}')
        orb_config.enable_stream(depth_profile)
        pipeline.start(orb_config)
        print('  [成功] 摄像头启动')
    except Exception as e:
        print(f'  [失败] 摄像头初始化失败: {e}')
        return

    # ==================== 视频保存设置 ====================
    video_save_path = r"D:\Desktop\hand_gesture_recoganition\my_recognition\save_videos\extract.avi"
    os.makedirs(os.path.dirname(video_save_path), exist_ok=True)
    
    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video_writer = cv2.VideoWriter(video_save_path, fourcc, 30.0, (640, 480), isColor=False)
    
    if not video_writer.isOpened():
        print(f"[错误] 无法创建视频文件: {video_save_path}")
        pipeline.stop()
        return
    
    print(f"\n[信息] 视频将保存至: {video_save_path}")
    print("[信息] 按 'q' 退出并保存视频\n")
    print("=" * 60)

    num_frame = 0
    
    # ==================== 主循环 ====================
    try:
        while True:
            t1 = time.time()

            # 获取深度帧
            frames = pipeline.wait_for_frames(100)
            if frames is None:
                continue

            depth_frame = frames.get_depth_frame()
            if depth_frame is None or depth_frame.get_format() != OBFormat.Y16:
                continue

            # 获取深度数据
            width = depth_frame.get_width()
            height = depth_frame.get_height()
            scale = depth_frame.get_depth_scale()
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((height, width))
            depth_data = (depth_data.astype(np.float32) * scale).astype(np.uint16)

            # 使用 extract_nearest_object 处理
            processed_frame = extract_nearest_object(depth_data)
            
            # 调整大小并保存
            display_frame = cv2.resize(processed_frame, (640, 480))
            video_writer.write(display_frame)
            num_frame += 1

            # 计算帧率
            elapsed = time.time() - t1
            fps = 1.0 / elapsed if elapsed > 0 else 0

            # 显示预览
            cv2.putText(display_frame, f"FPS: {fps:.1f} | Frame: {num_frame}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display_frame, "Press 'q' to save and exit",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.imshow('Extract Nearest Object - Recording', display_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print('\n[信息] 用户中断')
    finally:
        # 释放资源
        video_writer.release()
        cv2.destroyAllWindows()
        pipeline.stop()

        print("\n" + "=" * 60)
        print(f"[完成] 视频已保存: {video_save_path}")
        print(f"[完成] 总帧数: {num_frame}")
        print("=" * 60)


if __name__ == '__main__':
    main()
