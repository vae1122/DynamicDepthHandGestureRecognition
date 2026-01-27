"""
实时深度流手势预测 - 简单归一化版本
直接从深度摄像头读取，跳过 detector，仅用 classifier 预测
使用简单的深度归一化（不使用 extract_nearest_object）
利用8个窗口进行投票预测输出结果
"""
import os
import sys
import time
import numpy as np
import cv2
import torch
from torch.autograd import Variable
from torch.nn import functional as F
from PIL import Image, ImageDraw, ImageFont
from argparse import Namespace
from collections import Counter

# 添加项目根目录到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
sys.path.insert(0, SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from pyorbbecsdk import Config as OBConfig, Pipeline, OBSensorType, OBFormat
from model import generate_model
from mean import get_mean, get_std
from spatial_transforms import Compose, Scale, CenterCrop, ToTensor, Normalize


# ==================== 深度范围配置 ====================
MIN_DEPTH = 10   # 最小有效深度 (mm)
MAX_DEPTH = 700   # 最大有效深度 (mm)


# ==================== 加载类别名称 ====================
def load_class_names(class_file_path):
    """Load class index to name mapping"""
    class_names = {}
    if not os.path.exists(class_file_path):
        return class_names
    with open(class_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                parts = line.split()
                if len(parts) >= 2:
                    idx, name = parts[0], ' '.join(parts[1:])
                    class_names[int(idx) - 1] = name
    return class_names


# ==================== 中文文本绘制函数 ====================
def put_chinese_text(img, text, position, font_size=24, color=255):
    """
    在图像上绘制中文文本
    :param img: OpenCV 图像 (numpy array)
    :param text: 要显示的文本
    :param position: 文本位置 (x, y)
    :param font_size: 字体大小
    :param color: 文本颜色，灰度图用整数(0-255)，彩色图用元组(R,G,B)
    :return: 绘制后的图像
    """
    # 转换为 PIL Image
    img_pil = Image.fromarray(img)
    draw = ImageDraw.Draw(img_pil)
    
    # 尝试加载中文字体
    try:
        # Windows 系统字体路径
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", font_size)
    except:
        try:
            # 备选字体
            font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", font_size)
        except:
            # 如果都失败，使用默认字体
            font = ImageFont.load_default()
    
    # 灰度图使用整数，彩色图使用元组
    if len(img.shape) == 2 or img.shape[2] == 1:
        # 灰度图：color 必须是整数
        fill_color = color if isinstance(color, int) else 255
    else:
        # 彩色图：转换 BGR 到 RGB
        if isinstance(color, tuple) and len(color) == 3:
            fill_color = (color[2], color[1], color[0])
        else:
            fill_color = (255, 255, 255)
    
    # 绘制文本
    draw.text(position, text, font=font, fill=fill_color)
    
    # 转换回 OpenCV 格式
    return np.array(img_pil)


# ==================== 深度帧预处理（简单归一化）====================
def preprocess_depth_frame(depth_data, min_depth=None, max_depth=None):
    """
    将深度流数据转换为与nvGesture深度图片相同格式的灰度图
    简单归一化版本（不提取最近物体）
    
    Args:
        depth_data: Raw depth data (H, W), uint16, unit: mm
        min_depth: Minimum valid depth (mm)
        max_depth: Maximum valid depth (mm)
    
    Returns:
        PIL Image (grayscale mode 'L', 1 channel)
    """
    if min_depth is None:
        min_depth = MIN_DEPTH
    if max_depth is None:
        max_depth = MAX_DEPTH

    # 创建有效深度掩码
    valid_mask = (depth_data > min_depth) & (depth_data < max_depth)
    
    # 初始化输出图像（无效区域为0/黑色）
    depth_uint8 = np.zeros_like(depth_data, dtype=np.uint8)
    
    if valid_mask.any():
        # 将有效深度值归一化到0-255
        # 近处（min_depth）-> 255（白色/亮）
        # 远处（max_depth）-> 0（黑色/暗）
        valid_depths = depth_data[valid_mask].astype(np.float32)
        normalized = 255.0 * (1.0 - (valid_depths - min_depth) / (max_depth - min_depth))
        normalized = np.clip(normalized, 0, 255)
        depth_uint8[valid_mask] = normalized.astype(np.uint8)
    
    return Image.fromarray(depth_uint8, mode='L')


def main():
    print("\n" + "=" * 70)
    print("实时深度流手势预测 (简单归一化 + classifier)")
    print("=" * 70)
    print(f"深度范围: {MIN_DEPTH}mm - {MAX_DEPTH}mm")
    
    # ==================== 配置 ====================
    opt = Namespace(
        root_path='',
        dataset='nvgesture',
        manual_seed=1,
        
        # 归一化
        norm_value=1,
        no_mean_norm=False,
        std_norm=False,
        
        # 多尺度
        initial_scale=1.0,
        n_scales=5,
        scale_step=0.84089641525,
        
        # 分类器配置
        resume_path=r'model\nvgesture_resnext_1.0x_Depth_32_best_10.pth',  # 使用有效的模型文件
        pretrain_path='',
        sample_duration=32,
        model='resnext',
        model_depth=101,
        width_mult=1,
        modality='Depth',
        resnet_shortcut='B',
        n_classes=10,
        n_finetune_classes=10,
        
        sample_size=112,
        no_cuda=False,
        ft_portion='complete',
        resnext_cardinality=32,
    )
    
    # ==================== 加载类别名称 ====================
    class_file = r"class10Chinese.txt"
    gesture_names = load_class_names(class_file)
    if not gesture_names:
        gesture_names = {i: f"手势_{i+1}" for i in range(opt.n_classes)}
    print(f"[信息] 已加载 {len(gesture_names)} 个类别名称")
    
    # ==================== 加载模型 ====================
    print("\n[信息] 加载分类模型...")
    print(f"  模型: {opt.model}, 深度: {opt.model_depth}")
    print(f"  权重: {opt.resume_path}")
    
    opt.scales = [opt.initial_scale]
    for i in range(1, opt.n_scales):
        opt.scales.append(opt.scales[-1] * opt.scale_step)
    opt.arch = '{}'.format(opt.model)
    opt.mean = get_mean(opt.norm_value)
    opt.std = get_std(opt.norm_value)
    
    torch.manual_seed(opt.manual_seed)
    model, _ = generate_model(opt)
    model = model.cuda()
    
    if opt.resume_path:
        checkpoint = torch.load(opt.resume_path, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        print('  [成功] 模型加载完成')
    
    model.eval()
    
    # ==================== 空间变换 ====================
    if opt.no_mean_norm and not opt.std_norm:
        norm_method = Normalize([0], [1])
    elif not opt.std_norm:
        norm_method = Normalize([opt.mean[0]], [1])
    else:
        norm_method = Normalize([opt.mean[0]], [opt.std[0]])
    
    spatial_transform = Compose([
        Scale(112),
        CenterCrop(112),
        ToTensor(opt.norm_value),
        norm_method
    ])
    
    # ==================== 初始化奥比中光相机 ====================
    print("\n[信息] 初始化奥比中光深度摄像头...")
    orb_config = OBConfig()
    pipeline = Pipeline()

    try:
        profile_list = pipeline.get_stream_profile_list(OBSensorType.DEPTH_SENSOR)
        
        # 尝试设置 WFOV binned 512x512 30fps
        depth_profile = None
        try:
            depth_profile = profile_list.get_video_stream_profile(480, 480, OBFormat.Y16, 30)
            print(f'  尝试设置: 512x512 @ 30fps (WFOV binned)')
        except Exception as e:
            print(f'  [警告] 无法设置 512x512 @ 30fps: {e}')
        
        # 如果失败，使用默认配置
        if depth_profile is None:
            depth_profile = profile_list.get_default_video_stream_profile()
            print(f'  使用默认配置')
        
        print(f'  深度流配置: {depth_profile}')
        orb_config.enable_stream(depth_profile)
        pipeline.start(orb_config)
        print('  [成功] 摄像头启动')
    except Exception as e:
        print(f'  [失败] 摄像头初始化失败: {e}')
        return
    
    # ==================== 等待第一帧 ====================
    print("\n[信息] 等待深度帧...")
    initial_frame = None
    while initial_frame is None:
        frames = pipeline.wait_for_frames(100)
        if frames:
            depth_frame = frames.get_depth_frame()
            if depth_frame and depth_frame.get_format() == OBFormat.Y16:
                width = depth_frame.get_width()
                height = depth_frame.get_height()
                scale = depth_frame.get_depth_scale()
                data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((height, width))
                initial_frame = (data.astype(np.float32) * scale).astype(np.uint16)
                print(f"  深度帧尺寸: {width}x{height}")
    
    # 用初始帧填充clip
    pil_frame = preprocess_depth_frame(initial_frame)
    
    spatial_transform.randomize_parameters()
    clip = []
    for _ in range(opt.sample_duration):
        clip.append(spatial_transform(pil_frame))
    
    print("\n[信息] 开始实时识别...")
    print("  按 'q' 退出\n")
    print("=" * 70)
    
    num_frame = 0
    recent_predictions = []  # 最近N次预测结果（用于投票）
    vote_window = 16  # 投票窗口大小
    prob_threshold = 0.8  # 概率阈值，超过才输出
    last_output_gesture = None  # 上次输出的手势
    last_output_frame = 0  # 上次输出的帧号
    output_cooldown = 60  # 输出冷却时间（帧数），避免重复输出
    min_vote_ratio = 0.75  # 最小投票比例（4/8），确保稳定性
    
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

            # 使用简单归一化处理（与 online_test_depth_camera.py 一致）
            pil_frame = preprocess_depth_frame(depth_data)
            
            # 更新 clip
            clip.pop(0)
            clip.append(spatial_transform(pil_frame))
            num_frame += 1
            
            # 构建输入张量
            im_dim = clip[0].size()[-2:]
            n_channels = clip[0].size()[0]
            test_data = torch.cat(clip, 0).view((opt.sample_duration, n_channels) + im_dim).permute(1, 0, 2, 3)
            inputs = test_data.unsqueeze(0)  # (1, C, T, H, W)
            
            # 推理（直接分类，不用detector）
            with torch.no_grad():
                inputs = Variable(inputs.cuda())
                outputs = model(inputs)
                outputs = F.softmax(outputs, dim=1)
                probs = outputs.cpu().numpy()[0]
            
            # 获取预测结果
            top1_idx = probs.argmax()
            top1_prob = probs[top1_idx]
            gesture_name = gesture_names.get(top1_idx, f"手势_{top1_idx+1}")
            
            # 只有概率超过阈值才添加到投票窗口
            if top1_prob >= prob_threshold:
                recent_predictions.append(top1_idx)
                if len(recent_predictions) > vote_window:
                    recent_predictions.pop(0)
            
            # 投票结果
            if len(recent_predictions) >= vote_window // 2:
                counter = Counter(recent_predictions)
                vote_result = counter.most_common(1)[0]
                vote_gesture_idx = vote_result[0]
                vote_gesture = gesture_names.get(vote_gesture_idx, f"手势_{vote_gesture_idx+1}")
                vote_count = vote_result[1]
                vote_ratio = vote_count / len(recent_predictions)
                
                # 检查是否满足输出条件
                can_output = (
                    vote_ratio >= min_vote_ratio and  # 投票比例足够高
                    (num_frame - last_output_frame) >= output_cooldown and  # 冷却时间已过
                    vote_gesture_idx != last_output_gesture  # 不是重复手势
                )
                
                # 如果满足条件，输出并清空窗口
                if can_output:
                    print(f"\n{'='*50}")
                    print(f"[识别成功] {vote_gesture}")
                    print(f"  置信度: {vote_ratio:.1%} ({vote_count}/{len(recent_predictions)})")
                    print(f"  帧号: {num_frame}")
                    print(f"{'='*50}\n")
                    
                    # 更新状态
                    last_output_gesture = vote_gesture_idx
                    last_output_frame = num_frame
                    
                    # 清空投票窗口，准备下一个手势
                    recent_predictions.clear()
            else:
                vote_gesture = "..."
                vote_count = 0
                vote_ratio = 0
            
            # 计算帧率
            elapsed = time.time() - t1
            fps = 1.0 / elapsed if elapsed > 0 else 0

            # 显示预览（使用中文）
            # 生成显示用的深度图（使用裁剪后的数据）
            valid_mask = (depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH)
            display_frame = np.zeros_like(depth_data, dtype=np.uint8)
            if valid_mask.any():
                valid_depths = depth_data[valid_mask].astype(np.float32)
                normalized = 255.0 * (1.0 - (valid_depths - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH))
                display_frame[valid_mask] = np.clip(normalized, 0, 255).astype(np.uint8)
            display_frame = cv2.resize(display_frame, (640, 480))
            
            display_frame = put_chinese_text(display_frame, f"帧率: {fps:.1f} | 帧数: {num_frame}", 
                                            (10, 10), font_size=20, color=255)
            display_frame = put_chinese_text(display_frame, f"当前识别: {gesture_name} ({top1_prob:.2f})", 
                                            (10, 40), font_size=18, color=255)
            
            # 显示投票信息
            if len(recent_predictions) >= vote_window // 2:
                display_frame = put_chinese_text(display_frame, 
                    f"投票结果: {vote_gesture} ({vote_count}/{len(recent_predictions)}) {vote_ratio:.0%}", 
                    (10, 70), font_size=18, color=255)
            else:
                display_frame = put_chinese_text(display_frame, 
                    f"投票结果: 等待中... ({len(recent_predictions)}/{vote_window})", 
                    (10, 70), font_size=18, color=200)
            
            display_frame = put_chinese_text(display_frame, "按 'q' 退出", 
                                            (10, 100), font_size=16, color=200)
            cv2.imshow('实时手势识别', display_frame)

            # 只在识别成功时输出（已在投票逻辑中处理）
            # 不再每秒打印调试信息

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print('\n[信息] 用户中断')
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()

        print("\n" + "=" * 70)
        print("[完成] 实时识别结束")
        print(f"[完成] 总帧数: {num_frame}")
        print("=" * 70)


if __name__ == '__main__':
    main()
