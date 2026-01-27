"""
直接输入视频文件进行手势预测
支持深度视频（灰度）和普通视频
"""
import os
import sys
import numpy as np
import cv2
import torch
from torch.autograd import Variable
from torch.nn import functional as F
from PIL import Image
from argparse import Namespace
from collections import Counter

# 添加项目根目录到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from model import generate_model
from mean import get_mean, get_std
from spatial_transforms import Compose, Scale, CenterCrop, ToTensor, Normalize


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


def predict_video(video_path, model, spatial_transform, opt, gesture_names):
    """
    对视频文件进行手势预测
    使用滑动窗口 + 投票机制，支持识别多个手势
    
    Args:
        video_path: 视频文件路径
        model: 分类模型
        spatial_transform: 空间变换
        opt: 配置参数
        gesture_names: 类别名称字典
    
    Returns:
        预测结果列表
    """
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video_path}")
        return None
    
    # 获取视频信息
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"[信息] 视频信息: {width}x{height}, {total_frames}帧, {fps:.1f}fps")
    
    sample_duration = opt.sample_duration
    
    if total_frames < sample_duration:
        print(f"[警告] 视频帧数({total_frames})少于所需帧数({sample_duration})")
    
    # 读取所有帧
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # 转为灰度图
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        frames.append(Image.fromarray(gray, mode='L'))
    cap.release()
    
    print(f"[信息] 读取了 {len(frames)} 帧")
    
    # 帧数不足时填充
    while len(frames) < sample_duration:
        frames.append(frames[-1])
    
    num_frames = len(frames)
    
    # 滑动窗口预测
    stride = 1  # 每帧都预测
    num_windows = num_frames - sample_duration + 1
    
    print(f"\n[信息] 窗口数: {num_windows}, 窗口大小: {sample_duration}, 步长: {stride}")
    print("=" * 70)
    
    # 存储每帧的预测结果
    frame_predictions = []
    
    for i in range(num_windows):
        start_idx = i * stride
        end_idx = start_idx + sample_duration
        
        # 构建 clip
        clip = []
        spatial_transform.randomize_parameters()
        for j in range(start_idx, end_idx):
            clip.append(spatial_transform(frames[j]))
        
        # 构建输入张量
        im_dim = clip[0].size()[-2:]
        n_channels = clip[0].size()[0]
        test_data = torch.cat(clip, 0).view((sample_duration, n_channels) + im_dim).permute(1, 0, 2, 3)
        inputs = test_data.unsqueeze(0)
        
        # 推理
        with torch.no_grad():
            inputs = Variable(inputs.cuda())
            outputs = model(inputs)
            outputs = F.softmax(outputs, dim=1)
            probs = outputs.cpu().numpy()[0]
        
        # 获取预测结果
        top1_idx = probs.argmax()
        top1_prob = probs[top1_idx]
        
        frame_predictions.append({
            'frame': end_idx - 1,  # 使用窗口的最后一帧作为预测帧
            'prediction': top1_idx,
            'probability': top1_prob
        })
        
        if (i + 1) % 50 == 0:
            print(f"  处理进度: {i+1}/{num_windows} ({100*(i+1)/num_windows:.1f}%)")
    
    print(f"  处理完成: {num_windows}/{num_windows} (100.0%)")
    
    # ==================== 投票机制识别多个手势 ====================
    print("\n" + "=" * 70)
    print("使用投票窗口识别手势")
    print("=" * 70)
    
    vote_window = 8  # 投票窗口大小
    min_vote_ratio = 0.75  # 最小投票比例（6/8）
    prob_threshold = 0.6  # 概率阈值
    output_cooldown = 30  # 冷却时间（帧数）
    
    recent_predictions = []
    detected_gestures = []
    last_output_gesture = None
    last_output_frame = 0
    
    for i, pred in enumerate(frame_predictions):
        frame_num = pred['frame']
        pred_idx = pred['prediction']
        pred_prob = pred['probability']
        
        # 只有概率超过阈值才添加到投票窗口
        if pred_prob >= prob_threshold:
            recent_predictions.append(pred_idx)
            if len(recent_predictions) > vote_window:
                recent_predictions.pop(0)
        
        # 投票结果
        if len(recent_predictions) >= vote_window // 2:
            counter = Counter(recent_predictions)
            vote_result = counter.most_common(1)[0]
            vote_gesture_idx = vote_result[0]
            vote_count = vote_result[1]
            vote_ratio = vote_count / len(recent_predictions)
            
            # 检查是否满足输出条件
            can_output = (
                vote_ratio >= min_vote_ratio and
                (frame_num - last_output_frame) >= output_cooldown and
                vote_gesture_idx != last_output_gesture
            )
            
            # 如果满足条件，记录识别结果
            if can_output:
                gesture_name = gesture_names.get(vote_gesture_idx, f"手势_{vote_gesture_idx+1}")
                detected_gestures.append({
                    'frame': frame_num,
                    'gesture_id': vote_gesture_idx,
                    'gesture_name': gesture_name,
                    'confidence': vote_ratio,
                    'vote_count': f"{vote_count}/{len(recent_predictions)}"
                })
                
                print(f"[识别] 帧 {frame_num:4d} | {gesture_name} | 置信度: {vote_ratio:.1%} ({vote_count}/{len(recent_predictions)})")
                
                # 更新状态
                last_output_gesture = vote_gesture_idx
                last_output_frame = frame_num
                
                # 清空投票窗口
                recent_predictions.clear()
    
    return detected_gestures


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='视频手势预测')
    parser.add_argument('--video', type=str, 
                        default=r'data\extract.avi',
                        help='输入视频路径')
    parser.add_argument('--model_path', type=str,
                        default=r'model\nv_resnext_101_Depth_32.pth',
                        help='模型权重路径')
    parser.add_argument('--class_file', type=str,
                        default=r'classIndAllChinese.txt',
                        help='类别名称文件')
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print("视频手势预测")
    print("=" * 70)
    
    # ==================== 配置 ====================
    opt = Namespace(
        root_path='',
        dataset='nvgesture',
        manual_seed=1,
        norm_value=1,
        no_mean_norm=False,
        std_norm=False,
        initial_scale=1.0,
        n_scales=5,
        scale_step=0.84089641525,
        resume_path=args.model_path,
        pretrain_path='',
        sample_duration=32,
        model='resnext',
        model_depth=101,
        width_mult=1,
        modality='Depth',
        resnet_shortcut='B',
        n_classes=25,
        n_finetune_classes=25,
        sample_size=112,
        no_cuda=False,
        ft_portion='complete',
        resnext_cardinality=32,
    )
    
    # ==================== 加载类别名称 ====================
    gesture_names = load_class_names(args.class_file)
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
    
    # ==================== 预测 ====================
    print(f"\n[信息] 输入视频: {args.video}")
    
    if not os.path.exists(args.video):
        print(f"[错误] 视频文件不存在: {args.video}")
        return
    
    results = predict_video(args.video, model, spatial_transform, opt, gesture_names)
    
    if results is None:
        return
    
    # ==================== 统计结果 ====================
    print("\n" + "=" * 70)
    print("预测结果汇总")
    print("=" * 70)
    
    if results:
        print(f"\n检测到 {len(results)} 个手势:")
        for i, r in enumerate(results, 1):
            print(f"  {i}. 帧 {r['frame']:4d} | {r['gesture_name']} | 置信度: {r['confidence']:.1%} ({r['vote_count']})")
        
        # 统计各手势出现次数
        gesture_counter = Counter([r['gesture_id'] for r in results])
        print(f"\n各手势出现次数:")
        for gesture_id, count in gesture_counter.most_common():
            gesture_name = gesture_names.get(gesture_id, f"手势_{gesture_id+1}")
            print(f"  {gesture_name}: {count} 次")
    else:
        print("  未检测到手势")
    
    print("\n" + "=" * 70)
        for r in results:
            pred = r['prediction']
            if pred not in avg_probs:
                avg_probs[pred] = []
            avg_probs[pred].append(r['probability'])
        
        for pred in avg_probs:
            avg_probs[pred] = np.mean(avg_probs[pred])
        
        best_avg_id = max(avg_probs, key=avg_probs.get)
        best_avg_name = gesture_names.get(best_avg_id, f"手势_{best_avg_id+1}")
        
        print(f"\n[投票结果] 最可能的手势: {most_common_name} (出现 {counter[most_common_id]} 次)")
        print(f"[平均概率] 最可能的手势: {best_avg_name} (平均概率 {avg_probs[best_avg_id]:.3f})")
    
    print("\n" + "=" * 70)


if __name__ == '__main__':
    main()
