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
    
    results = []
    num_frames = len(frames)
    
    # 滑动窗口预测
    stride = 8
    num_windows = (num_frames - sample_duration) // stride + 1
    
    print(f"\n[信息] 窗口数: {num_windows}, 窗口大小: {sample_duration}, 步长: {stride}")
    print("=" * 70)
    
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
        top3_idx = probs.argsort()[-3:][::-1]
        top1_idx = top3_idx[0]
        top1_prob = probs[top1_idx]
        
        gesture_name = gesture_names.get(top1_idx, f"手势_{top1_idx+1}")
        
        results.append({
            'window': i,
            'start_frame': start_idx,
            'end_frame': end_idx,
            'prediction': top1_idx,
            'gesture_name': gesture_name,
            'probability': top1_prob,
            'top3': [(gesture_names.get(idx, f"手势_{idx+1}"), probs[idx]) for idx in top3_idx]
        })
        
        print(f"[窗口 {i:3d}] 帧 {start_idx:4d}-{end_idx:4d} | {gesture_name} | 概率: {top1_prob:.3f}")
    
    return results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='视频手势预测')
    parser.add_argument('--video', type=str, 
                        default=r'D:\Desktop\hand_gesture_recoganition\my_recognition\save_videos\extract.avi',
                        help='输入视频路径')
    parser.add_argument('--model_path', type=str,
                        default=r'D:\Desktop\hand_gesture_recoganition\my_recognition\model\nv_resnext_101_Depth_32.pth',
                        help='模型权重路径')
    parser.add_argument('--class_file', type=str,
                        default=r'D:\Desktop\hand_gesture_recoganition\my_recognition\classIndAllChinese.txt',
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
    print("预测结果统计")
    print("=" * 70)
    
    if results:
        predictions = [r['prediction'] for r in results]
        counter = Counter(predictions)
        
        print("\n各手势出现次数:")
        for class_id, count in counter.most_common():
            gesture_name = gesture_names.get(class_id, f"手势_{class_id+1}")
            print(f"  {gesture_name}: {count} 次 ({100*count/len(predictions):.1f}%)")
        
        # 投票结果
        most_common_id = counter.most_common(1)[0][0]
        most_common_name = gesture_names.get(most_common_id, f"手势_{most_common_id+1}")
        
        # 平均概率
        avg_probs = {}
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
