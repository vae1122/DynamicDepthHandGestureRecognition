import os
import sys
import json
import time
import numpy as np
import cv2
import torch
from torch.autograd import Variable
from torch.nn import functional as F
from PIL import Image

# 添加项目根目录到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
sys.path.insert(0, PROJECT_ROOT)

from pyorbbecsdk import Config as OBConfig, Pipeline, OBSensorType, OBFormat, FrameSet
from opts import parse_opts_online
from model import generate_model
from mean import get_mean, get_std
from spatial_transforms import Compose, Scale, CenterCrop, ToTensor, Normalize
from utils import Queue
from argparse import Namespace


# ==================== Class Name Loading ====================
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


def weighting_func(x):
    return (1 / (1 + np.exp(-0.2 * (x - 9))))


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
        min_depth = MIN_DEPTH
    if max_depth is None:
        max_depth = MAX_DEPTH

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



# ==================== Main Function ====================
def main():
    global MIN_DEPTH, MAX_DEPTH
    
    # Parse command line arguments
    # opt = parse_opts_online()
    
    # Check for depth range arguments
    # import argparse
    # parser = argparse.ArgumentParser(add_help=False)
    # parser.add_argument('--min_depth', type=int, default=MIN_DEPTH, help='Minimum depth in mm')
    # parser.add_argument('--max_depth', type=int, default=MAX_DEPTH, help='Maximum depth in mm')
    # args, _ = parser.parse_known_args()
    # MIN_DEPTH = args.min_depth
    # MAX_DEPTH = args.max_depth

    opt = Namespace(
        # ========== 通用 ==========
        root_path='',  # 例如: r'D:\xxx\project'
        dataset='nvgesture',  # 例如: 'nvgesture' 或 'egogesture'
        manual_seed=1,

        # 归一化相关（与原 opts 保持一致语义）
        norm_value=1,
        no_mean_norm=False,
        std_norm=False,

        # 多尺度（如 bat 里有）
        initial_scale=1.0,
        n_scales=5,
        scale_step=0.84089641525,

        # stride
        stride_len=1,

        # ========== Detector 配置（\*_det）==========
        resume_path_det=r'D:\Desktop\hand_gesture_recoganition\my_recognition\model\nv_resnetl_10_Depth_8.pth',  # 例如: r'D:\...\detector.pth'
        pretrain_path_det=r'',
        sample_duration_det=8,
        model_det='resnetl',  # 修复：使用 resnetl 而不是 resnet
        model_depth_det=10,   # 修复：ResNetL-10 模型
        width_mult_det=0.5,
        modality_det='Depth',
        resnet_shortcut_det='A',  # 修复：ResNetL 使用 'A' 类型快捷连接
        n_classes_det=2,
        n_finetune_classes_det=2,

        det_queue_size=4,
        det_strategy='median',  # 'raw'/'median'/'ma'/'ewma'
        det_counter=2,


        # ========== Classifier 配置（\*_clf）==========
        resume_path_clf=r'D:\Desktop\hand_gesture_recoganition\my_recognition\model\nv_resnext_101_Depth_32.pth',  # 例如: r'D:\...\classifier.pth'
        pretrain_path_clf=r'',
        sample_duration_clf=32,
        model_clf='resnext',   # 修复：使用 resnext 而不是 resnet
        model_depth_clf=101,   # 修复：ResNeXt-101 模型
        width_mult_clf=1,
        modality_clf='Depth',
        resnet_shortcut_clf='B',
        n_classes_clf=25,
        n_finetune_classes_clf=25,

        clf_queue_size=16,
        clf_strategy='median',  # 'raw'/'median'/'ma'/'ewma'
        clf_threshold_pre=1,
        clf_threshold_final=0.15,

        sample_size = 112,
        no_cuda = False,
        ft_portion = 'complete',
        resnext_cardinality = 32,
    )

    # 深度范围参数也直接写死为 bat 中的值（如 bat 里有这些参数）
    # MIN_DEPTH = 100  # bat: --min_depth
    # MAX_DEPTH = 500  # bat: --max_depth

    
    print("\n" + "=" * 70)
    print("奥比中光深度摄像头 - 实时手势识别")
    print("=" * 70)
    print(f"深度范围: {MIN_DEPTH}mm - {MAX_DEPTH}mm")
    
    # ==================== Load Models ====================
    def load_models(opt):
        # Detector configuration
        opt.resume_path = opt.resume_path_det
        opt.pretrain_path = opt.pretrain_path_det
        opt.sample_duration = opt.sample_duration_det
        opt.model = opt.model_det
        opt.model_depth = opt.model_depth_det
        opt.width_mult = opt.width_mult_det
        opt.modality = opt.modality_det
        opt.resnet_shortcut = opt.resnet_shortcut_det
        opt.n_classes = opt.n_classes_det
        opt.n_finetune_classes = opt.n_finetune_classes_det

        if opt.root_path != '':
            if opt.resume_path:
                opt.resume_path = os.path.join(opt.root_path, opt.resume_path)
            if opt.pretrain_path:
                opt.pretrain_path = os.path.join(opt.root_path, opt.pretrain_path)

        opt.scales = [opt.initial_scale]
        for i in range(1, opt.n_scales):
            opt.scales.append(opt.scales[-1] * opt.scale_step)
        opt.arch = '{}'.format(opt.model)
        opt.mean = get_mean(opt.norm_value)
        opt.std = get_std(opt.norm_value)

        print(f"\n[信息] 加载检测器模型...")
        print(f"  模型: {opt.model}, 深度: {opt.model_depth}")
        print(f"  模态: {opt.modality}")
        print(f"  均值: {opt.mean}")
        print(f"  标准差: {opt.std}")

        torch.manual_seed(opt.manual_seed)
        detector, _ = generate_model(opt)
        detector = detector.cuda()
        
        if opt.resume_path:
            print(f'  加载权重: {opt.resume_path}')
            checkpoint = torch.load(opt.resume_path, weights_only=False)
            detector.load_state_dict(checkpoint['state_dict'])
            print('  [成功] 检测器加载完成')

        # 分类器配置
        opt.resume_path = opt.resume_path_clf
        opt.pretrain_path = opt.pretrain_path_clf
        opt.sample_duration = opt.sample_duration_clf
        opt.model = opt.model_clf
        opt.model_depth = opt.model_depth_clf
        opt.width_mult = opt.width_mult_clf
        opt.modality = opt.modality_clf
        opt.resnet_shortcut = opt.resnet_shortcut_clf
        opt.n_classes = opt.n_classes_clf
        opt.n_finetune_classes = opt.n_finetune_classes_clf

        if opt.root_path != '':
            if opt.resume_path:
                opt.resume_path = os.path.join(opt.root_path, opt.resume_path)
            if opt.pretrain_path:
                opt.pretrain_path = os.path.join(opt.root_path, opt.pretrain_path)

        opt.scales = [opt.initial_scale]
        for i in range(1, opt.n_scales):
            opt.scales.append(opt.scales[-1] * opt.scale_step)
        opt.arch = '{}'.format(opt.model)
        opt.mean = get_mean(opt.norm_value)
        opt.std = get_std(opt.norm_value)

        print(f"\n[信息] 加载分类器模型...")
        print(f"  模型: {opt.model}, 深度: {opt.model_depth}")
        print(f"  模态: {opt.modality}")

        torch.manual_seed(opt.manual_seed)
        classifier, _ = generate_model(opt)
        classifier = classifier.cuda()
        
        if opt.resume_path:
            print(f'  加载权重: {opt.resume_path}')
            checkpoint = torch.load(opt.resume_path, weights_only=False)
            classifier.load_state_dict(checkpoint['state_dict'])
            print('  [成功] 分类器加载完成')

        return detector, classifier

    detector, classifier = load_models(opt)
    detector.eval()
    classifier.eval()

    # ==================== Spatial Transform ====================
    # 根据模态选择归一化参数
    # Depth模态使用单通道，RGB模态使用3通道
    if opt.modality_clf == 'Depth' or opt.modality_det == 'Depth':
        # 单通道深度图归一化
        if opt.no_mean_norm and not opt.std_norm:
            norm_method = Normalize([0], [1])
        elif not opt.std_norm:
            norm_method = Normalize([opt.mean[0]], [1])
        else:
            norm_method = Normalize([opt.mean[0]], [opt.std[0]])
    else:
        # RGB 3通道归一化
        if opt.no_mean_norm and not opt.std_norm:
            norm_method = Normalize([0, 0, 0], [1, 1, 1])
        elif not opt.std_norm:
            norm_method = Normalize(opt.mean, [1, 1, 1])
        else:
            norm_method = Normalize(opt.mean, opt.std)

    spatial_transform = Compose([
        Scale(112),
        CenterCrop(112),
        ToTensor(opt.norm_value),
        norm_method
    ])

    # ==================== Load Class Names ====================
    class_file = r"D:\Desktop\hand_gesture_recoganition\my_recognition\classIndAllChinese.txt"

    gesture_names = load_class_names(class_file)
    if not gesture_names:
        # 默认类别名称
        gesture_names = {i: f"手势_{i+1}" for i in range(opt.n_classes_clf)}
    print(f"\n[信息] 已加载 {len(gesture_names)} 个类别名称")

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

    # ==================== Initialize State ====================
    opt.sample_duration = max(opt.sample_duration_clf, opt.sample_duration_det)
    
    num_frame = 0
    clip = []
    active_index = 0
    passive_count = 0
    active = False
    prev_active = False
    finished_prediction = None
    pre_predict = False

    cum_sum = np.zeros(opt.n_classes_clf)
    clf_selected_queue = np.zeros(opt.n_classes_clf)
    det_selected_queue = np.zeros(opt.n_classes_det)
    myqueue_det = Queue(opt.det_queue_size, n_classes=opt.n_classes_det)
    myqueue_clf = Queue(opt.clf_queue_size, n_classes=opt.n_classes_clf)
    results = []
    prev_best1 = opt.n_classes_clf

    # ==================== 视频保存设置 ====================
    video_save_dir = os.path.join(PROJECT_ROOT, 'my', 'saved_videos')
    os.makedirs(video_save_dir, exist_ok=True)
    print(f"[信息] 视频保存目录: {video_save_dir}")
    
    # 用于保存手势视频的帧缓冲区
    frame_buffer = []
    buffer_size = 150  # 保存最近120帧（约4秒@30fps）
    video_writer = None
    gesture_start_frame = 0
    video_count = 0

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
    for _ in range(opt.sample_duration):
        clip.append(spatial_transform(pil_frame))

    print("\n[信息] 开始实时识别...")
    print("  按 'q' 退出\n")
    print("=" * 70)

    # ==================== Main Loop ====================
    try:
        while True:
            t1 = time.time()

            # Get depth frame
            frames = pipeline.wait_for_frames(100)
            if frames is None:
                continue

            depth_frame = frames.get_depth_frame()
            if depth_frame is None or depth_frame.get_format() != OBFormat.Y16:
                continue

            # Get depth data
            width = depth_frame.get_width()
            height = depth_frame.get_height()
            scale = depth_frame.get_depth_scale()
            depth_data = np.frombuffer(depth_frame.get_data(), dtype=np.uint16).reshape((height, width))
            depth_data = (depth_data.astype(np.float32) * scale).astype(np.uint16)

            # Update clip
            clip.pop(0)
            pil_frame = preprocess_depth_frame(depth_data)
            clip.append(spatial_transform(pil_frame))
            num_frame += 1

            # Build input tensor
            im_dim = clip[0].size()[-2:]
            n_channels = clip[0].size()[0]
            test_data = torch.cat(clip, 0).view((opt.sample_duration, n_channels) + im_dim).permute(1, 0, 2, 3)
            inputs = test_data.unsqueeze(0)  # (1, C, T, H, W)

            # Inference
            with torch.no_grad():
                inputs = Variable(inputs.cuda())
                
                # Detector input
                inputs_det = inputs[:, :, -opt.sample_duration_det:, :, :]
                outputs_det = detector(inputs_det)
                outputs_det = F.softmax(outputs_det, dim=1)
                outputs_det = outputs_det.cpu().numpy()[0].reshape(-1)

                # Enqueue detector results
                myqueue_det.enqueue(outputs_det.tolist())

                if opt.det_strategy == 'raw':
                    det_selected_queue = outputs_det
                elif opt.det_strategy == 'median':
                    det_selected_queue = myqueue_det.median
                elif opt.det_strategy == 'ma':
                    det_selected_queue = myqueue_det.ma
                elif opt.det_strategy == 'ewma':
                    det_selected_queue = myqueue_det.ewma

                prediction_det = np.argmax(det_selected_queue)
                prob_gesture = det_selected_queue[1] if len(det_selected_queue) > 1 else 0

                # If gesture detected, run classifier
                if prediction_det == 1:
                    inputs_clf = inputs
                    outputs_clf = classifier(inputs_clf)
                    outputs_clf = F.softmax(outputs_clf, dim=1)
                    outputs_clf = outputs_clf.cpu().numpy()[0].reshape(-1)

                    myqueue_clf.enqueue(outputs_clf.tolist())
                    passive_count = 0

                    if opt.clf_strategy == 'raw':
                        clf_selected_queue = outputs_clf
                    elif opt.clf_strategy == 'median':
                        clf_selected_queue = myqueue_clf.median
                    elif opt.clf_strategy == 'ma':
                        clf_selected_queue = myqueue_clf.ma
                    elif opt.clf_strategy == 'ewma':
                        clf_selected_queue = myqueue_clf.ewma
                else:
                    outputs_clf = np.zeros(opt.n_classes_clf)
                    myqueue_clf.enqueue(outputs_clf.tolist())
                    passive_count += 1

            # State update
            if passive_count >= opt.det_counter:
                active = False
            else:
                active = True

            # 控制台输出手部检测状态
            if active and not prev_active:
                print(f"[帧 {num_frame}] 检测到手 - 概率: {prob_gesture:.3f}")
            elif not active and prev_active:
                print(f"[帧 {num_frame}] 手离开")

            if active:
                active_index += 1
                cum_sum = ((cum_sum * (active_index - 1)) + (1.0 * clf_selected_queue)) / active_index
                best2, best1 = tuple(cum_sum.argsort()[-2:][::1])
                if float(cum_sum[best1] - cum_sum[best2]) > opt.clf_threshold_pre:
                    finished_prediction = True
                    pre_predict = True
            else:
                active_index = 0

            if not active and prev_active:
                finished_prediction = True
            elif active and not prev_active:
                finished_prediction = False

            # 输出识别结果
            if finished_prediction:
                best2, best1 = tuple(cum_sum.argsort()[-2:][::1])
                if cum_sum[best1] > opt.clf_threshold_final:
                    gesture_name = gesture_names.get(best1, f"手势_{best1}")
                    frame_pos = (num_frame * opt.stride_len) + opt.sample_duration_clf
                    print(f"[识别] {gesture_name} | 概率: {cum_sum[best1]:.2f} | 帧: {frame_pos}")
                    results.append((frame_pos, best1))
                    prev_best1 = best1
                    
                    # 保存手势视频
                    if len(frame_buffer) > 0:
                        video_count += 1
                        timestamp = time.strftime("%Y%m%d_%H%M%S")
                        # 使用类别ID作为文件名的一部分，避免中文路径问题
                        video_filename = f"gesture_{best1+1:02d}_{timestamp}_{video_count}.avi"
                        video_path = os.path.join(video_save_dir, video_filename)
                        
                        # 创建视频写入器
                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        out = cv2.VideoWriter(video_path, fourcc, 30.0, (640, 480), isColor=False)
                        
                        # 写入缓冲区中的所有帧
                        for frame in frame_buffer:
                            out.write(frame)
                        out.release()
                        
                        print(f"[保存] 视频已保存: {video_filename} ({len(frame_buffer)} 帧)")

                finished_prediction = False
                cum_sum = np.zeros(opt.n_classes_clf)

            if not active and prev_active:
                pre_predict = False

            prev_active = active

            # Visualization
            elapsed = time.time() - t1
            fps = 1.0 / elapsed if elapsed > 0 else 0

            # Display depth image (grayscale) - 与模型输入格式一致
            # 近处亮（白），远处暗（黑），无效区域为黑色
            valid_mask = (depth_data > MIN_DEPTH) & (depth_data < MAX_DEPTH)
            display = np.zeros_like(depth_data, dtype=np.uint8)
            if valid_mask.any():
                valid_depths = depth_data[valid_mask].astype(np.float32)
                normalized = 255.0 * (1.0 - (valid_depths - MIN_DEPTH) / (MAX_DEPTH - MIN_DEPTH))
                display[valid_mask] = np.clip(normalized, 0, 255).astype(np.uint8)
            display = cv2.resize(display, (640, 480))
            
            # 将当前帧添加到缓冲区
            frame_buffer.append(display.copy())
            if len(frame_buffer) > buffer_size:
                frame_buffer.pop(0)

            status = "Detecting" if prediction_det == 1 else "Waiting"
            cv2.putText(display, f"FPS: {fps:.1f} | {status} | prob: {prob_gesture:.3f}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, f"Frame: {num_frame}", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            cv2.imshow('Depth Camera Gesture Recognition', display)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print('\n[信息] 用户中断')
    finally:
        cv2.destroyAllWindows()
        pipeline.stop()

        print("\n" + "=" * 70)
        print("识别结果汇总:")
        print("=" * 70)
        if results:
            predicted = np.array(results)[:, 1]
            print(f"检测到 {len(results)} 个手势:")
            for frame_num, class_id in results:
                print(f"  帧 {frame_num}: {gesture_names.get(class_id, f'手势_{class_id}')}")
            print(f"\n预测类别: {predicted}")
        else:
            print("  未检测到手势")
        print("=" * 70)

# ==================== Depth Range Configuration ====================
# Adjustable depth range (mm)
MIN_DEPTH = 100   # Minimum valid depth (mm)
MAX_DEPTH = 600  # Maximum valid depth (mm)


if __name__ == '__main__':
    main()
