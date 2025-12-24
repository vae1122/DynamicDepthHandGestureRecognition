import argparse


def parse_opts():
    # github https://github.com/ahmetgunduz/Real-time-GesRec/tree/master
    rootpath = f"/home/administrator/Desktop/PythonProject/Real-time-GesRec/Real-time-GesRec"
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', default=rootpath, type=str, help='数据的根目录路径')  # 根目录
    parser.add_argument('--video_path', default='/dataVideos/'+'UCF101', type=str, help='视频文件的目录路径')
    parser.add_argument('--annotation_path', default='/annotation_UCF101/ucf101_01.json', type=str, help='标注文件的路径')
    parser.add_argument('--result_path', default='results', type=str, help='结果的保存目录路径')
    parser.add_argument('--store_name', default='model', type=str, help='用于保存检查点的名称')
    parser.add_argument('--modality', default='RGB', type=str,
                        help='生成模型的输入模态，可选值：RGB、Flow（光流）或 RGBFlow（RGB+光流）')
    parser.add_argument('--pretrain_modality', default='RGB', type=str,
                        help='预训练模型的输入模态，可选值：RGB、Flow（光流）或 RGBFlow（RGB+光流）')
    parser.add_argument('--dataset', default='ucf101', type=str,
                        help='使用的数据集（可选：activitynet、kinetics、ucf101、hmdb51）')
    parser.add_argument('--n_classes', default=101, type=int,
                        help='类别数量（activitynet：200类，kinetics：400类，ucf101：101类，hmdb51：51类）')
    parser.add_argument('--n_finetune_classes', default=101, type=int,
                        help='微调任务的类别数量，预训练时该值需与n_classes（总类别数）保持一致')
    parser.add_argument('--sample_size', default=112, type=int, help='输入数据的高度和宽度（统一尺寸）')
    parser.add_argument('--sample_duration', default=16, type=int,
                        help='输入数据的时间维度长度（滑动窗口的帧长度）')

    # ---------------------------------------------------一般下面不需要修改---------------------------------------------------------------------------------------
    parser.add_argument('--downsample', default=1, type=int, help='下采样系数，即每N帧选取1帧（1表示不进行下采样）')
    parser.add_argument('--initial_scale', default=1.0, type=float, help='多尺度裁剪的初始缩放比例')
    parser.add_argument('--n_scales', default=5, type=int, help='多尺度裁剪的尺度数量')
    parser.add_argument('--scale_step', default=0.84089641525, type=float,
                        help='多尺度裁剪的尺度步长（每次缩放的比例系数）')
    parser.add_argument('--train_crop', default='corner', type=str,
                        help='训练过程中的空间裁剪方式：random（随机均匀裁剪）、corner（从4个角和1个中心位置选择裁剪）、center（中心裁剪）（可选值：random | corner | center）')
    parser.add_argument('--learning_rate', default=0.04, type=float,
                        help='初始学习率（训练中会通过学习率调度器按10倍比例衰减）')
    parser.add_argument('--lr_steps', default=[15, 25, 35, 45, 60, 50, 200, 250], type=float, nargs="+",
                        metavar='LRSteps',
                        help='学习率按10倍衰减的epoch节点（示例：[15, 30, 37, 50, 200, 250]）')  # [15, 30, 37, 50, 200, 250]
    parser.add_argument('--momentum', default=0.9, type=float, help='SGD优化器的动量参数')
    parser.add_argument('--dampening', default=0.9, type=float, help='SGD优化器的阻尼参数')
    parser.add_argument('--weight_decay', default=1e-3, type=float, help='权重衰减系数（用于防止模型过拟合）')
    parser.add_argument('--mean_dataset', default='activitynet', type=str,
                        help='用于均值减法归一化的数据集基准（可选：activitynet、kinetics）')
    parser.add_argument('--no_mean_norm', action='store_true', help='若启用该参数，输入数据不进行均值归一化')
    parser.set_defaults(no_mean_norm=False)
    parser.add_argument('--std_norm', action='store_true', help='若启用该参数，输入数据进行标准差归一化')
    parser.set_defaults(std_norm=False)
    parser.add_argument('--nesterov', action='store_true', help='是否启用Nesterov动量（一种加速收敛的优化策略）')
    parser.set_defaults(nesterov=False)
    parser.add_argument('--optimizer', default='sgd', type=str, help='当前仅支持的优化器类型：SGD（随机梯度下降）')
    parser.add_argument('--lr_patience', default=10, type=int,
                        help='学习率调度器（ReduceLROnPlateau）的耐心值，详见ReduceLROnPlateau文档（即验证集性能停滞N轮后衰减学习率）')
    parser.add_argument('--batch_size', default=128, type=int, help='训练批次大小（每次迭代输入模型的样本数量）')
    parser.add_argument('--n_epochs', default=250, type=int, help='训练的总epoch数（遍历完整数据集的次数）')
    parser.add_argument('--begin_epoch', default=1, type=int,
                        help='训练的起始epoch，若指定resume_path（断点路径），会加载对应模型从该epoch开始训练')
    parser.add_argument('--n_val_samples', default=3, type=int, help='每个动作类别的验证样本数量')
    parser.add_argument('--resume_path', default='', type=str, help='前序训练保存的模型数据路径（.pth文件，用于断点续训）')
    parser.add_argument('--pretrain_path', default='', type=str, help='预训练模型的路径（.pth文件，用于迁移学习）')
    parser.add_argument('--ft_portion', default='complete', type=str,
                        help='模型微调的范围，可选：complete（全模型微调）、last_layer（仅微调最后一层）')
    parser.add_argument('--no_train', action='store_true', help='若启用该参数，不执行训练流程')
    parser.set_defaults(no_train=False)
    parser.add_argument('--no_val', action='store_true', help='若启用该参数，不执行验证流程')
    parser.set_defaults(no_val=False)
    parser.add_argument('--test', action='store_true', help='若启用该参数，执行测试流程')
    parser.set_defaults(test=False)
    parser.add_argument('--test_subset', default='val', type=str,
                        help='测试时使用的数据集子集（可选：val（验证集）、test（测试集））')
    parser.add_argument('--scale_in_test', default=1.0, type=float, help='测试过程中的空间缩放比例')
    parser.add_argument('--crop_position_in_test', default='c', type=str,
                        help='测试过程中的裁剪方式（可选：c（中心）、tl（左上）、tr（右上）、bl（左下）、br（右下））')
    parser.add_argument('--no_softmax_in_test', action='store_true',
                        help='若启用该参数，测试时不对每个视频片段的输出进行softmax归一化')
    parser.set_defaults(no_softmax_in_test=False)
    parser.add_argument('--no_cuda', action='store_true', help='若启用该参数，不使用CUDA（即使用CPU进行计算）')
    parser.set_defaults(no_cuda=False)
    parser.add_argument('--n_threads', default=16, type=int, help='多线程数据加载的线程数量（用于加速数据读取）')
    parser.add_argument('--checkpoint', default=10, type=int,
                        help='模型检查点的保存间隔（每N个epoch保存一次训练好的模型）')
    parser.add_argument('--no_hflip', action='store_true', help='若启用该参数，不执行水平翻转数据增强')
    parser.set_defaults(no_hflip=False)
    parser.add_argument('--norm_value', default=1, type=int,
                        help='输入数据的范围基准：若为1，输入范围为[0-255]；若为255，输入范围为[0-1]')
    parser.add_argument('--model', default='resnet', type=str,
                        help='模型架构（可选：resnet（残差网络）、preresnet（预激活残差网络）、wideresnet（宽残差网络）、resnext（下一代残差网络）、densenet（密集连接网络））')
    parser.add_argument('--version', default=1.1, type=float, help='模型的版本号')
    parser.add_argument('--model_depth', default=18, type=int, help='ResNet系列模型的深度（可选：10、18、34、50、101）')
    parser.add_argument('--resnet_shortcut', default='B', type=str, help='ResNet模型的shortcut类型（可选：A、B）')
    parser.add_argument('--wide_resnet_k', default=2, type=int, help='WideResNet模型的宽度系数k')
    parser.add_argument('--resnext_cardinality', default=32, type=int, help='ResNeXt模型的基数（分组卷积的组数）')
    parser.add_argument('--groups', default=3, type=int, help='卷积层中分组卷积的组数')
    parser.add_argument('--width_mult', default=1.0, type=float, help='用于缩放滤波器数量的宽度乘数（调整模型宽度）')
    parser.add_argument('--manual_seed', default=1, type=int, help='手动设置的随机种子（保证实验可复现）')
    parser.add_argument('--train_validate', action='store_true',
                        help='若启用该参数，执行测试流程（注：此处help描述疑似笔误，应为“执行验证流程”）')
    parser.set_defaults(train_validate=False)
    args = parser.parse_args()
    return args


def parse_opts_online():
    # 含检测器和分类器架构的实时测试参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--root_path', default='D:\Desktop\hagrid_hand_gesture\Real-time-GesRec\Real-time-GesRec', type=str, help='数据的根目录路径')
    parser.add_argument('--video_path', default='data', type=str, help='视频文件的目录路径')
    parser.add_argument('--video', default='', type=str,
                        help='测试视频文件的目录路径')
    parser.add_argument('--whole_path', default='video_kinetics_jpg', type=str, help='视频文件的完整路径')
    parser.add_argument('--annotation_path', default='kinetics.json', type=str, help='标注文件的路径')
    parser.add_argument('--result_path', default='results', type=str, help='结果的保存目录路径')
    parser.add_argument('--store_name', default='model', type=str, help='用于保存检查点的名称')

    parser.add_argument('--modality', default='RGB', type=str,
                        help='输入数据的模态，可选值：RGB、Flow（光流）或 RGBFlow（RGB+光流）')
    parser.add_argument('--modality_det', default='RGB', type=str,
                        help='检测器输入数据的模态，可选值：RGB、Flow（光流）或 RGBFlow（RGB+光流）')
    parser.add_argument('--modality_clf', default='RGB', type=str,
                        help='分类器输入数据的模态，可选值：RGB、Flow（光流）或 RGBFlow（RGB+光流）')
    parser.add_argument('--dataset', default='kinetics', type=str,
                        help='使用的数据集（可选：activitynet、kinetics、ucf101、hmdb51）')
    parser.add_argument('--n_classes_det', default=400, type=int,
                        help='检测器的类别数量（activitynet：200类，kinetics：400类，ucf101：101类，hmdb51：51类）')
    parser.add_argument('--n_finetune_classes_det', default=400, type=int,
                        help='检测器微调任务的类别数量，预训练时该值需与n_classes（总类别数）保持一致')
    parser.add_argument('--n_classes_clf', default=400, type=int,
                        help='分类器的类别数量（activitynet：200类，kinetics：400类，ucf101：101类，hmdb51：51类）')
    parser.add_argument('--n_finetune_classes_clf', default=400, type=int,
                        help='分类器微调任务的类别数量，预训练时该值需与n_classes（总类别数）保持一致')
    parser.add_argument('--n_classes', default=400, type=int,
                        help='类别数量（activitynet：200类，kinetics：400类，ucf101：101类，hmdb51：51类）')
    parser.add_argument('--n_finetune_classes', default=400, type=int,
                        help='微调任务的类别数量，预训练时该值需与n_classes（总类别数）保持一致')
    parser.add_argument('--sample_size', default=112, type=int, help='输入数据的高度和宽度（统一尺寸）')
    parser.add_argument('--sample_duration_det', default=16, type=int, help='检测器输入数据的时间维度长度')
    parser.add_argument('--sample_duration_clf', default=16, type=int, help='分类器输入数据的时间维度长度')
    parser.add_argument('--sample_duration', default=16, type=int, help='输入数据的时间维度长度')
    parser.add_argument('--initial_scale', default=1.0, type=float, help='多尺度裁剪的初始缩放比例')
    parser.add_argument('--n_scales', default=5, type=int, help='多尺度裁剪的尺度数量')
    parser.add_argument('--scale_step', default=0.84089641525, type=float,
                        help='多尺度裁剪的尺度步长（每次缩放的比例系数）')
    parser.add_argument('--train_crop', default='corner', type=str,
                        help='训练过程中的空间裁剪方式：random（随机均匀裁剪）、corner（从4个角和1个中心位置选择裁剪）、center（中心裁剪）（可选值：random | corner | center）')
    parser.add_argument('--learning_rate', default=0.1, type=float,
                        help='初始学习率（训练中会通过学习率调度器按10倍比例衰减）')
    parser.add_argument('--lr_steps', default=[10, 20, 30, 40, 100], type=float, nargs="+", metavar='LRSteps',
                        help='学习率按10倍衰减的epoch节点')
    parser.add_argument('--momentum', default=0.9, type=float, help='SGD优化器的动量参数')
    parser.add_argument('--dampening', default=0.9, type=float, help='SGD优化器的阻尼参数')
    parser.add_argument('--weight_decay', default=1e-3, type=float, help='权重衰减系数（用于防止模型过拟合）')
    parser.add_argument('--mean_dataset', default='activitynet', type=str,
                        help='用于均值减法归一化的数据集基准（可选：activitynet、kinetics）')
    parser.add_argument('--no_mean_norm', action='store_true', help='若启用该参数，输入数据不进行均值归一化')
    parser.set_defaults(no_mean_norm=False)
    parser.add_argument('--std_norm', action='store_true', help='若启用该参数，输入数据进行标准差归一化')
    parser.set_defaults(std_norm=False)
    parser.add_argument('--nesterov', action='store_true', help='是否启用Nesterov动量（一种加速收敛的优化策略）')
    parser.set_defaults(nesterov=False)
    parser.add_argument('--optimizer', default='sgd', type=str, help='当前仅支持的优化器类型：SGD（随机梯度下降）')
    parser.add_argument('--lr_patience', default=10, type=int,
                        help='学习率调度器（ReduceLROnPlateau）的耐心值，详见ReduceLROnPlateau文档（即验证集性能停滞N轮后衰减学习率）')
    parser.add_argument('--batch_size', default=128, type=int, help='训练批次大小（每次迭代输入模型的样本数量）')
    parser.add_argument('--n_epochs', default=200, type=int, help='训练的总epoch数（遍历完整数据集的次数）')
    parser.add_argument('--begin_epoch', default=1, type=int,
                        help='训练的起始epoch，若指定resume_path（断点路径），会加载对应模型从该epoch开始训练')
    parser.add_argument('--n_val_samples', default=3, type=int, help='每个动作类别的验证样本数量')
    parser.add_argument('--resume_path_det', default='', type=str,
                        help='检测器前序训练保存的模型数据路径（.pth文件，用于断点续训）')
    parser.add_argument('--resume_path_clf', default='', type=str,
                        help='分类器前序训练保存的模型数据路径（.pth文件，用于断点续训）')
    parser.add_argument('--resume_path', default='', type=str, help='前序训练保存的模型数据路径（.pth文件，用于断点续训）')
    parser.add_argument('--pretrain_path_det', default='', type=str,
                        help='检测器预训练模型的路径（.pth文件，用于迁移学习）')
    parser.add_argument('--pretrain_path_clf', default='', type=str,
                        help='分类器预训练模型的路径（.pth文件，用于迁移学习）')
    parser.add_argument('--pretrain_path', default='', type=str, help='预训练模型的路径（.pth文件，用于迁移学习）')
    parser.add_argument('--ft_begin_index', default=0, type=int,
                        help='模型微调的起始块索引（指定从模型的哪一层开始微调）')
    parser.add_argument('--no_train', action='store_true', help='若启用该参数，不执行训练流程')
    parser.set_defaults(no_train=False)
    parser.add_argument('--no_val', action='store_true', help='若启用该参数，不执行验证流程')
    parser.set_defaults(no_val=False)
    parser.add_argument('--test', action='store_true', help='若启用该参数，执行测试流程')
    parser.set_defaults(test=True)
    parser.add_argument('--test_subset', default='val', type=str,
                        help='测试时使用的数据集子集（可选：val（验证集）、test（测试集））')
    parser.add_argument('--scale_in_test', default=1.0, type=float, help='测试过程中的空间缩放比例')
    parser.add_argument('--crop_position_in_test', default='c', type=str,
                        help='测试过程中的裁剪方式（可选：c（中心）、tl（左上）、tr（右上）、bl（左下）、br（右下））')
    parser.add_argument('--no_softmax_in_test', action='store_true',
                        help='若启用该参数，测试时不对每个视频片段的输出进行softmax归一化')
    parser.set_defaults(no_softmax_in_test=False)
    parser.add_argument('--no_cuda', action='store_true', help='若启用该参数，不使用CUDA（即使用CPU进行计算）')
    parser.set_defaults(no_cuda=False)
    parser.add_argument('--n_threads', default=4, type=int, help='多线程数据加载的线程数量（用于加速数据读取）')
    parser.add_argument('--checkpoint', default=10, type=int,
                        help='模型检查点的保存间隔（每N个epoch保存一次训练好的模型）')
    parser.add_argument('--no_hflip', action='store_true', help='若启用该参数，不执行水平翻转数据增强')
    parser.set_defaults(no_hflip=False)
    parser.add_argument('--norm_value', default=1, type=int,
                        help='输入数据的范围基准：若为1，输入范围为[0-255]；若为255，输入范围为[0-1]')
    parser.add_argument('--model_det', default='resnet', type=str,
                        help='检测器的模型架构（可选：resnet（残差网络）、preresnet（预激活残差网络）、wideresnet（宽残差网络）、resnext（下一代残差网络）、densenet（密集连接网络））')
    parser.add_argument('--model_depth_det', default=18, type=int,
                        help='检测器ResNet系列模型的深度（可选：10、18、34、50、101）')
    parser.add_argument('--resnet_shortcut_det', default='B', type=str, help='检测器ResNet模型的shortcut类型（可选：A、B）')
    parser.add_argument('--wide_resnet_k_det', default=2, type=int, help='检测器WideResNet模型的宽度系数k')
    parser.add_argument('--resnext_cardinality_det', default=32, type=int,
                        help='检测器ResNeXt模型的基数（分组卷积的组数）')
    parser.add_argument('--model', default='resnet', type=str,
                        help='模型架构（可选：resnet（残差网络）、preresnet（预激活残差网络）、wideresnet（宽残差网络）、resnext（下一代残差网络）、densenet（密集连接网络））')
    parser.add_argument('--model_depth', default=18, type=int, help='ResNet系列模型的深度（可选：10、18、34、50、101）')
    parser.add_argument('--resnet_shortcut', default='B', type=str, help='ResNet模型的shortcut类型（可选：A、B）')
    parser.add_argument('--wide_resnet_k', default=2, type=int, help='WideResNet模型的宽度系数k')
    parser.add_argument('--resnext_cardinality', default=32, type=int, help='ResNeXt模型的基数（分组卷积的组数）')
    parser.add_argument('--model_clf', default='resnet', type=str,
                        help='分类器的模型架构（可选：resnet（残差网络）、preresnet（预激活残差网络）、wideresnet（宽残差网络）、resnext（下一代残差网络）、densenet（密集连接网络））')
    parser.add_argument('--model_depth_clf', default=18, type=int,
                        help='分类器ResNet系列模型的深度（可选：10、18、34、50、101）')
    parser.add_argument('--resnet_shortcut_clf', default='B', type=str, help='分类器ResNet模型的shortcut类型（可选：A、B）')
    parser.add_argument('--wide_resnet_k_clf', default=2, type=int, help='分类器WideResNet模型的宽度系数k')
    parser.add_argument('--resnext_cardinality_clf', default=32, type=int,
                        help='分类器ResNeXt模型的基数（分组卷积的组数）')
    parser.add_argument('--width_mult', default=1.0, type=float, help='用于缩放滤波器数量的宽度乘数（调整模型宽度）')
    parser.add_argument('--width_mult_det', default=1.0, type=float,
                        help='检测器用于缩放滤波器数量的宽度乘数（调整检测器模型宽度）')
    parser.add_argument('--width_mult_clf', default=1.0, type=float,
                        help='分类器用于缩放滤波器数量的宽度乘数（调整分类器模型宽度）')

    parser.add_argument('--manual_seed', default=1, type=int, help='手动设置的随机种子（保证实验可复现）')
    parser.add_argument('--det_strategy', default='raw', type=str,
                        help='检测器的输出滤波策略（可选：raw（原始输出）、median（中位数滤波）、ma（移动平均滤波）、ewma（指数加权移动平均滤波））')
    parser.add_argument('--det_queue_size', default=1, type=int, help='检测器滤波的队列大小（存储历史输出用于滤波计算）')
    parser.add_argument('--det_counter', default=1, type=float, help='检测器连续检测的计数阈值（用于判断稳定的检测结果）')
    parser.add_argument('--clf_strategy', default='raw', type=str,
                        help='分类器的输出滤波策略（可选：raw（原始输出）、median（中位数滤波）、ma（移动平均滤波）、ewma（指数加权移动平均滤波））')
    parser.add_argument('--clf_queue_size', default=1, type=int, help='分类器滤波的队列大小（存储历史输出用于滤波计算）')
    parser.add_argument('--clf_threshold_pre', default=1, type=float,
                        help='分类器预预测的累积和阈值（用于早期生成预测结果）')
    parser.add_argument('--clf_threshold_final', default=1, type=float,
                        help='分类器最终预测的累积和阈值（用于确定最终预测结果）')
    parser.add_argument('--stride_len', default=1, type=int,
                        help='视频加载窗口的步长（滑动窗口每次移动的帧数，影响实时测试效率）')
    parser.add_argument('--ft_portion', default='complete', type=str,
                        help='模型微调的范围，可选：complete（全模型微调）、last_layer（仅微调最后一层）')
    parser.add_argument('--groups', default=3, type=int, help='卷积层中分组卷积的组数')
    parser.add_argument('--downsample', default=1, type=int, help='下采样系数，即每N帧选取1帧（1表示不进行下采样）')

    args = parser.parse_args()
    return args