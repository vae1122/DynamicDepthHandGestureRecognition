def get_mean(norm_value=255, dataset='activitynet', modality='RGB'):
    # 保留原逻辑，新增 modality 参数支持深度图
    assert dataset in ['activitynet', 'kinetics', 'nvgesture', 'egogesture']
    assert modality in ['RGB', 'Depth']

    if modality == 'Depth':
        return [127.5 / norm_value]  # 深度图单通道均值（示例值）
    else:  # RGB
        if dataset == 'activitynet':
            return [114.7748 / norm_value, 107.7354 / norm_value, 99.4750 / norm_value]
        elif dataset in ['kinetics', 'nvgesture', 'egogesture']:
            return [110.63666788 / norm_value, 103.16065604 / norm_value, 96.29023126 / norm_value]


def get_std(norm_value=255, modality='RGB'):
    # 移除 dataset 参数，仅保留必要的 modality 参数
    assert modality in ['RGB', 'Depth']

    if modality == 'Depth':
        return [127.5 / norm_value]  # 深度图单通道标准差（示例值）
    else:  # RGB
        return [38.7568578 / norm_value, 37.88248729 / norm_value, 40.02898126 / norm_value]