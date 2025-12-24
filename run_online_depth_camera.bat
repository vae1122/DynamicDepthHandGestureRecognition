@echo off

:: 使用奥比中光深度摄像头进行实时手势识别
:: 检测器和分类器都使用深度模型

python my/scripts/online_test_depth_camera.py ^
	--root_path D:\Desktop\hand_gesture_recoganition\Real-time-GesRec\Real-time-GesRec ^
	--resume_path_det Efficient-3DCNNs\depth\nv_resnetl_10_Depth_8.pth ^
	--resume_path_clf Efficient-3DCNNs\depth\nv_resnext_101_Depth_32.pth ^
	--result_path results\depth_camera ^
	--dataset nvgesture ^
	--sample_duration_det 8 ^
	--sample_duration_clf 32 ^
	--model_det resnetl ^
	--model_clf resnext ^
	--model_depth_det 10 ^
	--width_mult_det 0.5 ^
	--model_depth_clf 101 ^
	--width_mult_clf 1 ^
	--resnet_shortcut_det A ^
	--resnet_shortcut_clf B ^
	--batch_size 1 ^
	--n_classes_det 2 ^
	--n_finetune_classes_det 2 ^
	--n_classes_clf 25 ^
	--n_finetune_classes_clf 25 ^
	--n_threads 0 ^
	--checkpoint 1 ^
	--modality_det Depth ^
	--modality_clf Depth ^
	--n_val_samples 1 ^
	--train_crop random ^
	--test_subset test ^
	--det_strategy median ^
	--det_queue_size 4 ^
	--det_counter 2 ^
	--clf_strategy median ^
	--clf_queue_size 16 ^
	--clf_threshold_pre 1.0 ^
	--clf_threshold_final 0.15 ^
	--stride_len 1

pause
