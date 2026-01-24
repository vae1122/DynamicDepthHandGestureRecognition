"""
将视频拆分为序列帧图片
"""
import os
import cv2


def extract_frames(video_path, output_dir, prefix="frame"):
    """
    将视频拆分为序列帧图片
    
    Args:
        video_path: 视频文件路径
        output_dir: 输出目录
        prefix: 图片文件名前缀
    """
    # 检查视频是否存在
    if not os.path.exists(video_path):
        print(f"[错误] 视频文件不存在: {video_path}")
        return
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[错误] 无法打开视频: {video_path}")
        return
    
    # 获取视频信息
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("\n" + "=" * 60)
    print("视频拆帧工具")
    print("=" * 60)
    print(f"视频路径: {video_path}")
    print(f"输出目录: {output_dir}")
    print(f"视频信息: {width}x{height}, {fps:.1f}fps, {total_frames}帧")
    print("=" * 60)
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 保存帧图片
        frame_filename = f"{prefix}_{frame_count:06d}.png"
        frame_path = os.path.join(output_dir, frame_filename)
        cv2.imwrite(frame_path, frame)
        
        frame_count += 1
        
        # 显示进度
        if frame_count % 30 == 0:
            print(f"[进度] {frame_count}/{total_frames} ({100*frame_count/total_frames:.1f}%)")
    
    cap.release()
    
    print("\n" + "=" * 60)
    print(f"[完成] 共提取 {frame_count} 帧图片")
    print(f"[完成] 保存至: {output_dir}")
    print("=" * 60)


if __name__ == '__main__':
    # 视频路径
    video_path = r"D:\Desktop\hand_gesture_recoganition\my_recognition\save_videos\extract.avi"
    
    # 输出目录（在save_videos下创建extract_frames子文件夹）
    output_dir = r"D:\Desktop\hand_gesture_recoganition\my_recognition\save_videos\extract_frames"
    
    # 执行拆帧
    extract_frames(video_path, output_dir, prefix="extract")
