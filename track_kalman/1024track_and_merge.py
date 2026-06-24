#!/usr/bin/env python3
"""
多目标跟踪+轨迹合并一体化脚本
- 支持命令行参数
- 输出中间跟踪结果和最终合并结果
"""
import numpy as np
import os
from collections import defaultdict
from filterpy.kalman import KalmanFilter
from scipy.optimize import linear_sum_assignment
import glob
import argparse
from pathlib import Path



# ===================== 主流程 =====================
def parse_args():
    parser = argparse.ArgumentParser(description="多目标跟踪+轨迹合并一体化脚本")
    parser.add_argument('--mask_root_dir', type=str, default='/home/lihaixin/DeepPro/log/sem_seg/best_SatVideoIRSDT1024__2025-08-05_15-39__BCEFocalSoftIoU_DeepPro_MultiScale_CBAM_DataL40/visual', help='分割mask序列根目录（如指定则先生成centroid txt）')
    parser.add_argument('--centroid_txt_dir', type=str, default='/home/lihaixin/DeepPro/output/1024track_and_merge/centroid_txt', help='质心检测txt输出目录（如指定则track输入为此目录）')
    parser.add_argument('--detection_dir', type=str, default='/home/lihaixin/DeepPro/output/1024track_and_merge/centroid_txt', help='检测结果目录')
    parser.add_argument('--track_dir', type=str, default='/home/lihaixin/DeepPro/output/1024track_and_merge/track_txt', help='中间跟踪结果输出目录')
    parser.add_argument('--merge_dir', type=str, default='/home/lihaixin/DeepPro/output/1024track_and_merge/res_merge', help='最终合并结果输出目录')
    parser.add_argument('--compare_dir', type=str, default='/home/lihaixin/DeepPro/output/1024track_and_merge/compare', help='compare图输出目录')
    parser.add_argument('--img_root', type=str, default='/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/val', help='原图根目录，每个序列一个子文件夹')
    parser.add_argument('--gt_root', type=str, default='/home/lihaixin/DeepPro/datasets/SatVideoIRSDT/val', help='GT mask根目录，每个序列一个子文件夹')
    parser.add_argument('--csv_root', type=str, default='/data/ssd1/lihaixin/SatVideoIRSDT/val', help='抖动csv根目录，每个序列一个csv')
    parser.add_argument('--metrics_file', type=str, default='/home/lihaixin/DeepPro/metrics_SatVideoIRSDT_thre100_det256.txt', help='metrics文件路径')
    parser.add_argument('--dist_threshold', type=float, default=40.0, help='轨迹合并距离阈值')
    parser.add_argument('--max_age', type=int, default=40, help='跟踪器最大未匹配帧数')
    parser.add_argument('--min_hits', type=int, default=1, help='确认目标所需最小命中数')
    parser.add_argument('--iou_threshold', type=float, default=20, help='跟踪关联距离阈值')
    parser.add_argument('--mask_thresh', type=int, default=100, help='mask二值化阈值')
    parser.add_argument('--min_track_length', type=int, default=80, help='最小轨迹长度，短于此长度的轨迹将被过滤')
    parser.add_argument('--max_interpolate_gap', type=int, default=20, help='最大插值间隔，超过此间隔的缺失不会被插值')
    return parser.parse_args()



# ===================== mask2centroid部分 =====================
def calculate_centroids(mask):
    """计算二值图中各目标的质心坐标，并分配动态ID"""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    results = []
    for label in range(1, num_labels):
        target_mask = np.uint8(labels == label) * 255
        contours, _ = cv2.findContours(target_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            M = cv2.moments(max_contour)
            if M["m00"] != 0:
                cx = M["m10"] / M["m00"]
                cy = M["m01"] / M["m00"]
                results.append((label, round(cy, 2), round(cx, 2)))
            else:
                y, x = np.where(labels == label)
                centroid_row = np.mean(y).round(2)
                centroid_col = np.mean(x).round(2)
                results.append((label, centroid_row, centroid_col))
    return results

def process_sequence_mask2centroid(seq_folder, output_txt, thresh):
    mask_files = sorted(glob.glob(os.path.join(seq_folder, '*.png')))
    if not mask_files:
        print(f"警告：在 {seq_folder} 中未找到PNG文件")
        return
    with open(output_txt, 'w') as f:
        for frame_idx, mask_path in enumerate(mask_files, start=1):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"警告：无法读取图像 {mask_path}")
                continue
            _, binary_mask = cv2.threshold(mask, thresh, 255, cv2.THRESH_BINARY)
            centroids = calculate_centroids(binary_mask)
            num_targets = len(centroids)
            line = f"{frame_idx:05d}   {num_targets}   "
            centroids.sort(key=lambda x: x[0])
            for _, row, col in centroids:
                line += f"0     {row:.2f}  {col:.2f}   "
            f.write(line.strip() + '\n')
            print(f"已处理：{os.path.basename(mask_path)} - 检测到 {num_targets} 个目标")

def batch_mask2centroid(mask_root_dir, centroid_txt_dir, thresh):
    os.makedirs(centroid_txt_dir, exist_ok=True)
    seq_folders = sorted(glob.glob(os.path.join(mask_root_dir, '0*')))
    if not seq_folders:
        print(f"错误：在 {mask_root_dir} 中未找到序列文件夹")
        return
    print(f"找到 {len(seq_folders)} 个序列文件夹，开始处理...")
    for seq_folder_path in seq_folders:
        seq_name = os.path.basename(seq_folder_path)
        mask_folder_path = os.path.join(seq_folder_path)
        output_txt_path = os.path.join(centroid_txt_dir, f"{seq_name}.txt")
        if os.path.exists(mask_folder_path):
            print(f"\n处理序列: {seq_name}")
            os.makedirs(os.path.dirname(output_txt_path), exist_ok=True)
            process_sequence_mask2centroid(mask_folder_path, output_txt_path, thresh)
            print(f"处理完成！结果已保存至: {output_txt_path}")
        else:
            print(f"警告：序列 {seq_name} 中未找到mask文件夹")
    print("\n所有序列处理完成！")

# ===================== 跟踪部分 =====================
class KalmanBoxTracker:
    """
    使用卡尔曼滤波器跟踪边界框
    """
    count = 0

    def __init__(self, bbox):
        """
        初始化跟踪器，使用检测框作为初始状态
        参数:
            bbox: [x, y] 检测框中心坐标
        """
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.F = np.array([[1, 0, 1, 0],
                              [0, 1, 0, 1],
                              [0, 0, 1, 0],
                              [0, 0, 0, 1]])
        self.kf.H = np.array([[1, 0, 0, 0],
                              [0, 1, 0, 0]])
        self.kf.Q[2:, 2:] *= 10.
        self.kf.R[2:, 2:] *= 0.01
        self.kf.P[2:, 2:] *= 1000.
        self.kf.x[:2] = bbox.reshape(2, 1)
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        self.kf.update(bbox[:2])

    def predict(self):
        if (self.kf.x[2] + self.kf.x[3]) > 0:
            self.hit_streak = 0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self.kf.x[:2].reshape(1, 2))
        return self.history[-1]

    def get_state(self):
        return self.kf.x[:2].reshape(1, 2)


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
    iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
    for d, det in enumerate(detections):
        for t, trk in enumerate(trackers):
            dist = np.sqrt((det[0] - trk[0]) ** 2 + (det[1] - trk[1]) ** 2)
            iou_matrix[d, t] = 1.0 / (1.0 + dist)
    matched_indices = linear_sum_assignment(-iou_matrix)
    matched_indices = np.asarray(matched_indices).T
    unmatched_detections = []
    for d, det in enumerate(detections):
        if d not in matched_indices[:, 0]:
            unmatched_detections.append(d)
    unmatched_trackers = []
    for t, trk in enumerate(trackers):
        if t not in matched_indices[:, 1]:
            unmatched_trackers.append(t)
    matches = []
    for m in matched_indices:
        if iou_matrix[m[0], m[1]] < 1.0 / (1.0 + iou_threshold):
            unmatched_detections.append(m[0])
            unmatched_trackers.append(m[1])
        else:
            matches.append(m.reshape(1, 2))
    if len(matches) == 0:
        matches = np.empty((0, 2), dtype=int)
    else:
        matches = np.concatenate(matches, axis=0)
    return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

class SORT:
    def __init__(self, max_age=1, min_hits=3, iou_threshold=2.0):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets):
        self.frame_count += 1
        trks = np.zeros((len(self.trackers), 2))
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1]]
            if np.any(np.isnan(pos)):
                to_del.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)
        matched, unmatched_dets, unmatched_trks = associate_detections_to_trackers(dets, trks, self.iou_threshold)
        for m in matched:
            self.trackers[m[1]].update(dets[m[0]])
        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i])
            self.trackers.append(trk)
        for trk in self.trackers:
            d = trk.get_state()[0]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(
                    np.concatenate(([trk.id + 1], d)).reshape(1, -1))
        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 3))


def parse_detection_file(file_path):
    detections = {}
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            frame_id = int(parts[0])
            target_count = int(parts[1])
            frame_detections = []
            for i in range(target_count):
                x = float(parts[3 + i * 3])
                y = float(parts[4 + i * 3])
                frame_detections.append([x, y])
            detections[frame_id] = frame_detections
    return detections

def interpolate_missing_detections(tracked_results, max_gap=5):
    all_ids = set()
    for frame_id in tracked_results:
        for obj in tracked_results[frame_id]:
            all_ids.add(obj[0])
    interpolated_results = {}
    for obj_id in all_ids:
        observations = {}
        for frame_id in tracked_results:
            for obj in tracked_results[frame_id]:
                if obj[0] == obj_id:
                    observations[frame_id] = obj[1:]
                    break
        if not observations:
            continue
        min_frame = min(observations.keys())
        max_frame = max(observations.keys())
        prev_frame = None
        for frame_id in range(min_frame, max_frame + 1):
            if frame_id in observations:
                prev_frame = frame_id
                continue
            if prev_frame is None:
                continue
            next_frame = None
            for f in range(frame_id + 1, max_frame + 1):
                if f in observations:
                    next_frame = f
                    break
            if next_frame is None or (next_frame - prev_frame) > max_gap:
                continue
            ratio = (frame_id - prev_frame) / (next_frame - prev_frame)
            prev_x, prev_y = observations[prev_frame]
            next_x, next_y = observations[next_frame]
            interp_x = prev_x + ratio * (next_x - prev_x)
            interp_y = prev_y + ratio * (next_y - prev_y)
            observations[frame_id] = [interp_x, interp_y]
        for frame_id in observations:
            if frame_id not in interpolated_results:
                interpolated_results[frame_id] = []
            interpolated_results[frame_id].append([obj_id] + observations[frame_id])
    return interpolated_results

def process_video_detections(detection_files, max_age=30, min_hits=1, iou_threshold=11):
    results = {}
    for file_path in detection_files:
        video_name = os.path.splitext(os.path.basename(file_path))[0]
        detections = parse_detection_file(file_path)
        mot_tracker = SORT(
            max_age=max_age,
            min_hits=min_hits,
            iou_threshold=iou_threshold
        )
        tracked_results = {}
        for frame_id in sorted(detections.keys()):
            dets = np.array(detections[frame_id])
            tracked_objects = mot_tracker.update(dets)
            frame_results = []
            for obj in tracked_objects:
                obj_id, x, y = int(obj[0]), float(obj[1]), float(obj[2])
                frame_results.append([obj_id, x, y])
            tracked_results[frame_id] = frame_results
        interpolated_results = interpolate_missing_detections(tracked_results, max_gap=1)
        results[video_name] = interpolated_results
    return results

def save_tracking_results(results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for video_name, tracked_data in results.items():
        output_file = os.path.join(output_dir, f"{video_name}.txt")
        with open(output_file, 'w') as f:
            for frame_id in sorted(tracked_data.keys()):
                objects = tracked_data[frame_id]
                line = [f"{frame_id:05d}", str(len(objects))]
                for obj in objects:
                    line.extend([str(obj[0]), f"{obj[1]:.2f}", f"{obj[2]:.2f}"])
                f.write(' '.join(line) + '\n')

# ===================== 合并部分 =====================
def load_tracking_results(file_path):
    tracks = defaultdict(list)
    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            frame_id = int(parts[0])
            obj_count = int(parts[1])
            for i in range(obj_count):
                obj_id = int(parts[2 + i * 3])
                x = float(parts[3 + i * 3])
                y = float(parts[4 + i * 3])
                tracks[frame_id].append((obj_id, x, y))
    return tracks

def reassign_close_targets(tracks, dist_threshold=10.0):
    all_tracks = defaultdict(list)
    for frame_id in sorted(tracks.keys()):
        for obj_id, x, y in tracks[frame_id]:
            all_tracks[obj_id].append((frame_id, x, y))
    obj_velocity = {}
    for obj_id in all_tracks:
        if len(all_tracks[obj_id]) < 2:
            continue
        velocities = []
        for i in range(1, len(all_tracks[obj_id])):
            dx = all_tracks[obj_id][i][1] - all_tracks[obj_id][i - 1][1]
            dy = all_tracks[obj_id][i][2] - all_tracks[obj_id][i - 1][2]
            dt = all_tracks[obj_id][i][0] - all_tracks[obj_id][i - 1][0]
            if dt > 0:
                velocities.append((dx / dt, dy / dt))
        if velocities:
            obj_velocity[obj_id] = np.mean(velocities, axis=0)
    merge_pairs = []
    obj_ids = list(all_tracks.keys())
    for i in range(len(obj_ids)):
        id1 = obj_ids[i]
        if id1 not in obj_velocity:
            continue
        for j in range(i + 1, len(obj_ids)):
            id2 = obj_ids[j]
            if id2 not in obj_velocity:
                continue
            frames1 = {f[0] for f in all_tracks[id1]}
            frames2 = {f[0] for f in all_tracks[id2]}
            if frames1 & frames2:
                continue
            last_frame1 = max(all_tracks[id1], key=lambda x: x[0])
            first_frame2 = min(all_tracks[id2], key=lambda x: x[0])
            if first_frame2[0] <= last_frame1[0]:
                continue
            gap = first_frame2[0] - last_frame1[0]
            pred_x = last_frame1[1] + obj_velocity[id1][0] * gap
            pred_y = last_frame1[2] + obj_velocity[id1][1] * gap
            dist = np.sqrt((pred_x - first_frame2[1]) ** 2 + (pred_y - first_frame2[2]) ** 2)
            if dist < dist_threshold:
                merge_pairs.append((id1, id2, dist))
    id_mapping = {}
    for id1, id2, _ in sorted(merge_pairs, key=lambda x: x[2]):
        while id1 in id_mapping:
            id1 = id_mapping[id1]
        while id2 in id_mapping:
            id2 = id_mapping[id2]
        if id1 == id2:
            continue
        new_id = min(id1, id2)
        old_id = max(id1, id2)
        id_mapping[old_id] = new_id
    processed_tracks = defaultdict(list)
    for frame_id in tracks:
        for obj_id, x, y in tracks[frame_id]:
            while obj_id in id_mapping:
                obj_id = id_mapping[obj_id]
            processed_tracks[frame_id].append((obj_id, x, y))
    return processed_tracks

def save_processed_tracks(tracks, output_path):
    with open(output_path, 'w') as f:
        for frame_id in sorted(tracks.keys()):
            objs = tracks[frame_id]
            line = [f"{frame_id:05d}", str(len(objs))]
            for obj_id, x, y in objs:
                line.extend([str(obj_id), f"{x:.2f}", f"{y:.2f}"])
            f.write(' '.join(line) + '\n')

def filter_short_tracks(tracks, min_length=3):
    """
    过滤掉短轨迹
    参数:
        tracks: 轨迹字典 {frame_id: [(obj_id, x, y), ...]}
        min_length: 最小轨迹长度
    返回:
        过滤后的轨迹字典
    """
    # 统计每个轨迹的长度
    track_lengths = defaultdict(int)
    for frame_id in tracks:
        for obj_id, x, y in tracks[frame_id]:
            track_lengths[obj_id] += 1
    
    # 找出需要保留的轨迹ID
    valid_track_ids = {obj_id for obj_id, length in track_lengths.items() if length >= min_length}
    
    # 过滤轨迹
    filtered_tracks = defaultdict(list)
    for frame_id in tracks:
        for obj_id, x, y in tracks[frame_id]:
            if obj_id in valid_track_ids:
                filtered_tracks[frame_id].append((obj_id, x, y))
    
    removed_count = len(track_lengths) - len(valid_track_ids)
    print(f"过滤掉 {removed_count} 条短轨迹（长度 < {min_length}），保留 {len(valid_track_ids)} 条轨迹")
    
    return filtered_tracks

def interpolate_track_gaps(tracks, max_gap=5):
    """
    对轨迹中的缺失帧进行插值
    参数:
        tracks: 轨迹字典 {frame_id: [(obj_id, x, y), ...]}
        max_gap: 最大插值间隔，超过此间隔的缺失不会被插值
    返回:
        插值后的轨迹字典
    """
    # 重新组织数据：按轨迹ID分组
    track_by_id = defaultdict(list)
    for frame_id in tracks:
        for obj_id, x, y in tracks[frame_id]:
            track_by_id[obj_id].append((frame_id, x, y))
    
    # 对每个轨迹进行插值
    interpolated_tracks = defaultdict(list)
    
    for obj_id, track_points in track_by_id.items():
        # 按帧号排序
        track_points.sort(key=lambda x: x[0])
        
        if len(track_points) < 2:
            # 单点轨迹直接添加
            for frame_id, x, y in track_points:
                interpolated_tracks[frame_id].append((obj_id, x, y))
            continue
            
        # 插值处理
        interpolated_points = []
        
        for i in range(len(track_points)):
            current_frame, current_x, current_y = track_points[i]
            interpolated_points.append((current_frame, current_x, current_y))
            
            # 检查与下一个点之间是否需要插值
            if i < len(track_points) - 1:
                next_frame, next_x, next_y = track_points[i + 1]
                gap = next_frame - current_frame
                
                # 如果间隔大于1且小于等于最大插值间隔，进行插值
                if 1 < gap <= max_gap:
                    for j in range(1, gap):
                        interp_frame = current_frame + j
                        ratio = j / gap
                        interp_x = current_x + ratio * (next_x - current_x)
                        interp_y = current_y + ratio * (next_y - current_y)
                        interpolated_points.append((interp_frame, interp_x, interp_y))
        
        # 添加插值后的轨迹点
        for frame_id, x, y in interpolated_points:
            interpolated_tracks[frame_id].append((obj_id, x, y))
    
    # 统计插值效果
    original_points = sum(len(tracks[frame_id]) for frame_id in tracks)
    interpolated_points_count = sum(len(interpolated_tracks[frame_id]) for frame_id in interpolated_tracks)
    added_points = interpolated_points_count - original_points
    
    if added_points > 0:
        print(f"轨迹插值完成：添加了 {added_points} 个插值点")
    
    return interpolated_tracks

def process_tracking_file(input_path, output_path, dist_threshold=10.0, min_track_length=3, max_interpolate_gap=5):
    tracks = load_tracking_results(input_path)
    processed_tracks = reassign_close_targets(tracks, dist_threshold)
    # 添加短轨迹过滤
    filtered_tracks = filter_short_tracks(processed_tracks, min_track_length)
    # 添加轨迹插值
    interpolated_tracks = interpolate_track_gaps(filtered_tracks, max_interpolate_gap)
    save_processed_tracks(interpolated_tracks, output_path)




# ---- metrics面板复用 ----
def read_metrics(metrics_file):
    metrics_dict = {}
    try:
        with open(metrics_file, 'r') as f:
            lines = f.readlines()
            for line in lines[1:]:
                parts = line.strip().split()
                if len(parts) >= 6:
                    seq_name = parts[0]
                    precision = float(parts[1])
                    recall = float(parts[2])
                    f1 = float(parts[3])
                    det_gt = parts[4]
                    false_gt = parts[5]
                    metrics_dict[seq_name] = {
                        'precision': precision,
                        'recall': recall,
                        'f1': f1,
                        'det_gt': det_gt,
                        'false_gt': false_gt
                    }
    except Exception as e:
        print(f"[warn] error reading metrics file: {e}")
    return metrics_dict

def create_metrics_panel(metrics_info, H, W):
    panel = np.full((H, W, 3), 240, dtype=np.uint8)
    if metrics_info is None:
        return panel
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    color = (0, 0, 0)
    y_start = 40
    line_height = 30
    cv2.putText(panel, "Metrics", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += int(line_height * 1.5)
    cv2.putText(panel, f"Precision: {metrics_info['precision']:.4f}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    cv2.putText(panel, f"Recall: {metrics_info['recall']:.4f}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    cv2.putText(panel, f"F1: {metrics_info['f1']:.4f}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    cv2.putText(panel, f"Det/Gt: {metrics_info['det_gt']}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    cv2.putText(panel, f"False/Gt: {metrics_info['false_gt']}", (20, int(y_start)), font, font_scale, color, thickness)
    return panel

# ---- 抖动csv读取 ----
def read_shifts(csv_path):
    dx, dy = [], []
    try:
        with open(csv_path) as f:
            next(f)
            for r in f:
                parts = r.strip().split(',')
                if len(parts) >= 5:
                    dx.append(float(parts[3]))
                    dy.append(float(parts[4]))
    except Exception as e:
        print(f"[warn] error reading csv {csv_path}: {e}")
    return list(zip(dx, dy))

def get_color(val: int):
    np.random.seed(val)
    return tuple(int(x) for x in np.random.randint(50, 255, 3))

def generate_compare_image(seq_name, img_root, gt_root, merge_txt_path, compare_out_dir, csv_root=None, metrics_dict=None, detection_dir=None):
    # 1. 读取轨迹点
    frame_dict = {}
    with open(merge_txt_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            frame_id = int(parts[0])
            num = int(parts[1])
            items = parts[2:]
            for i in range(num):
                tid = int(items[i*3])
                y = float(items[i*3+1])
                x = float(items[i*3+2])
                frame_dict.setdefault(frame_id, []).append((tid, x, y))
    
    # 2. 读取原始检测结果（用于pred可视化）
    pred_frame_dict = {}
    if detection_dir:
        pred_txt_path = os.path.join(detection_dir, f"{seq_name}.txt")
        if os.path.exists(pred_txt_path):
            with open(pred_txt_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2:
                        continue
                    frame_id = int(parts[0])
                    num = int(parts[1])
                    items = parts[2:]
                    for i in range(num):
                        # 原始检测结果格式: frame_id num [id y x] [id y x] ...
                        det_id = int(items[i*3]) if len(items) > i*3 else 0
                        y = float(items[i*3+1]) if len(items) > i*3+1 else 0
                        x = float(items[i*3+2]) if len(items) > i*3+2 else 0
                        pred_frame_dict.setdefault(frame_id, []).append((x, y))
    
    # 3. 读取抖动csv
    shifts = None
    if csv_root:
        csv_path = Path(csv_root)/seq_name/'translation_params.csv'
        if csv_path.is_file():
            shifts = read_shifts(str(csv_path))
    
    # 4. 读取原图和GT
    img_dir = Path(img_root)/seq_name/'img'
    gt_dir = Path(gt_root)/seq_name/'mask'
    img_files = sorted(img_dir.glob('*.png'))
    gt_files = sorted(gt_dir.glob('*.png'))
    if not img_files:
        print(f"[warn] no images for {seq_name}"); return
    ori = cv2.imread(str(img_files[0]))
    H, W = ori.shape[:2]
    
    # --- GT 彩色 ---
    gt_canvas = np.zeros_like(ori)
    for mp in gt_files:
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is not None:
            for lb in np.unique(m):
                if lb == 0: continue
                gt_canvas[m == lb] = get_color(int(lb))
    
    # --- Track 彩色（轨迹结果）---
    trk_id_map = np.zeros((H, W), np.int32)
    for f in sorted(frame_dict):
        for tid, x, y in frame_dict[f]:
            dx_shift = dy_shift = 0
            if shifts and (f-1) < len(shifts):
                dx_shift, dy_shift = shifts[f-1]
            cx, cy = int(round(x + dx_shift)), int(round(y + dy_shift))
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < H and 0 <= xx < W:
                        trk_id_map[yy, xx] = tid
    tr_color = np.zeros_like(ori)
    for tid in np.unique(trk_id_map):
        if tid == 0: continue
        tr_color[trk_id_map == tid] = get_color(int(tid))
    
    # --- Pred 红色（原始检测结果）---
    pred_canvas = np.zeros_like(ori)
    for f in sorted(pred_frame_dict):
        for x, y in pred_frame_dict[f]:
            dx_shift = dy_shift = 0
            if shifts and (f-1) < len(shifts):
                dx_shift, dy_shift = shifts[f-1]
            cx, cy = int(round(x + dx_shift)), int(round(y + dy_shift))
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    yy, xx = cy + dy, cx + dx
                    if 0 <= yy < H and 0 <= xx < W:
                        pred_canvas[yy, xx] = (0, 0, 255)
    
    # --- metrics ---
    metrics_info = metrics_dict.get(seq_name, None) if metrics_dict else None
    metrics_panel_width = 200
    metrics_panel = create_metrics_panel(metrics_info, H, metrics_panel_width)
    
    # --- 拼接：原图 | GT | 轨迹 | 检测 | metrics ---
    gap = np.full((H, 4, 3), 255, np.uint8)
    concat = cv2.hconcat([ori, gap, gt_canvas, gap, tr_color, gap, pred_canvas, gap, metrics_panel])
    Path(compare_out_dir).mkdir(parents=True, exist_ok=True)
    out_path = Path(compare_out_dir)/f'{seq_name}.png'
    cv2.imwrite(str(out_path), concat)
    print(f'  compare image saved: {out_path}')

# ===================== 主要功能模块 =====================
# 1. mask2centroid部分 - 将分割mask转换为质心坐标
# 2. 跟踪部分 - 使用卡尔曼滤波器进行多目标跟踪
#    - KalmanBoxTracker类：单个目标跟踪器
#    - SORT类：多目标跟踪管理器
#    - 数据关联和插值功能
# 3. 合并部分 - 基于轨迹预测合并断裂轨迹
# 4. 可视化部分 - 生成对比图显示跟踪效果

# ===================== 关键算法特点 =====================
# 1. 卡尔曼滤波器：4维状态空间(x,y,vx,vy)，2维观测空间(x,y)
# 2. 匈牙利算法：用于检测与跟踪器的最优关联
# 3. 距离度量：使用欧几里得距离进行关联判断
# 4. 轨迹插值：对丢失帧进行线性插值补全
# 5. 速度预测：基于历史轨迹预测目标位置进行合并

# ===================== 输入输出格式 =====================
# 输入格式：frame_id num_targets [id x y] [id x y] ...
# 输出格式：frame_id num_targets [id x y] [id x y] ...
# 坐标系：x为列坐标，y为行坐标

if __name__ == "__main__":
    import cv2
    args = parse_args()
    # 1. mask2centroid（如指定）
    if args.mask_root_dir and args.centroid_txt_dir:
        batch_mask2centroid(args.mask_root_dir, args.centroid_txt_dir, args.mask_thresh)
        detection_dir = args.centroid_txt_dir
    else:
        detection_dir = args.detection_dir
    os.makedirs(args.track_dir, exist_ok=True)
    os.makedirs(args.merge_dir, exist_ok=True)
    detection_files = glob.glob(os.path.join(detection_dir, "*.txt"))
    if not detection_files:
        print(f"错误: 在目录 {detection_dir} 中未找到任何.txt文件")
        exit(1)
    print(f"找到 {len(detection_files)} 个检测文件:")
    for file in detection_files[:5]:
        print(f"  - {os.path.basename(file)}")
    if len(detection_files) > 5:
        print(f"  ... 和 {len(detection_files) - 5} 个其他文件")
    # 2. 跟踪
    print("\n开始目标跟踪...")
    tracking_results = process_video_detections(
        detection_files,
        max_age=args.max_age,
        min_hits=args.min_hits,
        iou_threshold=args.iou_threshold
    )
    save_tracking_results(tracking_results, args.track_dir)
    print(f"跟踪完成，中间结果保存在: {args.track_dir}")
    # 3. 合并
    print("\n开始轨迹合并...")
    track_files = glob.glob(os.path.join(args.track_dir, "*.txt"))
    for input_file in track_files:
        filename = os.path.basename(input_file)
        output_file = os.path.join(args.merge_dir, filename)
        process_tracking_file(input_file, output_file, args.dist_threshold, args.min_track_length, args.max_interpolate_gap)
    print(f"\n全部处理完成，最终结果保存在: {args.merge_dir}")
    
    # 4. compare图生成
    if args.img_root and args.gt_root:
        print("\n开始生成compare图...")
        metrics_dict = read_metrics(args.metrics_file) if args.metrics_file else None
        merge_files = glob.glob(os.path.join(args.merge_dir, '*.txt'))
        for merge_file in merge_files:
            seq_name = os.path.splitext(os.path.basename(merge_file))[0]
            generate_compare_image(seq_name, args.img_root, args.gt_root, merge_file, args.compare_dir, 
                                 csv_root=args.csv_root, metrics_dict=metrics_dict, detection_dir=detection_dir)
        print(f"compare图已全部生成，保存在: {args.compare_dir}")