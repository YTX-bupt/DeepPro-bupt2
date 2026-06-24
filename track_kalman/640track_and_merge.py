#!/usr/bin/env python3
"""
pipeline_track_post_draw.py
===========================
一步完成：检测→在线追踪→轨迹后处理(合并+过滤)→单张序列对比图。

输出目录结构 (以 --out=OUT 为例)：
OUT/
 ├── txt/        过滤+合并后的 <seq>.txt
 ├── mask/       过滤后的轨迹 mask，按序列/帧保存
 └── compare/    每个序列 1 张对比 PNG  (原图 | Track | Detect)

阈值 & 超参放在文件最前方便修改。

用法示例：
    python pipeline_track_post_draw.py \
        --dataset_root /home/lihaixin/DeepPro/datasets/SatVideoIRSDT/val \
        --pred_root    /home/lihaixin/DeepPro/log/sem_seg/.../visual \
        --out          /home/lihaixin/DeepPro/output/full_pipeline 
"""

# -------------------- 全局可调超参数 --------------------
BIN_THR      = 130    # 二值化阈值
MIN_AREA     = 4     # 最小面积要求

# 追踪关联 - 保守设置，避免错误关联
DIST_T1      = 25     # 第一阶段关联距离（保守）
DIST_T2      = 35    # 第二阶段关联距离（保守）


# 后处理合并 - 这里是重点，做智能合并
TIME_GAP     = 80    # 合并时间间隔
DIST_GAP     = 40    # 合并距离间隔
COS_THRESH   = 0.6  # 不考虑方向，只要时空条件满足就合并
MIN_LEN      = 5     # 只过滤真正的孤立点

# 最终结果长度过滤阈值（合并完成后再过滤极短轨迹）
FINAL_MIN_LEN =150    # 点数 <3 的轨迹将被删除
FINAL_AREA = 9
# -------------------- 功能开关 --------------------
ENABLE_ADVANCED_PROCESSING = True  # 是否启用高级处理功能
# True:  启用插值、孤立点过滤等智能功能
# False: 最大化保留检测点，仅做基础轨迹合并

# -------------------- Imports --------------------
from pathlib import Path
import cv2, numpy as np, random, argparse, glob, csv, os, re

# -------------------- 帮助函数 --------------------

def get_color(val:int):
    random.seed(val)
    return tuple(int(x) for x in (
        random.randint(50,255),
        random.randint(50,255),
        random.randint(50,255)
    ))[::-1]

# -------------------- Kalman & Tracker --------------------
class KalmanFilterCA2D:
    """2D constant-acceleration Kalman (x,y,vx,vy,ax,ay)."""
    def __init__(self, x:float, y:float, dt:float=1.):
        self.x = np.array([[x, y, 0., 0., 0., 0.]]).T
        dt2 = 0.5*dt*dt
        self.F = np.array([[1,0,dt,0,dt2,0],
                           [0,1,0,dt,0,dt2],
                           [0,0,1,0,dt,0],
                           [0,0,0,1,0,dt],
                           [0,0,0,0,1,0],
                           [0,0,0,0,0,1]],float)
        self.H = np.array([[1,0,0,0,0,0],
                           [0,1,0,0,0,0]],float)
        # 调整协方差矩阵，提高跟踪稳定性
        self.P = np.eye(6)*50.   # 降低初始不确定性
        self.Q = np.eye(6)*0.5   # 降低过程噪声，提高预测稳定性
        self.R = np.eye(2)*10.   # 降低观测噪声，更信任观测值
    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2].reshape(-1)
    def update(self,z):
        z = z.reshape(2,1)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(6)-K@self.H)@self.P

class Track:
    _count = 1
    def __init__(self,cx,cy):
        self.id = Track._count; Track._count+=1
        self.kf = KalmanFilterCA2D(cx,cy)
        self.time_since_update=0
        self.hit_streak=1
        self.history=[]  # (frame,x,y)
    def predict(self):
        self.time_since_update+=1
        return self.kf.predict()
    def update(self,f,cx,cy):
        self.time_since_update=0
        self.hit_streak+=1
        self.kf.update(np.array([cx,cy]))
        self.history.append((f,cx,cy))
    def state(self):
        return self.kf.x[:2].reshape(-1)

class MOT:
    def __init__(self):
        self.tracks=[]
    def _associate(self,dets):
        if not self.tracks or not dets:
            return [], list(range(len(self.tracks))), list(range(len(dets)))
        trk_arr = np.array([t.state() for t in self.tracks])
        det_arr = np.array(dets)
        D = np.linalg.norm(det_arr[:,None,:]-trk_arr[None,:,:],axis=2)
        matches,ut,ud=[],set(range(len(self.tracks))),set(range(len(dets)))
        def greedy(thr):
            nonlocal D
            while True:
                i,j=np.unravel_index(np.argmin(D),D.shape)
                if D[i,j]>thr:break
                matches.append((j,i))
                D[i,:]=D[:,j]=1e9
                ut.discard(j);ud.discard(i)
        greedy(DIST_T1);greedy(DIST_T2)
        return matches, list(ut), list(ud)
    def step(self,frame_idx,dets):
        for t in self.tracks:t.predict()
        m,ut,ud=self._associate(dets)
        for trk_idx,det_idx in m:
            cx,cy=dets[det_idx]
            self.tracks[trk_idx].update(frame_idx,cx,cy)
        for di in ud:
            cx,cy=dets[di]
            nt=Track(cx,cy)
            nt.update(frame_idx,cx,cy)
            self.tracks.append(nt)
        # 不删除任何轨迹，保留所有检测到的点
        # 所有轨迹都保留，后续通过合并来处理
        pass

# -------------------- Utils --------------------

def detect_centroids(mask):
    """根据开关决定是否过滤孤立点"""
    # 使用连通域检测所有目标
    num, lbl, stat, centroids = cv2.connectedComponentsWithStats(mask, 8)
    dets = []

    for i in range(1, num):
        area = stat[i, cv2.CC_STAT_AREA]
        # 基础过滤：面积太小的噪声点
        if area < MIN_AREA:
            continue

        # 高级过滤：孤立小点（仅在启用高级处理时）
        if ENABLE_ADVANCED_PROCESSING and area < 4:
            cx, cy = centroids[i]
            is_isolated = check_if_isolated_point(cx, cy, stat, centroids, num, isolation_radius=20)
            if is_isolated:
                continue  # 跳过孤立的小点

        # 使用连通域的质心
        cx, cy = centroids[i]
        dets.append((cx, cy))

    mode_str = "智能过滤" if ENABLE_ADVANCED_PROCESSING else "最大保留"
    # print(f"    检测到 {len(dets)} 个目标点 ({mode_str}模式)")
    return dets

def check_if_isolated_point(target_cx, target_cy, stat, centroids, num, isolation_radius=20):
    """检查一个点是否为孤立点"""
    nearby_count = 0

    for j in range(1, num):
        if stat[j, cv2.CC_STAT_AREA] < MIN_AREA:
            continue

        other_cx, other_cy = centroids[j]

        # 跳过自己
        if abs(target_cx - other_cx) < 1 and abs(target_cy - other_cy) < 1:
            continue

        # 计算距离
        distance = np.hypot(target_cx - other_cx, target_cy - other_cy)

        if distance <= isolation_radius:
            nearby_count += 1

        # 如果有邻居，就不是孤立点
        if nearby_count > 0:
            return False

    # 没有邻居，是孤立点
    return True

def filter_isolated_tracks(tracks_dict):
    """过滤孤立的短轨迹，降低误检率"""
    if not tracks_dict:
        return tracks_dict

    filtered_tracks = {}
    filtered_count = 0

    for tid, pts in tracks_dict.items():
        track_length = len(pts)

        # 长轨迹总是保留
        if track_length >= 8:
            filtered_tracks[tid] = pts
            continue

        # 短轨迹需要检查是否孤立
        if track_length <= 4:
            is_isolated = check_track_isolation(tid, pts, tracks_dict)
            if is_isolated:
                filtered_count += 1
                continue  # 过滤掉孤立的短轨迹

        # 保留非孤立的轨迹
        filtered_tracks[tid] = pts

    if filtered_count > 0:
        print(f"    过滤了 {filtered_count} 条孤立短轨迹")

    return filtered_tracks

def check_track_isolation(target_tid, target_pts, all_tracks):
    """检查轨迹是否孤立"""
    if len(target_pts) == 0:
        return True

    # 获取目标轨迹的时空范围
    target_frames = [pt[0] for pt in target_pts]  # 只取帧号
    target_start_frame = min(target_frames)
    target_end_frame = max(target_frames)

    # 计算轨迹的平均位置
    avg_x = sum(pt[1] for pt in target_pts) / len(target_pts)  # 只取x坐标
    avg_y = sum(pt[2] for pt in target_pts) / len(target_pts)  # 只取y坐标

    nearby_tracks = 0

    for other_tid, other_pts in all_tracks.items():
        if other_tid == target_tid or len(other_pts) == 0:
            continue

        other_frames = [pt[0] for pt in other_pts]  # 只取帧号
        other_start_frame = min(other_frames)
        other_end_frame = max(other_frames)

        # 检查时间重叠或接近
        time_overlap = not (target_end_frame < other_start_frame - 10 or
                           target_start_frame > other_end_frame + 10)

        if time_overlap:
            # 计算空间距离
            other_avg_x = sum(pt[1] for pt in other_pts) / len(other_pts)  # 只取x坐标
            other_avg_y = sum(pt[2] for pt in other_pts) / len(other_pts)  # 只取y坐标

            spatial_distance = np.hypot(avg_x - other_avg_x, avg_y - other_avg_y)

            # 如果在合理距离内有其他轨迹，就不是孤立的
            if spatial_distance <= 50:  # 50像素范围内
                nearby_tracks += 1

                # 有邻居就不是孤立的
                if nearby_tracks > 0:
                    return False

    # 没有邻居轨迹，是孤立的
    return True

def merge_similar_tracks(tracks_dict):
    """合并相似的轨迹，基于距离、方向和时间间隔"""
    if not tracks_dict:
        return {}

    # 将轨迹转换为列表形式，便于处理
    track_list = []
    for tid, points in tracks_dict.items():
        if len(points) > 0:
            # 按帧号排序
            sorted_points = sorted(points, key=lambda p: p[0])
            track_list.append((tid, sorted_points))

    if not track_list:
        return {}

    print(f"      待合并轨迹数: {len(track_list)}")

    # 构建合并图：哪些轨迹可以合并
    merge_graph = build_merge_graph(track_list)

    # 找到连通分量，每个分量内的轨迹应该合并
    merged_groups = find_connected_components(merge_graph, len(track_list))

    # 执行合并
    merged_tracks = {}
    new_track_id = 1

    for group in merged_groups:
        if len(group) == 1:
            # 单独的轨迹，直接保留
            idx = group[0]
            _, points = track_list[idx]
            merged_tracks[new_track_id] = points
        else:
            # 需要合并的轨迹组
            print(f"      合并轨迹组: {[track_list[i][0] for i in group]} -> ID {new_track_id}")
            merged_points = merge_track_group([track_list[i][1] for i in group])
            merged_tracks[new_track_id] = merged_points

        new_track_id += 1

    return merged_tracks

def build_merge_graph(track_list):
    """构建轨迹合并图，判断哪些轨迹可以合并"""
    n = len(track_list)
    merge_graph = [[False] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            tid1, points1 = track_list[i]
            tid2, points2 = track_list[j]

            if can_merge_tracks(points1, points2):
                merge_graph[i][j] = True
                merge_graph[j][i] = True

    return merge_graph

def can_merge_tracks(track1, track2):
    """判断两条轨迹是否可以合并"""
    if not track1 or not track2:
        return False

    # 按时间排序
    track1_sorted = sorted(track1, key=lambda p: p[0])
    track2_sorted = sorted(track2, key=lambda p: p[0])

    # 获取时间范围
    t1_start, t1_end = track1_sorted[0][0], track1_sorted[-1][0]
    t2_start, t2_end = track2_sorted[0][0], track2_sorted[-1][0]

    # 检查时间间隔
    time_gap = 0
    if t1_end < t2_start:
        time_gap = t2_start - t1_end
        first_track, second_track = track1_sorted, track2_sorted
    elif t2_end < t1_start:
        time_gap = t1_start - t2_end
        first_track, second_track = track2_sorted, track1_sorted
    else:
        # 时间重叠，暂不合并
        return False

    if time_gap > TIME_GAP:
        return False

    # 检查空间距离
    end_point = (first_track[-1][1], first_track[-1][2])
    start_point = (second_track[0][1], second_track[0][2])

    distance = np.sqrt((end_point[0] - start_point[0])**2 + (end_point[1] - start_point[1])**2)

    if distance > DIST_GAP:
        return False

    # 检查方向一致性
    direction_score = calculate_direction_consistency(first_track, second_track)

    if direction_score < COS_THRESH:
        return False

    return True

def calculate_direction_consistency(track1, track2):
    """计算两条轨迹的方向一致性"""
    if len(track1) < 2 or len(track2) < 2:
        return 0.0

    # 计算第一条轨迹的方向
    dir1 = np.array([track1[-1][1] - track1[0][1], track1[-1][2] - track1[0][2]])
    norm1 = np.linalg.norm(dir1)
    if norm1 == 0:
        return 0.0
    dir1 = dir1 / norm1

    # 计算第二条轨迹的方向
    dir2 = np.array([track2[-1][1] - track2[0][1], track2[-1][2] - track2[0][2]])
    norm2 = np.linalg.norm(dir2)
    if norm2 == 0:
        return 0.0
    dir2 = dir2 / norm2

    # 计算余弦相似度
    cos_sim = np.dot(dir1, dir2)
    return cos_sim

def find_connected_components(graph, n):
    """找到图中的连通分量"""
    visited = [False] * n
    components = []

    def dfs(node, component):
        visited[node] = True
        component.append(node)
        for neighbor in range(n):
            if graph[node][neighbor] and not visited[neighbor]:
                dfs(neighbor, component)

    for i in range(n):
        if not visited[i]:
            component = []
            dfs(i, component)
            components.append(component)

    return components

def merge_track_group(track_group):
    """合并一组轨迹，不进行插值"""
    if not track_group:
        return []

    if len(track_group) == 1:
        return track_group[0]

    # 将所有轨迹点合并并按时间排序
    all_points = []
    for track in track_group:
        all_points.extend(track)

    # 按帧号排序
    all_points.sort(key=lambda p: p[0])

    # 去除重复帧（保留最接近轨迹中心的点）
    merged_points = []
    current_frame = None
    frame_points = []

    for point in all_points:
        frame, x, y = point
        if current_frame is None or frame == current_frame:
            current_frame = frame
            frame_points.append((x, y))
        else:
            # 处理上一帧的点
            if frame_points:
                if len(frame_points) == 1:
                    merged_points.append((current_frame, frame_points[0][0], frame_points[0][1]))
                else:
                    # 多个点，取平均值
                    avg_x = sum(p[0] for p in frame_points) / len(frame_points)
                    avg_y = sum(p[1] for p in frame_points) / len(frame_points)
                    merged_points.append((current_frame, avg_x, avg_y))

            # 开始新帧
            current_frame = frame
            frame_points = [(x, y)]

    # 处理最后一帧
    if frame_points:
        if len(frame_points) == 1:
            merged_points.append((current_frame, frame_points[0][0], frame_points[0][1]))
        else:
            avg_x = sum(p[0] for p in frame_points) / len(frame_points)
            avg_y = sum(p[1] for p in frame_points) / len(frame_points)
            merged_points.append((current_frame, avg_x, avg_y))

    return merged_points

def connect_broken_tracks(tracks_dict):
    """连接断裂的轨迹片段"""
    if not tracks_dict:
        return tracks_dict

    print(f"      开始轨迹连接，输入轨迹数: {len(tracks_dict)}")
    
    # 将轨迹转换为列表形式
    track_list = []
    for tid, points in tracks_dict.items():
        if len(points) > 0:
            sorted_points = sorted(points, key=lambda p: p[0])
            track_list.append((tid, sorted_points))

    if len(track_list) <= 1:
        return tracks_dict

    # 构建连接图
    connection_graph = build_connection_graph(track_list)
    
    # 找到可以连接的轨迹对
    connections = find_track_connections(track_list, connection_graph)
    
    # 执行连接
    connected_tracks = {}
    used_tracks = set()
    new_track_id = 1

    for connection in connections:
        track1_idx, track2_idx = connection
        if track1_idx in used_tracks or track2_idx in used_tracks:
            continue

        # 连接两条轨迹
        track1_points = track_list[track1_idx][1]
        track2_points = track_list[track2_idx][1]
        
        # 按时间排序并连接
        if track1_points[-1][0] < track2_points[0][0]:
            # track1在前，track2在后
            connected_points = track1_points + track2_points
        else:
            # track2在前，track1在后
            connected_points = track2_points + track1_points

        connected_tracks[new_track_id] = connected_points
        used_tracks.add(track1_idx)
        used_tracks.add(track2_idx)
        new_track_id += 1

    # 添加未连接的轨迹
    for i, (tid, points) in enumerate(track_list):
        if i not in used_tracks:
            connected_tracks[new_track_id] = points
            new_track_id += 1

    print(f"      连接完成: {len(tracks_dict)} -> {len(connected_tracks)}")
    return connected_tracks

def build_connection_graph(track_list):
    """构建轨迹连接图"""
    n = len(track_list)
    graph = [[False] * n for _ in range(n)]
    
    for i in range(n):
        for j in range(i + 1, n):
            if can_connect_tracks(track_list[i][1], track_list[j][1]):
                graph[i][j] = True
                graph[j][i] = True
    
    return graph

# === 补全：轨迹统计 / 动态gap / 合理性判断函数 (供插值调用) ===
def analyze_track_statistics(points):
    """统计轨迹平均/最大速度 (像素/帧) 与方向"""
    if len(points) < 2:
        return {'avg_speed':0,'max_speed':0,'avg_direction':None,'length':len(points)}
    speeds=[]; directions=[]
    for i in range(len(points)-1):
        f1,x1,y1 = points[i]
        f2,x2,y2 = points[i+1]
        gap = max(1, f2-f1)
        dx,dy = x2-x1, y2-y1
        dist = (dx*dx+dy*dy)**0.5
        speeds.append(dist/gap)
        if dist>0:
            directions.append(np.arctan2(dy,dx))
    return {
        'avg_speed': float(np.mean(speeds)) if speeds else 0,
        'max_speed': float(np.max(speeds)) if speeds else 0,
        'avg_direction': float(np.mean(directions)) if directions else None,
        'length': len(points)
    }

def calculate_dynamic_max_gap(points, current_idx, track_stats):
    """根据轨迹长度与平均速度动态限制最大插值间隔"""
    L = track_stats['length']; v = track_stats['avg_speed']
    base = 15
    if L >= 20: base += 10
    elif L >= 10: base += 5
    if v > 5: base += 5
    elif v > 2: base += 3
    return min(25, base)

def is_interpolation_reasonable(p1, p2, track_stats):
    """限制异常速度 / 距离"""
    f1,x1,y1 = p1; f2,x2,y2 = p2
    gap = f2 - f1
    if gap <= 0: return False
    dx,dy = x2-x1, y2-y1
    dist = (dx*dx+dy*dy)**0.5
    speed = dist / gap
    avg_v = track_stats['avg_speed']; max_v = track_stats['max_speed']
    if avg_v > 0:
        r = speed / avg_v
        if r > 3.0 or r < 0.2: return False
    if max_v > 1 and speed > max_v * 2: return False
    if dist > 100: return False
    return True

def _estimate_tail_velocity(points, tail_len: int = 3):
    """估计轨迹末端平均速度与方向（像素/帧）。返回 (vx, vy, speed)。"""
    pts = sorted(points, key=lambda p: p[0])
    if len(pts) < 2:
        return 0.0, 0.0, 0.0
    tail = pts[-max(2, min(tail_len, len(pts))):]
    dt = tail[-1][0] - tail[0][0]
    if dt <= 0:
        return 0.0, 0.0, 0.0
    dx = tail[-1][1] - tail[0][1]
    dy = tail[-1][2] - tail[0][2]
    vx, vy = dx / dt, dy / dt
    speed = (vx * vx + vy * vy) ** 0.5
    return vx, vy, speed


def _estimate_head_velocity(points, head_len: int = 3):
    """估计轨迹开头平均速度与方向。返回 (vx, vy, speed)。"""
    pts = sorted(points, key=lambda p: p[0])
    if len(pts) < 2:
        return 0.0, 0.0, 0.0
    head = pts[:max(2, min(head_len, len(pts)))]
    dt = head[-1][0] - head[0][0]
    if dt <= 0:
        return 0.0, 0.0, 0.0
    dx = head[-1][1] - head[0][1]
    dy = head[-1][2] - head[0][2]
    vx, vy = dx / dt, dy / dt
    speed = (vx * vx + vy * vy) ** 0.5
    return vx, vy, speed


def _cosine(u, v):
    ux, uy = u
    vx, vy = v
    nu = (ux * ux + uy * uy) ** 0.5
    nv = (vx * vx + vy * vy) ** 0.5
    if nu == 0 or nv == 0:
        return 0.0
    return (ux * vx + uy * vy) / (nu * nv)


def can_connect_tracks(track1, track2):
    """判断两条轨迹是否可以连接（动态门限 + 方向/速度一致性 + 预测位置检验）。"""
    if not track1 or not track2:
        return False

    track1_sorted = sorted(track1, key=lambda p: p[0])
    track2_sorted = sorted(track2, key=lambda p: p[0])

    # 时间关系与间隔
    t1_end = track1_sorted[-1][0]
    t2_start = track2_sorted[0][0]
    if t1_end >= t2_start:  # 不允许时间重叠
        return False
    time_gap = t2_start - t1_end

    # 基于末端/开头速度的方向与速度一致性
    v1 = _estimate_tail_velocity(track1_sorted)
    v2 = _estimate_head_velocity(track2_sorted)
    dir_cos = _cosine((v1[0], v1[1]), (v2[0], v2[1]))  # 方向余弦
    speed1, speed2 = v1[2], v2[2]

    # 动态门限（时间越久、速度越快，允许的空间误差越大）
    # 基础半径 12 像素，叠加速度项；对极慢目标保留最小门限
    dyn_radius = max(12.0, 2.0 * max(speed1, 0.5) * time_gap)

    # 固定上限，避免长距离“跳接”
    if time_gap > 15:
        return False

    # 速度一致性（倍数范围）
    if speed1 > 0 and speed2 > 0:
        r = speed2 / speed1
        if r < 0.4 or r > 2.5:
            return False

    # 方向一致性（余弦越接近1越好）
    if dir_cos < 0.6:
        return False

    # 预测位置检验：用 track1 末端速度外推到 track2 起始帧，要求距离在 dyn_radius 内
    x1, y1 = track1_sorted[-1][1], track1_sorted[-1][2]
    pred_x = x1 + v1[0] * time_gap
    pred_y = y1 + v1[1] * time_gap
    start_x, start_y = track2_sorted[0][1], track2_sorted[0][2]
    pred_dist = ((pred_x - start_x) ** 2 + (pred_y - start_y) ** 2) ** 0.5
    if pred_dist > dyn_radius:
        return False

    # 额外的静态距离保护（更严格的小半径）
    static_dist = ((x1 - start_x) ** 2 + (y1 - start_y) ** 2) ** 0.5
    if static_dist > max(25.0, 1.2 * dyn_radius):
        return False

    return True


def calculate_connection_score(track1, track2):
    """连接质量分数：综合时间间隔、静态/预测距离、方向与速度一致性。"""
    if not track1 or not track2:
        return 0.0

    t1e = sorted(track1, key=lambda p: p[0])[-1]
    t2s = sorted(track2, key=lambda p: p[0])[0]
    time_gap = t2s[0] - t1e[0]
    if time_gap <= 0:
        return 0.0

    # 方向/速度
    v1 = _estimate_tail_velocity(track1)
    v2 = _estimate_head_velocity(track2)
    dir_cos = max(-1.0, min(1.0, _cosine((v1[0], v1[1]), (v2[0], v2[1]))))
    speed1, speed2 = v1[2], v2[2]
    speed_ratio = (min(speed1, speed2) / max(speed1, speed2)) if max(speed1, speed2) > 0 else 1.0

    # 静态距离与预测距离
    x1, y1 = t1e[1], t1e[2]
    x2, y2 = t2s[1], t2s[2]
    static_dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    pred_x = x1 + v1[0] * time_gap
    pred_y = y1 + v1[1] * time_gap
    pred_dist = ((pred_x - x2) ** 2 + (pred_y - y2) ** 2) ** 0.5

    # 动态尺度
    d0 = max(10.0, 2.0 * max(speed1, 0.5) * time_gap)
    t0 = 8.0

    # 归一化分数（越大越好）
    s_dist = np.exp(-static_dist / (d0 + 1e-6))
    s_pred = np.exp(-pred_dist / (d0 + 1e-6))
    s_time = np.exp(-time_gap / t0)
    s_dir = (dir_cos + 1.0) / 2.0
    s_spd = speed_ratio  # 0~1

    score = 0.25 * s_dist + 0.25 * s_pred + 0.2 * s_time + 0.2 * s_dir + 0.1 * s_spd
    return float(score)

def find_track_connections(track_list, connection_graph):
    """找到最优的轨迹连接方案"""
    n = len(track_list)
    connections = []
    used = [False] * n

    # 贪心算法：优先连接距离最近的轨迹对
    while True:
        best_connection = None
        best_score = -1

        for i in range(n):
            if used[i]:
                continue
            for j in range(i + 1, n):
                if used[j] or not connection_graph[i][j]:
                    continue

                # 计算连接质量分数
                score = calculate_connection_score(track_list[i][1], track_list[j][1])
                if score > best_score:
                    best_score = score
                    best_connection = (i, j)

        if best_connection is None:
            break

        connections.append(best_connection)
        used[best_connection[0]] = True
        used[best_connection[1]] = True

    return connections

def filter_short_and_isolated_tracks(tracks_dict):
    """过滤短轨迹和孤立轨迹"""
    if not tracks_dict:
        return {}

    # 第一步：过滤过短的轨迹
    length_filtered = {}
    for tid, points in tracks_dict.items():
        if len(points) >= MIN_LEN:
            length_filtered[tid] = points

    print(f"      长度过滤: {len(tracks_dict)} -> {len(length_filtered)}")

    return length_filtered

def interpolate_missing_frames_improved(points, frame_max=None, img_hw=None):
    """改进的轨迹插值，增加运动一致性检查 / 边界限制 / 帧号限制"""
    if len(points) < 2:
        return points
    sorted_points = sorted(points, key=lambda p: p[0])
    track_stats = analyze_track_statistics(sorted_points)
    interpolated = []
    for i in range(len(sorted_points) - 1):
        current_frame, current_x, current_y = sorted_points[i]
        next_frame,   next_x,    next_y    = sorted_points[i + 1]
        interpolated.append((current_frame, current_x, current_y))
        frame_gap = next_frame - current_frame
        if frame_gap <= 1:
            continue
        max_gap = calculate_dynamic_max_gap(sorted_points, i, track_stats)
        if frame_gap > max_gap:
            continue
        if not is_interpolation_reasonable(
            (current_frame, current_x, current_y),
            (next_frame, next_x, next_y),
            track_stats
        ):
            continue
        segment = smooth_interpolate_improved(
            current_frame, current_x, current_y,
            next_frame, next_x, next_y,
            track_stats,
            img_hw=img_hw
        )
        # 只保留严格在两真实帧之间且不超过 frame_max 的插值点
        for f,x,y in segment:
            if current_frame < f < next_frame and (frame_max is None or f <= frame_max):
                interpolated.append((f,x,y))
    interpolated.append(sorted_points[-1])
    # 再次裁剪（防御）
    if frame_max is not None:
        interpolated = [p for p in interpolated if p[0] <= frame_max]
    return interpolated

def smooth_interpolate_improved(frame1, x1, y1, frame2, x2, y2, track_stats, img_hw=None):
    """改进平滑插值：使用图像真实尺寸限制；必要时改为线性"""
    gap = frame2 - frame1
    if gap <= 1:
        return []
    distance = np.hypot(x2 - x1, y2 - y1)
    expected_speed = distance / gap
    avg_speed = track_stats['avg_speed']
    use_linear = avg_speed > 0 and expected_speed > avg_speed * 2
    H, W = (img_hw if img_hw else (1080, 1920))
    out = []
    for i in range(1, gap):
        t = i / gap
        smooth_t = t if use_linear else (1 - np.cos(t * np.pi)) / 2
        xi = x1 + smooth_t * (x2 - x1)
        yi = y1 + smooth_t * (y2 - y1)
        xi = max(0, min(W - 1, xi))
        yi = max(0, min(H - 1, yi))
        out.append((frame1 + i, xi, yi))
    return out

def interpolate_final_tracks_loose(tracks_dict, frame_max=None, img_hw=None):
    """改进宽松插值（增加 frame_max / img_hw 控制)"""
    if not tracks_dict:
        return {}
    interpolated_tracks = {}
    print(f"      开始改进插值，轨迹数: {len(tracks_dict)}")
    total_orig = 0
    total_after = 0
    for tid, pts in tracks_dict.items():
        if len(pts) < 2:
            interpolated_tracks[tid] = pts
            total_orig += len(pts); total_after += len(pts)
            continue
        orig_n = len(pts)
        new_pts = interpolate_missing_frames_improved(pts, frame_max=frame_max, img_hw=img_hw)
        # 去重 & 按帧排序（防御）
        uniq = {}
        for f,x,y in new_pts:
            # 如果同一帧出现多个插值/真实点，取距离前后端中点最近（简单策略：后覆盖即可）
            uniq[f] = (f,x,y)
        new_pts_sorted = sorted(uniq.values(), key=lambda p:p[0])
        interpolated_tracks[tid] = new_pts_sorted
        total_orig += orig_n
        total_after += len(new_pts_sorted)
        if len(new_pts_sorted) > orig_n:
            print(f"        轨迹{tid}: {orig_n} -> {len(new_pts_sorted)} (+{len(new_pts_sorted)-orig_n})")
    print(f"      改进插值完成: 总点数 {total_orig} -> {total_after} (+{total_after-total_orig})")
    return interpolated_tracks

def _dense_interpolate_single_track(points, frame_max=None, img_hw=None):
    """对单条轨迹做致密插值：在首尾真实点之间尽量补齐所有缺失帧。
    不限制最大间隔，使用平滑插值（必要时退化为线性），并裁剪到 img_hw 边界。"""
    if len(points) < 2:
        return points
    pts_sorted = sorted(points, key=lambda p: p[0])
    track_stats = analyze_track_statistics(pts_sorted)
    out = []
    for i in range(len(pts_sorted) - 1):
        f1, x1, y1 = pts_sorted[i]
        f2, x2, y2 = pts_sorted[i + 1]
        out.append((f1, x1, y1))
        if f2 - f1 <= 1:
            continue
        seg = smooth_interpolate_improved(
            f1, x1, y1,
            f2, x2, y2,
            track_stats,
            img_hw=img_hw
        )
        for f, x, y in seg:
            if f1 < f < f2 and (frame_max is None or f <= frame_max):
                out.append((f, x, y))
    out.append(pts_sorted[-1])
    # 去重与排序（同帧取后一项覆盖）
    uniq = {p[0]: p for p in out}
    return sorted(uniq.values(), key=lambda p: p[0])

def interpolate_final_tracks_dense(tracks_dict, frame_max=None, img_hw=None):
    """对所有轨迹做致密插值，确保在首尾真实点之间尽量每帧都有点。"""
    if not tracks_dict:
        return {}
    dense_tracks = {}
    total_before = sum(len(v) for v in tracks_dict.values())
    total_after = 0
    for tid, pts in tracks_dict.items():
        if len(pts) < 2:
            dense_tracks[tid] = pts
        else:
            dense_tracks[tid] = _dense_interpolate_single_track(pts, frame_max=frame_max, img_hw=img_hw)
        total_after += len(dense_tracks[tid])
    print(f"    面积过滤后致密插值: 总点数 {total_before} -> {total_after} (+{total_after-total_before})")
    return dense_tracks

def _kalman_smooth_dense_single_track(points, frame_max=None, img_hw=None):
    """基于常速度模型的卡尔曼滤波 + RTS平滑，对单条轨迹在首尾帧之间逐帧致密化。"""
    if len(points) == 0:
        return []
    pts = sorted(points, key=lambda p: p[0])
    f_start, f_end = pts[0][0], pts[-1][0]
    if f_start == f_end:
        return pts
    # 观测表
    obs = {f: (x, y) for f, x, y in pts}
    # 状态: [x, y, vx, vy]
    def F(dt):
        return np.array([[1, 0, dt, 0],
                         [0, 1, 0, dt],
                         [0, 0, 1, 0],
                         [0, 0, 0, 1]], dtype=float)
    H = np.array([[1, 0, 0, 0],
                  [0, 1, 0, 0]], dtype=float)
    def Q(dt, q=0.05):
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        return q * np.array([[dt4/4, 0,     dt3/2, 0],
                             [0,     dt4/4, 0,     dt3/2],
                             [dt3/2, 0,     dt2,   0],
                             [0,     dt3/2, 0,     dt2 ]], dtype=float)
    R = np.eye(2, dtype=float) * 4.0  # 观测噪声（像素^2）
    # 初值（用前两点估计初速度）
    x0, y0 = pts[0][1], pts[0][2]
    if len(pts) >= 2 and pts[1][0] > pts[0][0]:
        dt0 = max(1, pts[1][0] - pts[0][0])
        vx0 = (pts[1][1] - pts[0][1]) / dt0
        vy0 = (pts[1][2] - pts[0][2]) / dt0
    else:
        vx0 = 0.0; vy0 = 0.0
    x_f = np.array([x0, y0, vx0, vy0], dtype=float)
    P_f = np.diag([10.0, 10.0, 100.0, 100.0]).astype(float)
    # 前向滤波缓存
    frames = list(range(f_start, f_end + 1))
    x_filt = []  # x_t|t
    P_filt = []  # P_t|t
    x_pred = []  # x_t|t-1 对应下一步索引对齐
    P_pred = []  # P_t|t-1
    F_list = []
    for i, f in enumerate(frames):
        if i == 0:
            # 第一帧：若有观测，更新；否则保留初值
            if f in obs:
                z = np.array(obs[f], dtype=float)
                S = H @ P_f @ H.T + R
                K = P_f @ H.T @ np.linalg.inv(S)
                x_f = x_f + K @ (z - H @ x_f)
                P_f = (np.eye(4) - K @ H) @ P_f
            x_filt.append(x_f.copy()); P_filt.append(P_f.copy())
            # 预测到下一帧
            if len(frames) > 1:
                Fk = F(1.0)
                x_p = Fk @ x_f
                P_p = Fk @ P_f @ Fk.T + Q(1.0)
                x_pred.append(x_p); P_pred.append(P_p); F_list.append(Fk)
                x_f = x_p; P_f = P_p
            continue
        # 当前帧已经是预测结果（来自上一轮结尾）
        # 若有观测则更新
        if frames[i] in obs:
            z = np.array(obs[frames[i]], dtype=float)
            S = H @ P_f @ H.T + R
            K = P_f @ H.T @ np.linalg.inv(S)
            x_f = x_f + K @ (z - H @ x_f)
            P_f = (np.eye(4) - K @ H) @ P_f
        x_filt.append(x_f.copy()); P_filt.append(P_f.copy())
        # 预测到下一帧（除最后一帧外）
        if i < len(frames) - 1:
            Fk = F(1.0)
            x_p = Fk @ x_f
            P_p = Fk @ P_f @ Fk.T + Q(1.0)
            x_pred.append(x_p); P_pred.append(P_p); F_list.append(Fk)
            x_f = x_p; P_f = P_p
    # RTS 后向平滑
    T = len(frames)
    x_smooth = [None] * T
    P_smooth = [None] * T
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]
    for t in range(T - 2, -1, -1):
        # 与 t 对应的预测是 t->t+1 的 x_pred[t], P_pred[t]
        Pt = P_filt[t]
        Ft = F_list[t]
        Ptp = P_pred[t]
        J = Pt @ Ft.T @ np.linalg.inv(Ptp)
        x_smooth[t] = x_filt[t] + J @ (x_smooth[t + 1] - x_pred[t])
        P_smooth[t] = Pt + J @ (P_smooth[t + 1] - Ptp) @ J.T
    # 生成输出
    H_img, W_img = (img_hw if img_hw else (1080, 1920))
    out = []
    for i, f in enumerate(frames):
        if frame_max is not None and f > frame_max:
            break
        xs, ys = float(x_smooth[i][0]), float(x_smooth[i][1])
        xs = max(0.0, min(W_img - 1.0, xs))
        ys = max(0.0, min(H_img - 1.0, ys))
        out.append((f, xs, ys))
    return out

def kalman_smooth_dense_tracks(tracks_dict, frame_max=None, img_hw=None):
    """对所有轨迹执行卡尔曼滤波+RTS平滑的致密化插值，提升精度并保证致密。"""
    if not tracks_dict:
        return {}
    smoothed = {}
    total_before = sum(len(v) for v in tracks_dict.values())
    total_after = 0
    for tid, pts in tracks_dict.items():
        smoothed_pts = _kalman_smooth_dense_single_track(pts, frame_max=frame_max, img_hw=img_hw)
        smoothed[tid] = smoothed_pts
        total_after += len(smoothed_pts)
    print(f"    面积过滤后致密插值(Kalman平滑): 总点数 {total_before} -> {total_after} (+{total_after-total_before})")
    return smoothed

def merge_and_filter(tracks_dict, frame_max=None, img_hw=None):
    """轨迹合并 + 连接 + (可选)过滤 + 插值 (受 frame_max 限制)"""
    print(f"    开始轨迹合并，输入轨迹数: {len(tracks_dict)}")
    merged_tracks = merge_similar_tracks(tracks_dict)
    print(f"    合并后轨迹数: {len(merged_tracks)}")
    connected_tracks = connect_broken_tracks(merged_tracks)
    print(f"    连接后轨迹数: {len(connected_tracks)}")
    if ENABLE_ADVANCED_PROCESSING:
        print("    启用高级处理：过滤孤立点和短轨迹")
        filtered_tracks = filter_short_and_isolated_tracks(connected_tracks)
        print(f"    过滤后轨迹数: {len(filtered_tracks)}")
    else:
        print("    基础处理模式：保留所有合并后的轨迹")
        filtered_tracks = connected_tracks
    final_tracks = interpolate_final_tracks_loose(filtered_tracks, frame_max=frame_max, img_hw=img_hw)
    # 插值后再一次裁剪防止超帧
    if frame_max is not None:
        clipped = {}
        removed = 0
        for tid, pts in final_tracks.items():
            keep = [p for p in pts if p[0] <= frame_max]
            removed += (len(pts) - len(keep))
            if keep:
                clipped[tid] = keep
        if removed:
            print(f"    插值后裁剪移除 {removed} 个超出帧号点")
        final_tracks = clipped
    return final_tracks

# -------------------- 后处理 --------------------

def read_shifts(csv_path):
    dx,dy=[],[]
    with open(csv_path) as f:
        next(f)
        for r in csv.reader(f):
            dx.append(float(r[3])); dy.append(float(r[4]))
    return list(zip(dx,dy))

def read_metrics(metrics_file):
    """读取metrics文件，返回字典格式的得分信息"""
    metrics_dict = {}
    try:
        with open(metrics_file, 'r') as f:
            lines = f.readlines()
            for line in lines[1:]:  # 跳过header
                parts = line.strip().split()
                if len(parts) >= 6:
                    seq_name = parts[0]
                    precision = float(parts[1])
                    recall = float(parts[2])
                    f1 = float(parts[3])
                    # GT相关指标已移除，因为没有真值
                    metrics_dict[seq_name] = {
                        'precision': precision,
                        'recall': recall,
                        'f1': f1
                    }
    except FileNotFoundError:
        print(f"  [warn] metrics file {metrics_file} not found")
    except Exception as e:
        print(f"  [warn] error reading metrics file: {e}")
    
    return metrics_dict

def create_metrics_panel(metrics_info, H, W):
    """创建得分信息面板"""
    if metrics_info is None:
        # 如果没有得分信息，创建空白面板
        panel = np.full((H, W, 3), 240, dtype=np.uint8)  # 浅灰色背景
        return panel
    
    # 创建面板
    panel = np.full((H, W, 3), 240, dtype=np.uint8)  # 浅灰色背景
    
    # 设置字体参数
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1
    color = (0, 0, 0)  # 黑色文字
    
    # 计算文字位置
    y_start = 40
    line_height = 30
    
    # 标题
    cv2.putText(panel, "Metrics", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height * 1.5
    
    # 各项指标
    cv2.putText(panel, f"Precision: {metrics_info['precision']:.4f}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    
    cv2.putText(panel, f"Recall: {metrics_info['recall']:.4f}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    
    cv2.putText(panel, f"F1: {metrics_info['f1']:.4f}", (20, int(y_start)), font, font_scale, color, thickness)
    y_start += line_height
    
    # GT相关指标显示已移除，因为没有真值
    
    return panel


def process_sequence(seq_name,dataset_root,pred_root,out_root,csv_root=None,metrics_file=None):
    print(f"\n=== {seq_name} ===")
    # 为了保证每个序列的轨迹 ID 都从 1 开始，重置 Track 全局计数器
    Track._count = 1
    seq_img_dir=Path(dataset_root)/seq_name/'img'
    seq_pred_dir=Path(pred_root)/seq_name
    
    print(f"  Image directory: {seq_img_dir}")
    print(f"  Prediction directory: {seq_pred_dir}")
    print(f"  Image directory exists: {seq_img_dir.exists()}")
    print(f"  Prediction directory exists: {seq_pred_dir.exists()}")
    
    # 读取metrics信息
    metrics_dict = {}
    if metrics_file and Path(metrics_file).exists():
        metrics_dict = read_metrics(metrics_file)
    metrics_info = metrics_dict.get(seq_name, None)

    pred_files = sorted(seq_pred_dir.glob('*.png'))
    print(f"  Found {len(pred_files)} prediction files")
    if not pred_files:
        print('  [skip] no prediction masks');return

    # 记录实际的帧数范围
    actual_frame_count = len(pred_files)
    actual_min_frame = 1
    actual_max_frame = actual_frame_count
    print(f"  实际帧范围: {actual_min_frame} - {actual_max_frame} (共{actual_frame_count}帧)")

    # 改进的图像文件查找逻辑
    img_files = []
    
    # 尝试多种文件格式和命名方式
    for ext in ['.bmp', '.jpg', '.jpeg', '.png']:
        pattern_files = sorted(seq_img_dir.glob(f'*{ext}'))
        if pattern_files:
            img_files = pattern_files
            print(f"  找到 {len(img_files)} 个{ext}格式的图像文件")
            break
    
    if not img_files:
        print(f'  [skip] no images found in {seq_img_dir}')
        if seq_img_dir.exists():
            all_files = list(seq_img_dir.iterdir())
            print(f"  目录中的所有文件: {[f.name for f in all_files[:10]]}")  # 显示前10个文件
        return
        
    print(f"  使用 {len(img_files)} 张图像，第一张: {img_files[0].name}")
    H,W=cv2.imread(str(img_files[0])).shape[:2]

    mot=MOT(); tracks_dict={}

    # 移除CSV抖动复原逻辑
    shifts=None

    for idx,pred_p in enumerate(pred_files,1):
        mask=cv2.imread(str(pred_p),cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f'  [warn] missing {pred_p.name}, skip frame'); continue
        _,binm=cv2.threshold(mask,BIN_THR,255,cv2.THRESH_BINARY)
        dets=detect_centroids(binm)
        mot.step(idx,dets)
    # collect histories
    for t in mot.tracks:
        tracks_dict[t.id]=t.history.copy()

    # merge & filter
    final_tracks = merge_and_filter(tracks_dict, frame_max=actual_max_frame, img_hw=(H,W))
    print(f"  tracks after post: {len(final_tracks)}")

    # 额外的孤立轨迹过滤（仅在启用高级处理时）
    if ENABLE_ADVANCED_PROCESSING:
        final_tracks = filter_isolated_tracks(final_tracks)
        print(f"  tracks after isolation filter: {len(final_tracks)}")
    else:
        print("  跳过孤立轨迹过滤（最大保留模式）")

    # -------- 最终长度过滤 --------
    before_cnt = len(final_tracks)
    final_tracks = {tid: pts for tid, pts in final_tracks.items() if len(pts) >= FINAL_MIN_LEN}
    if before_cnt != len(final_tracks):
        print(f"  tracks after FINAL_MIN_LEN={FINAL_MIN_LEN}: {len(final_tracks)} (removed {before_cnt-len(final_tracks)})")
    else:
        print("  无极短轨迹需要过滤")


    # -------- 最终面积过滤 --------
    if FINAL_AREA is not None:
        before_area_cnt = len(final_tracks)
        area_filtered_tracks = {}
        removed_by_area = 0
        for tid, pts in final_tracks.items():
            if not pts:
                continue
            xs = [p[1] for p in pts]
            ys = [p[2] for p in pts]
            bbox_w = (max(xs) - min(xs)) if len(xs) > 1 else 0.0
            bbox_h = (max(ys) - min(ys)) if len(ys) > 1 else 0.0
            bbox_area = bbox_w * bbox_h
            if bbox_area >= FINAL_AREA:
                area_filtered_tracks[tid] = pts
            else:
                removed_by_area += 1
        final_tracks = area_filtered_tracks
        if before_area_cnt != len(final_tracks):
            print(f"  tracks after FINAL_AREA={FINAL_AREA}: {len(final_tracks)} (removed {removed_by_area})")
        else:
            print("  无需面积过滤")
    
    # -------- 面积过滤后再做致密插值（尽量保证每帧都有点） --------
    if final_tracks:
        # 使用基于常速度模型的卡尔曼滤波+RTS平滑做致密插值，提升精度
        final_tracks = kalman_smooth_dense_tracks(final_tracks, frame_max=actual_max_frame, img_hw=(H, W))
    
    # -------- 过滤超出帧范围的轨迹点 --------
    filtered_final_tracks = {}
    total_removed_points = 0
    
    for tid, pts in final_tracks.items():
        valid_pts = []
        for f, x, y in pts:
            if actual_min_frame <= f <= actual_max_frame:
                valid_pts.append((f, x, y))
            else:
                total_removed_points += 1
        
        if valid_pts:  # 只保留有有效点的轨迹
            filtered_final_tracks[tid] = valid_pts
    
    final_tracks = filtered_final_tracks
    if total_removed_points > 0:
        print(f"  移除了 {total_removed_points} 个超出帧范围的轨迹点")
    
    print(f"  最终轨迹数: {len(final_tracks)}")

    # build frame_dict (不再应用shift)
    frame_dict={}
    for tid,pts in final_tracks.items():
        for f,x,y in pts:
            frame_dict.setdefault(f,[]).append((tid,x,y))

    # 验证frame_dict的帧范围
    if frame_dict:
        dict_min_f, dict_max_f = min(frame_dict), max(frame_dict)
        print(f"  frame_dict范围: {dict_min_f} - {dict_max_f}")
        
        # 确保不超出实际帧范围
        dict_min_f = max(dict_min_f, actual_min_frame)
        dict_max_f = min(dict_max_f, actual_max_frame)
        print(f"  限制后范围: {dict_min_f} - {dict_max_f}")
    else:
        dict_min_f = dict_max_f = actual_min_frame

    # write txt - 不再应用shift
    (out_root/'txt').mkdir(exist_ok=True,parents=True)
    txt_path=out_root/'txt'/f'{seq_name}.txt'
    with open(txt_path,'w') as fw:
        # 使用实际帧范围，而不是轨迹中的最大范围
        for f in range(actual_min_frame, actual_max_frame + 1):
            items=frame_dict.get(f,[])
            line=f"{f:05d}   {len(items)}"
            for tid,x,y in sorted(items,key=lambda z:z[0]):
                line+=f"   {tid} {y:.4f} {x:.4f}"
            fw.write(line+"\n")
    
    # 统计输出信息
    total_output_lines = actual_max_frame - actual_min_frame + 1
    non_empty_lines = len(frame_dict)
    print(f"  txt saved: {txt_path.name} (共{total_output_lines}行, 其中{non_empty_lines}行有轨迹点)")

    # save masks per frame - 不再应用shift
    mask_dir=out_root/'mask'/seq_name; mask_dir.mkdir(parents=True,exist_ok=True)
    for f in sorted(frame_dict):
        canvas=np.zeros((H,W),np.uint8)
        for tid,x,y in frame_dict[f]:
            cx,cy=int(round(x)),int(round(y))
            # 确保轨迹ID在有效范围内
            mask_id = (tid % 254) + 1  # 避免使用255，保留给特殊用途
            for dy in range(-1,2):
                for dx in range(-1,2):
                    yy,xx=cy+dy,cx+dx
                    if 0<=yy<H and 0<=xx<W:
                        canvas[yy,xx]=mask_id
        cv2.imwrite(str(mask_dir/f'{f:05d}.png'),canvas)
    print("  masks saved")

    # -------- build comparison image --------
    ori=cv2.imread(str(img_files[0]))
    trk_id_map=np.zeros((H,W),np.int32)
    det_canvas=np.zeros_like(ori)
    # accumulate Track + Detect - 不再应用shift
    for f in sorted(frame_dict):
        # track (mark 3×3)
        for tid,x,y in frame_dict[f]:
            cx,cy=int(round(x)),int(round(y))
            for dy in range(-1,2):
                for dx in range(-1,2):
                    yy,xx=cy+dy,cx+dx
                    if 0<=yy<H and 0<=xx<W:
                        trk_id_map[yy,xx]=tid
    # detect - 不再应用shift
    for idx,pmp in enumerate(pred_files,1):
        m=cv2.imread(str(pmp),cv2.IMREAD_GRAYSCALE)
        if m is None:
            print(f"  [warn] failed to read {pmp.name}"); continue
        _,b=cv2.threshold(m,BIN_THR,255,cv2.THRESH_BINARY)
        det_canvas[b>0]=(0,0,255)

    # convert id map to color image
    tr_color=np.zeros_like(ori)
    for tid in np.unique(trk_id_map):
        if tid==0:continue
        tr_color[trk_id_map==tid]=get_color(int(tid))

    # assemble
    gap=np.full((H,4,3),255,np.uint8)
    
    # 创建metrics面板
    metrics_panel_width = 200  # 设置面板宽度
    metrics_panel = create_metrics_panel(metrics_info, H, metrics_panel_width)
    
    # 拼接图像：原图 | Track | Detect | Metrics (移除GT)
    concat=cv2.hconcat([ori,gap,tr_color,gap,det_canvas,gap,metrics_panel])
    compare_dir=out_root/'compare'; compare_dir.mkdir(exist_ok=True,parents=True)
    cv2.imwrite(str(compare_dir/f'{seq_name}.png'),concat)
    print(f"  compare image saved: {seq_name}.png")

    # -------- optional progressive video --------
    if args.make_video:
        video_dir = out_root/'video'; video_dir.mkdir(exist_ok=True, parents=True)

        # 尝试多种编码器和格式，优先使用兼容性更好的
        codecs_to_try = [
            ('mp4v', cv2.VideoWriter_fourcc(*'mp4v'), '.mp4'),  # 最兼容的mp4编码器
            ('XVID', cv2.VideoWriter_fourcc(*'XVID'), '.avi'),  # 备选：avi格式
            ('MJPG', cv2.VideoWriter_fourcc(*'MJPG'), '.avi'),  # 备选：Motion JPEG
        ]

        # ensure even dimensions for encoder (3 panels + 2 gaps + metrics panel, 移除GT)
        metrics_panel_width = 200
        h_even = H//2*2; w_even = ((3*W + 2*gap.shape[1] + metrics_panel_width)//2)*2

        # 限制视频尺寸，避免超宽视频导致播放问题
        max_width = 2048  # 降低到2K宽度限制，提高兼容性
        original_w, original_h = w_even, h_even

        if w_even > max_width:
            scale = max_width / w_even
            w_even = max_width
            h_even = int(h_even * scale // 2) * 2  # 保持偶数
            print(f"  视频尺寸过大，从 {original_w}x{original_h} 缩放至: {w_even}x{h_even}")

        print(f"  最终视频尺寸: {w_even}x{h_even}")

        writer = None
        vid_path = None

        for codec_name, fourcc, ext in codecs_to_try:
            vid_path = video_dir / f'{seq_name}{ext}'
            writer = cv2.VideoWriter(str(vid_path), fourcc, args.fps, (w_even, h_even))
            if writer.isOpened():
                print(f"  使用编码器: {codec_name}, 格式: {ext}")
                break
            else:
                writer.release()
                writer = None

        if writer is None or not writer.isOpened():
            print(f" 有编码器都不可用，跳过视频生成")
            return

        progressive_map = np.zeros_like(trk_id_map)      # track accumulation
        progressive_det = np.zeros_like(trk_id_map, dtype=np.uint8)  # detection accumulation (binary)

        # precompute detection binary masks list for quick access
        det_binary_list=[]
        for idx_p, p in enumerate(pred_files, 1):
            m=cv2.imread(str(p),cv2.IMREAD_GRAYSCALE)
            if m is None:
                det_binary_list.append(None); continue
            _,b=cv2.threshold(m,BIN_THR,255,cv2.THRESH_BINARY)
            # apply jitter shift if enabled
            if shifts and (idx_p-1) < len(shifts):
                dx_shift,dy_shift = shifts[idx_p-1]
                if dx_shift!=0 or dy_shift!=0:
                    M = np.float32([[1,0,dx_shift],[0,1,dy_shift]])
                    b = cv2.warpAffine(b, M, (W, H), borderValue=0)
            det_binary_list.append(b)
        for idx, img_p in enumerate(img_files, 1):
            ori = cv2.imread(str(img_p))
            # accumulate TRACK
            if idx in frame_dict:
                for tid,x,y in frame_dict[idx]:
                    dx_shift=dy_shift=0
                    if shifts and (idx-1)<len(shifts):
                        dx_shift,dy_shift=shifts[idx-1]
                    cx,cy=int(round(x+dx_shift)),int(round(y+dy_shift))
                    for dy in range(-1,2):
                        for dx in range(-1,2):
                            yy,xx=cy+dy,cx+dx
                            if 0<=yy<H and 0<=xx<W:
                                progressive_map[yy,xx]=tid

            # GT累积已移除，因为没有真值

            # build colored track image
            prog_color=np.zeros_like(ori)
            for tid in np.unique(progressive_map):
                if tid==0:continue
                prog_color[progressive_map==tid]=get_color(int(tid))

            # accumulate DETECTION
            if idx-1 < len(det_binary_list) and det_binary_list[idx-1] is not None:
                progressive_det = cv2.bitwise_or(progressive_det, det_binary_list[idx-1])

            det_color = np.zeros_like(ori)
            det_color[progressive_det>0]=(0,0,255)

            # GT颜色图像生成已移除，因为没有真值

            # 创建metrics面板
            metrics_panel = create_metrics_panel(metrics_info, H, metrics_panel_width)
            
            frame = cv2.hconcat([ori, gap, prog_color, gap, det_color, gap, metrics_panel])

            # 如果需要缩放，先缩放再写入
            if frame.shape[1] != w_even or frame.shape[0] != h_even:
                frame = cv2.resize(frame, (w_even, h_even), interpolation=cv2.INTER_LINEAR)

            # 确保帧数据格式正确
            if frame.shape[:2] == (h_even, w_even):
                # 确保数据类型和内存连续性
                frame = np.ascontiguousarray(frame.astype(np.uint8))

                # 写入帧（忽略返回值，因为OpenCV的write()返回值不可靠）
                writer.write(frame)

                # 每100帧显示一次进度
                if idx % 100 == 0:
                    print(f"  处理进度: {idx}/{len(img_files)}")
            else:
                print(f"  第{idx}帧尺寸不匹配: {frame.shape} vs ({h_even}, {w_even})")

        writer.release()

        # 验证生成的视频
        if vid_path.exists():
            file_size = vid_path.stat().st_size / (1024 * 1024)  # MB
            print(f"  video saved: {vid_path.name} ({file_size:.2f} MB)")

            cap = cv2.VideoCapture(str(vid_path))
            if cap.isOpened():
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                duration = frame_count / fps if fps > 0 else 0

                print(f"  视频验证: {frame_count}帧, {w_even}x{h_even}, {fps:.1f}fps, {duration:.1f}s")

                # 测试读取第一帧
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"  视频可正常播放")
                else:
                    print(f"  视频可能存在播放问题")

                cap.release()
            else:
                print(f" 生成的视频无法打开")
        else:
            print(f" 视频文件未生成")

# -------------------- Main --------------------
if __name__=='__main__':
    ap=argparse.ArgumentParser("Full pipeline tracking + post + draw")
    ap.add_argument('--dataset_root',default='../datasets/SatVideoIRSDT/test_aligned',help='Dataset root containing <seq>/{img,mask} (supports .jpg, .png, .bmp)')
    ap.add_argument('--pred_root',default='../log/sem_seg/best_SatVideoIRSDT640__2025-08-12_17-07__BCEFocalSoftIoU_DeepPro-Plus_DataL40/visual',help='Segmentation prediction visual root (<seq>/*.png)')
    ap.add_argument('--out',default='../output/640track_and_merge',help='Output root dir')
    # 移除CSV相关参数
    ap.add_argument('--make_video',default=False, action='store_true',help='Save progressive trajectory video')
    ap.add_argument('--fps',type=int,default=5,help='FPS for output video')
    ap.add_argument('--metrics_file',type=str,default='',help='Metrics file path')
    args=ap.parse_args()

    out_root=Path(args.out); out_root.mkdir(parents=True,exist_ok=True)
    
    print(f"Dataset root: {args.dataset_root}")
    print(f"Dataset root exists: {Path(args.dataset_root).exists()}")

    seqs=sorted([p.name for p in Path(args.dataset_root).iterdir() if p.is_dir() and (p.name.isdigit() or p.name.startswith('0'))])
    print(f"Found sequences: {seqs}")
    
    if not seqs:
        print(f"No sequences found! Checking directory contents...")
        if Path(args.dataset_root).exists():
            all_dirs = [p.name for p in Path(args.dataset_root).iterdir() if p.is_dir()]
            print(f"All directories in dataset_root: {all_dirs}")
        
    for seq in seqs:
        process_sequence(seq,args.dataset_root,args.pred_root,out_root,
                         csv_root=None,
                         metrics_file=args.metrics_file)
    print('\nAll done!')