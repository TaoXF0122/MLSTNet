import os
import shutil
#
# 设置路径
# folder_A = '/media/a1/DataA/sensei/图片/'
# folder_B = '/media/a1/DataA/sensei/mask2/'
# folder_C = '/media/a1/DataA/DAUB/VIVIM/TrainRS/'
#
# # 获取文件夹A和B中的子文件夹名称
# subfolders = os.listdir(folder_A)
#
# for name in subfolders:
#     subfolder_A_path = os.path.join(folder_A, name)
#     subfolder_B_path = os.path.join(folder_B, name)
#
#     if os.path.isdir(subfolder_A_path) and os.path.isdir(subfolder_B_path):
#         # 创建C中对应的子文件夹
#         target_subfolder = os.path.join(folder_C, name)
#         os.makedirs(target_subfolder, exist_ok=True)
#
#         # 复制A中的内容到C/name/Frame
#         target_frame_path = os.path.join(target_subfolder, 'Frame')
#         if os.path.exists(target_frame_path):
#             shutil.rmtree(target_frame_path)
#         shutil.copytree(subfolder_A_path, target_frame_path)
#
#         # 复制B中的内容到C/name/GT
#         target_gt_path = os.path.join(target_subfolder, 'GT')
#         if os.path.exists(target_gt_path):
#             shutil.rmtree(target_gt_path)
#         shutil.copytree(subfolder_B_path, target_gt_path)
#
# print("复制完成。")

# import os
#
# # 设置大文件夹路径
# parent_folder = '/media/a1/DataA/sensei/图片/'
#
# # 遍历大文件夹中的每个子文件夹
# for subfolder_name in os.listdir(parent_folder):
#     subfolder_path = os.path.join(parent_folder, subfolder_name)
#
#     # 确保是文件夹
#     if os.path.isdir(subfolder_path):
#         # 获取该子文件夹中的所有png文件
#         png_files = [f for f in os.listdir(subfolder_path) if f.endswith('.png')]
#
#         # 对图片按顺序排序
#         png_files.sort()
#
#         # 按顺序重新命名图片
#         for idx, old_filename in enumerate(png_files):
#             # 构造新的文件名，按六位数字格式命名
#             new_filename = f"{idx + 1:06d}.png"
#             old_filepath = os.path.join(subfolder_path, old_filename)
#             new_filepath = os.path.join(subfolder_path, new_filename)
#
#             # 重命名文件
#             os.rename(old_filepath, new_filepath)
#
# print("重命名完成。")

# import os
# import math
#
# # 设置包含多个 txt 文件的文件夹路径
# folder_path = '/media/a1/DataA/sensei/coord/57/'
#
#
# def parse_line(line):
#     # 自动判断分隔符为空格或逗号
#     parts = line.strip().replace(',', ' ').split()
#     return list(map(float, parts[1:3]))
#
#
# def euclidean_distance(p1, p2):
#     return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))
#
#
# # 初始化全局最小距离为正无穷
# global_min_distance = float('inf')
# min_file = None
# # 遍历文件夹中所有txt文件
# for filename in os.listdir(folder_path):
#     if filename.endswith('.txt'):
#         file_path = os.path.join(folder_path, filename)
#
#         # 读取所有坐标
#         with open(file_path, 'r') as f:
#             points = [parse_line(line) for line in f if line.strip()]
#
#         # 计算当前文件中的最小距离
#         for i in range(len(points)):
#             for j in range(i + 1, len(points)):
#                 dist = euclidean_distance(points[i], points[j])
#                 if dist < global_min_distance:
#                     global_min_distance = dist
#                     min_file=filename
#
# # 输出最终最小距离
# print(f"所有txt文件中的最小欧氏距离为: {global_min_distance:.6f}")
# print(f"所有txt文件中的最小欧氏距离为: {min_file}")

import os
import math

# 文件夹路径
folder_path = '/media/a1/DataA/sensei/coord/47/'

# 获取所有txt文件，并按文件名排序
txt_files = sorted([f for f in os.listdir(folder_path) if f.endswith('.txt')])

# 距离总和与计数器（编号1到4）
distance_sum = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
count = {1: 0, 2: 0, 3: 0, 4: 0}

def parse_line(line):
    parts = line.strip().split()
    return int(parts[0]), float(parts[1]), float(parts[2])

def euclidean_distance(x1, y1, x2, y2):
    return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

# 遍历相邻txt文件对
for i in range(len(txt_files) - 1):
    file1 = os.path.join(folder_path, txt_files[i])
    file2 = os.path.join(folder_path, txt_files[i + 1])

    with open(file1, 'r') as f1, open(file2, 'r') as f2:
        lines1 = [parse_line(line) for line in f1 if line.strip()]
        lines2 = [parse_line(line) for line in f2 if line.strip()]

        # 编号 → 坐标映射
        coords1 = {num: (x, y) for num, x, y in lines1}
        coords2 = {num: (x, y) for num, x, y in lines2}

        # 遍历编号 1~4
        for num in range(1, 5):
            if num in coords1 and num in coords2:
                x1, y1 = coords1[num]
                x2, y2 = coords2[num]
                dist = euclidean_distance(x1, y1, x2, y2)
                distance_sum[num] += dist
                count[num] += 1
            # 如果缺少编号，自动跳过该对

# 输出结果
print("编号对应的平均欧氏距离：")
for num in range(1, 5):
    if count[num] > 0:
        avg = distance_sum[num] / count[num]
        print(f"编号 {num}: 平均距离 = {avg:.6f} （参与计算的次数: {count[num]}）")
    else:
        print(f"编号 {num}: 无有效数据可计算")
