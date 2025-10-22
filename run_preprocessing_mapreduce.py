import subprocess
import os
import glob
from collections import defaultdict

print("QUẢN LÝ SƠ CHẾ: 🎬 Bắt đầu dây chuyền tiền xử lý!")

# --- CẤU HÌNH ---
# Liệt kê tất cả các bộ dữ liệu và category tương ứng
# Bạn có thể bật/tắt các bộ dữ liệu bằng cách comment/uncomment
DATASETS = {
    # "mvtec": {
    #     "path": "./data/mvtec",
    #     "categories": ["bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather", "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper"],
    #     "ext": "png",
    #     "mask_path": "./masks/mvtec"
    # },
    # "visa": {
    #     "path": "./data/VisA_pytorch/1cls",
    #     "categories": ["candle", "capsules", "chewinggum", "cashew", "fryum", "pipe_fryum", "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4"],
    #     "ext": "JPG",
    #     "mask_path": "./masks/VisA_pytorch/1cls"
    # },
    "mvtec_loco": {
        "path": "./data/mvtec_loco_caption",
        "categories": ['breakfast_box', 'juice_bottle', 'pushpins', 'screw_bag', 'splicing_connectors'],
        "ext": "png",
        "mask_path": "./masks/mvtec_loco_caption"
    }
}

MAX_WORKERS = 2  # Giới hạn số worker chạy cùng lúc để tránh quá tải bộ nhớ

# --- THU THẬP TẤT CẢ CÔNG VIỆC ---
all_tasks = []
print("QUẢN LÝ SƠ CHẾ: Đang kiểm kê tất cả các nguyên liệu cần sơ chế...")
for ds_name, ds_info in DATASETS.items():
    mask_path = ds_info["mask_path"]
    os.makedirs(mask_path, exist_ok=True)
    
    for category in ds_info["categories"]:
        # Tìm tất cả ảnh trong cả thư mục train và test
        train_images = glob.glob(f"{ds_info['path']}/{category}/train/**/*." + ds_info['ext'], recursive=True)
        test_images = glob.glob(f"{ds_info['path']}/{category}/test/**/*." + ds_info['ext'], recursive=True)
        all_images = train_images + test_images
        
        if all_images:
            task = {
                "category": category,
                "image_paths": all_images,
                "mask_path": mask_path
            }
            all_tasks.append(task)
            print(f"  - Đã tìm thấy {len(all_images)} ảnh cho món '{category}'")

# --- GIAI ĐOẠN MAP ---
print(f"\nQUẢN LÝ SƠ CHẾ: 🚀 Bắt đầu giao việc cho {MAX_WORKERS} dây chuyền song song!")
running_processes = []
for task in all_tasks:
    if len(running_processes) >= MAX_WORKERS:
        p = running_processes.pop(0)
        p.wait()

    # Xây dựng câu lệnh
    # Bọc các đường dẫn ảnh trong dấu nháy để xử lý tên file có dấu cách
    image_paths_str = " ".join([f'"{p}"' for p in task["image_paths"]])
    command = f'python create_mask_worker.py --category "{task["category"]}" --mask_path "{task["mask_path"]}" --image_paths {image_paths_str}'
    
    print(f"QUẢN LÝ: Giao việc xử lý category '{task['category']}'...")
    process = subprocess.Popen(command, shell=True)
    running_processes.append(process)

# Đợi các worker cuối cùng hoàn thành
for p in running_processes:
    p.wait()

print("\nQUẢN LÝ SƠ CHẾ: ✅ Đã hoàn thành việc tạo tất cả các mặt nạ!")