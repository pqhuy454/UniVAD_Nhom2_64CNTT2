import argparse
import os
import yaml
import torch
import sys

# "Tấm bản đồ" cho Phụ Bếp - Vẫn giữ lại để đảm bảo ổn định
current_working_directory = os.getcwd() 
sys.path.append(current_working_directory)

# ===================================================================
# ===================================================================
from models.component_segmentaion import grounding_segmentation

def read_config(config_path):
    with open(config_path, "r") as f:
        return yaml.load(f, Loader=yaml.SafeLoader)

def process_single_category(image_paths, category, mask_base_path):
    print(f"WORKER: 🚀 Bắt đầu xử lý category: {category}...")
    
    config_path = f"./configs/class_histogram/{category}.yaml"
    if not os.path.exists(config_path):
        print(f"WORKER: ❌ Không tìm thấy file config cho {category} tại {config_path}. Bỏ qua.")
        return
    config = read_config(config_path)

    save_path = os.path.join(mask_base_path, category)
    os.makedirs(save_path, exist_ok=True)
    
    try:
        grounding_segmentation(image_paths, save_path, config["grounding_config"])
        print(f"WORKER: ✅ Đã xử lý xong category: {category}")
    except Exception as e:
        print(f"WORKER: ❌ Lỗi khi xử lý category {category}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Worker để tạo mặt nạ cho một category.")
    parser.add_argument("--category", required=True)
    parser.add_argument("--image_paths", nargs='+')
    parser.add_argument("--mask_path", required=True)
    args = parser.parse_args()
    process_single_category(args.image_paths, args.category, args.mask_path)