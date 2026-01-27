import sys
import cv2
import json
import math
import argparse
import calendar
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from typing import List, Tuple, Optional
from datetime import datetime, date, timedelta, time


INDIR = Path(r"C:\Users\Egor\My projects\detect-date\data\Photoes 25.01-20260125T151623Z-1-001\test")
OUTDIR_IMAGE = Path(r"C:\Users\Egor\My projects\detect-date\out_dir\image")
OUTDIR_JSON = Path(r"C:\Users\Egor\My projects\detect-date\out_dir\json")
YOLO_PATH = Path(r"C:\Users\Egor\My projects\detect-date\weight\best (9).pt")

CONF = 0.3
IOU = 0.3
SAVE_DETECTION = True


VALID_EXTS = {'.jpg', '.jpeg', '.png'}


def get_image_paths(indir: Path) -> List[Path]:
    return [p for p in indir.rglob('*') if p.suffix.lower() in VALID_EXTS and p.is_file()]

def parse_args():
    p = argparse.ArgumentParser(description="Batch detect + save annotated images and results")
    p.add_argument('--indir', required=True, help='Папка с изображениями (будут обработаны рекурсивно)')
    p.add_argument('--outdir_image', required=True, help='Папка для сохранения разметки')
    p.add_argument('--outdir_json', required=True, help='Папка для сохранения результатов')
    p.add_argument('--save_detection', type=bool, default=True, help='Сохранить результаты разметки (True/False)')    
    p.add_argument('--yolo', default=r"weight\best.pt", help='Путь до .pt модели YOLO (Ultralytics)')
    p.add_argument('--conf', type=float, default=0.3, help='conf для предсказаний YOLO (default 0.3)')
    p.add_argument('--iou', type=float, default=0.3, help='IOU для предсказаний YOLO (default 0.3)')

    return p.parse_args()

def detection_date(images_dir: Path, out_dir_image: Path, out_dir_json: Path, yolo_model: YOLO, iou: float=0.3, conf: float=0.4):
    image_paths = get_image_paths(images_dir)
    
    print(f"Обработка {len(image_paths)} файлов...")
    for img_path in image_paths:
        print(img_path.name)
        results = yolo_model(img_path, conf=conf, iou=iou)

        result = results[0]
        result.show()
        numbers_inf = [] # [0] - center, int, (x, y); [1] - line, bool, True - верхняя, False - нижняя
        centers = []
        for i, box in enumerate(result.boxes):
            x1, y1, x2, y2 = [float(x) for x in box.xyxy[0].tolist()]  # [x1,y1,x2,y2]
            center_x = (x1 + x2)//2
            center_y = (y1 + y2)//2
            centers.append((center_x, center_y, int(box.cls[0]), i))

        idx_min = -1
        minim = 10**6
        centers = sorted(centers, key=lambda x: x[1])
        main_x, main_y, main_cls_name, id_main = centers[0]
        for i in range(1, len(centers)):
            x, y, cls_name, id_box = centers[i]
            distance = ((main_x - x) ** 2 + (main_y - y) ** 2) ** 0.5
            if distance < minim:
                minim = distance
                idx_min = i

        x1, y1 = main_x, main_y
        x2, y2, second_cls_name = centers[idx_min][0], centers[idx_min][1], centers[idx_min][2]

        distance_for_line = 0
        distances = []
        print(main_cls_name, second_cls_name)
        for i in range(len(centers)):
            x0, y0, class_name, id_number = centers[i]
            numerator = abs((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1))
            denominator = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

            if denominator != 0:
                distance_for_line = numerator / denominator
            else:
                distance_for_line = 0
            
            if distance_for_line < 35:
                distances.append((distance_for_line, id_number))

        if len(distances) < 6:
            print("ОШИБКА. ПРОПУСТИЛИ ЦИФРУ")
            continue
        id_numbers = [item[1] for item in sorted(distances)[:6]]
        up_line = []
        down_line = []
        for i, box in enumerate(result.boxes):
            x1_, y1_, x2_, y2_ = [float(x) for x in box.xyxy[0].tolist()]  # [x1,y1,x2,y2]
            center_x = (x1_ + x2_)//2
            center_y = (y1_ + y2_)//2
            print(center_x, center_y, int(box.cls[0]))
            if i in id_numbers:
                up_line.append((center_x, int(box.cls[0])))
            else:
                down_line.append((center_x, int(box.cls[0])))

        up_line = sorted(up_line, key=lambda x: x[0])
        down_line = sorted(down_line, key=lambda x: x[0])
        print(up_line)
        print(down_line)

        if (len(down_line) > 7 or len(down_line) <= 5):
            print("ОШИБКА детекции нижней строки", len(up_line), len(down_line))
            continue

        try:
            day_1 = str(up_line[0][1]) + str(up_line[1][1])
            day_2 = str(up_line[2][1]) + str(up_line[3][1])
            day_3 = str(up_line[4][1]) + str(up_line[5][1])

            month_1 = str(down_line[0][1]) + str(down_line[1][1])
            year_1 = str(down_line[2][1]) + str(down_line[3][1])
            number_shipment = 0
            if len(down_line) == 6:
                number_shipment = str(down_line[4][1]) + str(down_line[5][1])
            elif len(down_line) == 7:
                number_shipment = str(down_line[4][1]) + str(down_line[5][1]) + str(down_line[6][1])


            date_str = day_1 + '.' + month_1 + '.' + year_1
            print(day_1, day_2, day_3)
            print(month_1, year_1)
            date_1 = datetime.strptime(date_str, "%d.%m.%y")
            days_in_current_month = calendar.monthrange(date_1.year, date_1.month)[1]
            date_2 = date_1 + timedelta(days=3)
            date_3 = date_2 + timedelta(days=5)
            data = {
                "cooked": date_1.strftime("%d.%m.%y"),
                "defrost": date_2.strftime("%d.%m.%y"), 
                "write-off": date_3.strftime("%d.%m.%y")
            }

            
            out_dir_json.mkdir(parents=True, exist_ok=True)
            output_path_json = OUTDIR_JSON / f"{img_path.stem}.json"
            with open(output_path_json, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            annotated_frame = result.plot()
            out_dir_image.mkdir(parents=True, exist_ok=True)

            output_path = out_dir_image / img_path.name
            cv2.imwrite(output_path, annotated_frame)

        except ValueError as e:
            print(f"  Ошибка обработки даты: {e}")
            continue

def main():
    args = parse_args()
    indir = Path(args.indir)
    outdir_img = Path(args.outdir_image)
    outdir_json = Path(args.outdir_json)
    save_detection = args.save_detection
    yolo_path = args.yolo
    conf_arg = args.conf
    iou_arg = args.iou 
    
    print(indir)
    model = YOLO(yolo_path)
    detection_date(indir, outdir_img, outdir_json, model)

if __name__ == "__main__":
    main()

#model = YOLO(YOLO_PATH)
#detection_date(INDIR, OUTDIR_IMAGE, OUTDIR_JSON, model)
