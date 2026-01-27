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


def validate_date_components(day_digits, month_digits, year_digits):
    """Проверяет все компоненты даты с учётом високосных годов"""
    if not (day_digits.isdigit() and month_digits.isdigit() and year_digits.isdigit()):
        return False, "Компоненты должны состоять из цифр"
    
    try:
        day = int(day_digits)
        month = int(month_digits)
        year = int(year_digits) + 2000
    except ValueError:
        return False, "Неверный формат чисел"
    
    if not (1 <= month <= 12):
        return False, f"Невалидный месяц: {month}"
    
    current_year = datetime.now().year
    if not (2000 <= year <= current_year):
        return False, f"Невалидный год: {year} (допустимый диапазон: 1900-{current_year})"
    

    days_in_month = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    
    def is_leap_year(y):
        """Определяет, является ли год високосным"""
        return (y % 4 == 0 and y % 100 != 0) or (y % 400 == 0)
    
    if month == 2 and is_leap_year(year):
        max_days = 29
    else:
        max_days = days_in_month[month - 1]
    
    if not (1 <= day <= max_days):
        month_names = [
            "январе", "феврале", "марте", "апреле", "мае", "июне",
            "июле", "августе", "сентябре", "октябре", "ноябре", "декабре"
        ]
        month_name = month_names[month - 1]
        
        if month == 2 and is_leap_year(year):
            return False, f"В феврале {year} года (високосный) может быть только 1-29 дней"
        
        return False, f"В {month_name} может быть только 1-{max_days} дней"
    
    if month == 2 and day == 29 and not is_leap_year(year):
        return False, f"29 февраля может быть только в високосный год ({year} не високосный)"
    
    return True, f"Дата {day:02d}.{month:02d}.{year} валидна"

def compute_date(date_str: str, number_date):
    if number_date == 1:
        date_1 = datetime.strptime(date_str, "%d.%m.%y")
        date_2 = date_1 + timedelta(days=3)
        date_3 = date_2 + timedelta(days=5)
    elif number_date == 2:
        date_2 = datetime.strptime(date_str, "%d.%m.%y")
        date_1 = date_2 - timedelta(days=3)
        date_3 = date_2 + timedelta(days=5)
    elif number_date == 3:
        date_3 = datetime.strptime(date_str, "%d.%m.%y")
        date_2 = date_3 - timedelta(days=5)
        date_1 = date_2 - timedelta(days=3)


    data = {
        "cooked": date_1.strftime("%d.%m.%y"),
        "defrost": date_2.strftime("%d.%m.%y"), 
        "write-off": date_3.strftime("%d.%m.%y")
    }

    return data

def date_recognition(id_1, id_2, month, year, diff_numbers, up_line): # return result (true/false), next_step, data_str, message
    if len(up_line) > id_2 + 1:
        print(abs(up_line[id_1][0] - up_line[id_2][0]))
        if abs(up_line[id_1][0] - up_line[id_2][0]) < diff_numbers:
            day_1 = str(up_line[id_1][1]) + str(up_line[id_2][1])
            date_str = day_1 + '.' + month + '.' + year
            print(date_str)
            is_valid, message = validate_date_components(day_1, month, year)
            print("valid_message", message)
            if is_valid:
                return is_valid, 0, date_str, "Верно распознали дату"
            else:
                return False, 2, "-", "Неверно распознали дату"
        else:
            return False, 1,'-', "Цифры относятся к разным датам"
    return False, 1, '-', "Ошибка. Вышли за пределы массива"
    


def detection_date(images_dir: Path, out_dir_image: Path, out_dir_json: Path, yolo_model: YOLO, iou: float=0.3, conf: float=0.4):
    image_paths = get_image_paths(images_dir)
    
    print(f"Обработка {len(image_paths)} файлов...")
    for img_path in image_paths:
        results = yolo_model(img_path, conf=conf, iou=iou)

        result = results[0]
        image = result.plot()
        diff_number = image.shape[0] // 4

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
        for i in range(len(centers)):
            x0, y0, class_name, id_number = centers[i]
            numerator = abs((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1))
            denominator = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

            if denominator != 0:
                distance_for_line = numerator / denominator
            else:
                distance_for_line = 0
            
            if distance_for_line < 50:
                distances.append((distance_for_line, id_number))



        id_numbers = [item[1] for item in sorted(distances)]
        up_line = []
        down_line = []
        for i, box in enumerate(result.boxes):
            x1_, y1_, x2_, y2_ = [float(x) for x in box.xyxy[0].tolist()]  # [x1,y1,x2,y2]
            center_x = (x1_ + x2_)//2
            center_y = (y1_ + y2_)//2
            if i in id_numbers and len(up_line) < 6:
                up_line.append((center_x, int(box.cls[0]), center_y))
            else:
                down_line.append((center_x, int(box.cls[0]), center_y))
        


        up_line = sorted(up_line, key=lambda x: x[0])
        down_line = sorted(down_line, key=lambda x: x[0])

        if (len(down_line) > 7 or len(down_line) <= 5):
            print("ОШИБКА детекции нижней строки", len(up_line), len(down_line))
            continue
        if len(up_line) < 2:
            print("ОШИБКА детекции верхней строки", len(up_line), len(down_line))
            continue

        try:
            month = str(down_line[0][1]) + str(down_line[1][1])
            year = str(down_line[2][1]) + str(down_line[3][1])
            position = 0
            data = 0
            # Шаг 1. Проверяем первую дату
            is_date, step, date, message = date_recognition(position, position + 1, month, year, diff_number, up_line)
            print(message)
            if is_date:
                data = compute_date(date, 1)
            else:
                # Шаг 2. Проверяем вторую дату
                position += step
                print("ШАГ 2", position, up_line)
                is_date, step, date, message = date_recognition(position, position + 1, month, year, diff_number, up_line)
                print(message)
                if is_date:
                    data = compute_date(date, 2)
                else:
                    # Шаг 3. Проверяем трью дату
                    position += step
                    is_date, step, date, message = date_recognition(position, position + 1, month, year, diff_number, up_line)
                    print(message)
                    if is_date:
                        data = compute_date(date, 3)
                    else:
                        print("Не удалось распознать не одну из дат")
    
                

                
                

            start_point = (int(up_line[0][0]), int(up_line[0][2]))
            end_point = (int(up_line[1][0]), int(up_line[1][2]))
            print(start_point, end_point, up_line[0][0] - up_line[1][0])

            number_shipment = 0
            if len(down_line) == 6:
                number_shipment = str(down_line[4][1]) + str(down_line[5][1])
            elif len(down_line) == 7:
                number_shipment = str(down_line[4][1]) + str(down_line[5][1]) + str(down_line[6][1])

            if data != 0:
                print("data", data)
                out_dir_json.mkdir(parents=True, exist_ok=True)
                output_path_json = out_dir_json / f"{img_path.stem}.json"
                print(output_path_json)
                with open(output_path_json, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)

        
            else:
                print("Не удалось распознать дату")

            annotated_frame = result.plot()
        
            #cv2.line(annotated_frame, start_point, end_point, (0, 0, 255), 5)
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
