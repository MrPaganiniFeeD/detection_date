import re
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


INDIR = Path(r"\\192.168.0.103\CoLab\CS Folders\Learning data\dought\2 pack TEST")
OUTDIR_IMAGE = Path(r"..\out_dir\image")
OUTDIR_JSON = Path(r"..\out_dir\json")
YOLO_PATH = Path(r"..\weight\detect_date_v1.onnx", task ="detect")

CONF = 0.5
IOU = 0.3
SAVE_DETECTION = False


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


def draw_dates_on_image(image, dates_dict, positions=None, font_scale=0.7,
                        font_thickness=2, text_color=(0, 0, 255), bg_color=(255, 255, 255)):
    """
    Рисует три даты на изображении.

    Параметры:
    - image: изображение (numpy array)
    - dates_dict: словарь с датами в формате {"cooked": "15.01.24", "defrost": "18.01.24", "write-off": "23.01.24"}
    - positions: список позиций [(x1, y1), (x2, y2), (x3, y3)] для дат (опционально)
    - font_scale: размер шрифта
    - font_thickness: толщина шрифта
    - text_color: цвет текста в формате BGR
    - bg_color: цвет фона под текстом в формате BGR

    Возвращает:
    - image: изображение с нарисованными датами
    """
    required_keys = ["cooked", "defrost", "write-off"]
    for key in required_keys:
        if key not in dates_dict:
            raise ValueError(f"Отсутствует ключ '{key}' в dates_dict")
    texts = [
        f"1: {dates_dict['cooked']}",
        f"2: {dates_dict['defrost']}",
        f"3: {dates_dict['write-off']}"
    ]

    if positions is None:
        height, width = image.shape[:2]

        start_x = 20
        start_y = 40

        line_spacing = 35

        positions = []
        for i in range(3):
            positions.append((start_x, start_y + i * line_spacing))
    def draw_text_with_background(img, text, position, font=cv2.FONT_HERSHEY_SIMPLEX,
                                  font_scale=font_scale, font_thickness=font_thickness,
                                  text_color=text_color, bg_color=bg_color,
                                  padding=5):
        x, y = position

        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, font_thickness
        )

        rect_x1 = x - padding
        rect_y1 = y - text_height - padding
        rect_x2 = x + text_width + padding
        rect_y2 = y + padding

        cv2.rectangle(img, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color, -1)

        cv2.putText(img, text, (x, y), font, font_scale, text_color, font_thickness)

        return img

    for i, (text, pos) in enumerate(zip(texts, positions)):
        if i == 0:
            color = (0, 255, 0)
        elif i == 1:
            color = (255, 0, 0)
        else:
            color = (0, 0, 255)

        image = draw_text_with_background(image, text, pos, text_color=color)

    return image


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

def divide_line_into_quarters(start_point, end_point):
    """
    Делит отрезок между start_point и end_point на 4 равные части
    и возвращает точки на 1/4, 1/2 и 3/4.
    """
    sx, sy = start_point
    ex, ey = end_point

    # Вычисляем вектор направления
    dx = ex - sx
    dy = ey - sy

    # Точка на 1/4
    x1 = sx + dx * 0.25
    y1 = sy + dy * 0.25

    # Точка на 1/2 (середина)
    x2 = sx + dx * 0.5
    y2 = sy + dy * 0.5

    # Точка на 3/4
    x3 = sx + dx * 0.75
    y3 = sy + dy * 0.75

    return [(int(x1), int(y1)), (int(x2), int(y2)), (int(x3), int(y3))]



def create_data(date_1, date_2, date_3):
    data = {
        "OK": True,
        "cooked": date_1.strftime("%d.%m.%y"),
        "defrost": date_2.strftime("%d.%m.%y"),
        "write-off": date_3.strftime("%d.%m.%y")
    }

    return data

def recovery_date(date_str: str, number_date):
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


    data = create_data(date_1, date_2, date_3)

    return data

def date_recognition(id_1, id_2, month, year, diff_numbers, up_line): # return result (true/false), day
    # print(abs(up_line[id_1][0] - up_line[id_2][0]))
    if abs(up_line[id_1][0] - up_line[id_2][0]) < diff_numbers:
        day = str(up_line[id_1][1]) + str(up_line[id_2][1])
        return True, day
    else:
        return False, 0

def add_month(month):
    month = int(month)
    if month == 12:
        month = 1
    else:
        month += 1
    return str(month)


def find_division_points_on_line(x1, y1, x2, y2, height, width):
    """
    Находит точки деления линии на 4 равные части.
    start_point всегда слева, end_point всегда справа.
    """
    if abs(x2 - x1) < 1e-6:
        if y1 < y2:
            start_point = (int(x1), 0)
            end_point = (int(x1), height)
        else:
            start_point = (int(x1), height)
            end_point = (int(x1), 0)
    else:
        k = (y2 - y1) / (x2 - x1)
        b = y1 - k * x1

        points = []

        # Левая граница (x = 0)
        y = b
        if 0 <= y <= height:
            points.append((0, int(y)))

        # Правая граница (x = width)
        y = k * width + b
        if 0 <= y <= height:
            points.append((width, int(y)))

        # Верхняя граница (y = 0)
        if abs(k) > 1e-6:
            x = -b / k
            if 0 <= x <= width:
                points.append((int(x), 0))

        # Нижняя граница (y = height)
        if abs(k) > 1e-6:
            x = (height - b) / k
            if 0 <= x <= width:
                points.append((int(x), height))

        if len(points) >= 2:
            max_dist = -1
            for i in range(len(points)):
                for j in range(i+1, len(points)):
                    dist = np.sqrt((points[i][0] - points[j][0])**2 +
                                 (points[i][1] - points[j][1])**2)
                    if dist > max_dist:
                        max_dist = dist
                        start_point = points[i]
                        end_point = points[j]
        else:
            direction = np.array([x2 - x1, y2 - y1])
            norm = np.linalg.norm(direction)
            if norm > 0:
                direction = direction / norm

            start_point = (int(x1 - direction[0] * 1000), int(y1 - direction[1] * 1000))
            end_point = (int(x1 + direction[0] * 1000), int(y1 + direction[1] * 1000))

    if start_point[0] > end_point[0]:
        start_point, end_point = end_point, start_point

    # Теперь делим найденную линию на 4 части
    return divide_line_into_quarters(start_point, end_point)



def get_two_nearby_point(original_x, l, r, up_line):
    minim_1 = 10**10
    index_1 = -1

    minim_2 = 10**10
    index_2 = -1

    for i in range(len(up_line)):
        # print(abs(original_x - up_line[i][0]), up_line[i][1])
        if abs(original_x - up_line[i][0]) <= minim_1 and l < up_line[i][0] < r:
            minim_2 = minim_1
            index_2 = index_1

            minim_1 = abs(original_x - up_line[i][0])
            index_1 = i
        elif abs(original_x - up_line[i][0]) <= minim_2 and l < up_line[i][0] < r:
            minim_2 = abs(original_x - up_line[i][0])
            index_2 = i

    # sort
    if up_line[index_1][0] > up_line[index_2][0]:
        return index_2, index_1
    return index_1, index_2


def detection_date(images_dir: Path, out_dir_image: Path, out_dir_json: Path, yolo_model: YOLO, iou: float=0.3, conf: float=0.4):
    image_paths = get_image_paths(images_dir)
    c = 1
    st = datetime.now()
    print(f"Обработка {len(image_paths)} файлов...")
    for img_path in image_paths:
        print(img_path)
        try:
            orig_img = cv2.imread(str(img_path))
            res = OCR_dought(yolo_model, img_path, orig_img)

            print(res)
        except Exception as e:
            with open(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERRCODE_TXT{img_path.name}.txt',
                      'w') as f:
                f.write(f"{e }")
            cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path.name}', orig_img)
            print(e)

        c+=1
    print((datetime.now() - st).total_seconds()/c)
def OCR_dought(yolo_model, img_path,orig_img , conf = 0.5):
            result = {"OK": False}
            results = yolo_model(img_path, conf=conf, iou=0.6, verbose=False)
            # img_name = re.sub(r'[^dought_.*]','', img_path)
            # print(img_name)
            result = results[0]

            image = result.plot()

            diff_number = image.shape[0] // 4  # расстояние между двумя цифрами

            numbers_inf = []  # [0] - center, int, (x, y); [1] - line, bool, True - верхняя, False - нижняя
            centers = []
            for i, box in enumerate(result.boxes):
                x1, y1, x2, y2 = [float(x) for x in box.xyxy[0].tolist()]  # [x1,y1,x2,y2]
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                centers.append((center_x, center_y, int(box.cls[0]), i))

            idx_min = -1
            minim = 10 ** 6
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

            x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)

            division_points = find_division_points_on_line(x1, y1, x2, y2, image.shape[0], image.shape[1])
            quarter_pt, half_pt, three_quarter_pt = division_points

            distance_for_line = 0
            distances = []
            for i in range(len(centers)):
                x0, y0, class_name, id_number = centers[i]
                numerator = abs((x2 - x1) * (y1 - y0) - (x1 - x0) * (y2 - y1))
                denominator = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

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
                center_x = (x1_ + x2_) // 2
                center_y = (y1_ + y2_) // 2
                if i in id_numbers and len(up_line) < 6:
                    up_line.append((center_x, int(box.cls[0])))
                else:
                    down_line.append((center_x, int(box.cls[0])))

            up_line = sorted(up_line, key=lambda x: x[0])
            down_line = sorted(down_line, key=lambda x: x[0])

            # print(up_line)
            # print(down_line)

            if (len(down_line) > 7 or len(down_line) <= 3):
                print(up_line)
                print(down_line)
                print("ОШИБКА детекции нижней строки", len(up_line), len(down_line))
                # print(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path}.png')
                with open(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_TXT{img_path.name}.txt', 'w') as f:
                    f.write(f"ОШИБКА детекции нижней строки, {len(up_line)}, {len(down_line)}")
                cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path.name}', orig_img)
                cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_ANN{img_path.name}', image)
                cv2.imshow("image", image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                return result
            if len(up_line) < 2:
                print("ОШИБКА детекции верхней строки", len(up_line), len(down_line))
                with open(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_TXT{img_path.name}.txt', 'w') as f:
                    f.write(f"ОШИБКА детекции верхней строки, {len(up_line)}, {len(down_line)}")
                cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path.name}', orig_img)
                cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_ANN{img_path.name}', image)
                cv2.imshow("image", image)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                return result

            try:
                month = str(down_line[0][1]) + str(down_line[1][1])
                year = str(down_line[2][1]) + str(down_line[3][1])
                position = 0
                data = 0

                # Шаг 1. Проверяем первую дату
                date_1_ind_1, date_1_ind_2 = get_two_nearby_point(quarter_pt[0], 0, half_pt[0], up_line)
                if date_1_ind_1 != -1 and date_1_ind_2 != -1:
                    is_recognition_1, day_1 = date_recognition(date_1_ind_1, date_1_ind_2, month, year, diff_number,
                                                               up_line)

                if is_recognition_1:
                    date_1_str = day_1 + '.' + month + '.' + year
                    is_date_1, message = validate_date_components(day_1, month, year)
                    # print(date_1_str, message)

                # Шаг 2. Проверяем вторую дату
                date_2_ind_1, date_2_ind_2 = get_two_nearby_point(half_pt[0], quarter_pt[0], three_quarter_pt[0],
                                                                  up_line)
                if date_2_ind_1 != -1 and date_2_ind_2 != -1:
                    is_recognition_2, day_2 = date_recognition(date_2_ind_1, date_2_ind_2, month, year, diff_number,
                                                               up_line)
                if is_recognition_2:
                    if int(day_2) - 3 <= 0:
                        month = add_month(month)
                        if month == "1":
                            year = str(int(year) + 1)
                    date_2_str = day_2 + '.' + month + '.' + year
                    is_date_2, message = validate_date_components(day_2, month, year)
                    # print(date_2_str, message)

                # Шаг 3. Проверяем третью дату
                date_3_ind_1, date_3_ind_2 = get_two_nearby_point(three_quarter_pt[0], half_pt[0], image.shape[1],
                                                                  up_line)
                if date_3_ind_1 != -1 and date_3_ind_2 != -1:
                    is_recognition_3, day_3 = date_recognition(date_3_ind_1, date_3_ind_2, month, year, diff_number,
                                                               up_line)
                if is_recognition_3:
                    if int(day_3) - 5 <= 0:
                        month = add_month(month)
                        if month == "1":
                            year = str(int(year) + 1)
                    date_3_str = day_3 + '.' + month + '.' + year
                    is_date_3, message = validate_date_components(day_3, month, year)
                    # print(date_3_str, message)

                # all true (1, 1, 1)
                if is_date_1 and is_date_2 and is_date_3:
                    # all corrected
                    # print(date_1_str)
                    date_1 = datetime.strptime(date_1_str, "%d.%m.%y")
                    date_2 = datetime.strptime(date_2_str, "%d.%m.%y")
                    date_3 = datetime.strptime(date_3_str, "%d.%m.%y")
                    if abs((date_1 - date_2).days) == 3 and abs((date_2 - date_3).days) == 5:
                        data = create_data(date_1, date_2, date_3)
                    # [0, 1, 1]
                    elif abs((date_1 - date_2).days) != 3 and abs((date_2 - date_3).days) == 5:
                        # udpate date_1
                        date_1 = date_2 - timedelta(days=3)
                        data = create_data(date_1, date_2, date_3)
                    # [1, 0, 1]
                    elif abs((date_1 - date_3).days) == 8 and abs((date_2 - date_3).days) != 5:
                        # udpate date_2
                        date_2 = date_1 + timedelta(days=3)
                        data = create_data(date_1, date_2, date_3)
                    # [1, 1, 0]
                    elif abs((date_1 - date_2).days) == 3 and abs((date_2 - date_3).days) != 5:
                        # udpate date_3
                        date_3 = date_2 + timedelta(days=5)
                        data = create_data(date_1, date_2, date_3)
                elif is_date_1 == True or is_date_2 == True or is_date_3 == True:
                    if is_date_1:
                        # print(is_date_1, "rec")
                        data = recovery_date(date_1_str, 1)
                    elif is_date_2:
                        data = recovery_date(date_2_str, 2)
                    elif is_date_3:
                        data = recovery_date(date_3_str, 3)
                else:
                    print("Не распознал ни одной даты")
                    with open(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_TXT{img_path.name}.txt',
                              'w') as f:
                        f.write(f"Не распознал ни одной даты")
                    cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path.name}', orig_img)
                    cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_ANN{img_path.name}',
                                image)
                    cv2.imshow("image", image)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                    return result

                number_shipment = 0
                if len(down_line) == 6:
                    number_shipment = str(down_line[4][1]) + str(down_line[5][1])
                elif len(down_line) == 7:
                    number_shipment = str(down_line[4][1]) + str(down_line[5][1]) + str(down_line[6][1])

                if data != 0:
                    # print("data", data)
                    return data
                    # out_dir_json.mkdir(parents=True, exist_ok=True)
                    # output_path_json = out_dir_json / f"{img_path.stem}.json"
                    # print(output_path_json)
                    # with open(output_path_json, 'w', encoding='utf-8') as f:
                    #     json.dump(data, f, indent=2, ensure_ascii=False)
                else:
                    print("Не удалось распознать дату")
                    print(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path}.png')
                    with open(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_TXT{img_path.name}.txt',
                              'w') as f:
                        f.write(f"Не удалось распознать дату")
                    cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_{img_path.name}', orig_img)
                    cv2.imwrite(f'//192.168.0.103/CoLab/CS Folders/Learning data/ERR_dought/ERR_ANN{img_path.name}',
                                image)
                    cv2.imshow("image", image)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
                    return result

                # annotated_frame = result.plot()
                # if data != 0:
                #     annotated_frame = draw_dates_on_image(annotated_frame, data)
                #
                # points = division_points
                # colors = [(0, 255, 0), (255, 0, 0), (0, 255, 255)]  # Зеленый, Синий, Желтый
                # labels = ["1/4", "1/2", "3/4"]
                #
                # for i, (px, py) in enumerate(points):
                #     cv2.circle(annotated_frame, (px, py), 8, colors[i], -1)
                #     cv2.putText(annotated_frame, labels[i], (px + 10, py - 10),
                #                 cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)
                #
                #     k = (y2 - y1) / (x2 - x1) if (x2 - x1) != 0 else float('inf')
                #     if k != float('inf'):
                #         b = y1 - k * x1
                #         y_expected = k * px + b
                #         print(f"Точка {labels[i]}: ({px}, {py})")
                #         print(f"  Ожидаемая y: {y_expected:.1f}, Фактическая y: {py}")
                #         print(f"  Разница: {abs(py - y_expected):.1f}")
                # cv2.line(annotated_frame, start_point, end_point, (0, 0, 255), 5)
                # out_dir_image.mkdir(parents=True, exist_ok=True)

                # output_path = out_dir_image / img_path.name
                # cv2.imwrite(output_path, annotated_frame)

            except ValueError as e:
                print(f"  Ошибка обработки даты: {e}")
                return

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
    # main()

    model = YOLO(YOLO_PATH)
    detection_date(INDIR, OUTDIR_IMAGE, OUTDIR_JSON, model)

