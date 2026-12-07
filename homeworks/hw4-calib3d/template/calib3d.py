# -*- coding: utf-8 -*-
"""Учебная копия исходного решения: добавлены русские пояснения."""
# Подключаем разбор аргументов командной строки.
import argparse
# Подключаем чтение и запись JSON (текстовый формат словарей).
import json
# Path нужен для работы с путями и каталогами.
from pathlib import Path

# OpenCV предоставляет чтение изображений, калибровку и стереосопоставление.
import cv2
# NumPy нужен для работы с числовыми массивами и матрицами.
import numpy as np


def read_image(path):
    """
    Читает фотографию с диска в массив цветов.
    path — путь к PNG/JPEG, передаётся detect_board или main.
    Результат: uint8 (H,W,3), H — высота, W — ширина в пикселях;
    image[v,u] = [B,G,R] (синий, зелёный, красный), каждый канал 0..255.
    """
    # Читаем байты файла, затем OpenCV декодирует их в цветной массив (H,W,3) BGR; fromfile поддерживает кириллицу в пути.
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    # Если OpenCV не смог получить изображение, вернулось None.
    if image is None:
        # Останавливаемся с сообщением о конкретном файле.
        raise ValueError('Не удалось прочитать ' + str(path))
    # Возвращаем прочитанную фотографию.
    return image


def board_points(columns, rows, square_m):
    """
    TODO 1. Создаёт известные физические координаты внутренних углов доски.
    columns, rows — число внутренних углов по горизонтали и вертикали, вводятся пользователем.
    square_m — измеренная длина стороны клетки в метрах (например, 0.03).
    Результат: float32 (columns*rows,3), каждая строка — (X,Y,Z) в метрах
    от первого внутреннего угла доски; X вдоль ряда, Y вдоль столбца, Z=0.
    Например, для 3 столбцов, 2 рядов и 0.03 м: (0,0,0), (0.03,0,0),
    (0.06,0,0), (0,0.03,0), (0.03,0.03,0), (0.06,0.03,0).
    Эти координаты detect_board передаёт в calibrate; порядок совпадает с порядком
    углов, найденных OpenCV на фото.
    """
    # Проверяем, что есть хотя бы один угол по каждой оси, а сторона клетки — конечное положительное число.
    if columns < 1 or rows < 1 or not np.isfinite(square_m) or square_m <= 0:
        # При некорректных входных данных прекращаем вычисление.
        raise ValueError('Некорректные параметры шахматной доски')
    # Строим две таблицы (rows,columns): x хранит номер столбца, y — номер ряда. Например x=[[0,1,2],[0,1,2]], y=[[0,0,0],[1,1,1]].
    x, y = np.meshgrid(np.arange(columns), np.arange(rows))
    # Создаём N строк по три нуля: место для координат X,Y,Z каждого угла доски.
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    # Разворачиваем x и y по строкам, соединяем в (N,2) и умножаем номера клеток на их длину в метрах. Заполняем первые два столбца; Z остаётся 0.
    points[:, :2] = np.column_stack((x.ravel(), y.ravel())) * square_m
    # Возвращаем координаты углов в метрах в порядке обхода рядов.
    return points


def reprojection_errors(objects, images, K, distortion, rvecs, tvecs):
    """
    TODO 2. Проверяет, насколько хорошо уже найденные параметры камеры объясняют фотографии.
    objects — список из M массивов (N,3): физические координаты N углов доски в метрах,
    из board_points (через detect_board) либо готового NPZ. M — число фотографий.
    images — список из M массивов (N,1,2) или (N,2): координаты тех же углов
    на каждой фотографии в пикселях (u вправо, v вниз); из detect_board/NPZ.
    K — матрица (3,3) из calibrateCamera: [[fx,0,cx],[0,fy,cy],[0,0,1]].
    fx,fy — фокусные расстояния в пикселях; (cx,cy) — положение на фото,
    соответствующее направлению строго вперёд от камеры.
    distortion — коэффициенты искажения объектива (обычно (1,5)), из calibrateCamera.
    rvecs, tvecs — списки из M векторов (3,1), из calibrateCamera:
    rvec задаёт поворот доски относительно камеры (направление оси и угол),
    tvec — положение первого угла доски относительно центра камеры, в метрах.
    Результат: float64 (M,), ошибка каждой фотографии в пикселях: sqrt(среднее
    квадратов евклидовых расстояний между вычисленными и найденными на фото углами).
    Здесь параметры НЕ обучаются; cv2.projectPoints только вычисляет проекции.
    """
    # Каждому снимку должны соответствовать физические углы, найденные пиксели, поворот и перенос.
    if not (len(objects) == len(images) == len(rvecs) == len(tvecs)):
        # Если число снимков в списках разное, нельзя сопоставить их корректно.
        raise ValueError('Количество поз и наблюдений не совпадает')
    # Создаём пустой список: будем добавлять по одной ошибке на снимок.
    errors = []
    # zip берёт четыре объекта одного снимка: obj=(N,3) в метрах, observed=(N,1,2) в пикселях, rvec и tvec по 3 числа.
    for obj, observed, rvec, tvec in zip(objects, images, rvecs, tvecs):
        # OpenCV вычисляет, в каких пикселях должны находиться известные физические углы при заданных параметрах. Не подбирает параметры; второй результат (производные) не используем.
        projected, _ = cv2.projectPoints(np.asarray(obj, np.float32),
                                         # Передаём поворот данной доски в формате float64.
                                         np.asarray(rvec, np.float64),
                                         # Передаём перенос в метрах, общую матрицу камеры K и коэффициенты искажения; projected имеет форму (N,1,2).
                                         np.asarray(tvec, np.float64), K, distortion)
        # Приводим оба массива к (N,2) и вычитаем реальные пиксели из вычисленных: residual[i]=(ошибка по u, ошибка по v) в пикселях.
        residual = projected.reshape(-1, 2) - np.asarray(observed).reshape(-1, 2)
        # Если точек нет, среднюю ошибку вычислять не по чему.
        if not len(residual):
            # Останавливаемся с пояснением причины.
            raise ValueError('Пустой набор точек')
        # Для каждой точки считаем du²+dv² (sum axis=1), затем среднее по точкам и квадратный корень. Например (3,4) и (0,0) дают sqrt((25+0)/2) px.
        errors.append(np.sqrt(np.mean(np.sum(residual.astype(np.float64)**2, axis=1))))
    # Возвращаем одномерный массив из M ошибок, одна на фотографию.
    return np.asarray(errors, dtype=np.float64)


def calibrate(objects, images, image_size):
    """
    TODO 3. По известным углам доски и их положениям на фотографиях находит параметры камеры.
    objects — M массивов (N,3), физические координаты углов из board_points/detect_board или NPZ.
    images — M массивов (N,1,2) либо (N,2), пиксельные координаты тех же углов
    из detect_board (findChessboardCornersSB) либо NPZ. M — число снимков, N — число углов.
    image_size — (W,H), ширина и высота фотографий, из detect_board или NPZ.
    Результат — 6 объектов: rms (общая ошибка в пикселях), K (3,3), distortion (обычно (1,5)),
    rvecs и tvecs (по M векторов (3,1)), per_image (M,).
    K описывает перевод координат относительно камеры в пиксели; distortion — искажение
    объектива; rvec/tvec описывают положение и поворот доски на конкретном снимке.
    Внутри cv2.calibrateCamera подбирает эти параметры, минимизируя различия между
    найденными на фото углами и углами, вычисленными по модели камеры.
    """
    # TODO 3
    # Проверяем, что имеется хотя бы три снимка и для каждого есть наблюдения на фото.
    if len(objects) < 3 or len(images) != len(objects):
        # Сообщаем, что данных для калибровки недостаточно.
        raise ValueError('Для калибровки нужно не меньше трёх пар наблюдений')
    # Размер фото должен состоять из двух положительных чисел W,H.
    if len(image_size) != 2 or min(image_size) <= 0:
        # Прекращаем выполнение при ошибочном размере.
        raise ValueError('Некорректный размер изображения')
    # Для каждого снимка превращаем физические точки в (N,3) float32 и размещаем их непрерывно в памяти (формат OpenCV).
    obj = [np.ascontiguousarray(np.asarray(o, dtype=np.float32).reshape(-1, 3))
           # Повторяем преобразование для каждого массива списка objects.
           for o in objects]
    # Пиксельные координаты превращаем в (N,1,2) float32: для каждого угла одна пара (u,v).
    img = [np.ascontiguousarray(np.asarray(p, dtype=np.float32).reshape(-1, 1, 2))
           # Повторяем для каждого снимка из images.
           for p in images]
    # Проверяем по каждому снимку: не меньше 4 точек и одинаковое число физических углов и пикселей.
    if any(len(o) < 4 or len(o) != len(p) for o, p in zip(obj, img)):
        # Нельзя оценить параметры по недостаточным или несогласованным данным.
        raise ValueError('Недостаточно соответствующих точек')
    # Вызываем калибровку OpenCV: библиотека находит K, distortion, отдельные rvec/tvec и общую RMS-ошибку в пикселях.
    rms, K, distortion, rvecs, tvecs = cv2.calibrateCamera(
        # Передаём подготовленные списки, (W,H) целыми числами, None,None — не задаём начальные K и коэффициенты искажения.
        obj, img, tuple(int(x) for x in image_size), None, None)
    # Уже с найденными параметрами вычисляем отдельную ошибку каждого снимка в TODO 2.
    per_image = reprojection_errors(obj, img, K, distortion, rvecs, tvecs)
    # Возвращаем все шесть результатов, чтобы другие функции могли измерять длины или отбрасывать плохие кадры.
    return rms, K, distortion, rvecs, tvecs, per_image


def plane_measure(pixels, K, distortion, rvec, tvec):
    """
    TODO 4. Восстанавливает координаты выбранных пикселей, если известно, что они на плоскости доски.
    pixels — (N,2), N выбранных пользователем пикселей нового фото (u,v), из JSON measure.
    K (3,3), distortion (обычно (1,5)) — параметры камеры из calibrate/JSON калибровки.
    rvec, tvec — по три числа из cv2.solvePnP на новом фото (команда pose).
    Они задают P_camera = R @ P_board + t: R — матрица поворота, t — положение начала доски
    в координатах камеры (метры). Начало доски — первый внутренний угол; её плоскость Z_board=0.
    Результат: (N,3), координаты (X,Y,0) в метрах относительно первого угла доски.
    Один пиксель задаёт целый луч, а не единственную физическую точку. Поэтому сначала
    находим направление луча, затем переводим его в координаты доски и пересекаем с Z=0.
    Расстояние между двумя точками вычисляет main: norm(xyz[1]-xyz[0]).
    """
    # TODO 4
    # Преобразуем выбранные пиксели к float64 (N,1,2), формат входа OpenCV.
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    # OpenCV убирает искажение объектива и переводит пиксель в безразмерные отношения x=X_camera/Z_camera, y=Y_camera/Z_camera. Получаем (N,2).
    normalized = cv2.undistortPoints(pixels, K, distortion).reshape(-1, 2)
    # Добавляем к каждой паре (x,y) единицу: направление луча d=(x,y,1). Любая точка на этом луче в координатах камеры имеет вид λ*d, где λ — глубина в метрах.
    camera_rays = np.column_stack((normalized, np.ones(len(normalized))))
    # Rodrigues превращает тройку rvec (ось и угол поворота) в матрицу R (3,3), переводящую координаты доски в координаты камеры; второй результат не нужен.
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    # Преобразуем перенос в одномерный вектор (3,): координаты начала доски относительно камеры, метры.
    t = np.asarray(tvec, dtype=np.float64).reshape(3)
    # Из P_camera=R@P_board+t получаем P_board=R.T@(P_camera-t). Для центра камеры P_camera=0, значит center=-R.T@t: положение камеры относительно доски, метры.
    center = -R.T @ t
    # Переводим направления лучей в координаты доски. Для столбца было бы R.T@d, но здесь направления лежат в строках (N,3), поэтому справа умножаем на R.
    rays = camera_rays @ R
    # Если у хотя бы одного направления Z-компонента практически 0, луч идёт параллельно плоскости Z_board=0.
    if np.any(np.abs(rays[:, 2]) < 1e-12):
        # У такого луча нельзя однозначно вычислить пересечение с доской через деление на Z-компоненту.
        raise ValueError('Луч параллелен плоскости доски')
    # В координатах доски луч равен center+λ*rays. На доске Z=0, значит center[2]+λ*rays[:,2]=0. Вычисляем λ для каждого пикселя (N,).
    scale = -center[2] / rays[:, 2]
    # Отрицательная или нулевая λ означает, что пересечение не находится перед камерой.
    if np.any(scale <= 0):
        # Не возвращаем физически неподходящие точки.
        raise ValueError('Плоскость находится за камерой')
    # scale[:,None] имеет форму (N,1), умножает все три координаты каждого направления на его λ; добавляем центр камеры, получаем (N,3) в координатах доски.
    xyz = center + scale[:, None] * rays
    # Обнуляем Z доски явно (из-за округления мог остаться очень маленький ненулевой остаток).
    xyz[:, 2] = 0.0
    # Возвращаем физические точки на доске в метрах; длина между ними вычисляется отдельно.
    return xyz


def disparity_metrics(prediction, truth, valid):
    """
    TODO 5. Сравнивает предсказанную диспаратность с известной правильной диспаратностью.
    prediction — (H,W), результат sgbm; prediction[v,u] — разность u_left-u_right для
    пикселя (u,v) левой фотографии, в пикселях; NaN означает, что соответствие не найдено.
    truth — (H,W), эталонная диспаратность из gt.npz; valid — булев (H,W) из того же файла:
    True, если эталон для этого пикселя доступен и его нужно учитывать.
    Результат: словарь valid_pixels (число оцениваемых пикселей), bad2_pct (% ошибок
    больше 2 px или отсутствующих предсказаний), rmse_px (корень из средней квадратичной
    ошибки по всем valid, None при пропусках), coverage_pct (% доступных предсказаний).
    Нельзя просто выкидывать неудачные предсказания из оценки качества.
    """
    # НАЧАЛО МОЕЙ ЧАСТИ — TODO 5
    # Переводим предсказанную диспаратность в float64 (H,W), чтобы безопасно вычислять разности.
    pred = np.asarray(prediction, dtype=np.float64)
    # Так же переводим эталонную диспаратность из gt.npz.
    gt = np.asarray(truth, dtype=np.float64)
    # Булев массив True/False указывает, какие пиксели по эталону нужно оценить.
    mask = np.asarray(valid, dtype=bool)
    # Все три массива должны относиться к одним и тем же пикселям левого снимка.
    if pred.shape != gt.shape or pred.shape != mask.shape:
        # Сообщаем об ошибке, если размеры не совпадают.
        raise ValueError('Размеры prediction, truth и valid должны совпадать')
    # Считаем True в маске: общее число оцениваемых пикселей.
    count = int(np.count_nonzero(mask))
    # Проверяем, что есть хотя бы один такой пиксель и что эталон на всех них — конечные числа.
    if count == 0 or not np.isfinite(gt[mask]).all():
        # Иначе корректно оценить качество невозможно.
        raise ValueError('Нет корректных GT-пикселей')
    # Создаём новую маску: пиксель учитывается в coverage, если в эталоне он valid и предсказанная диспаратность конечна и больше 0. Это ещё НЕ означает, что предсказание точное.
    good = mask & np.isfinite(pred) & (pred > 0)
    # Считаем число оцениваемых пикселей, где имеется допустимое предсказание.
    coverage = int(np.count_nonzero(good))
    # Ошибками считаем все пропуски (count-coverage) плюс допустимые предсказания с |d_pred-d_gt| строго больше 2 px; не считаем пропуски дважды.
    bad = count - coverage + int(np.count_nonzero(np.abs(pred[good] - gt[good]) > 2.0))
    # Если пропусков нет, для всех valid считаем корень из среднего квадрата ошибки в пикселях.
    rmse = (float(np.sqrt(np.mean((pred[mask] - gt[mask]) ** 2)))
            # Если хотя бы один пропуск есть, RMSE возвращаем None, а не скрываем пропуск удалением пикселя.
            if coverage == count else None)
    # Сохраняем число оцениваемых пикселей и процент ошибочных: 100*bad/count.
    return dict(valid_pixels=count, bad2_pct=100.0 * bad / count,
                # Дополняем словарь RMSE и процентом пикселей с допустимым предсказанием.
                rmse_px=rmse, coverage_pct=100.0 * coverage / count)
    # КОНЕЦ МОЕЙ ЧАСТИ — TODO 5


def stereo_depth(disparity, focal_px, baseline_m, doffs=0.0):
    """
    TODO 6. Переводит диспаратность в физическую глубину.
    disparity — (H,W), результат sgbm: d=u_left-u_right в пикселях.
    focal_px — фокусное расстояние по горизонтали в пикселях, K[0,0] из gt.npz.
    baseline_m — расстояние между центрами левой и правой камер в метрах, из gt.npz.
    doffs — cx_right-cx_left в пикселях, из gt.npz (0 по умолчанию).
    Результат: float64 (H,W), depth[v,u] — Z, расстояние вперёд вдоль оси левой камеры
    в метрах, не евклидово расстояние от камеры. NaN — глубина не вычислена.
    Для пары, где соответствующие пиксели лежат в одной строке, Z=f*B/(d+doffs).
    Например, f=500 px, B=0.1 м, d=20 px, doffs=0: Z=2.5 м.
    """
    # Проверяем, что фокусное расстояние — конечное положительное число.
    if not (np.isfinite(focal_px) and focal_px > 0 and
            # Также проверяем расстояние между камерами и конечность поправки doffs.
            np.isfinite(baseline_m) and baseline_m > 0 and np.isfinite(doffs)):
        # При нарушении условий формула глубины неприменима.
        raise ValueError('f, B должны быть положительными, doffs конечным')
    # Сохраняем диспаратность как float64 (H,W), d[v,u] измеряется в пикселях.
    d = np.asarray(disparity, dtype=np.float64)
    # Создаём карту глубины того же размера, пока заполняем её NaN (глубина не известна).
    z = np.full(d.shape, np.nan, dtype=np.float64)
    # Выбираем пиксели с конечной положительной d и положительным знаменателем d+doffs.
    good = np.isfinite(d) & (d > 0) & ((d + doffs) > 0)
    # Только для выбранных пикселей вычисляем Z=f*B/(d+doffs) в метрах; например 500*0.1/20=2.5. Остальные остаются NaN.
    z[good] = float(focal_px) * float(baseline_m) / (d[good] + doffs)
    # Возвращаем глубину для каждого пикселя левого фото.
    return z


def sgbm(left, right, num_disparities=32, block_size=5):
    """
    left,right — (H,W,3) BGR либо (H,W) серые массивы uint8 из read_image; пара уже
    ректифицирована: одна и та же физическая точка на двух фото лежит в одной строке v.
    num_disparities — число проверяемых целых значений d=u_left-u_right: 0..D-1;
    block_size — размер квадратного окна сравнения (в пикселях). Оба из аргументов CLI.
    Результат: float32 (H,W), диспаратность в пикселях, NaN при отсутствии соответствия.
    Внутри OpenCV для каждого пикселя сравнивает его с кандидатами справа при разных d,
    затем выбирает значения с учётом качества сравнения и согласованности соседей.
    Мы не реализуем этот поиск вручную: настраиваем библиотечный объект и вызываем compute.
    """
    # TODO 7 Находит диспаратность для пикселей левой фотографии по двум снимкам.
    # OpenCV требует положительное целое число вариантов диспаратности, кратное 16 (например 32 — варианты 0..31).
    if not isinstance(num_disparities, (int, np.integer)) or num_disparities < 16 or num_disparities % 16:
        # Сообщаем об ошибке параметра, если условие нарушено.
        raise ValueError('num_disparities должен быть положительным кратным 16')
    # Сторона окна должна быть положительным нечётным целым числом (например 5), чтобы у окна был центральный пиксель.
    if not isinstance(block_size, (int, np.integer)) or block_size < 1 or block_size % 2 == 0:
        # При неподходящем размере окна останавливаемся.
        raise ValueError('block_size должен быть нечётным положительным')
    # Превращаем левую и правую фотографии в массивы NumPy a и b.
    a, b = np.asarray(left), np.asarray(right)
    # Проверяем одинаковые размеры и наличие двух осей (серое) либо трёх (цветное).
    if a.shape != b.shape or a.ndim not in (2, 3):
        # Без совпадения размеров не можем применить алгоритм к данной паре.
        raise ValueError('Левая и правая картинки должны иметь одинаковый размер')
    # OpenCV ожидает яркости/цветовые каналы типа uint8 (целые от 0 до 255).
    if a.dtype != np.uint8 or b.dtype != np.uint8:
        # Не принимаем массивы другого типа.
        raise ValueError('SGBM ожидает изображения uint8')
    # Если у изображения три оси, то последняя содержит каналы цвета.
    if a.ndim == 3:
        # Проверяем, что каналов ровно три: синий, зелёный, красный.
        if a.shape[2] != 3:
            # Останавливаемся, если цветовой формат неизвестен.
            raise ValueError('Ожидается серое изображение или BGR')
        # Переводим оба BGR-кадра в серые (H,W), то есть оставляем по одному числу яркости на пиксель.
        a, b = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    # Создаём настроенный объект StereoSGBM; сам поиск будет только при compute ниже.
    matcher = cv2.StereoSGBM_create(
        # Задаём нижнюю границу d=0, число вариантов d и размер окна для сравнения яркостей.
        minDisparity=0, numDisparities=int(num_disparities), blockSize=int(block_size),
        # P1 — штраф за разность диспаратностей соседних пикселей на 1; P2 — за разность больше 1. Так алгоритм предпочитает согласованные значения. Коэффициенты масштабируются площадью окна.
        P1=8 * block_size ** 2, P2=32 * block_size ** 2,
        # Допустимое расхождение при проверке слева-направо и обратно — 1 px; uniquenessRatio=5 требует превосходства лучшего варианта над конкурентами; фильтр мелких областей отключён (0).
        disp12MaxDiff=1, uniquenessRatio=5, speckleWindowSize=0,
        # Выбираем реализацию SGBM_3WAY (вариант агрегации стоимости по направлениям внутри OpenCV).
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    # OpenCV вычисляет диспаратность для каждого пикселя левой фотографии; raw — (H,W) int16, значения хранятся умноженными на 16.
    raw = matcher.compute(a, b)
    # Делим на 16.0, чтобы получить настоящие пиксельные значения; например raw=328 означает d=20.5 px.
    disparity = raw.astype(np.float32) / 16.0
    # При minDisparity=0 значение -16 означает отсутствие соответствия; такие значения (и меньшие) заменяем NaN.
    disparity[raw <= -16] = np.nan
    # Возвращаем (H,W) float32 с диспаратностью для расчёта метрик и глубины.
    return disparity


def point_cloud(depth, K):
    """
    TODO 8. По известной глубине восстанавливает три физические координаты для каждого пикселя.
    depth — (H,W), из stereo_depth; depth[v,u]=Z в метрах вперёд от центра левой камеры.
    K — (3,3) из gt.npz для левой ректифицированной камеры:
    [[fx,0,cx],[0,fy,cy],[0,0,1]]. fx,fy — фокусные расстояния в пикселях;
    (cx,cy) — координаты пикселя, соответствующего направлению строго вперёд.
    Результат: float64 (H,W,3), xyz[v,u]=(X,Y,Z) в метрах от центра левой камеры:
    X положителен вправо, Y вниз, Z вперёд. Если глубина неизвестна — все три NaN.
    Используем обратное преобразование u=fx*X/Z+cx, v=fy*Y/Z+cy:
    X=(u-cx)*Z/fx, Y=(v-cy)*Z/fy.
    Например, fx=fy=800, cx=320, cy=240, u=480, v=320, Z=2 м:
    X=0.4 м, Y=0.2 м, Z=2 м. Результат дальше передаётся write_ply.
    """
    # Превращаем depth из stereo_depth в float64 (H,W); z[v,u] — глубина Z в метрах данного пикселя левой фотографии.
    z = np.asarray(depth, dtype=np.float64)
    # Имя intrinsic здесь означает ту же самую матрицу K, только преобразованную в float64. Новая величина не появляется.
    intrinsic = np.asarray(K, dtype=np.float64)
    # Проверяем, что z — двумерная таблица глубин, а K — матрица 3 на 3.
    if z.ndim != 2 or intrinsic.shape != (3, 3):
        # При неверных формах невозможно сопоставить вычисления с пикселями.
        raise ValueError('Ожидаются карта глубины HxW и матрица K 3x3')
    # Из K извлекаем fx и fy (фокусные расстояния в пикселях по горизонтали и вертикали), через них переводим отклонение пикселя в отношение X/Z и Y/Z.
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    # Проверяем, что оба фокусных расстояния конечны и не равны нулю, потому что ниже будем на них делить.
    if not np.isfinite([fx, fy]).all() or fx == 0 or fy == 0:
        # Прерываем вычисление, если деление невозможно.
        raise ValueError('Неверные фокусные расстояния')
    # Создаём две таблицы координат размера (H,W): v — номер строки (вниз), u — номер столбца (вправо). Например для (2,3) v=[[0,0,0],[1,1,1]], u=[[0,1,2],[0,1,2]].
    v, u = np.indices(z.shape, dtype=np.float64)
    # Вычисляем таблицу X в метрах. intrinsic[0,2]=cx — горизонтальная координата пикселя, соответствующего направлению прямо вперёд. u-cx показывает отклонение в px от него, деление на fx даёт X/Z, умножение на z даёт X.
    # Например u=480,cx=320,fx=800,z=2: X=0.4 м вправо.
    xyz = np.stack(((u - intrinsic[0, 2]) * z / fx,
                    # Аналогично Y: intrinsic[1,2]=cy, (v-cy)*z/fy в метрах вниз. Третья таблица — уже известная глубина z. stack(...,axis=-1) соединяет три (H,W) таблицы в (H,W,3): xyz[v,u]=[X,Y,Z].
                    (v - intrinsic[1, 2]) * z / fy, z), axis=-1)
    # Для пикселей с NaN, бесконечной или неположительной глубиной записываем NaN во все три координаты, поскольку физическая точка не восстановлена.
    xyz[~np.isfinite(z) | (z <= 0)] = np.nan
    # Возвращаем тройки физических координат (X,Y,Z) в метрах относительно центра левой камеры; передаём их в write_ply.
    return xyz


def write_ply(path, xyz, colors):
    """
    Сохраняет восстановленные физические точки и их цвета в текстовый PLY-файл.
    path — путь результата из main; xyz — (H,W,3) из point_cloud, метры;
    colors — (H,W,3) uint8, исходная левая фотография BGR из read_image.
    Невычисленные точки NaN не записываются. Возвращаемого значения нет.
    """
    # Создаём маску (H,W), где True только если все три координаты X,Y,Z конечны.
    valid = np.isfinite(xyz).all(axis=-1)
    # Выбираем N допустимых точек (N,3) и цвета соответствующих пикселей (N,3); [::-1] по каналам меняет BGR на RGB.
    points, rgb = xyz[valid], colors[valid][:, ::-1]
    # Создаём каталог назначения, если он ещё не существует.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Открываем текстовый файл для записи в UTF-8 с переносами строк LF.
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        # Записываем заголовок формата PLY, текстовый вариант, число точек N.
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(points))
        # Указываем три вещественных поля координат X,Y,Z.
        f.write('property float x\nproperty float y\nproperty float z\n')
        # Указываем три целочисленных цветовых поля 0..255 и завершаем заголовок.
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        # Обходим одновременно точку p и соответствующий ей цвет c.
        for p, c in zip(points, rgb):
            # Пишем одну строку: X Y Z (6 знаков после запятой), R G B (целые).
            f.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def detect_board(folder, columns, rows, square_m):
    """
    Читает набор фото доски и находит соответствия физических углов пикселям.
    folder — каталог снимков из CLI; columns,rows — число внутренних углов по двум осям;
    square_m — измеренная сторона клетки в метрах, параметры пользователя.
    Возвращает objects (M массивов (N,3) метров из board_points), images (M массивов
    (N,1,2) пикселей из findChessboardCornersSB), size=(W,H), names (имена M успешных фото).
    N=columns*rows, M — число фото, где найдена доска. Все фото одного размера.
    """
    # Создаём списки физических точек, найденных пикселей, имён успешных фото и пока неизвестный размер.
    objects, images, names, size = [], [], [], None
    # Обходим файлы каталога в сортированном порядке, чтобы результат был воспроизводимым.
    for p in sorted(Path(folder).glob('*')):
        # Проверяем расширение файла, поддерживаем PNG и JPEG.
        if p.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            # Пропускаем остальные файлы.
            continue
        # Читаем очередное фото и получаем один канал яркости (H,W).
        gray = cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)
        # OpenCV ожидает размер (W,H); извлекаем ширину и высоту из формы (H,W).
        current = (gray.shape[1], gray.shape[0])
        # Если размер уже задан предыдущим фото, сравниваем с ним.
        if size is not None and current != size:
            # Для одной калибровки нужны фотографии одинакового разрешения.
            raise ValueError('Все фото калибровки должны иметь один размер')
        # Запоминаем размер кадра.
        size = current
        # OpenCV ищет columns*rows внутренних углов шахматной доски; ok сообщает успех, corners — (N,1,2) пикселей в порядке рядов.
        ok, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
        # Добавляем данные только для фото, где найдены углы.
        if ok:
            # Генерируем физические координаты тех же углов (N,3) из известного размера доски.
            objects.append(board_points(columns, rows, square_m))
            # Сохраняем найденные координаты пикселей этого снимка.
            images.append(corners)
            # Сохраняем имя, чтобы знать, какая ошибка относится к какому файлу.
            names.append(p.name)
    # Возвращаем согласованные списки, размер и имена для калибровки.
    return objects, images, size, names


def calibration_report(objects, images, size, max_error=None):
    """
    Калибрует камеру, при необходимости удаляет фотографии с большой ошибкой и калибрует заново.
    objects,images — списки M массивов (N,3) метров и (N,1,2) пикселей из detect_board/NPZ.
    size — (W,H) из того же источника; max_error — допустимая ошибка фото в px из CLI, None — не удалять.
    Возвращает словарь с K, искажением, поворотами/переносами, ошибками до/после и индексами
    сохранённых фотографий, все массивы преобразованы в списки для JSON.
    """
    # Калибруем по всем снимкам и получаем шесть результатов, включая ошибки каждого фото (последний результат).
    before = calibrate(objects, images, size)
    # Если порог не задан, сохраняем все фото; иначе keep[i]=True для ошибки фото i не выше max_error.
    keep = np.ones(len(objects), bool) if max_error is None else before[-1] <= max_error
    # Считаем оставшиеся фотографии и проверяем минимальное число.
    if keep.sum() < 3:
        # Останавливаемся, если после исключения плохих фото нельзя калибровать.
        raise ValueError('После отбраковки осталось меньше трёх поз')
    # Создаём список физических точек только для сохранённых фотографий.
    selected = calibrate([o for o,k in zip(objects,keep) if k],
                         # Аналогично фильтруем наблюдаемые пиксели тем же keep и заново калибруем с прежним размером.
                         [p for p,k in zip(images,keep) if k], size)
    # Распаковываем шесть результатов повторной калибровки.
    rms, K, distortion, rotations, translations, errors = selected
    # Собираем словарь с общей ошибкой до/после и K; NumPy-массив превращаем в список для JSON.
    return dict(rms_before=float(before[0]), rms_after=float(rms), K=K.tolist(),
                # Сохраняем коэффициенты искажения плоским списком и ошибки всех исходных фотографий.
                distortion=distortion.ravel().tolist(), per_image_before_px=before[-1].tolist(),
                # Добавляем ошибки оставшихся фото и исходные индексы, где keep=True.
                per_image_after_px=errors.tolist(), kept_indices=np.flatnonzero(keep).tolist(),
                # Сохраняем список векторов поворота каждой оставшейся доски.
                rvecs=[r.ravel().tolist() for r in rotations],
                # Сохраняем список векторов переноса доски (метры) и возвращаем словарь.
                tvecs_m=[t.ravel().tolist() for t in translations])


def main():
    """
    Точка входа CLI. Аргументов Python нет; параметры читает из командной строки.
    calibrate: фото/NPZ -> calibration_report -> JSON; pose: новое фото и калибровка -> solvePnP -> JSON;
    measure: пиксели и поза из JSON -> plane_measure -> длина; stereo: пара фото и gt.npz -> sgbm,
    метрики, глубина, облако точек. Печатает JSON, отдельного возвращаемого значения нет.
    """
    # Создаём разборщик параметров командной строки.
    parser = argparse.ArgumentParser(description='HW4: калибровка и 3D')
    # Требуем выбрать одну подкоманду; её имя попадёт в args.command.
    sub = parser.add_subparsers(dest='command', required=True)
    # Добавляем режим калибровки камеры.
    p = sub.add_parser('calibrate')
    # Пользователь обязан выбрать ровно один из двух источников данных.
    source = p.add_mutually_exclusive_group(required=True)
    # Первый источник: готовые массивы наблюдений в NPZ.
    source.add_argument('--observations', help='NPZ: object_points, image_points, image_size')
    # Второй: каталог фотографий шахматной доски.
    source.add_argument('--images', help='Папка фото шахматки')
    # Число внутренних углов по горизонтали (целое, по умолчанию 7).
    p.add_argument('--columns', type=int, default=7)
    # Число внутренних углов по вертикали (целое, по умолчанию 5).
    p.add_argument('--rows', type=int, default=5)
    # Длина стороны клетки в метрах (по умолчанию 0.03).
    p.add_argument('--square-m', type=float, default=0.03)
    # Необязательный порог ошибки фото в пикселях для удаления.
    p.add_argument('--max-error', type=float)
    # Обязательный путь выходного JSON.
    p.add_argument('-o', '--output', required=True)
    # Добавляем режим восстановления глубины по стереопаре.
    p = sub.add_parser('stereo')
    # Обязательный каталог с двумя фото и gt.npz.
    p.add_argument('sample', help='Папка left.png/right.png/gt.npz')
    # Число проверяемых диспаратностей для sgbm (по умолчанию 32).
    p.add_argument('--num-disparities', type=int, default=32)
    # Размер окна сравнения для sgbm (по умолчанию 5).
    p.add_argument('--block-size', type=int, default=5)
    # Обязательный каталог для результатов стерео.
    p.add_argument('-o', '--output', required=True, help='Каталог результата')
    # Добавляем режим измерения длины на плоскости доски.
    p = sub.add_parser('measure')
    # Обязательный путь JSON с параметрами камеры, позой, пикселями и эталонной длиной.
    p.add_argument('spec', help='JSON: K, distortion, rvec, tvec_m, pixels, truth_length_m')
    # Добавляем режим определения положения доски на новом фото.
    p = sub.add_parser('pose')
    # Путь к новому фото доски.
    p.add_argument('image')
    # Путь JSON с результатом calibrate, откуда берутся K и distortion.
    p.add_argument('--calibration', required=True, help='JSON из команды calibrate')
    # Число внутренних углов по горизонтали на новой доске.
    p.add_argument('--columns', type=int, default=7)
    # Число внутренних углов по вертикали на новой доске.
    p.add_argument('--rows', type=int, default=5)
    # Размер клетки новой доски в метрах.
    p.add_argument('--square-m', type=float, default=0.03)
    # Обязательный путь JSON с найденной позой.
    p.add_argument('-o', '--output', required=True)
    # Читаем фактические параметры, переданные пользователем.
    args = parser.parse_args()
    # Если выбран режим калибровки, сначала получаем наблюдения.
    if args.command == 'calibrate':
        # Если указан готовый NPZ, фото заново не обрабатываем.
        if args.observations:
            # Открываем NPZ без загрузки сериализованных Python-объектов.
            with np.load(args.observations, allow_pickle=False) as data:
                # Читаем массивы физических углов, пикселей и (W,H) из файла.
                objects, images, size = data['object_points'], data['image_points'], data['image_size']
        # Иначе пользователь указал папку с фото.
        else:
            # Находим углы через detect_board; список имён в этом режиме не используем (_).
            objects, images, size, _ = detect_board(args.images, args.columns, args.rows, args.square_m)
        # Калибруем и при необходимости повторяем после удаления плохих фото.
        result = calibration_report(objects, images, size, args.max_error)
        # Создаём родительский каталог файла результата.
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        # Сохраняем параметры и ошибки в читаемый JSON.
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    # Если выбран режим стерео, запускаем отдельный конвейер.
    elif args.command == 'stereo':
        # Превращаем путь каталога в Path.
        folder = Path(args.sample)
        # Читаем левый и правый кадры, уже подготовленные и выровненные по строкам.
        left, right = read_image(folder/'left.png'), read_image(folder/'right.png')
        # Открываем файл с эталонными данными и параметрами стереопары.
        with np.load(folder/'gt.npz', allow_pickle=False) as data:
            # Берём эталонную диспаратность (H,W), маску её доступности (H,W) и K левой камеры (3,3).
            truth, valid, K = data['disparity'], data['valid'], data['K']
            # Берём расстояние между камерами в метрах и поправку cx_right-cx_left в пикселях.
            baseline, doffs = float(data['baseline_m']), float(data['doffs'])
        # По паре фото вычисляем диспаратность для каждого пикселя левого кадра (H,W).
        disparity = sgbm(left, right, args.num_disparities, args.block_size)
        # Сравниваем с эталоном и получаем метрики качества.
        result = disparity_metrics(disparity, truth, valid)
        # По диспаратности, фокусу, расстоянию между камерами и поправке вычисляем глубины (H,W) в метрах.
        depth = stereo_depth(disparity, K[0,0], baseline, doffs)
        # Создаём объект пути выходного каталога.
        out = Path(args.output)
        # Создаём сам каталог, если его нет.
        out.mkdir(parents=True, exist_ok=True)
        # Записываем диспаратность и глубину в сжатый NPZ (массивы остаются числовыми).
        np.savez_compressed(out/'result.npz', disparity=disparity, depth_m=depth)
        # Восстанавливаем XYZ по глубине и K и записываем допустимые точки вместе с цветами левого кадра в PLY.
        write_ply(out/'cloud.ply', point_cloud(depth, K), left)
        # Сохраняем словарь метрик в JSON.
        (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    # Если выбран pose, ищем положение доски на новом фото, используя ранее найденные параметры камеры.
    elif args.command == 'pose':
        # Читаем калибровочный JSON.
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        # Извлекаем K и коэффициенты искажения в NumPy float64.
        K, distortion = np.float64(data['K']), np.float64(data['distortion'])
        # Читаем новый кадр и переводим в один канал яркости.
        gray = cv2.cvtColor(read_image(args.image), cv2.COLOR_BGR2GRAY)
        # OpenCV находит пиксельные координаты внутренних углов новой доски (N,1,2).
        found, corners = cv2.findChessboardCornersSB(gray, (args.columns, args.rows))
        # Если углы найти не удалось, оценивать позу не по чему.
        if not found:
            # Сообщаем, что доска не найдена.
            raise ValueError('Доска не найдена на кадре измерения')
        # Генерируем физические координаты N тех же углов (N,3) в метрах.
        objects = board_points(args.columns, args.rows, args.square_m)
        # OpenCV solvePnP подбирает rvec,tvec для нового фото по известным K,distortion и соответствиям физических углов пикселям. Параметры камеры заново не оцениваются.
        ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
        # Проверяем статус решения.
        if not ok:
            # Прерываемся, если оценить позу не удалось.
            raise ValueError('solvePnP не нашёл позу')
        # Собираем K, искажение и найденный поворот в словарь списков для JSON.
        result = dict(K=K.tolist(), distortion=distortion.tolist(), rvec=rvec.ravel().tolist(),
                      # Добавляем перенос и евклидово расстояние от центра камеры до первого угла доски: norm(tvec).
                      tvec_m=tvec.ravel().tolist(), board_origin_distance_m=float(np.linalg.norm(tvec)),
                      # Вычисляем ошибку проекции для одного нового снимка (поэтому каждый аргумент со снимками — список из одного массива).
                      reprojection_rms_px=float(reprojection_errors([objects], [corners], K,
                                               # Передаём искажение, один поворот и перенос; берём единственную ошибку из результата.
                                               distortion, [rvec], [tvec])[0]))
        # Создаём каталог для JSON.
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        # Записываем параметры позы на диск.
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    # Оставшийся режим — measure, измерение длины по заданным пикселям.
    else:
        # Читаем JSON с пикселями, K, искажением, позой и эталонной длиной.
        data = json.loads(Path(args.spec).read_text(encoding='utf-8'))
        # Передаём выбранные пиксели и параметры камеры в plane_measure, чтобы получить точки в метрах на плоскости доски.
        xyz = plane_measure(data['pixels'], np.float64(data['K']), np.float64(data['distortion']),
                            # Передаём также поворот и перенос из pose; результат xyz=(N,3).
                            np.float64(data['rvec']), np.float64(data['tvec_m']))
        # Вычисляем евклидово расстояние между первыми двумя точками (метры).
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        # Сохраняем координаты и длину в словаре.
        result = dict(points_m=xyz.tolist(), length_m=length,
                      # Считаем относительную ошибку длины в процентах по заданной эталонной длине (она должна быть положительной).
                      relative_error_pct=100*abs(length-data['truth_length_m'])/data['truth_length_m'],
                      # Дополняем расстоянием от камеры до начала доски.
                      board_origin_distance_m=float(np.linalg.norm(data['tvec_m'])))
    # Печатаем результат выбранной команды в JSON; запрещаем нестандартные JSON-числа NaN.
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


# Если файл запускается как программа, а не импортируется в тестах, выполняем main.
if __name__ == '__main__':
    # Запускаем разбор аргументов и соответствующий конвейер.
    main()
