# signal_processor.py
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from config import (
    DEFAULT_FS,
    HPF_CUTOFF_HZ,
    HPF_ORDER,
    MOVING_AVG_WINDOW,
    QRS_BOUNDARY_RATIO,
    QRS_SEARCH_WINDOW_MS,
    REFRACTORY_PERIOD_MS,
    R_PEAK_THRESHOLD_RATIO,
    R_REFINE_WINDOW_SEC,
)


def filter_signal(
    raw_data: np.ndarray,
    fs: float = DEFAULT_FS,
    order: int = HPF_ORDER,
    fc: float = HPF_CUTOFF_HZ,
    win_size: int = MOVING_AVG_WINDOW,
    **kwargs
) -> np.ndarray:
    """
    Предварительная обработка ЭКГ-сигнала:
    - ФВЧ Баттерворта 2-го порядка (0.5 Гц) для устранения дрейфа изолинии.
    - Сглаживание скользящим средним (окно 7 отсчётов) для подавления тремора.
    """
    # Расчёт коэффициентов ФВЧ Баттерворта
    fn = 0.5 * fs  # половина частоты дискретизации (частота Найквиста)
    normal_fc = fc / fn  # нормированная частота среза (от 0 до 1)
    b, a = butter(order, normal_fc, btype="high", analog=False)

    # Фильтрация с нулевой фазой
    prefiltered_data = filtfilt(b, a, raw_data)

    # Расчёт скользящего среднего
    filtered_data = []
    window = []
    for x in prefiltered_data:
        window.append(x)
        filtered_data.append(np.mean(window))
        if len(window) == win_size:
            window.pop(0)

    return np.array(filtered_data, dtype=float)


def detect_events(
    filtered_data: np.ndarray,
    fs: float = DEFAULT_FS,
    threshold_ratio: float = R_PEAK_THRESHOLD_RATIO,
    energy_ratio: float = QRS_BOUNDARY_RATIO,
    pause: float = REFRACTORY_PERIOD_MS,
    qrs_window: float = QRS_SEARCH_WINDOW_MS,
    refine_sec: float = R_REFINE_WINDOW_SEC,
    **kwargs
) -> list:
    """
    Детекция QRS-комплексов:
    Определение границ начала и окончания каждого QRS-комплекса
    по падению энергии первой производной ниже 10% от локального максимума.
    """
    if len(filtered_data) == 0:
        return []

    diff_data = np.gradient(filtered_data)
    energy = diff_data ** 2

    # Расчёт порога и рефрактерного периода
    r_threshold = threshold_ratio * np.max(energy)
    min_distance = max(1, int((pause / 1000.0) * fs))
    rough_peaks, _ = find_peaks(energy, height=r_threshold, distance=min_distance)

    # Уточнение вершины R-пика в малой окрестности
    refine_win = max(1, int(refine_sec * fs))
    r_peaks = []
    for p in rough_peaks:
        left_bound = max(0, p - refine_win)
        right_bound = min(len(filtered_data), p + refine_win + 1)
        exact_r = left_bound + int(np.argmax(np.abs(filtered_data[left_bound:right_bound])))
        r_peaks.append(exact_r)

    # Определение границ QRS по порогу 0.1 * A_max
    half_win = max(1, int((qrs_window / 1000.0) * fs))
    qrs_boundaries = []

    for r_idx in r_peaks:
        win_start = max(0, r_idx - half_win)
        win_end = min(len(energy), r_idx + half_win + 1)

        local_energy = energy[win_start:win_end]
        if len(local_energy) == 0:
            continue

        a_max = np.max(local_energy)
        bound_threshold = energy_ratio * a_max

        # Находим максимумы энергии на левом и правом склонах R-зубца
        left_slope_idx = win_start + int(np.argmax(energy[win_start : r_idx + 1]))
        right_slope_idx = r_idx + int(np.argmax(energy[r_idx:win_end]))

        # Идём от склонов наружу до падения энергии ниже порога
        qrs_start = left_slope_idx
        while qrs_start > win_start and energy[qrs_start] >= bound_threshold:
            qrs_start -= 1

        qrs_end = right_slope_idx
        while qrs_end < win_end - 1 and energy[qrs_end] >= bound_threshold:
            qrs_end += 1

        qrs_boundaries.append([int(qrs_start), int(qrs_end)])

    return qrs_boundaries


def extract_features(filtered_data: np.ndarray, event_indices: list, fs: float = DEFAULT_FS) -> dict:
    """
    Расчёт клинических и статистических параметров ЭКГ:
    - Средняя ширина QRS-комплекса (мс)
    - Максимальная пиковая амплитуда по всему сигналу (артефактный максимум)
    """
    if event_indices:
        durations_samples = [end - start for start, end in event_indices]
        mean_qrs_duration_ms = float((np.mean(durations_samples) / fs) * 1000.0)
    else:
        mean_qrs_duration_ms = 0.0

    max_peak_amplitude = float(np.max(np.abs(filtered_data))) if len(filtered_data) > 0 else 0.0

    features = {
        "mean_amplitude": float(np.mean(filtered_data)),
        "std_amplitude": float(np.std(filtered_data)),
        "mean_qrs_duration_ms": round(mean_qrs_duration_ms, 2),
        "max_peak_amplitude": round(max_peak_amplitude, 4),
    }

    return features


def process_biosignal(raw_signal_list: list, fs: float = DEFAULT_FS) -> dict:
    """Центральная функция управления конвейером обработки."""
    raw_np = np.array(raw_signal_list, dtype=float)

    # Этап 1: Очистка от шумов
    filtered_np = filter_signal(raw_np, fs)

    # Этап 2: Поиск событий / паттернов
    events = detect_events(filtered_np, fs)

    # Этап 3: Расчёт признаков
    features = extract_features(filtered_np, events, fs)

    return {
        "raw_signal": raw_np.tolist(),
        "filtered_signal": filtered_np.tolist(),
        "detected_events": events,
        "calculated_features": features,
    }