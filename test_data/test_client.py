from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import requests

URL = "http://127.0.0.1:8000/analyze"
FILE_PATH = Path(__file__).parent / "raw_signal.txt"

# Отправка POST-запроса с файлом и query-параметром fs
with open(FILE_PATH, "rb") as f:
    response = requests.post(URL, files={"file": f}, params={"fs": 250.0})

response.raise_for_status()
data = response.json()

# Отрисовка исходного и очищенного сигналов с метками QRS
t = np.arange(len(data["raw_signal"])) / data["fs"]
filtered = np.array(data["filtered_signal"])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax1.plot(t, data["raw_signal"], color="gray", label="Исходный сигнал")
ax1.legend()
ax1.set_ylabel("Амплитуда, мВ")
ax1.grid(True)

ax2.plot(t, filtered, label="Отфильтрованный сигнал")
for i, (start, end) in enumerate(data["detected_events"]):
    ax2.axvspan(t[start], t[end], color="orange", alpha=0.3, label="QRS" if i == 0 else "")
    ax2.scatter([t[start], t[end]], [filtered[start], filtered[end]], color=["green", "red"], zorder=5)

ax2.set_ylabel("Амплитуда, мВ")
ax2.set_xlabel("Время, с")
ax2.legend()
ax2.grid(True)
plt.tight_layout()
plt.show()