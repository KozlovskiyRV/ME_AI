"""
Скрипт для загрузки датасета AI4I 2020 с UCI и сохранения его локально
"""

import os
import sys

try:
    from ucimlrepo import fetch_ucirepo
    import pandas as pd
    
    print("Загрузка датасета AI4I 2020 Predictive Maintenance...")
    
    # Загрузка датасета
    dataset = fetch_ucirepo(id=601)
    
    # Получение данных
    X = dataset.data.features
    y = dataset.data.targets
    
    # Объединение в один DataFrame
    data = pd.concat([X, y], axis=1)
    
    # Создание папки data если её нет
    os.makedirs("data", exist_ok=True)
    
    # Сохранение в CSV
    output_path = "data/predictive_maintenance.csv"
    data.to_csv(output_path, index=False)
    
    print(f"✓ Датасет успешно загружен и сохранён в {output_path}")
    print(f"  Размер: {data.shape[0]} строк, {data.shape[1]} столбцов")
    print(f"  Столбцы: {', '.join(data.columns)}")
    
except ImportError:
    print("ERROR: Модуль 'ucimlrepo' не установлен")
    print("Установите его командой: pip install ucimlrepo")
    sys.exit(1)
except Exception as e:
    print(f"ERROR: Ошибка при загрузке датасета: {e}")
    sys.exit(1)
