
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from pathlib import Path
from functools import lru_cache


MODEL_PATH = Path(__file__).parent / "mnist_model.keras"


@lru_cache(maxsize=1)
def get_model():
    return tf.keras.models.load_model(MODEL_PATH)


# Видалення сторонніх пікселів
def remove_noise(image):
    pixels = np.array(image)
    mask = pixels > 50

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)

    largest_component = []

    for y, x in np.argwhere(mask):

        if visited[y, x]:
            continue

        stack = [(y, x)]
        component = []
        visited[y, x] = True

        while stack:
            cy, cx = stack.pop()
            component.append((cy, cx))

            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):

                    ny = cy + dy
                    nx = cx + dx

                    if (
                        0 <= ny < height
                        and 0 <= nx < width
                        and mask[ny, nx]
                        and not visited[ny, nx]
                    ):
                        visited[ny, nx] = True
                        stack.append((ny, nx))

        if len(component) > len(largest_component):
            largest_component = component

    cleaned = np.zeros_like(pixels)

    for y, x in largest_component:
        cleaned[y, x] = pixels[y, x]

    return Image.fromarray(cleaned)


# Центрування за центром мас
def center_digit(canvas):

    pixels = np.array(canvas, dtype=np.float32)

    total = pixels.sum()

    if total == 0:
        raise ValueError("Зображення не містить цифри.")

    yy, xx = np.indices(pixels.shape)

    center_x = (xx * pixels).sum() / total
    center_y = (yy * pixels).sum() / total

    shift_x = int(round(13.5 - center_x))
    shift_y = int(round(13.5 - center_y))

    return canvas.transform(
        (28, 28),
        Image.Transform.AFFINE,
        (1, 0, -shift_x, 0, 1, -shift_y),
        fillcolor=0
    )


# Розпізнавання цифри
def predict_digit(image_file):

    # Перетворення у відтінки сірого
    image = Image.open(image_file).convert("L")

    # Інвертування світлого фону
    if np.mean(image) > 127:
        image = ImageOps.invert(image)

    # Підвищення контрастності
    image = ImageOps.autocontrast(image)

    # Видалення сторонніх пікселів
    image = remove_noise(image)

    # Виділення основного контуру цифри
    bbox = image.getbbox()

    if bbox is None:
        raise ValueError("Зображення не містить цифри.")

    image = image.crop(bbox)

    # Масштабування зі збереженням пропорцій
    scale = 20 / max(image.size)

    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Відновлення контрастності
    image = ImageOps.autocontrast(image)

    # Створення полотна 28 x 28
    canvas = Image.new("L", (28, 28), 0)

    x = (28 - image.width) // 2
    y = (28 - image.height) // 2

    canvas.paste(image, (x, y))

    # Центрування за центром мас
    canvas = center_digit(canvas)

    # Збереження діагностичних зображень
    canvas.save("debug_digit.png")

    canvas.resize(
        (280, 280),
        Image.Resampling.NEAREST
    ).save("debug_large.png")

    # Нормалізація зображення
    image_array = np.array(
        canvas, dtype=np.float32
    ) / 255.0

    image_array = image_array.reshape(1, 28, 28)

    # Прогноз нейронної мережі
    predictions = get_model().predict(
        image_array, verbose=0
    )

    digit = int(np.argmax(predictions[0]))
    confidence = float(np.max(predictions[0]) * 100)

    return digit, round(confidence, 2)
