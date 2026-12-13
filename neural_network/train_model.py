import tensorflow as tf
from pathlib import Path

# Завантаження набору даних MNIST
mnist = tf.keras.datasets.mnist

(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Нормалізація зображень
x_train = x_train / 255.0
x_test = x_test / 255.0

# Створення нейронної мережі
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(10, activation="softmax")
])

# Налаштування моделі
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# Навчання моделі
model.fit(x_train, y_train, epochs=5)

# Оцінювання точності
loss, accuracy = model.evaluate(x_test, y_test)

print(f"Test accuracy: {accuracy:.2%}")

# Збереження навченої моделі
model_path = Path(__file__).parent / "mnist_model.keras"
model.save(model_path)

print("Model saved successfully!")