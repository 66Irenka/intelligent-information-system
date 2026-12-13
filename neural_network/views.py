
import base64
from io import BytesIO

from django.shortcuts import render
from PIL import Image
from .predict import predict_digit


def index(request):
    context = {}

    if request.method == "POST":
        image = request.FILES.get("image")

        if image:
            try:
                # Підготовка зображення для відображення
                preview = Image.open(image).convert("RGB")
                preview.thumbnail((600, 600))

                buffer = BytesIO()
                preview.save(buffer, format="PNG")

                image_base64 = base64.b64encode(
                    buffer.getvalue()
                ).decode("utf-8")

                # Повернення до початку файлу
                image.seek(0)

                # Розпізнавання цифри
                digit, confidence = predict_digit(image)

                context["digit"] = digit
                context["confidence"] = confidence
                context["image_data"] = (
                    f"data:image/png;base64,{image_base64}"
                )
                context["image_name"] = image.name

            except Exception:
                context["error"] = (
                    "Не вдалося розпізнати зображення."
                )
        else:
            context["error"] = "Оберіть зображення."

    return render(
        request,
        "neural_network/index.html",
        context
    )
