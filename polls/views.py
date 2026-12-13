
from django.shortcuts import get_object_or_404, render, redirect
from django.db.models import F
from django.views.decorators.http import require_POST
from .models import Question


def index(request):
    questions = Question.objects.order_by("-pub_date")
    return render(request, "polls/index.html", {
        "questions": questions
    })


def detail(request, question_id):
    question = get_object_or_404(Question, pk=question_id)
    return render(request, "polls/detail.html", {
        "question": question
    })


def results(request, question_id):
    question = get_object_or_404(Question, pk=question_id)
    return render(request, "polls/results.html", {
        "question": question
    })


@require_POST
def vote(request, question_id):
    question = get_object_or_404(Question, pk=question_id)

    choice_id = request.POST.get("choice", "")

    if not choice_id.isdigit():
        return render(request, "polls/detail.html", {
            "question": question,
            "error_message": "Оберіть варіант відповіді."
        })

    updated = question.choice_set.filter(
        pk=choice_id
    ).update(votes=F("votes") + 1)

    if not updated:
        return render(request, "polls/detail.html", {
            "question": question,
            "error_message": "Оберіть коректний варіант відповіді."
        })

    return redirect("polls:results", question_id=question.id)
