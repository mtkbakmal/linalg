"""Веб-интерфейс калькулятора. Запуск: uvicorn main:app --reload"""
import logging
from fractions import Fraction
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from calculator import (
    OPERATIONS, InputError, MathError,
    format_matrix, format_system, format_vector,
)

BASE_DIR = Path(__file__).parent
MAX_SIZE = 10 # максимальный размер матрицы/вектора
MAX_NUMBER_LENGTH = 20 # максимальная длина введённого числа

app = FastAPI(title="Калькулятор матриц и векторов")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


# Чтение данных из формы

def to_number(text):
    text = (text or "").strip().replace(",", ".")
    if not text:
        raise InputError("есть пустое поле")
    if len(text) > MAX_NUMBER_LENGTH:
        raise InputError("слишком длинное число")
    try:
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        raise InputError(f"«{text}» не является числом")


def to_size(params, name):
    try:
        size = int(params.get(name, ""))
    except ValueError:
        raise InputError("размеры должны быть целыми числами")
    if not 1 <= size <= MAX_SIZE:
        raise InputError(f"размер должен быть от 1 до {MAX_SIZE}")
    return size


def read_sizes(fields, params):
    """Размеры всех матриц и векторов: {имя: {"rows": ..., "cols": ...}}."""
    sizes = {}
    for kind, name in fields:
        if kind == "number":
            continue
        rows = 1 if kind == "vector" else to_size(params, f"rows_{name}")
        cols = to_size(params, f"cols_{name}")
        sizes[name] = {"rows": rows, "cols": cols}
    return sizes


def read_values(fields, sizes, form):
    """Числа из формы. Возвращает словарь {имя: значение}."""
    data = {}
    for kind, name in fields:
        if kind == "number":
            data[name] = to_number(form.get(name))
            continue
        rows, cols = sizes[name]["rows"], sizes[name]["cols"]
        if kind == "vector":
            data[name] = [to_number(form.get(f"{name}_{j}")) for j in range(cols)]
        else:  # matrix или system
            data[name] = [
                [to_number(form.get(f"{name}_{i}_{j}")) for j in range(cols)]
                for i in range(rows)
            ]
        if kind == "system":
            data["b"] = [to_number(form.get(f"b_{i}")) for i in range(rows)]
    return data


def describe_inputs(fields, data):
    """Текст «Исходные данные» для первого шага решения."""
    lines = []
    for kind, name in fields:
        if kind == "matrix":
            lines.append(f"Матрица {name}:\n{format_matrix(data[name])}")
        elif kind == "vector":
            lines.append(f"Вектор {name} = {format_vector(data[name])}")
        elif kind == "number":
            lines.append(f"Число {name} = {data[name]}")
        else:
            lines.append(f"Система:\n{format_system(data['A'], data['b'])}")
    return "\n".join(lines)


# Страницы

def get_operation(key):
    operation = OPERATIONS.get(key)
    if operation is None:
        raise HTTPException(status_code=404, detail="Неизвестная операция")
    return operation


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    groups = {}
    for key, operation in OPERATIONS.items():
        groups.setdefault(operation.group, []).append((key, operation.title))
    return templates.TemplateResponse(request, "index.html", {"groups": groups})


@app.get("/op/{key}", response_class=HTMLResponse)
def operation_form(request: Request, key: str):
    """Шаг 1: выбор размеров. Шаг 2 (если размеры переданы): ввод чисел."""
    operation = get_operation(key)
    sizes, error = None, None
    if request.query_params:
        try:
            sizes = read_sizes(operation.fields, request.query_params)
        except InputError as e:
            error = f"Ошибка ввода: {e}"
    context = {"key": key, "op": operation, "sizes": sizes, "error": error}
    return templates.TemplateResponse(request, "op.html", context)


@app.post("/op/{key}", response_class=HTMLResponse)
async def operation_result(request: Request, key: str):
    """Шаг 3: вычисление и вывод решения."""
    operation = get_operation(key)
    form = await request.form()
    steps, answer, error = [], None, None

    try:
        sizes = read_sizes(operation.fields, form)
        data = read_values(operation.fields, sizes, form)
        steps.append("Исходные данные:\n" + describe_inputs(operation.fields, data))
        answer = operation.run(steps, **data)
    except InputError as e:
        error = f"Ошибка ввода: {e}"
    except MathError as e:
        error = f"Операция невозможна: {e}"
    except Exception:
        logging.exception("Сбой при выполнении операции %s", key)
        error = "Сбой при выполнении операции. Попробуйте ещё раз."

    context = {"key": key, "op": operation, "steps": steps, "answer": answer, "error": error}
    return templates.TemplateResponse(request, "result.html", context)
