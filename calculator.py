"""Логика калькулятора
Используются стандартные методы линейной алгебры:
    определитель - формулы 2x2 и 3x3 (правило Саррюса), для больших матриц - приведение к треугольному виду;
    ранг - элементарные преобразования строк до ступенчатого вида;
    СЛАУ - обратная матрица через алгебраические дополнения / формулы Крамера / метод Гаусса.
"""
from fractions import Fraction
from typing import Callable, NamedTuple


class InputError(Exception):
    """Пользователь ввёл некорректные данные."""


class MathError(Exception):
    """Операция математически невозможна."""

# Вывод чисел, матриц, векторов

def p(x):
    """Отрицательное число берём в скобки: 3·(-2)."""
    return f"({x})" if x < 0 else str(x)


def format_vector(v):
    return "(" + ", ".join(str(x) for x in v) + ")"


def format_matrix(m):
    """Матрица в виде столбика строк, числа выровнены по правому краю."""
    cells = [[str(x) for x in row] for row in m]
    width = max(len(text) for row in cells for text in row)
    return "\n".join("[" + " ".join(t.rjust(width) for t in row) + "]" for row in cells)


def format_system(A, b):
    """Система уравнений: (1)·x1 + (2)·x2 = 5"""
    lines = []
    for row, free_term in zip(A, b):
        left = " + ".join(f"({c})·x{j + 1}" for j, c in enumerate(row))
        lines.append(f"{left} = {free_term}")
    return "\n".join(lines)


def format_solution(x):
    return "\n".join(f"x{i + 1} = {value}" for i, value in enumerate(x))

# 1. Матрицы

def transposed(A):
    """Транспонированная матрица без пояснений: строки становятся столбцами."""
    return [list(column) for column in zip(*A)]


def matrix_add_sub(steps, A, B, sign):
    """A + B (sign = 1) или A - B (sign = -1): действия над соответствующими элементами."""
    if len(A) != len(B) or len(A[0]) != len(B[0]):
        raise MathError("матрицы должны быть одного размера")

    symbol = "+" if sign == 1 else "-"
    result = []
    for i, (row_a, row_b) in enumerate(zip(A, B)):
        row = [a + sign * b for a, b in zip(row_a, row_b)]
        steps.append(f"Строка {i + 1}: {format_vector(row_a)} {symbol} {format_vector(row_b)} = {format_vector(row)}")
        result.append(row)
    return result


def matrix_scale(steps, A, k):
    """k·A: каждый элемент умножается на k."""
    result = []
    for i, row_a in enumerate(A):
        row = [a * k for a in row_a]
        steps.append(f"Строка {i + 1}: {format_vector(row_a)} · {p(k)} = {format_vector(row)}")
        result.append(row)
    return result


def matrix_multiply(steps, A, B):
    """C = A·B, где c_ij = a_i1·b_1j + a_i2·b_2j + ... (строка A на столбец B)."""
    if len(A[0]) != len(B):
        raise MathError("число столбцов первой матрицы должно равняться числу строк второй")

    result = []
    for i, row in enumerate(A):
        result_row = []
        for j in range(len(B[0])):
            column = [B[k][j] for k in range(len(B))]
            value = sum(a * b for a, b in zip(row, column))
            terms = " + ".join(f"{p(a)}·{p(b)}" for a, b in zip(row, column))
            steps.append(f"c{i + 1}{j + 1} = {terms} = {value}")
            result_row.append(value)
        result.append(result_row)
    return result


def matrix_transpose(steps, A):
    steps.append("Строки матрицы записываем как столбцы: элемент a_ij переходит на место a_ji")
    return transposed(A)


# Определитель

def det_2x2(steps, A):
    """| a b |
       | c d |  =  a·d - b·c"""
    a, b = A[0]
    c, d = A[1]
    value = a * d - b * c
    steps.append(f"det = a11·a22 - a12·a21 = {p(a)}·{p(d)} - {p(b)}·{p(c)} = {value}")
    return value


def det_3x3(steps, A):
    """Правило треугольников (Саррюса).

    Со знаком «+»: главная диагональ и два «треугольника» рядом с ней.
    Со знаком «-»: побочная диагональ и два «треугольника» рядом с ней.
    """
    plus = [(A[0][0], A[1][1], A[2][2]),
            (A[0][1], A[1][2], A[2][0]),
            (A[0][2], A[1][0], A[2][1])]
    minus = [(A[0][2], A[1][1], A[2][0]),
             (A[0][0], A[1][2], A[2][1]),
             (A[0][1], A[1][0], A[2][2])]

    plus_sum = sum(x * y * z for x, y, z in plus)
    minus_sum = sum(x * y * z for x, y, z in minus)
    plus_text = " + ".join(f"{p(x)}·{p(y)}·{p(z)}" for x, y, z in plus)
    minus_text = " + ".join(f"{p(x)}·{p(y)}·{p(z)}" for x, y, z in minus)

    steps.append("Правило треугольников (Саррюса): det = (сумма «плюс») - (сумма «минус»)")
    steps.append(f"Сумма «плюс»  = {plus_text} = {plus_sum}")
    steps.append(f"Сумма «минус» = {minus_text} = {minus_sum}")
    steps.append(f"det = {plus_sum} - {p(minus_sum)} = {plus_sum - minus_sum}")
    return plus_sum - minus_sum


def det_triangular(steps, A):
    """Определитель большой матрицы: приводим к треугольному виду.

    Свойства определителя:
    * прибавление к строке другой строки, умноженной на число, определитель не меняет;
    * перестановка двух строк меняет знак определителя;
    * определитель треугольной матрицы равен произведению диагональных элементов.
    """
    n = len(A)
    m = [row[:] for row in A]
    sign = 1

    for col in range(n):
        # ищем в столбце ненулевой элемент(опорный) на диагонали или ниже
        pivot = next((r for r in range(col, n) if m[r][col] != 0), None)
        if pivot is None:
            steps.append(f"В столбце {col + 1} на диагонали и ниже все элементы равны 0, поэтому det = 0")
            return Fraction(0)

        if pivot != col:
            m[col], m[pivot] = m[pivot], m[col]
            sign = -sign
            steps.append(f"Меняем местами строки {col + 1} и {pivot + 1} (знак определителя меняется):\n{format_matrix(m)}")

        # обнуляем элементы столбца под опорным
        for r in range(col + 1, n):
            factor = m[r][col] / m[col][col]
            if factor != 0:
                m[r] = [x - factor * y for x, y in zip(m[r], m[col])]
                steps.append(f"Из строки {r + 1} вычитаем строку {col + 1}, умноженную на {factor}:\n{format_matrix(m)}")

    value = sign
    for i in range(n):
        value *= m[i][i]
    diagonal = "·".join(p(m[i][i]) for i in range(n))
    steps.append(f"Матрица треугольная. det = ({sign})·{diagonal} = {value}")
    return value


def determinant(steps, A):
    if len(A) != len(A[0]):
        raise MathError("определитель существует только у квадратных матриц")

    n = len(A)
    if n == 1:
        steps.append(f"Определитель матрицы 1×1 равен её элементу: {A[0][0]}")
        return A[0][0]
    if n == 2:
        return det_2x2(steps, A)
    if n == 3:
        return det_3x3(steps, A)
    return det_triangular(steps, A)


# Ранг

def to_echelon_form(steps, matrix, columns):
    """Приведение к ступенчатому виду элементарными преобразованиями строк (прямой ход).

    Работает только с первыми `columns` столбцами при выборе опорных элементов.
    Возвращает преобразованную матрицу и номера столбцов, в которых нашлись опорные элементы.
    """
    m = [row[:] for row in matrix]
    pivot_columns = []
    row = 0  # в этой строке ищем следующий опорный элемент

    for col in range(columns):
        if row == len(m):
            break
        pivot = next((r for r in range(row, len(m)) if m[r][col] != 0), None)
        if pivot is None:
            continue  # в столбце нечего обнулять, идём к следующему

        if pivot != row:
            m[row], m[pivot] = m[pivot], m[row]
            steps.append(f"Меняем местами строки {row + 1} и {pivot + 1}:\n{format_matrix(m)}")

        for r in range(row + 1, len(m)):
            factor = m[r][col] / m[row][col]
            if factor != 0:
                m[r] = [x - factor * y for x, y in zip(m[r], m[row])]
                steps.append(f"Из строки {r + 1} вычитаем строку {row + 1}, умноженную на {factor}:\n{format_matrix(m)}")

        pivot_columns.append(col)
        row += 1

    return m, pivot_columns


def matrix_rank(steps, A):
    """Ранг - число ненулевых строк ступенчатой матрицы."""
    steps.append("Приводим матрицу к ступенчатому виду элементарными преобразованиями строк.")
    echelon, pivot_columns = to_echelon_form(steps, A, len(A[0]))
    steps.append(f"Ненулевых строк в ступенчатой матрице: {len(pivot_columns)}")
    return len(pivot_columns)

# 2. Системы линейных уравнений  A·x = b

def check_square_system(A):
    if len(A) != len(A[0]):
        raise MathError("метод применим, только если число уравнений равно числу неизвестных")


# Матричный метод

def minor_matrix(A, i, j):
    """Матрица A без строки i и столбца j."""
    return [row[:j] + row[j + 1:] for r, row in enumerate(A) if r != i]


def algebraic_complement(steps, A, i, j):
    """A_ij = (-1)^(i+j) · M_ij, где минор M_ij - определитель матрицы без строки i и столбца j."""
    if len(A) == 1:
        return Fraction(1)

    minor = determinant([], minor_matrix(A, i, j))  # пустой список: шаги минора не показываем
    sign = 1 if (i + j) % 2 == 0 else -1
    value = sign * minor
    steps.append(f"A{i + 1}{j + 1} = (-1)^{i + j + 2} · M{i + 1}{j + 1} = {p(sign)}·{p(minor)} = {value}")
    return value


def inverse_matrix(steps, A):
    """A^(-1) = (1/det A) · A*, где A* - транспонированная матрица алгебраических дополнений."""
    det = determinant(steps, A)
    steps.append(f"det(A) = {det}")
    if det == 0:
        raise MathError("определитель равен 0, обратной матрицы не существует")

    n = len(A)
    steps.append("Находим алгебраические дополнения всех элементов:")
    cofactors = [[algebraic_complement(steps, A, i, j) for j in range(n)] for i in range(n)]
    steps.append(f"Матрица алгебраических дополнений:\n{format_matrix(cofactors)}")

    adjugate = transposed(cofactors)
    steps.append(f"Транспонируем её (присоединённая матрица A*):\n{format_matrix(adjugate)}")

    inverse = [[x / det for x in row] for row in adjugate]
    steps.append(f"A^(-1) = A* / det(A):\n{format_matrix(inverse)}")
    return inverse


def solve_matrix_method(steps, A, b):
    """x = A^(-1) · b"""
    check_square_system(A)
    inverse = inverse_matrix(steps, A)

    steps.append("Решение x = A^(-1)·b (строка обратной матрицы умножается на столбец b):")
    x = []
    for i, row in enumerate(inverse):
        value = sum(r * free for r, free in zip(row, b))
        terms = " + ".join(f"{p(r)}·{p(free)}" for r, free in zip(row, b))
        steps.append(f"x{i + 1} = {terms} = {value}")
        x.append(value)
    return format_solution(x)


# Метод Крамера

def solve_cramer(steps, A, b):
    """x_i = Δ_i / Δ, где Δ = det A, а Δ_i - определитель A с заменой i-го столбца на b."""
    check_square_system(A)
    n = len(A)

    delta = determinant(steps, A)
    steps.append(f"Главный определитель Δ = {delta}")
    if delta == 0:
        raise MathError("Δ = 0, метод Крамера неприменим (решений нет или их бесконечно много)")

    x = []
    for i in range(n):
        replaced = [row[:i] + [b[r]] + row[i + 1:] for r, row in enumerate(A)]
        delta_i = determinant([], replaced)
        value = delta_i / delta
        steps.append(
            f"Заменяем столбец {i + 1} столбцом свободных членов:\n{format_matrix(replaced)}\n"
            f"Δ{i + 1} = {delta_i}\n"
            f"x{i + 1} = Δ{i + 1} / Δ = {delta_i} / {delta} = {value}"
        )
        x.append(value)
    return format_solution(x)


# Метод Гаусса

def format_expression(values, free_columns):
    """[2, 3, -1] при свободных x3, x4  ->  «2 + 3·x3 - 1·x4»."""
    text = str(values[0])
    for coefficient, col in zip(values[1:], free_columns):
        if coefficient != 0:
            sign = "+" if coefficient > 0 else "-"
            text += f" {sign} {abs(coefficient)}·x{col + 1}"
    return text


def solve_gauss(steps, A, b):
    """Метод Гаусса: прямой ход (ступенчатый вид), затем обратный ход (подстановка снизу вверх)."""
    n = len(A[0])  # число неизвестных
    augmented = [row + [free] for row, free in zip(A, b)]
    steps.append(f"Расширенная матрица [A | b]:\n{format_matrix(augmented)}")

    # прямой ход
    steps.append("Прямой ход: приводим матрицу к ступенчатому виду.")
    echelon, pivot_columns = to_echelon_form(steps, augmented, n)

    # проверка совместности (теорема Кронекера-Капелли)
    for row in echelon:
        if all(x == 0 for x in row[:n]) and row[n] != 0:
            raise MathError(f"система несовместна: получилось уравнение 0 = {row[n]}")

    free_columns = [j for j in range(n) if j not in pivot_columns]
    steps.append(f"Ранг = {len(pivot_columns)}, неизвестных = {n}. "
                 + ("Решение единственное." if not free_columns
                    else f"Свободные неизвестные: {', '.join(f'x{j + 1}' for j in free_columns)}."))

    # обратный ход
    # Каждая неизвестная хранится как [число, коэф. при 1-й свободной, коэф. при 2-й свободной, ...].
    # Если свободных неизвестных нет, это просто [число].
    size = 1 + len(free_columns)
    solution = [None] * n
    for k, col in enumerate(free_columns):
        solution[col] = [Fraction(int(i == k + 1)) for i in range(size)]  # x_col = 1·(само себя)

    steps.append("Обратный ход: идём по строкам снизу вверх и находим неизвестные.")
    for row_index in reversed(range(len(pivot_columns))):
        col = pivot_columns[row_index]
        row = echelon[row_index]

        # a·x_col + (уже известные неизвестные справа) = b   =>   x_col = (b - ...) / a
        value = [row[n]] + [Fraction(0)] * (size - 1)
        for j in range(col + 1, n):
            value = [v - row[j] * s for v, s in zip(value, solution[j])]
        value = [v / row[col] for v in value]
        solution[col] = value

        if free_columns:
            steps.append(f"x{col + 1} = {format_expression(value, free_columns)}")
        else:
            known = "".join(f" - {p(row[j])}·{p(solution[j][0])}" for j in range(col + 1, n))
            steps.append(f"x{col + 1} = ({row[n]}{known}) / {p(row[col])} = {value[0]}")

    # ответ
    if not free_columns:
        return format_solution([s[0] for s in solution])

    lines = ["Система имеет бесконечно много решений:"]
    for j in range(n):
        if j in free_columns:
            lines.append(f"x{j + 1} - любое число")
        else:
            lines.append(f"x{j + 1} = {format_expression(solution[j], free_columns)}")
    return "\n".join(lines)

# 3. Векторы

def check_same_length(a, b):
    if len(a) != len(b):
        raise MathError("векторы должны иметь одинаковую размерность")


def check_3d(*vectors):
    if any(len(v) != 3 for v in vectors):
        raise MathError("векторное и смешанное произведения определены только для трёхмерных векторов")


def vector_add_sub(steps, a, b, sign):
    """a + b или a - b: действия над соответствующими координатами."""
    check_same_length(a, b)
    symbol = "+" if sign == 1 else "-"
    result = [x + sign * y for x, y in zip(a, b)]
    for i, (x, y, r) in enumerate(zip(a, b, result)):
        steps.append(f"Координата {i + 1}: {p(x)} {symbol} {p(y)} = {r}")
    return result


def vector_scale(steps, a, k):
    """k·a: каждая координата умножается на k."""
    result = [x * k for x in a]
    for i, (x, r) in enumerate(zip(a, result)):
        steps.append(f"Координата {i + 1}: {p(x)} · {p(k)} = {r}")
    return result


def dot_product(steps, a, b):
    """Скалярное произведение: a·b = a1·b1 + a2·b2 + ... + an·bn."""
    check_same_length(a, b)
    value = sum(x * y for x, y in zip(a, b))
    terms = " + ".join(f"{p(x)}·{p(y)}" for x, y in zip(a, b))
    steps.append(f"Сумма произведений соответствующих координат: {terms} = {value}")
    return value


def cross_product(steps, a, b):
    """Векторное произведение - разложение определителя | i j k / a1 a2 a3 / b1 b2 b3 | по первой строке:

        x = a2·b3 - a3·b2
        y = a3·b1 - a1·b3     (это уже с учётом знака «минус» перед j)
        z = a1·b2 - a2·b1
    """
    check_3d(a, b)
    a1, a2, a3 = a
    b1, b2, b3 = b
    result = [a2 * b3 - a3 * b2,
              a3 * b1 - a1 * b3,
              a1 * b2 - a2 * b1]
    steps.append(f"x = a2·b3 - a3·b2 = {p(a2)}·{p(b3)} - {p(a3)}·{p(b2)} = {result[0]}")
    steps.append(f"y = a3·b1 - a1·b3 = {p(a3)}·{p(b1)} - {p(a1)}·{p(b3)} = {result[1]}")
    steps.append(f"z = a1·b2 - a2·b1 = {p(a1)}·{p(b2)} - {p(a2)}·{p(b1)} = {result[2]}")
    return result


def mixed_product(steps, a, b, c):
    """Смешанное произведение (a × b)·c: сначала векторное, потом скалярное."""
    check_3d(a, b, c)
    cross = cross_product(steps, a, b)
    steps.append(f"a × b = {format_vector(cross)}. Умножаем скалярно на c:")
    return dot_product(steps, cross, c)

# Каталог операций для веб-интерфейса
# Каждая функция run_* получает steps и данные под именами полей формы
# и возвращает текст ответа.

def run_matrix_add(steps, A, B):
    return format_matrix(matrix_add_sub(steps, A, B, 1))


def run_matrix_sub(steps, A, B):
    return format_matrix(matrix_add_sub(steps, A, B, -1))


def run_matrix_scale(steps, A, k):
    return format_matrix(matrix_scale(steps, A, k))


def run_matrix_mul(steps, A, B):
    return format_matrix(matrix_multiply(steps, A, B))


def run_matrix_transpose(steps, A):
    return format_matrix(matrix_transpose(steps, A))


def run_matrix_det(steps, A):
    return f"det(A) = {determinant(steps, A)}"


def run_matrix_rank(steps, A):
    return f"rank(A) = {matrix_rank(steps, A)}"


def run_vector_add(steps, a, b):
    return format_vector(vector_add_sub(steps, a, b, 1))


def run_vector_sub(steps, a, b):
    return format_vector(vector_add_sub(steps, a, b, -1))


def run_vector_scale(steps, a, k):
    return format_vector(vector_scale(steps, a, k))


def run_vector_dot(steps, a, b):
    return f"a · b = {dot_product(steps, a, b)}"


def run_vector_cross(steps, a, b):
    return f"a × b = {format_vector(cross_product(steps, a, b))}"


def run_vector_mixed(steps, a, b, c):
    return f"(a × b) · c = {mixed_product(steps, a, b, c)}"


class Operation(NamedTuple):
    title: str # название на кнопке
    group: str # раздел меню
    fields: list # что вводит пользователь: ("matrix" | "vector" | "number" | "system", имя)
    run: Callable # функция, выполняющая операцию


MATRICES = "Матрицы"
SLAE = "Системы уравнений (СЛАУ)"
VECTORS = "Векторы"

OPERATIONS = {
    "matrix-add":       Operation("Сложение матриц", MATRICES, [("matrix", "A"), ("matrix", "B")], run_matrix_add),
    "matrix-sub":       Operation("Вычитание матриц", MATRICES, [("matrix", "A"), ("matrix", "B")], run_matrix_sub),
    "matrix-scale":     Operation("Умножение матрицы на число", MATRICES, [("matrix", "A"), ("number", "k")], run_matrix_scale),
    "matrix-mul":       Operation("Перемножение матриц", MATRICES, [("matrix", "A"), ("matrix", "B")], run_matrix_mul),
    "matrix-transpose": Operation("Транспонирование матрицы", MATRICES, [("matrix", "A")], run_matrix_transpose),
    "matrix-det":       Operation("Определитель матрицы", MATRICES, [("matrix", "A")], run_matrix_det),
    "matrix-rank":      Operation("Ранг матрицы", MATRICES, [("matrix", "A")], run_matrix_rank),

    "slae-matrix":      Operation("Матричный метод", SLAE, [("system", "A")], solve_matrix_method),
    "slae-cramer":      Operation("Метод Крамера", SLAE, [("system", "A")], solve_cramer),
    "slae-gauss":       Operation("Метод Гаусса", SLAE, [("system", "A")], solve_gauss),

    "vector-add":       Operation("Сложение векторов", VECTORS, [("vector", "a"), ("vector", "b")], run_vector_add),
    "vector-sub":       Operation("Вычитание векторов", VECTORS, [("vector", "a"), ("vector", "b")], run_vector_sub),
    "vector-scale":     Operation("Умножение вектора на число", VECTORS, [("vector", "a"), ("number", "k")], run_vector_scale),
    "vector-dot":       Operation("Скалярное произведение", VECTORS, [("vector", "a"), ("vector", "b")], run_vector_dot),
    "vector-cross":     Operation("Векторное произведение", VECTORS, [("vector", "a"), ("vector", "b")], run_vector_cross),
    "vector-mixed":     Operation("Смешанное произведение", VECTORS, [("vector", "a"), ("vector", "b"), ("vector", "c")], run_vector_mixed),
}
