import numpy as np
import matplotlib.pyplot as plt

# Функции принадлежности входных переменных:
# низкий = trap(0, 0, 2, 5)
# средний = triangle(2, 5, 8)
# высокий = trap(5, 8, 10, 10)

def triangle(x, a, b, c):
    x = np.asarray(x, dtype=float)
    left = (x - a) / (b - a)
    right = (c - x) / (c - b)
    return np.maximum(0.0, np.minimum(left, right))

def trapezoid(x, a, b, c, d):
    x = np.asarray(x, dtype=float)
    result = np.zeros_like(x)

    if b > a:
        rising = (x > a) & (x < b)
        result[rising] = (x[rising] - a) / (b - a)

    plateau = (x >= b) & (x <= c)
    result[plateau] = 1.0

    if d > c:
        falling = (x > c) & (x < d)
        result[falling] = (d - x[falling]) / (d - c)

    return result

def input_memberships(x):
    """Степени принадлежности входа термам: низкий, средний, высокий."""
    return np.array([
        trapezoid(np.array([x]), 0, 0, 2, 5)[0],
        triangle(np.array([x]), 2, 5, 8)[0],
        trapezoid(np.array([x]), 5, 8, 10, 10)[0]
    ])

def output_memberships(x):
    """Функции принадлежности выходного риска."""
    return [
        trapezoid(x, 0, 0, 25, 50),      # низкий
        triangle(x, 25, 50, 75),         # средний
        trapezoid(x, 50, 75, 100, 100)   # высокий
    ]

# Строки: вероятность проблемы — низкая, средняя, высокая.
# Столбцы: тяжесть последствий — низкая, средняя, высокая.
# Числа: 0 = низкий риск, 1 = средний, 2 = высокий.
RULES = [
    [0, 0, 1],
    [0, 1, 2],
    [1, 2, 2]
]

def infer_risk(probability, impact):
    """Нечёткий вывод Мамдани с min, max и центроидом."""
    p = input_memberships(probability)
    i = input_memberships(impact)

    # Находим силу срабатывания правил для каждого выходного терма.
    strengths = np.zeros(3)

    for p_term in range(3):
        for i_term in range(3):
            output_term = RULES[p_term][i_term]
            firing_strength = min(p[p_term], i[i_term])
            strengths[output_term] = max(
                strengths[output_term], firing_strength
            )

    # Формируем и объединяем выходные нечёткие множества.
    output_range = np.linspace(0, 100, 1001)
    output_sets = output_memberships(output_range)

    clipped_sets = [
        np.minimum(strengths[k], output_sets[k])
        for k in range(3)
    ]
    aggregated = np.maximum.reduce(clipped_sets)

    # При равномерной сетке сумма приближает интеграл центроида.
    denominator = np.sum(aggregated)
    if denominator == 0:
        score = 0.0
    else:
        score = np.sum(output_range * aggregated) / denominator

    category_memberships = output_memberships(np.array([score]))
    category_values = [float(mf[0]) for mf in category_memberships]
    labels = ["низкий", "средний", "высокий"]
    category = labels[int(np.argmax(category_values))]

    return score, category, output_range, aggregated

# Пример входных значений по условной шкале от 0 до 10.
probability = 6.5
impact = 7.2

score, category, output_range, aggregated = infer_risk(
    probability, impact
)

print(f"Вероятность проблемы: {probability:.1f} из 10")
print(f"Тяжесть последствий: {impact:.1f} из 10")
print(f"Итоговая оценка: {score:.1f} из 100")
print(f"Категория риска: {category}")

# Графики функций принадлежности и результата.
x_in = np.linspace(0, 10, 301)
x_out = np.linspace(0, 100, 1001)

fig = plt.figure(figsize=(12, 8))

ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(x_in, trapezoid(x_in, 0, 0, 2, 5), label="Низкая")
ax1.plot(x_in, triangle(x_in, 2, 5, 8), label="Средняя")
ax1.plot(x_in, trapezoid(x_in, 5, 8, 10, 10), label="Высокая")
ax1.set_title("Вероятность проблемы")
ax1.set_xlabel("Оценка, баллы")
ax1.set_ylabel("Степень принадлежности")
ax1.legend()
ax1.grid(True)

ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(x_in, trapezoid(x_in, 0, 0, 2, 5), label="Низкая")
ax2.plot(x_in, triangle(x_in, 2, 5, 8), label="Средняя")
ax2.plot(x_in, trapezoid(x_in, 5, 8, 10, 10), label="Высокая")
ax2.set_title("Тяжесть последствий")
ax2.set_xlabel("Оценка, баллы")
ax2.set_ylabel("Степень принадлежности")
ax2.legend()
ax2.grid(True)

ax3 = fig.add_subplot(2, 2, 3)
ax3.plot(x_out, output_memberships(x_out)[0], label="Низкий риск")
ax3.plot(x_out, output_memberships(x_out)[1], label="Средний риск")
ax3.plot(x_out, output_memberships(x_out)[2], label="Высокий риск")
ax3.fill_between(x_out, aggregated, alpha=0.3, label="Результат правил")
ax3.axvline(score, color="black", linestyle="--",
            label=f"Центроид: {score:.1f}")
ax3.set_title("Выходная оценка риска")
ax3.set_xlabel("Риск, баллы")
ax3.set_ylabel("Степень принадлежности")
ax3.legend()
ax3.grid(True)

# Поверхность решений для комбинаций двух входных оценок.
ax4 = fig.add_subplot(2, 2, 4, projection="3d")
grid = np.linspace(0, 10, 31)
P, I = np.meshgrid(grid, grid)
Z = np.zeros_like(P)

for row in range(P.shape[0]):
    for col in range(P.shape[1]):
        Z[row, col] = infer_risk(P[row, col], I[row, col])[0]

ax4.plot_surface(P, I, Z, cmap="viridis")
ax4.set_title("Поверхность решений")
ax4.set_xlabel("Вероятность проблемы")
ax4.set_ylabel("Тяжесть последствий")
ax4.set_zlabel("Итоговый риск")

plt.tight_layout()
plt.show()