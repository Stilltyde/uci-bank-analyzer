StandardScaler вычисляет среднее и стандартное отклонение на обучающей выборке: 

```math
z = \frac{x - \mu_{\mathrm{train}}}{\sigma_{\mathrm{train}}}
```

RobustScaler использует медиану и межквартильный размах обучающей выборки:

```math
z = \frac{x - Q_{2,\mathrm{train}}}{Q_{3,\mathrm{train}} - Q_{1,\mathrm{train}}}
```

Логарифмическое преобразование выполняется до стандартизации: 

```math
x' = \ln(1+x)
```
