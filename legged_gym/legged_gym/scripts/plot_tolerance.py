
import numpy as np
import torch
import matplotlib.pyplot as plt

def sigmoid(x, value_at_1):
    scale = np.sqrt(-2 * np.log(value_at_1))
    return torch.exp(-0.5 * (x * scale)**2)


def tolerance(x, bounds=(0.0, 0.0), margin=0.0, value_at_margin=0.1):
    lower, upper = bounds
    assert lower < upper
    assert margin >= 0

    in_bounds = torch.logical_and(lower <= x, x <= upper)
    if margin == 0:
        value = torch.where(in_bounds, 1.0, 0.0)
    else:
        d = torch.where(x < lower, lower - x, x - upper) / margin
        value = torch.where(in_bounds, 1.0, sigmoid(d.double(), value_at_margin))
    
    return value

x = torch.linspace(-7, 7, 400)  

margins = [0.0, 1.0, 2.0]
value_at_margins = [0.1, 0.5]


plt.figure(figsize=(12, 8))
for margin in margins:
    for value_at_margin in value_at_margins:
        y = tolerance(x, bounds=(-1.0, 1.0), margin=margin, value_at_margin=value_at_margin)
        label = f'margin={margin}, value_at_margin={value_at_margin}'
        plt.plot(x.numpy(), y.numpy(), label=label)


plt.title('Tolerance Function')
plt.xlabel('x')
plt.ylabel('tolerance(x)')
plt.legend()
plt.grid(True)
plt.show()